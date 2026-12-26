# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence DFlash2 block drafter for NVIDIA SM120."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from threading import RLock
from weakref import finalize

import numpy as np
import torch

from flagmega.ir.schemas.states.speculative_verify import DFLASH_TAP_WINDOW
from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit

HIDDEN = 2048
TAP_LAYERS = (19, 23, 27, 31, 35)
CAPACITY = 2112
WINDOW = DFLASH_TAP_WINDOW
_COMMIT_CHUNK = 256
BASE_ROWS = 24000
CONTEXT_ROWS = 1024
HEAD_ROWS = 25088
VOCAB_SIZE = 248320
MASK_ID = 248077


@dataclass(frozen=True)
class DFlash2DraftPrefix:
    keys: torch.Tensor
    values: torch.Tensor
    bounds: torch.Tensor
    selector: tuple[torch.Tensor, ...]
    minimum: int
    end: int | None
    vocabulary: tuple[int, ...]
    next_slot: int


class DFlash2VocabMap:
    """Keep the base columns stable and admit unique out-of-base context IDs in FIFO order."""

    def __init__(self, base_ids, *, vocab_size=VOCAB_SIZE, context_slots=CONTEXT_ROWS, prompt_tail=768):
        self.vocab_size = vocab_size
        self.context_slots = context_slots
        self.prompt_tail = min(prompt_tail, context_slots)
        self.base_ids = tuple(base_ids)
        if context_slots < 1 or prompt_tail < 0 or len(set(self.base_ids)) != len(self.base_ids):
            raise ValueError("invalid DFlash2 draft vocabulary")
        for token in self.base_ids:
            self._validate(token)
        self._base = frozenset(self.base_ids)
        self._base_mask = None
        self.reset()

    @classmethod
    def from_file(cls, path):
        lines = Path(path).read_text().splitlines()
        ids = [int(token) for line in lines for token in line.split("#", 1)[0].split()]
        if len(ids) != BASE_ROWS:
            raise ValueError(f"expected {BASE_ROWS} draft vocabulary IDs, got {len(ids)}")
        return cls(ids)

    @property
    def ids(self):
        return [*self.base_ids, *self._ring]

    def _validate(self, token):
        if not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError(f"DFlash2 token ID out of range: {token}")

    def reset(self):
        self._ring = [-1] * self.context_slots
        self._context = set()
        self._next = 0

    def note_prompt(self, ids):
        if isinstance(ids, torch.Tensor):
            if (ids.device.type == "cpu" and ids.ndim == 1 and ids.numel() >= 1024
                    and ids.dtype in (torch.int32, torch.int64)):
                return self._note_prompt_array(ids.numpy())
            ids = ids.tolist()
        prompt = list(ids)
        for token in prompt:
            self._validate(token)
        if not self.prompt_tail:
            return []
        missing = set()
        first = 0
        for index in range(len(prompt) - 1, -1, -1):
            token = prompt[index]
            if token in self._base or token in self._context or token in missing:
                continue
            if len(missing) == self.prompt_tail:
                first = index + 1
                break
            missing.add(token)
        changes = []
        for token in prompt[first:]:
            if token in missing:
                changes.append(self.note_token(token))
                missing.remove(token)
        return changes

    def _note_prompt_array(self, prompt):
        invalid = (prompt < 0) | (prompt >= self.vocab_size)
        if invalid.any():
            self._validate(int(prompt[invalid.argmax()]))
        if not self.prompt_tail:
            return []

        if self._base_mask is None:
            self._base_mask = np.zeros(self.vocab_size, dtype=np.bool_)
            self._base_mask[list(self.base_ids)] = True
        excluded = self._base_mask
        if self._context:
            excluded = excluded.copy()
            excluded[list(self._context)] = True
        missing = prompt[~excluded[prompt]]

        # The first extra ID encountered from the right ends the search. Within
        # that suffix, admit IDs in order of their first appearance.
        _, reverse_positions = np.unique(missing[::-1], return_index=True)
        if reverse_positions.size > self.prompt_tail:
            boundary = np.partition(reverse_positions, self.prompt_tail)[self.prompt_tail]
            missing = missing[len(missing) - boundary:]
        _, first = np.unique(missing, return_index=True)
        return [self.note_token(token) for token in missing[np.sort(first)].tolist()]

    def note_token(self, token):
        self._validate(token)
        if token in self._base or token in self._context:
            return None
        slot = self._next
        old = self._ring[slot]
        self._context.discard(old)
        self._context.add(token)
        self._ring[slot] = token
        self._next = (slot + 1) % self.context_slots
        return len(self.base_ids) + slot, old, token

    def _rollback(self, changes):
        for column, old, token in reversed(changes):
            self._context.remove(token)
            if old >= 0:
                self._context.add(old)
            self._next = column - len(self.base_ids)
            self._ring[self._next] = old


def _kernels():
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.dflash2 import (
        dyn_conv2,
        gemm_m8,
        ring_attn,
        selector,
    )

    return dyn_conv2, gemm_m8, ring_attn, selector


def _release_commit_words(event, _words):
    # The graph reads pinned words directly, so retain the allocation through
    # the last asynchronous replay even if its session is immediately dropped.
    event.synchronize()


def _row_int8(weight, device, *, group=None):
    """Symmetric INT8 with one scale per row or per group of 32 values."""
    width = weight.shape[1]
    size = width if group is None else group
    codes = torch.empty(weight.shape, device=device, dtype=torch.int8)
    scales = torch.empty(
        (len(weight), width // size), device=device,
        dtype=torch.float32 if group is None else torch.float16,
    )
    # Bound temporary device allocations when attaching beside the target model.
    for offset in range(0, len(weight), 256):
        rows = weight[offset:offset + 256]
        value = rows.to(device=device, dtype=torch.float32, copy=True).view(len(rows), width // size, size)
        scale = value.abs().amax(dim=2) / 127
        reciprocal = torch.where(scale > 0, scale.reciprocal(), 0)
        value.mul_(reciprocal[:, :, None])
        if group is None:
            value.round_()
        else:
            # Q8_0 rounds half away from zero against the FP32 scale.
            value.copy_(value.sign() * (value.abs() + 0.5).floor())
        value.clamp_(-127, 127)
        codes[offset:offset + len(rows)].copy_(value.view_as(rows))
        scales[offset:offset + len(rows)].copy_(scale)
    return codes, scales


def _check_config(config):
    supported = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB_SIZE,
        "num_hidden_layers": len(TAP_LAYERS),
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "is_causal": True,
        "sliding_window": WINDOW,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e7,
        "partial_rotary_factor": 1.0,
        "rope_is_neox_style": True,
        "use_gemma_norm": False,
        "attention_bias": False,
        "attention_sink_bias": False,
        "hidden_act": "silu",
        "layer_types": ["sliding_attention"] * len(TAP_LAYERS),
    }
    draft = {
        "block_size": 8,
        "target_layer_ids": list(TAP_LAYERS),
        "mask_token_id": MASK_ID,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "attention_mode": "gqa",
        "output_multiplier": 1.0,
        "attention_sink_bias": False,
        "attention_value_scale": None,
        "final_logit_softcapping": None,
        "projector_type": None,
    }
    for section, expected in ((config, supported), (config.get("dflash_config", {}), draft)):
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"unsupported DFlash2 config {key}={section.get(key)!r}")


class DFlash2DrafterRuntime:
    """Own one committed sequence, reusable workspaces, and one captured draft graph.

    Table embeddings may reside on this CUDA device or in pinned host memory.
    An embedding callback receives a one-element CUDA int32 tensor and must
    return a contiguous BF16 row on the same device using capture-safe operations.
    The caller keeps the target head table immutable while the runtime owns it.
    """

    @classmethod
    @torch.inference_mode()
    def load(
        cls, dflash2_dir, target_embed_fn_or_table, target_head_weights,
        draft_vocab_path=None, device="cuda:0", *, host_embedding=None, native_submission=None,
    ):
        from safetensors import safe_open

        path = Path(dflash2_dir)
        _check_config(json.loads((path / "config.json").read_text()))
        dev = torch.device(device)
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (12, 0):
            raise ValueError("DFlash2 requires the nvidia-sm120 CUDA target")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if target_head_weights.shape != (VOCAB_SIZE, HIDDEN) or target_head_weights.dtype != torch.bfloat16:
            raise ValueError("target head must be a BF16 [248320, 2048] weight table")
        if target_head_weights.device.type != "cpu" and target_head_weights.device != dev:
            raise ValueError("target head table belongs to another device")
        if draft_vocab_path is None:
            draft_vocab_path = os.environ.get("FLAGMEGA_DFLASH2_VOCAB") or path / "draft_vocab.txt"
        vocab = DFlash2VocabMap.from_file(draft_vocab_path)
        runtime = cls(dev, vocab, target_embed_fn_or_table, target_head_weights, host_embedding=host_embedding,
                      native_submission=native_submission)
        with torch.cuda.device(dev), safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
            runtime._load_weights(weights)
            runtime._allocate()
            for offset in range(0, BASE_ROWS, 1024):
                tokens = vocab.base_ids[offset:offset + 1024]
                runtime._publish_rows([(i, -1, token) for i, token in enumerate(tokens, offset)])
            runtime._done.record()
        return runtime

    def __init__(self, device, vocab, embed, head, *, host_embedding=None, native_submission=None):
        self.device = device
        self.vocab = vocab
        self._embed = embed
        self._host_embedding = host_embedding
        self._head = head.contiguous()
        self._conv, self._gemm, self._attn, self._selector = _kernels()
        self._projection_pdl = (os.environ.get("FLAGMEGA_DFLASH2_PDL", "1") == "1"
                                and torch.cuda.get_device_capability(device)[0] >= 9)
        self._lock = RLock()
        self._done = torch.cuda.Event()
        self._commit_stream = torch.cuda.Stream(device=device)
        self._device_index = self._commit_stream.device.index
        self._copy_driver = cuda_async_submit()
        from flagmega.runtime.backends.triton.cpu_nvfp4_experts import load_dflash_cuda_submit

        source, self._packed_embedding = native_submission or (None, None)
        self._native_submit = load_dflash_cuda_submit(source)
        self._native_draft = getattr(self._native_submit, "dflash_anchor_and_draft_launch", None)
        if source is not None and self._packed_embedding is not None and self._native_draft is None:
            logging.warning("Native DFlash2 draft submission unavailable. Using Python CUDA submission.")
        self._capture_stream = torch.cuda.Stream(device=device)
        self._selector_stream = torch.cuda.Stream(device=device)
        self._graph = None
        self._draft_exec = None
        self.defer_anchor_admission = host_embedding is not None
        self._commit_graph = None
        self._verify_commit = {}
        self._verify_commit_graphs = {}
        self._verify_commit_by_id = {}
        self._end = None
        self.min_pos = 0

    def _load_weights(self, source):
        def read(name, shape):
            value = source.get_tensor(name)
            if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
                raise ValueError(f"unexpected DFlash2 tensor shape or dtype for {name}")
            return value

        def small(name, shape):
            return read(name, shape).to(self.device)

        self.hidden_norm = small("hidden_norm.weight", (HIDDEN,))
        self.final_norm = small("norm.weight", (HIDDEN,))
        selector = "candidate_selector."
        self.sel_h = small(selector + "hidden_projection.weight", (256, HIDDEN))
        self.all_pred = read(selector + "predecessor_codebook", (VOCAB_SIZE, 256)).pin_memory()
        self.all_succ = read(selector + "successor_codebook", (VOCAB_SIZE, 256)).pin_memory()

        def q8(weight):
            codes, scales = _row_int8(weight, self.device, group=32)
            n, k = codes.shape
            # Keep each 16-row projection tile contiguous within a K panel.
            packed = codes.view(n // 16, 16, k // 256, 256).transpose(1, 2).contiguous()
            return packed.view(n, k), scales

        self.fc = q8(read("fc.weight", (HIDDEN, HIDDEN * len(TAP_LAYERS))))

        def conv_weights(weight):
            return weight.view(4, HIDDEN // 16, HIDDEN).transpose(0, 1).reshape(512, HIDDEN).to(self.device)

        layers = []
        for index in range(len(TAP_LAYERS)):
            def layer(name, shape, index=index):
                return read(f"layers.{index}.{name}", shape)

            q = layer("self_attn.q_proj.weight", (HIDDEN, HIDDEN))
            k = layer("self_attn.k_proj.weight", (256, HIDDEN))
            v = layer("self_attn.v_proj.weight", (256, HIDDEN))
            gate = layer("mlp.gate_proj.weight", (6144, HIDDEN))
            up = layer("mlp.up_proj.weight", (6144, HIDDEN))
            layers.append({
                "qkv": q8(torch.cat((q, k, v))),
                "qnorm": layer("self_attn.q_norm.weight", (128,)).to(self.device),
                "knorm": layer("self_attn.k_norm.weight", (128,)).to(self.device),
                "o": q8(layer("self_attn.o_proj.weight", (HIDDEN, HIDDEN))),
                "gate_up": q8(torch.stack((gate, up), dim=1).flatten(0, 1)),
                "down": q8(layer("mlp.down_proj.weight", (HIDDEN, 6144))),
                "attn_norm": layer("input_layernorm.weight", (HIDDEN,)).to(self.device),
                "mlp_norm": layer("post_attention_layernorm.weight", (HIDDEN,)).to(self.device),
                "attn_conv": conv_weights(layer("attention_conv.kernel_projection.weight", (512, HIDDEN))),
                "mlp_conv": conv_weights(layer("mlp_conv.kernel_projection.weight", (512, HIDDEN))),
                "attn_base": layer("attention_conv.base_kernel", (2, 2, HIDDEN)).to(self.device),
                "mlp_base": layer("mlp_conv.base_kernel", (2, 2, HIDDEN)).to(self.device),
            })
        self.layers = layers

    def _allocate(self):
        def empty(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, device=self.device, dtype=dtype)

        if self._host_embedding is None:
            self._anchor = empty(1, dtype=torch.int32)
            self._position = empty(1, dtype=torch.int32)
        else:
            words = torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True)
            self._draft_words = words.numpy()
            self._draft_word_address = words.data_ptr()
            self._anchor, self._position = words[:1], words[1:]
        self._bounds = torch.zeros(2, device=self.device, dtype=torch.int32)
        self._draft_host = torch.empty(7, dtype=torch.int32, device="cpu", pin_memory=True)
        self._draft_conf = torch.empty(7, dtype=torch.float32, device="cpu", pin_memory=True)
        self._out = self._draft_host if self._host_embedding is not None else empty(7, dtype=torch.int32)
        self._draft_visible = torch.cuda.Event()
        if self._host_embedding is not None:
            finalize(self, _release_commit_words, self._draft_visible, words).atexit = False
        self.tokens = torch.full((HEAD_ROWS,), -1, device=self.device, dtype=torch.int32)
        self.col_of = torch.full((VOCAB_SIZE,), -1, device=self.device, dtype=torch.int32)
        self.head_codes = torch.zeros((HEAD_ROWS, HIDDEN), device=self.device, dtype=torch.int8)
        self.head_scale = torch.zeros(HEAD_ROWS, device=self.device, dtype=torch.float32)
        self._context_head_pin = None
        if self._head.device.type == "cpu":
            self._context_head_pin = torch.empty(HIDDEN, dtype=torch.bfloat16, pin_memory=True)
            self._context_head_ready = torch.cuda.Event()
            finalize(self, _release_commit_words, self._context_head_ready, self._context_head_pin).atexit = False
        self.pred = empty(BASE_ROWS + CONTEXT_ROWS, 256)
        self.succ = torch.empty_like(self.pred)
        self.freq = 1e7 ** (-torch.arange(64, device=self.device, dtype=torch.float32) / 64)
        # FP16 keeps the 16-bit cache footprint and reduces rounding drift in later draft positions.
        self.keys = empty(len(TAP_LAYERS), CAPACITY, 2, 128, dtype=torch.float16)
        self.values = torch.empty_like(self.keys)
        self._commit_taps = empty(8, HIDDEN * len(TAP_LAYERS))
        self._commit_position = empty(1, dtype=torch.int32)
        self._commit_minimum = empty(1, dtype=torch.int32)
        self._commit_hidden = empty(_COMMIT_CHUNK, HIDDEN, dtype=torch.float32)
        self._commit_norm = empty(_COMMIT_CHUNK, HIDDEN, dtype=torch.float32)
        self._commit_kv = empty(_COMMIT_CHUNK, 512, dtype=torch.float32)
        self._residual = empty(8, HIDDEN, dtype=torch.float32)
        self._norm = torch.empty_like(self._residual)
        self._act = empty(8, HIDDEN, dtype=torch.float32)
        self._dyn = empty(8, 512, dtype=torch.float32)
        self._qkv = empty(8, 2560, dtype=torch.float32)
        self._query = empty(8, HIDDEN, dtype=torch.float32)
        self._draft_keys = empty(8, 2, 128, dtype=torch.float32)
        self._draft_values = torch.empty_like(self._draft_keys)
        self._att = empty(8, HIDDEN, dtype=torch.float32)
        self._partial = empty(128, 17, 128, dtype=torch.float32)
        self._stats = empty(128, 2, 17, dtype=torch.float32)
        self._proj = torch.empty_like(self._residual)
        self._glu = empty(8, 6144, dtype=torch.float32)
        self._head_planes = empty(16, HIDDEN, dtype=torch.float16)
        self._scales = empty(7, dtype=torch.float32)
        self.hidden = empty(7, HIDDEN, dtype=torch.float32)
        self.sel_hidden = empty(7, 256, dtype=torch.float32)
        self.candidates = empty(7, 16, dtype=torch.int32)
        self.logits = empty(7, 16, dtype=torch.float32)
        self._topk = empty(7, HEAD_ROWS // 128, 16, dtype=torch.int64)

        if self._host_embedding is not None:
            self._mask = self._host_embedding([MASK_ID]).reshape(HIDDEN).to(self.device)
            self._embed_row = empty(1, HIDDEN)
            self._embed_pin = torch.empty((1, HIDDEN), dtype=torch.bfloat16, pin_memory=True)
            self._embed_bytes = memoryview(self._embed_pin.view(torch.uint8).numpy()).cast("B")
            self._embed_dma = torch.cuda.Event()
            self._embedding_stream = torch.cuda.Stream(device=self.device)
            self._embed_addresses = self._embed_row.data_ptr(), self._embed_pin.data_ptr(), self._embed_pin.nbytes
            self._embed_dma.record(self._embedding_stream)
            finalize(self, _release_commit_words, self._embed_dma, (self._embed_pin, self._embed_row)).atexit = False
            self._staged_anchor = None
        elif callable(self._embed):
            mask = torch.tensor([MASK_ID], device=self.device, dtype=torch.int32)
            self._mask = self._embed(mask).reshape(HIDDEN).contiguous()
            if self._mask.dtype != torch.bfloat16 or self._mask.device != self.device:
                raise ValueError("embedding callback must return BF16 rows on the drafter's device")
        else:
            if self._embed.shape != (VOCAB_SIZE, HIDDEN) or self._embed.dtype != torch.bfloat16:
                raise ValueError("target embeddings must be a BF16 [248320, 2048] table")
            self._embed = self._embed.contiguous()
            if self._embed.device.type == "cpu" and not self._embed.is_pinned():
                self._embed = self._embed.pin_memory()
            if self._embed.device.type != "cpu" and self._embed.device != self.device:
                raise ValueError("target embedding table belongs to another device")
            self._mask = self._embed[MASK_ID].to(self.device)

    def _publish_rows(self, changes):
        if not changes:
            return
        slots, old, tokens = zip(*changes, strict=True)
        index = torch.tensor(slots, device=self.device)
        host = torch.tensor(tokens)
        device_tokens = host.to(self.device)
        source = self._head.index_select(0, host.to(self._head.device)).to(self.device)
        codes, scales = _row_int8(source, self.device)
        pred = self.all_pred.index_select(0, host).to(self.device)
        succ = self.all_succ.index_select(0, host).to(self.device)
        evicted = torch.tensor([token for token in old if token >= 0], device=self.device, dtype=torch.int64)
        token_ids = device_tokens.to(torch.int32)
        columns = index.to(torch.int32)
        self.col_of.index_fill_(0, evicted, -1)
        tiles = self.head_codes.view(HEAD_ROWS // 16, HIDDEN // 256, 16, 256)
        tiles[index // 16, :, index % 16, :] = codes.view(len(slots), HIDDEN // 256, 256)
        self.head_scale.index_copy_(0, index, scales.flatten())
        self.pred.index_copy_(0, index, pred)
        self.succ.index_copy_(0, index, succ)
        self.tokens.index_copy_(0, index, token_ids)
        self.col_of.index_copy_(0, device_tokens, columns)

    def _stream(self, stream):
        if stream is None:
            return torch.cuda.current_stream(self.device)
        if stream.device != self.device:
            raise ValueError("CUDA stream belongs to another device")
        return stream

    def _publish_context(self, changes):
        try:
            if len(changes) == 1:
                (column, old, token), = changes
                source = self._head[token]
                if self._context_head_pin is not None:
                    self._context_head_ready.synchronize()
                    self._context_head_pin.copy_(source)
                    source = self._context_head_pin
                self._selector.publish_context_row[(1,)](
                    source, self.all_pred, self.all_succ, self.head_codes, self.head_scale,
                    self.pred, self.succ, self.tokens, self.col_of, column, old, token, HIDDEN, 256,
                    num_warps=4, enable_fp_fusion=False,
                )
                if self._context_head_pin is not None:
                    self._context_head_ready.record()
            else:
                self._publish_rows(changes)
        except Exception:
            self.vocab._rollback(changes)
            raise

    @torch.inference_mode()
    def note_prompt(self, ids, *, stream=None):
        """Admit the latest unlisted prompt tokens and upload their rows."""
        active = self._stream(stream)
        with self._lock:
            changes = self.vocab.note_prompt(ids)
            if changes:
                with torch.cuda.stream(active):
                    self._done.wait()
                    self._publish_context(changes)
                    self._done.record()

    @torch.inference_mode()
    def note_token(self, token: int, *, stream=None):
        """Admit one recent token and upload its head and selector rows."""
        with self._lock:
            self.vocab._validate(token)
            if token in self.vocab._base or token in self.vocab._context:
                return
            with torch.cuda.stream(self._stream(stream)):
                self._done.wait()
                change = self.vocab.note_token(token)
                self._publish_context([change])
                self._done.record()

    @torch.inference_mode()
    def reset(self):
        """Clear committed coverage and dynamic vocabulary while preserving graph addresses."""
        with self._lock, torch.cuda.device(self.device):
            self._done.wait()
            stale = [token for token in self.vocab.ids[BASE_ROWS:] if token >= 0]
            if stale:
                self.col_of[torch.tensor(stale, device=self.device)] = -1
            self.tokens[BASE_ROWS:].fill_(-1)
            self._bounds.zero_()
            self.vocab.reset()
            self.min_pos = 0
            self._end = None
            self._done.record()

    @torch.inference_mode()
    def snapshot_prefix(self):
        with self._lock, torch.cuda.device(self.device):
            self._done.synchronize()
            return DFlash2DraftPrefix(
                self.keys.to("cpu", copy=True), self.values.to("cpu", copy=True), self._bounds.to("cpu", copy=True),
                tuple(buffer.to("cpu", copy=True) for buffer in self._prefix_selector_buffers()),
                self.min_pos, self._end, tuple(self.vocab._ring), self.vocab._next,
            )

    def _prefix_selector_buffers(self):
        dynamic = slice(BASE_ROWS, BASE_ROWS + CONTEXT_ROWS)
        # The packed codes use complete 16-row tiles; the dynamic region is tile-aligned.
        return (
            self.head_codes[dynamic], self.head_scale[dynamic], self.pred[dynamic], self.succ[dynamic],
            self.tokens[dynamic], self.col_of,
        )

    @torch.inference_mode()
    def restore_prefix(self, prefix):
        with self._lock, torch.cuda.device(self.device):
            self._done.wait()
            self.keys.copy_(prefix.keys)
            self.values.copy_(prefix.values)
            self._bounds.copy_(prefix.bounds)
            for buffer, saved in zip(self._prefix_selector_buffers(), prefix.selector, strict=True):
                buffer.copy_(saved)
            self.min_pos, self._end = prefix.minimum, prefix.end
            self.vocab._ring[:] = prefix.vocabulary
            self.vocab._next = prefix.next_slot
            self.vocab._context = {token for token in prefix.vocabulary if token >= 0}
            self._done.record()

    def _mma(self, x, weight, out, *, scales=None, tile=(16, 32, 32), wide=False, packed=False):
        m, k = x.shape
        n = weight.shape[0]
        bm, bn, bk = tile
        group = 0 if scales is None else k // scales.shape[1]
        self._gemm.gemm_mma[((m + bm - 1) // bm, (n + bn - 1) // bn)](
            x, weight, scales, out, m, n, k, bm, bn, bk, group, wide, packed,
        )

    def _bf16_m8(self, x, weight, out, *, base=None):
        m, k = x.shape
        n = weight.shape[0]
        options = {"PDL": True, "launch_pdl": True} if getattr(self, "_projection_pdl", False) else {}
        self._gemm.gemm_bf16_m8[((n + 15) // 16,)](
            x, weight, out, base, self._act, m, n, k, 16, 128, base is not None,
            num_warps=2, num_stages=3, enable_fp_fusion=False, **options,
        )

    def _q8(self, x, weight, out, *, swiglu=False):
        code, scale = weight
        m, k = x.shape
        n = code.shape[0]
        wide = x.dtype == torch.float32
        options = {"PDL": True, "launch_pdl": True} if getattr(self, "_projection_pdl", False) else {}
        if swiglu or (wide and 2 * n <= k < 4 * n):
            tile, split, warps, stages, registers = 16, 16, 4, 1, None
        elif 4 * n <= k and n <= 32 * 16:
            tile, split, warps, stages, registers = 8, 8, 2, 3, 128
        elif not wide and k >= 2 * n:
            tile, split, warps, stages, registers = 32, 8, 4, 3, 128
        elif n == k and wide:
            tile, split, warps, stages, registers = 32, 8, 4, 2, 128
        else:
            tile, split, warps, stages, registers = 16, 8, 2, 2, 128
            if wide and n > k:
                options["WEIGHT_EVICTION"] = ""
        split = gcd(split, k // 32)
        self._gemm.gemm_m8[((n + tile - 1) // tile,)](
            x, code, scale, out, m, n, k, tile, split, swiglu, num_warps=warps, num_stages=stages,
            maxnreg=registers, **options,
        )

    def _commit_rows(self, taps, start_pos, tile, *, device_position=False):
        t = taps.shape[0]
        hidden = self._commit_hidden[:t]
        norm = self._commit_norm[:t]
        kv = self._commit_kv[:t]
        if t <= 8:
            self._q8(taps, self.fc, hidden)
        else:
            self._mma(taps, self.fc[0], hidden, scales=self.fc[1], tile=tile, packed=True)
        self._conv.rmsnorm_bf16[(t,)](hidden, self.hidden_norm, norm, HIDDEN)
        for i, layer in enumerate(self.layers):
            code, scale = layer["qkv"]
            weights = code[HIDDEN:], scale[HIDDEN:]
            if t <= 8:
                self._q8(norm, weights, kv)
            else:
                self._mma(norm, weights[0], kv, scales=weights[1], tile=tile, wide=True, packed=True)
            self._attn.qk_norm_rope_ring_write[(t, 2)](
                kv, layer["qnorm"], layer["knorm"], self.freq, start_pos, self._query,
                self.keys[i], self.values[i], CAPACITY, 16, 2, 128, True,
                DEVICE_POSITION=device_position, num_warps=2, enable_fp_fusion=False,
            )

    def _commit_pass(self, taps, start_pos, min_pos, *, graph_stream=None):
        t = taps.shape[0]
        tile = (16, 32, 32) if t <= 16 else (32, 64, 32)
        if graph_stream is not None:
            binding = self._verify_commit.get(t)
            if binding is not None and taps is binding[0]:
                self._replay_verify_commit(binding, start_pos, min_pos, tile, graph_stream)
                return
        if graph_stream is not None and t == 8 and taps.dtype == self._commit_taps.dtype:
            self._commit_taps.copy_(taps)
            self._commit_position.fill_(start_pos)
            self._commit_minimum.fill_(min_pos)
            if self._commit_graph is None:
                def commit_fixed():
                    self._commit_rows(self._commit_taps, self._commit_position, tile, device_position=True)
                    self._bounds[:1].copy_(self._commit_minimum)
                    torch.add(self._commit_position, t, out=self._bounds[1:])

                capture = self._capture_stream
                capture.wait_stream(graph_stream)
                with torch.cuda.stream(capture):
                    commit_fixed()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture, capture_error_mode="thread_local"):
                        commit_fixed()
                graph_stream.wait_stream(capture)
                self._commit_graph = graph
            self._commit_graph.replay()
            return
        for offset in range(0, t, _COMMIT_CHUNK):
            self._commit_rows(taps[offset:offset + _COMMIT_CHUNK], start_pos + offset, tile)
        self._bounds[:1].fill_(min_pos)
        self._bounds[1:].fill_(start_pos + t)

    def bind_verify_taps(self, taps):
        """Bind the session's stable BF16 tap output directly to the commit graph."""
        if (taps.ndim != 2 or not 1 <= taps.shape[0] <= 8 or taps.shape[1] != HIDDEN * len(TAP_LAYERS)
                or taps.device != self.device
                or taps.dtype != torch.bfloat16 or not taps.is_contiguous()):
            raise ValueError("expected a contiguous BF16 CUDA tap output with one to eight rows")
        if taps.shape[0] in self._verify_commit:
            raise ValueError("verify taps are already bound for this width")
        words = torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True)
        done = torch.cuda.Event()
        finalize(self, _release_commit_words, done, words).atexit = False
        binding = taps, words, words.numpy(), done
        width = taps.shape[0]
        self._verify_commit[width] = binding
        self._verify_commit_by_id[id(taps)] = width, binding

    def _replay_verify_commit(self, binding, start_pos, min_pos, tile, stream):
        taps, words, host_words, done = binding
        t = taps.shape[0]
        if not done.query():
            done.synchronize()
        host_words[:] = start_pos, min_pos
        graph = self._verify_commit_graphs.get(t)
        if graph is None:
            def commit_fixed():
                self._commit_rows(taps, words, tile, device_position=True)
                self._attn.commit_bounds[(1,)](words, self._bounds, t, num_warps=1)

            capture = self._capture_stream
            capture.wait_stream(stream)
            with torch.cuda.stream(capture):
                commit_fixed()
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=capture, capture_error_mode="thread_local"):
                    commit_fixed()
                graph = cuda_async_submit().instantiate(graph)
            stream.wait_stream(capture)
            self._verify_commit_graphs[t] = graph
        graph.launch(stream.cuda_stream)
        done.record(stream)

    @torch.inference_mode()
    def commit_taps(self, taps_bf16_or_fp32: torch.Tensor, start_pos: int, *, stream=None):
        """Commit consecutive tap rows. Overwriting a retained prefix truncates its suffix."""
        taps = taps_bf16_or_fp32
        if (taps.ndim != 2 or taps.shape[1] != HIDDEN * len(TAP_LAYERS)
                or not 1 <= taps.shape[0] <= WINDOW or taps.device != self.device
                or taps.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("expected [T, 10240] BF16/FP32 CUDA taps with 1 <= T <= 2048")
        if not isinstance(start_pos, int) or not 0 <= start_pos < 2**31 - taps.shape[0] - 8:
            raise ValueError("commit position outside the int32 domain")
        end = start_pos + taps.shape[0]
        with self._lock, torch.cuda.stream(self._stream(stream)):
            if self._end is not None and not self.min_pos <= start_pos <= self._end:
                raise ValueError("commit must append to or replace retained context")
            first = start_pos if self._end is None else self.min_pos
            minimum = max(first, end - CAPACITY)
            self._done.wait()
            active = torch.cuda.current_stream(self.device)
            capture_stream = None if torch.cuda.is_current_stream_capturing() else active
            self._commit_pass(taps.contiguous(), start_pos, minimum, graph_stream=capture_stream)
            taps.record_stream(active)
            self.min_pos = minimum
            self._end = end
            self._done.record()

    @torch.inference_mode()
    def commit_after(self, event, taps_bf16_or_fp32: torch.Tensor, start_pos: int, *, stream=None):
        """Queue a tap commit behind a producer event on the dedicated commit stream."""
        commit_stream = self._commit_stream if stream is None else self._stream(stream)
        bound = self._verify_commit_by_id.get(id(taps_bf16_or_fp32))
        if (bound is not None and stream is None and isinstance(start_pos, int)
                and 0 <= start_pos < 2**31 - bound[0] - 8
                and torch.cuda.current_device() == self._device_index):
            width, (_, _, host_words, done) = bound
            graph = self._verify_commit_graphs.get(width)
            if graph is not None:
                with self._lock:
                    if self._end is not None and not self.min_pos <= start_pos <= self._end:
                        raise ValueError("commit must append to or replace retained context")
                    end = start_pos + width
                    minimum = max(start_pos if self._end is None else self.min_pos, end - CAPACITY)
                    if not done.query():
                        done.synchronize()
                    host_words[:] = start_pos, minimum
                    active = commit_stream.cuda_stream
                    driver = self._copy_driver
                    producer, previous = event.cuda_event, self._done.cuda_event
                    done_handle = done.cuda_event
                    if self._native_submit is not None:
                        driver.check(self._native_submit.dflash_commit_submit(
                            active, producer, previous, graph.handle, done_handle, previous,
                        ))
                    else:
                        if producer:
                            driver.check(driver.cuStreamWaitEvent(active, producer, 0))
                        if previous:
                            driver.check(driver.cuStreamWaitEvent(active, previous, 0))
                        graph.launch(active)
                        driver.check(driver.cuEventRecord(done_handle, active))
                        driver.check(driver.cuEventRecord(previous, active))
                    self.min_pos, self._end = minimum, end
                return
        commit_stream.wait_event(event)
        self.commit_taps(taps_bf16_or_fp32, start_pos, stream=commit_stream)

    def _convolution_input(self, layer, side, *, normalized=False):
        if not normalized:
            self._conv.rmsnorm_bf16[(8,)](self._residual, layer[f"{side}_norm"], self._norm, HIDDEN)
        self._bf16_m8(self._norm, layer[f"{side}_conv"], self._dyn, base=layer[f"{side}_base"])

    def _convolution_output(self, base):
        self._conv.dyn_conv2_add[(8, 8)](
            self._proj, self._dyn, base, self._residual, HIDDEN, 16, 256,
            enable_fp_fusion=False,
        )

    def _convolution_output_norm(self, base, norm, out, *, skip_anchor=False):
        self._conv.dyn_conv2_add_norm[(8,)](
            self._proj, self._dyn, base, self._residual, norm, out, self._head_planes, self._scales,
            HIDDEN, 16, skip_anchor, num_warps=8, enable_fp_fusion=False,
        )

    def _draft_pass(self, anchor, pos, out, confidence=None):
        gathered = self._host_embedding is not None or callable(self._embed)
        if self._host_embedding is not None:
            table = self._embed_row
        else:
            table = self._embed(anchor) if gathered else self._embed
        self._conv.embed_block[(8,)](
            table, self._mask, anchor, self._residual, self.layers[0]["attn_norm"], self._norm, HIDDEN, gathered,
        )
        for i, layer in enumerate(self.layers):
            self._convolution_input(layer, "attn", normalized=True)
            self._q8(self._act, layer["qkv"], self._qkv)
            self._attn.qk_norm_rope_ring_write[(8, 18)](
                self._qkv, layer["qnorm"], layer["knorm"], self.freq, pos, self._query,
                self._draft_keys, self._draft_values, 8, 16, 2, 128, False,
                num_warps=1, enable_fp_fusion=False,
            )
            self._attn.swa_gqa_attn_b8(
                self._query, self.keys[i], self.values[i], self._draft_keys, self._draft_values,
                pos, self._bounds, self._partial, self._stats, self._att,
            )
            self._q8(self._att, layer["o"], self._proj)
            self._convolution_output_norm(layer["attn_base"], layer["mlp_norm"], self._norm)
            self._convolution_input(layer, "mlp", normalized=True)
            self._q8(self._act, layer["gate_up"], self._glu, swiglu=True)
            self._q8(self._glu, layer["down"], self._proj)
            if i + 1 < len(self.layers):
                self._convolution_output_norm(layer["mlp_base"], self.layers[i + 1]["attn_norm"], self._norm)
            else:
                self._convolution_output_norm(layer["mlp_base"], self.final_norm, self.hidden, skip_anchor=True)

        stream = torch.cuda.current_stream(self.device)
        self._selector_stream.wait_stream(stream)
        with torch.cuda.stream(self._selector_stream):
            self._bf16_m8(self.hidden, self.sel_h, self.sel_hidden)
        self._selector.draft_vocab_head_topk16(
            self.head_codes, self.head_scale, self.tokens,
            self._head_planes, self._scales, self._topk, self.candidates, self.logits,
        )
        stream.wait_stream(self._selector_stream)
        self._selector.candidate_selector_walk[(1,)](
            anchor, self.candidates, self.logits, self.sel_hidden, self.col_of,
            self.pred, self.succ, self.all_pred, self.all_succ, out, confidence,
        )

    def _capture(self, stream):
        self._capture_stream.wait_stream(stream)
        with torch.cuda.stream(self._capture_stream):
            self._draft_pass(self._anchor, self._position, self._out, self._draft_conf)
            native = self._host_embedding is not None and self._packed_embedding is not None
            native = native and self._native_draft is not None
            graph = torch.cuda.CUDAGraph(keep_graph=native)
            with torch.cuda.graph(graph, stream=self._capture_stream, capture_error_mode="thread_local"):
                self._draft_pass(self._anchor, self._position, self._out, self._draft_conf)
        stream.wait_stream(self._capture_stream)
        self._graph = graph
        if native:
            self._draft_exec = self._copy_driver.instantiate(graph)

    @property
    def has_native_draft(self):
        return self._draft_exec is not None and torch.cuda.current_device() == self._device_index

    @torch.inference_mode()
    def draft_device(self, anchor_dev_i32, pos_dev_i32, out_draft_dev_i32, *, stream=None):
        """Replay the captured draft with device I/O.

        The token and position scalars must be in range, and the position must
        immediately follow context or name a retained position. For external
        capture, warm up first and order graph replays with commits on the caller's
        stream. Call note_token before drafting to admit an out-of-base anchor.
        """
        if self._host_embedding is not None:
            raise ValueError("Host-backed embeddings require a host-visible anchor via draft().")
        for tensor, size in ((anchor_dev_i32, 1), (pos_dev_i32, 1), (out_draft_dev_i32, 7)):
            if (tensor.dtype != torch.int32 or tensor.device != self.device
                    or tensor.numel() != size or not tensor.is_contiguous()):
                raise ValueError("draft_device requires contiguous int32 tensors on the runtime device")
        active = self._stream(stream)
        with self._lock, torch.cuda.stream(active):
            if torch.cuda.is_current_stream_capturing():
                if self._graph is None:
                    raise RuntimeError("warm up draft_device before external graph capture")
                self._draft_pass(anchor_dev_i32, pos_dev_i32, out_draft_dev_i32)
                return
            self._done.wait()
            self._anchor.copy_(anchor_dev_i32.reshape(1), non_blocking=True)
            self._position.copy_(pos_dev_i32.reshape(1), non_blocking=True)
            if self._graph is None:
                self._capture(active)
            self._graph.replay()
            out_draft_dev_i32.view(7).copy_(self._out, non_blocking=True)
            self._done.record()

    @torch.inference_mode()
    def stage_anchor(self, token, gather_into=None, *, gather_row_into=None):
        """Stage the accepted anchor while the target commits its own state."""
        if self._host_embedding is None:
            return
        with self._lock:
            source = self._embed_pin
            if not self._embed_dma.query():
                source = torch.empty_like(source, pin_memory=True)
            if gather_row_into is not None:
                destination = (self._embed_bytes if source is self._embed_pin
                               else memoryview(source.view(torch.uint8).numpy()).cast("B"))
                gather_row_into(token, destination)
            elif gather_into is not None:
                gather_into([token], out=source)
            else:
                source.copy_(self._host_embedding([token]))
            # A reentrant on_queued callback can stage the next anchor before
            # the current draft has finished reading this row.
            stream = self._embedding_stream
            if source is self._embed_pin and torch.cuda.current_device() == self._device_index:
                driver = self._copy_driver
                active = stream.cuda_stream
                after = None if self._draft_visible.query() else self._draft_visible.cuda_event
                ready = self._embed_dma.cuda_event
                if self._native_submit is not None:
                    driver.check(self._native_submit.dflash_copy_submit(
                        *self._embed_addresses, active, after, ready, None,
                    ))
                else:
                    if after:
                        driver.check(driver.cuStreamWaitEvent(active, after, 0))
                    driver.check(driver.cuMemcpyHtoDAsync_v2(*self._embed_addresses, active))
                    driver.check(driver.cuEventRecord(ready, active))
            else:
                with torch.cuda.stream(stream):
                    if not self._draft_visible.query():
                        stream.wait_event(self._draft_visible)
                    self._embed_row.copy_(source, non_blocking=True)
                    self._embed_dma.record(stream)
            self._staged_anchor = token

    @torch.inference_mode()
    def draft(self, anchor_token_id: int, pos: int, *, stream=None, on_queued=None, defer_anchor=False) -> list[int]:
        """Return seven greedy token IDs and admit the anchor into the vocabulary."""
        ids, _ = self._draft(anchor_token_id, pos, stream, on_queued, defer_anchor, with_confidence=False)
        return ids

    @torch.inference_mode()
    def draft_with_confidence(self, anchor_token_id: int, pos: int, *, stream=None, on_queued=None,
                              defer_anchor=False):
        """Return seven greedy token IDs and their top-16 selector probabilities."""
        return self._draft(anchor_token_id, pos, stream, on_queued, defer_anchor, with_confidence=True)

    def _draft(self, anchor_token_id, pos, stream, on_queued, defer_anchor, *, with_confidence):
        if not isinstance(pos, int) or not 0 <= pos < 2**31 - 8:
            raise ValueError("draft position outside the int32 domain")
        active = self._stream(stream)
        with self._lock:
            if self._end is not None and not self.min_pos <= pos <= self._end:
                raise ValueError("draft position is outside the committed context")
            if defer_anchor:
                self.vocab._validate(anchor_token_id)
            else:
                self.note_token(anchor_token_id, stream=active)
            if self.has_native_draft and self._staged_anchor is None:
                self._copy_driver.check(self._native_draft(
                    *self._embed_addresses, *self._packed_embedding, self._draft_word_address,
                    anchor_token_id, pos, active.cuda_stream, self._done.cuda_event,
                    self._draft_exec.handle, self._draft_visible.cuda_event,
                ))
            else:
                self._queue_draft(anchor_token_id, pos, active)
            try:
                if on_queued is not None:
                    on_queued()
                if defer_anchor:
                    self.note_token(anchor_token_id, stream=active)
            finally:
                # A callback can fail. Wait before releasing the pinned input and output rows.
                self._draft_visible.synchronize()
            return self._draft_host.tolist(), self._draft_conf.tolist() if with_confidence else None

    def _queue_draft(self, anchor, position, active):
        with torch.cuda.stream(active):
            self._done.wait()
            if self._host_embedding is not None:
                if self._staged_anchor != anchor:
                    self.stage_anchor(anchor)
                active.wait_event(self._embed_dma)
                self._staged_anchor = None
                self._draft_words[:] = anchor, position
            else:
                self._anchor.fill_(anchor)
                self._position.fill_(position)
            if self._graph is None:
                self._capture(active)
            if self._draft_exec is None:
                self._graph.replay()
            else:
                self._draft_exec.launch(active.cuda_stream)
            if self._out is not self._draft_host:
                self._draft_host.copy_(self._out, non_blocking=True)
            self._draft_visible.record()
            self._done.record()
