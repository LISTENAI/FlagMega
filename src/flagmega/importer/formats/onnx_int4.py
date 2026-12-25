# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read AMD's INT4-gs32 ONNX release of Qwen4-35B-A3B without converting it on disk.

Supported export profile:
- Directory containing ``text.onnx``, ``embedding.onnx``, ``engram.onnx``, and ``genai_config.json``
  matching the AMD ONNX GenAI Qwen4-35B-A3B INT4-gs32 layout
  (``amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32``).
- Quantized projections stored as uint8 4-bit codes with one FP16 scale per 32 columns
  (repacked lazily to GGUF ``Q4_0`` blocks on read).
- FP8 E4M3 n-gram embedding table with a single scalar FP32 scale in ``engram.onnx``.
- Fixed Qwen4 hybrid decoder profile parameters folded into the ONNX graph
  (16 GDN key heads, state size 128, top-8 routed experts, 64 rotary dims, 4 QSA indexer heads,
  2048 indexer top-k budget, and 4 hyper-connection streams).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import GGUFCheckpoint, TensorByteRange
from flagmega.io.checkpoint_storage import RawTensorMeta

PLE_TABLE = "per_layer_token_embd.weight"
_FILES = ("text.onnx", "embedding.onnx", "engram.onnx", "genai_config.json")
_FLOAT, _UINT8, _INT64, _FLOAT16, _FLOAT8E4M3FN = 1, 2, 7, 10, 17
_NUMPY = {_FLOAT: "<f4", _UINT8: "u1", _INT64: "<i8", _FLOAT16: "<f2", _FLOAT8E4M3FN: "u1"}
# Properties of the architecture that the ONNX graph folds into its nodes.
_KEY_HEADS, _STATE_SIZE, _EXPERTS_USED, _ROPE_DIMS = 16, 128, 8, 64
_INDEXER_HEADS, _INDEXER_BUDGET, _HC_COUNT = 4, 2048, 4


@dataclass(frozen=True)
class Initializer:
    dtype: int
    shape: tuple[int, ...]
    path: Path
    offset: int
    nbytes: int

    def array(self):
        import numpy as np

        if self.dtype not in _NUMPY:
            raise ImporterError(f"Unsupported ONNX initializer dtype code {self.dtype}.")
        if self.nbytes == 0:
            return np.empty(self.shape, dtype=_NUMPY[self.dtype])
        values = np.memmap(self.path, np.uint8, "r", self.offset, (self.nbytes,))
        return values.view(_NUMPY[self.dtype]).reshape(self.shape)


def _fields(buffer, position, end):
    def varint(position):
        value = shift = 0
        while True:
            if position >= end:
                raise ImporterError("Truncated protobuf varint in ONNX model.")
            byte = buffer[position]
            position += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, position
            shift += 7

    while position < end:
        tag, position = varint(position)
        wire = tag & 7
        if wire == 0:
            value, position = varint(position)
        elif wire == 2:
            size, position = varint(position)
            value = (position, position + size)
            position += size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = (position, position + size)
            position += size
        else:
            raise ImporterError(f"Unsupported protobuf wire type {wire}.")
        yield tag >> 3, wire, value


def read_initializers(path: Path) -> dict[str, Initializer]:
    """Locate the initializers of an ONNX model; no tensor data is read."""
    buffer = path.read_bytes()
    result = {}
    for field, _, graph in _fields(buffer, 0, len(buffer)):
        if field != 7:
            continue
        for field, _, tensor in _fields(buffer, *graph):
            if field != 5:
                continue
            shape, dtype, name, inline, external = [], 0, "", None, {}
            for field, wire, value in _fields(buffer, *tensor):
                if field == 1:
                    if wire == 0:
                        shape.append(value)
                    else:
                        # Packed dims: reuse the varint reader by scanning plain bytes.
                        number = shift = 0
                        for byte in buffer[slice(*value)]:
                            number |= (byte & 127) << shift
                            shift += 7
                            if byte < 128:
                                shape.append(number)
                                number = shift = 0
                elif field == 2:
                    dtype = value
                elif field == 8:
                    name = buffer[slice(*value)].decode()
                elif field == 9:
                    inline = value
                elif field == 13:
                    entry = {key: buffer[slice(*text)].decode() for key, _, text in _fields(buffer, *value)}
                    external[entry.get(1, "")] = entry.get(2, "")
            if inline is not None:
                result[name] = Initializer(dtype, tuple(shape), path, inline[0], inline[1] - inline[0])
            elif "location" in external:
                data = (path.parent / external["location"]).resolve()
                if not data.is_relative_to(path.parent.resolve()):
                    raise ImporterError(f"ONNX tensor {name!r} points outside {path.parent}.")
                offset = int(external.get("offset", 0))
                length = (
                    int(external["length"])
                    if "length" in external
                    else max(0, data.stat().st_size - offset)
                )
                result[name] = Initializer(dtype, tuple(shape), data, offset, length)
    return result


def pack_q4_0(codes, scales):
    """Reorder MatMulNBits nibbles (consecutive pairs) into GGUF Q4_0 blocks (halves)."""
    import numpy as np

    codes = np.ascontiguousarray(codes).reshape(*scales.shape, 16)
    scales = np.ascontiguousarray(scales)
    blocks = np.empty((*scales.shape, 18), np.uint8)
    blocks[..., :2] = scales[..., None].view(np.uint8)
    low, high = codes[..., :8], codes[..., 8:]
    blocks[..., 2::2] = (low & 15) | ((high & 15) << 4)
    blocks[..., 3::2] = (low >> 4) | (high & 240)
    return blocks.reshape(*scales.shape[:-1], scales.shape[-1] * 18)


def _decode(codes, scales):
    import numpy as np

    codes = np.ascontiguousarray(codes).reshape(*scales.shape, 16)
    values = np.empty((*scales.shape, 32), np.float32)
    values[..., 0::2], values[..., 1::2] = codes & 15, codes >> 4
    return ((values - 8) * scales[..., None].astype(np.float32)).reshape(*scales.shape[:-1], -1)


class _Lazy:
    """Stand in for ``ReaderTensor.data``: the shape is known, the payload is built on demand."""

    def __init__(self, shape, load):
        self.shape, self._load = tuple(shape), load

    def __array__(self, dtype=None, copy=None):
        values = self._load()
        if values.shape != self.shape:
            values = values.reshape(self.shape)
        return values if dtype is None else values.astype(dtype)


class OnnxInt4Checkpoint(GGUFCheckpoint):
    def __init__(self, path: str | Path) -> None:
        root = Path(path).resolve()
        root = root if root.is_dir() else root.parent
        missing = [name for name in _FILES if not (root / name).is_file()]
        if missing:
            raise ImporterError(f"INT4 ONNX checkpoint {root} lacks {', '.join(missing)}.")
        self.path = root / "text.onnx"
        try:
            config_bytes = (root / "genai_config.json").read_bytes()
            raw_config = json.loads(config_bytes.decode("utf-8"))
        except (OSError, ValueError) as error:
            raise ImporterError(f"INT4 ONNX checkpoint {root} has unreadable genai_config.json: {error}") from error
        self.genai_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        if not isinstance(raw_config, dict) or not isinstance(raw_config.get("model"), dict):
            raise ImporterError(f"INT4 ONNX checkpoint {root} genai_config.json lacks a valid 'model' profile.")
        self._model = raw_config["model"]
        decoder = self._model.get("decoder")
        required_decoder = (
            "num_hidden_layers", "hidden_size", "num_attention_heads",
            "num_key_value_heads", "head_size", "indexer_compress_ratio",
        )
        if not isinstance(decoder, dict) or any(type(decoder.get(k)) is not int for k in required_decoder):
            raise ImporterError(
                f"INT4 ONNX checkpoint {root} genai_config.json does not match the AMD Qwen4 decoder profile."
            )
        self._text = read_initializers(self.path)
        embedding_inits = read_initializers(root / "embedding.onnx")
        if "model.embed_tokens.weight" not in embedding_inits:
            raise ImporterError(f"INT4 ONNX checkpoint {root} embedding.onnx lacks 'model.embed_tokens.weight'.")
        self._embedding = embedding_inits["model.embed_tokens.weight"]
        self._engram = {name.removeprefix("model.ple."): value
                        for name, value in read_initializers(root / "engram.onnx").items()}
        required_engram = (
            "layer_multipliers", "head_offsets", "head_vocab_sizes",
            "eos_token_id", "ngram_embedding.weight", "ngram_embedding.weight_scale",
        )
        missing_engram = [name for name in required_engram if name not in self._engram]
        if missing_engram:
            raise ImporterError(
                f"INT4 ONNX checkpoint {root} engram.onnx lacks {', '.join(missing_engram)}."
            )
        self._source_digests = {}
        self._raw: dict[str, Any] = {}
        self._fields = self._metadata_fields()
        self._bind_tensors()
        files = {self.path, *(value.path for group in (self._text, self._engram) for value in group.values()),
                 self._embedding.path}
        self._readers = dict.fromkeys(sorted(files))
        self._tensor_files = dict.fromkeys(self._raw, self.path)
        self._digest_sources = frozenset(files)
        self._aliases = self._build_aliases()
        self._row_slices = {}
        for key, name in tuple(self._aliases.items()):
            if key.endswith(".in_proj_ba.weight"):
                half = self._raw[name].data.shape[0] // 2
                for part, rows in (("b", slice(0, half)), ("a", slice(half, 2 * half))):
                    alias = key.removesuffix("ba.weight") + part + ".weight"
                    self._aliases[alias], self._row_slices[alias] = name, rows
        self._virtual_scales = {}
        self._infos = {}
        self._config = self._build_config()
        self._config["gguf"].update(path=root.name, pack_q4_0x8=True)

    @staticmethod
    def accepts(path: str | Path) -> bool:
        candidate = Path(path)
        if candidate.is_file():
            if candidate.name not in _FILES:
                return False
            root = candidate.parent
        else:
            root = candidate
        return all((root / name).is_file() for name in _FILES)

    def _metadata(self, key: str, default: Any = None) -> Any:
        return self._fields.get(key, default)

    def _tensor(self, name) -> Initializer:
        try:
            return self._text[name]
        except KeyError as error:
            raise ImporterError(f"INT4 ONNX checkpoint {self.path.parent} lacks tensor {name!r}.") from error

    def _codes(self, base) -> tuple[Initializer, Initializer]:
        for codes, scales in ((".weight_Q4", ".weight_scales"), ("_Q4", "_scales"), (".qweight", ".scales")):
            if base + codes in self._text:
                codes, scales = self._text[base + codes], self._tensor(base + scales)
                if (codes.dtype, scales.dtype) != (_UINT8, _FLOAT16) or codes.nbytes != math.prod(scales.shape) * 16:
                    raise ImporterError(f"ONNX tensor {base!r} is not INT4 with one FP16 scale per 32 columns.")
                return codes, scales
        raise ImporterError(f"INT4 ONNX checkpoint {self.path.parent} lacks projection {base!r}.")

    def _metadata_fields(self) -> dict[str, Any]:
        decoder = self._model["decoder"]
        layers = decoder["num_hidden_layers"]
        linear = [f"model.layers.{layer}.linear_attn.A_log" in self._text for layer in range(layers)]
        ple = [layer for layer in range(layers) if f"model.layers.{layer}.ple.conv1d.weight" in self._text]
        if all(linear) or not any(linear) or not ple:
            raise ImporterError(f"{self.path} is not a Qwen4 hybrid decoder.")
        first, full = f"model.layers.{linear.index(True)}", f"model.layers.{linear.index(False)}"
        value_heads = math.prod(self._tensor(first + ".linear_attn.A_log").shape)
        integers = {name: [int(value) for value in self._engram[name].array().ravel()]
                    for name in ("layer_multipliers", "head_offsets", "head_vocab_sizes", "eos_token_id")}
        table = self._engram["ngram_embedding.weight"]
        scale = self._engram["ngram_embedding.weight_scale"]
        if table.dtype not in (_UINT8, _FLOAT8E4M3FN) or scale.dtype != _FLOAT or scale.nbytes != 4:
            raise ImporterError("The ONNX n-gram table must be FP8 E4M3 with one FP32 scale.")
        ngram = len(integers["layer_multipliers"])
        if ngram <= 1 or not integers["eos_token_id"]:
            raise ImporterError("The ONNX n-gram metadata requires ngram_size >= 2 and a non-empty eos_token_id.")
        fields = {
            "block_count": layers, "embedding_length": decoder["hidden_size"],
            "attention.compress_ratios": [0 if value else decoder["indexer_compress_ratio"] for value in linear],
            "attention.head_count": decoder["num_attention_heads"],
            "attention.head_count_kv": decoder["num_key_value_heads"],
            "attention.key_length": decoder["head_size"], "rope.dimension_count": _ROPE_DIMS,
            "rope.freq_base": 10000000.0, "attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
            "attention.indexer.head_count": _INDEXER_HEADS, "attention.indexer.top_k": _INDEXER_BUDGET,
            "attention.indexer.key_length": self._tensor(full + ".attn.indexer.q_norm.weight").shape[-1],
            "ssm.inner_size": value_heads * _STATE_SIZE, "ssm.time_step_rank": value_heads,
            "ssm.group_count": _KEY_HEADS, "ssm.state_size": _STATE_SIZE,
            "ssm.conv_kernel": self._tensor(first + ".linear_attn.conv1d.weight").shape[-1],
            "expert_count": self._codes(first + ".moe.router.MatMul")[1].shape[0],
            "expert_used_count": _EXPERTS_USED,
            "expert_feed_forward_length": self._codes(first + ".moe.experts.down_proj")[1].shape[-1] * 32,
            "expert_shared_feed_forward_length": self._codes(first + ".mlp.down_proj.MatMul")[1].shape[-1] * 32,
            "hyper_connection.count": _HC_COUNT,
            "hyper_connection.low_rank": self._codes(
                first + ".attn_hyper_connection.input_mix_weight_up.MatMul")[1].shape[-1] * 32,
            "ple.layers": ple, "ple.ngram_size": ngram,
            "ple.heads_per_ngram": len(integers["head_offsets"]) // (ngram - 1),
            "embedding_length_per_layer_input": table.shape[1],
            "ple.conv_kernel": self._tensor(f"model.layers.{ple[0]}.ple.conv1d.weight").shape[-1],
            "ple.eos_token_id": integers["eos_token_id"][0],
            "ple.layer_multipliers": integers["layer_multipliers"],
            "ple.head_offsets": integers["head_offsets"], "ple.head_vocab_sizes": integers["head_vocab_sizes"],
        }
        return {"general.architecture": "qwen4exp", **{f"qwen4exp.{key}": value for key, value in fields.items()}}

    def _add(self, name, encoding, shape, physical, load):
        self._raw[name] = SimpleNamespace(
            name=name, tensor_type=SimpleNamespace(name=encoding), shape=tuple(reversed(shape)),
            data=_Lazy(physical, load), n_bytes=math.prod(physical) * (1 if encoding == "Q4_0" else 4))

    def _q4(self, name, base, *, rows=None, groups=None, expert=None, mix=None):
        """``rows``/``groups`` select output rows and 32-column groups, ``expert`` the fused gate/up half."""
        import numpy as np

        codes, scales = self._codes(base)
        shape = list(scales.shape)
        if expert is not None:
            shape[1] //= 2
        if rows is not None:
            shape[0] = len(rows)
        if mix is not None:
            shape[0] += self._codes(mix)[1].shape[0]

        def load():
            q, s = codes.array().reshape(*scales.shape, 16), scales.array()
            if expert is not None:
                q, s = q[:, expert::2], s[:, expert::2]
            if rows is not None:
                q, s = q[rows], s[rows]
            if groups is not None:
                q, s = q[:, groups], s[:, groups]
            if mix is not None:
                # One head of queries, then the output gate of the same head.
                other = self._codes(mix)
                heads = self._model["decoder"]["num_attention_heads"]

                def join(a, b):
                    return np.stack(
                        [value.reshape(heads, -1, *value.shape[1:]) for value in (a, b)], 1,
                    ).reshape(-1, *a.shape[1:])

                q, s = (join(q, other[0].array().reshape(*other[1].shape, 16)), join(s, other[1].array()))
            return pack_q4_0(q, s)

        self._add(name, "Q4_0", (*shape[:-1], shape[-1] * 32), (*shape[:-1], shape[-1] * 18), load)

    def _f32(self, name, source, transform=None, shape=None, codes=False):
        import numpy as np

        if codes:
            q, s = self._codes(source)
            natural = (*s.shape[:-1], s.shape[-1] * 32)

            def read():
                return _decode(q.array().reshape(*s.shape, 16), s.array())
        else:
            value = source if isinstance(source, Initializer) else self._tensor(source)
            natural = value.shape

            def read():
                return np.asarray(value.array(), np.float32)
        shape = natural if shape is None else shape
        self._add(name, "F32", shape, shape, read if transform is None else lambda: transform(read()))

    def _bind_tensors(self) -> None:
        import numpy as np

        fields = {key.removeprefix("qwen4exp."): value for key, value in self._fields.items()}
        size, heads = fields["ssm.state_size"], fields["ssm.time_step_rank"]
        if heads <= 0 or heads % 2 != 0:
            raise ImporterError(
                f"AMD INT4 ONNX Qwen4 profile expects a positive even time_step_rank, got {heads}."
            )
        key_width = fields["ssm.group_count"] * size
        # The release groups value heads by key head; GGUF tiles them.
        order = np.concatenate([np.arange(0, heads, 2), np.arange(1, heads, 2)])
        inner = heads * size

        def value_rows(start):
            return np.concatenate([start + size * head + np.arange(size) for head in order])
        final = f"model.layers.{fields['block_count']}.final_hyper_connection"
        self._q4("output.weight", "lm_head.MatMul")
        self._f32("token_embd.weight", self._embedding)
        self._q4("output_hc_down.weight", final + ".input_mix_weight_down.MatMul")
        self._q4("output_hc_up.weight", final + ".input_mix_weight_up.MatMul")
        self._f32("output_hc_norm.weight", final + ".hc_norm.weight")
        ratios = fields["attention.compress_ratios"]
        for layer, ratio in enumerate(ratios):
            out, p = f"blk.{layer}.", f"model.layers.{layer}"
            if ratio:
                a = p + ".attn."
                q = fields["attention.head_count"] * fields["attention.key_length"]
                kv = fields["attention.head_count_kv"] * fields["attention.key_length"]
                index_q = fields["attention.indexer.head_count"] * fields["attention.indexer.key_length"]
                index_k = index_q + fields["attention.indexer.key_length"]
                self._q4(out + "attn_q.weight", a + "qkv_proj.MatMul", rows=np.arange(q), mix=a + "gate_proj.MatMul")
                self._q4(out + "attn_k.weight", a + "qkv_proj.MatMul", rows=np.arange(q, q + kv))
                self._q4(out + "attn_v.weight", a + "qkv_proj.MatMul", rows=np.arange(q + kv, q + 2 * kv))
                self._q4(out + "attn_output.weight", a + "o_proj.MatMul")
                self._f32(out + "attn_q_norm.weight", a + "q_norm.layernorm.weight")
                self._f32(out + "attn_k_norm.weight", a + "k_norm.layernorm.weight")
                self._q4(out + "indexer.q_proj.weight", a + "indexer.index_qk_proj.MatMul", rows=np.arange(index_q))
                self._q4(out + "indexer.k_proj.weight", a + "indexer.index_qk_proj.MatMul",
                         rows=np.arange(index_q, index_k))
                self._f32(out + "indexer.q_norm.weight", a + "indexer.q_norm.weight")
                self._f32(out + "indexer.k_norm.weight", a + "indexer.k_norm.weight")
            else:
                a = p + ".linear_attn."
                kernel = fields["ssm.conv_kernel"]
                conv_rows = np.concatenate([np.arange(key_width * 2), value_rows(key_width * 2)])
                self._q4(out + "attn_qkv_gate.weight", a + "qkv_z_proj.MatMul",
                         rows=np.concatenate([conv_rows, value_rows(key_width * 2 + inner)]))
                self._q4(out + "ssm_out.weight", a + "out_proj.MatMul",
                         groups=np.concatenate([size // 32 * head + np.arange(size // 32) for head in order]))
                self._f32(out + "ssm_beta_alpha.weight", a + "a_b_proj.MatMul.weight",
                          lambda v: v.T[np.concatenate([heads + order, order])],
                          tuple(reversed(self._tensor(a + "a_b_proj.MatMul.weight").shape)))
                self._f32(out + "ssm_a", a + "A_log", lambda v: -np.exp(v.ravel()[order]), (heads,))
                self._f32(out + "ssm_dt.bias", a + "dt_bias", lambda v: v.ravel()[order], (heads,))
                self._f32(
                    out + "ssm_conv1d.weight",
                    a + "conv1d.weight",
                    lambda v, rows=conv_rows, kernel=kernel: v.reshape(-1, kernel)[rows],
                    (len(conv_rows), kernel),
                )
                self._f32(out + "ssm_norm.weight", a + "norm.weight")
            shared = fields["expert_shared_feed_forward_length"]
            gate_up = p + ".mlp.gate_up_proj.MatMul.input_1"
            self._q4(out + "ffn_gate_shexp.weight", gate_up, rows=np.arange(shared))
            self._q4(out + "ffn_up_shexp.weight", gate_up, rows=np.arange(shared, 2 * shared))
            self._q4(out + "ffn_down_shexp.weight", p + ".mlp.down_proj.MatMul")
            self._q4(out + "ffn_gate_exps.weight", p + ".moe.experts.gate_up_proj", expert=0)
            self._q4(out + "ffn_up_exps.weight", p + ".moe.experts.gate_up_proj", expert=1)
            self._q4(out + "ffn_down_exps.weight", p + ".moe.experts.down_proj")
            self._q4(out + "ffn_gate_inp.weight", p + ".moe.router.MatMul")
            self._f32(out + "ffn_gate_inp_shexp.weight", p + ".shared_expert_gate.MatMul", np.ravel,
                      (fields["embedding_length"],), codes=True)
            for target, source in (("attn", "attn"), ("ffn", "mlp")):
                hc = f"{p}.{source}_hyper_connection."
                self._q4(f"{out}hc_{target}_down_inject.weight", hc + "input_mix_down_block_inject.MatMul")
                self._q4(f"{out}hc_{target}_up.weight", hc + "input_mix_weight_up.MatMul")
                self._f32(f"{out}hc_{target}_norm.weight", hc + "hc_norm.weight")
            if layer in fields["ple.layers"]:
                a = p + ".ple."
                self._q4(out + "ple_key.weight", a + "key_proj.MatMul")
                self._q4(out + "ple_value.weight", a + "value_proj.MatMul")
                for part in ("key", "query", "conv"):
                    norm = a + part + "_norm_scale"
                    self._f32(f"{out}ple_norm_{part}.weight", norm, np.ravel, (math.prod(self._tensor(norm).shape),))
                kernel = fields["ple.conv_kernel"]
                width = math.prod(self._tensor(a + "conv1d.weight").shape) // kernel
                self._f32(out + "ple_conv1d.weight", a + "conv1d.weight",
                          lambda v, kernel=kernel: v.reshape(-1, kernel), (width, kernel))
        table = self._engram["ngram_embedding.weight"]
        self._raw[PLE_TABLE] = SimpleNamespace(
            name=PLE_TABLE, tensor_type=SimpleNamespace(name="FP8"), shape=tuple(reversed(table.shape)),
            data=_Lazy(table.shape, table.array), n_bytes=table.nbytes)

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        if self._aliases.get(key, key) == PLE_TABLE:
            table = self._engram["ngram_embedding.weight"]
            return RawTensorMeta(key, "float8_e4m3fn", table.shape, table.path.name)
        return super().raw_tensor_meta(key)

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.raw_tensor_meta(key)
        if info.dtype_name == "float8_e4m3fn":
            raise ImporterError("The n-gram table is read row by row, never as a whole.")
        if info.quant_type is None:
            return super().load_tensor(key, device=device)
        import numpy as np
        import torch

        values = np.asarray(self._raw[self._aliases.get(key, key)].data)
        return torch.from_numpy(values).to(device=device)

    def tensor_byte_range(self, key: str) -> TensorByteRange | None:
        """Only the n-gram table is used in its on-disk layout."""
        if self.raw_tensor_meta(key).dtype_name != "float8_e4m3fn":
            return None
        table = self._engram["ngram_embedding.weight"]
        return TensorByteRange(table.path, table.offset, table.nbytes)

    def ple_scale_range(self) -> TensorByteRange:
        scale = self._engram["ngram_embedding.weight_scale"]
        return TensorByteRange(scale.path, scale.offset, scale.nbytes)
