#!/usr/bin/env python3
"""Check built-in NextN MTP transactions and record their match with T1 greedy decode."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter_ns

for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "benchmark"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch
from flagmega.ir import VectorType, kernel_dispatch_for_call
from flagmega.runtime import SharedReadonlyPool, load, longest_greedy_prefix

from build_mtp_suite import (
    ARTIFACT_NAMES, BASELINE_SUITE, BASELINE_T6, DRAFT_KV_NAMES, HERE, TARGET, flagmega,
    save_triton_cache, seed_triton_cache,
    verify_suite_artifact,
)
from numerics import read_prompt

GDN_STATE = ("gdn_state.convolution", "gdn_state.recurrent")
GDN_STATE_OUT = ("gdn_state_out.convolution", "gdn_state_out.recurrent")
PAGED = "paged_state."
KV = PAGED + "kv_caches"
LENGTH = PAGED + "seq_lens"
SLOT = PAGED + "slot_mapping"
QUERY = PAGED + "query_start_loc"
TABLE = PAGED + "block_table"
SHARED_STATE = (*GDN_STATE, KV, LENGTH, TABLE)
DECODE_TOKENS = 127
DRAFT_COUNTS = range(1, 6)
FIRST_TOKEN = 4763


def external_values(runtime, device, *, shared=None):
    values = {}
    for argument in runtime.prepare_arguments:
        name = argument["buffer"]
        buffer = runtime.buffer_plan.buffer_map[name]
        dtype = buffer.dtype
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        shape = (*buffer.shape, *lanes)
        torch_dtype = getattr(torch, scalar.value)
        if shared is not None and (name in SHARED_STATE or (name in GDN_STATE_OUT and name in shared)):
            tensor = shared[name]
            if tuple(tensor.shape) != shape or tensor.dtype != torch_dtype:
                raise ValueError(f"Incompatible shared target state buffer {name}")
        else:
            tensor = torch.zeros(shape, dtype=torch_dtype, device=device)
        values[name] = tensor
    if shared is None:
        table = values[TABLE]
        table.copy_(torch.arange(table.numel(), dtype=table.dtype, device=device).reshape_as(table))
    values[QUERY][1] = values["input_ids"].numel()
    return values


def output_name(values, prefix):
    matches = [name for name in values if name.split(".")[0] == prefix]
    if len(matches) != 1:
        raise ValueError(f"Expected one {prefix} output, found {matches} in {list(values)}")
    return matches[0]


def save_profile_input(artifact, path):
    """Serialize a batch-one, six-row prepare bundle with an empty KV cache."""
    runtime = load(artifact)
    try:
        values = external_values(runtime, "cpu")
        values["input_ids"].copy_(torch.tensor(read_prompt(HERE / "benchmark/prompts.json")[:6], dtype=torch.int32))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(values, path)
    finally:
        runtime.close()
    print(f"Profile input bundle: {path}", flush=True)


class Phase:
    def __init__(self, runtime, device, *, shared=None):
        self.device = device
        self.values = external_values(runtime, device, shared=shared)
        self.inputs = self.values["input_ids"]
        self.rows = self.inputs.numel()
        self.runtime = runtime
        self.headless = runtime.manifest["metadata"]["mode"] == "mtp-kv-sync"
        if not self.headless:
            self.logits = self.values[output_name(self.values, "logits")]
            self.greedy = self.values[output_name(self.values, "next_token")]
            hidden = self.values[output_name(self.values, "final_norm")]
            self.hidden = hidden.reshape(self.rows, -1)
            self.host_greedy = torch.empty_like(self.greedy, device="cpu", pin_memory=True)
        self.hidden_input = self.values.get("hidden_input")
        self.host_inputs = (torch.empty_like(self.inputs, device="cpu", pin_memory=True)
                            if self.rows > 1 else None)
        self.arguments = tuple(self.values.values())
        runtime.prepare(*self.arguments)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.launch()

    def launch(self, arguments=None):
        # The slot is the logical base for row zero. Attention uses base + row.
        self.values[SLOT].copy_(self.values[LENGTH])
        self.runtime.run_into(*(self.arguments if arguments is None else arguments))

    def run(self, tokens, *, hidden=None, check=None):
        if self.rows == 1:
            self.inputs.fill_(tokens[0])
        else:
            for index, token in enumerate(tokens):
                self.host_inputs[index] = token
            self.inputs.copy_(self.host_inputs, non_blocking=True)
        if hidden is not None:
            self.hidden_input.copy_(hidden.reshape_as(self.hidden_input))
        self.graph.replay()
        if check is not None:
            check.logical_and_(torch.isfinite(self.logits).all())

    def read_tokens(self):
        self.host_greedy.copy_(self.greedy, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return tuple(self.host_greedy.reshape(-1).tolist())

    def release_graph(self):
        torch.cuda.synchronize(self.device)
        self.graph.reset()


@contextmanager
def open_phase(path, device, shared_rdata, *, shared_state=None):
    print(f"Loading {path.name}", flush=True)
    runtime = load(path, device=device, shared_rdata=shared_rdata)
    try:
        phase = Phase(runtime, device, shared=shared_state)
        try:
            yield phase
        finally:
            phase.release_graph()
    finally:
        runtime.close()


# Tile, warps, register cap, CTA ordering, and streaming backup load policy.
PREFIX_COMMIT_CORE = (16, 8, 80, 0, 1)


class GdnPrefixCommit:
    def __init__(self, verify, shared_rdata, backups):
        from triton.language import bfloat16, float32
        from flagmega.codegen.triton.renderers.recurrent.gdn_sm120_kernels import (
            _gdn_commit_prefix_kernel, _gdn_commit_prefix_prep_kernel,
        )

        self.prep = _gdn_commit_prefix_prep_kernel
        self.commit = _gdn_commit_prefix_kernel
        runtime = verify.runtime
        module = runtime.ir_module
        metadata = runtime.manifest["metadata"]
        dispatches = [dispatch for node in module.nodes
                      if (dispatch := kernel_dispatch_for_call(module, node)) is not None
                      and dispatch.microkernel is not None and dispatch.microkernel.family == "gdn_fused_q8"]
        if not dispatches:
            raise ValueError("GDN prefix commit requires a verifier with fused GDN")
        attrs = dispatches[0].semantic_attrs
        if any(dispatch.semantic_attrs != attrs for dispatch in dispatches):
            raise ValueError("GDN commit requires shared recurrence semantics across layers")
        layers = [index for index, kind in zip(metadata["imported_layer_indices"], metadata["layer_types"], strict=True)
                  if kind == "linear_attention"]
        self.layers = len(layers)
        self.rows = verify.rows
        output_buffers = {argument["name"]: argument["buffer"] for argument in runtime.prepare_arguments
                          if argument["role"] == "result"}
        traces = []
        self.trace_tensors = []
        for layer in range(self.layers):
            for name, width in (("qkv", 10240), ("input", 5120)):
                trace = verify.values[output_buffers[f"gdn_trace_{name}_{layer}"]]
                if (trace.shape[0] != self.rows or trace.numel() != self.rows * width
                        or trace.dtype != torch.bfloat16 or not trace.is_contiguous()):
                    raise ValueError("Unexpected GDN trace tensor")
                self.trace_tensors.append(trace)
                traces.append(trace.data_ptr())
        self.traces = torch.tensor(traces, dtype=torch.int64, device=verify.device)

        suffixes = ("conv1d_weight", "in_proj_a_weight", "in_proj_b_weight", "dt_bias", "A_log")
        owners = {b.weight_key.split(".")[0]: b for b in runtime.buffer_plan.buffers
                  if b.storage == "rdata" and b.weight_key}
        prefix = "w_" + metadata["model_prefix"].replace(".", "_") + "layers_"
        weights = [[owners[f"{prefix}{index}_linear_attn_{suffix}"] for suffix in suffixes] for index in layers]
        dtypes = tuple(b.dtype.value for b in weights[0])
        if (dtypes[1:3] != ("uint8", "uint8")
                or any(tuple(b.dtype.value for b in layer) != dtypes for layer in weights)):
            raise ValueError("GDN commit requires uniform IQ4 gate weight storage")
        triton_dtypes = {"float32": float32, "bfloat16": bfloat16}
        self.weight_offsets = torch.tensor([[b.offset for b in layer] for layer in weights],
                                           dtype=torch.int64, device=verify.device)
        self.weights = [[shared_rdata.tensor[b.offset:b.offset + b.nbytes].view(getattr(torch, b.dtype.value))
                         for b in layer] for layer in weights]
        self.rdata = shared_rdata.tensor
        self.normalized = torch.empty((self.layers, self.rows, 10240), dtype=torch.float32, device=verify.device)
        self.beta = torch.empty((self.layers, self.rows, 48), dtype=torch.float32, device=verify.device)
        self.gate = torch.empty_like(self.beta)
        self.banks = backups
        (self.history, self.history_backup), (self.recurrent, self.recurrent_backup) = backups
        for live, backup, dtype, shape in (
            (self.history, self.history_backup, torch.bfloat16, (self.layers, 1280, 3, 8)),
            (self.recurrent, self.recurrent_backup, torch.float32, (self.layers, 48, 128, 32, 4)),
        ):
            if any(t.shape not in (shape, (1, *shape)) or t.dtype != dtype or not t.is_contiguous()
                   for t in (live, backup)):
                raise ValueError(f"Unexpected GDN state layout for {shape}")
        self.prep_constants = (
            triton_dtypes[dtypes[0]], triton_dtypes[dtypes[3]], triton_dtypes[dtypes[4]],
            attrs["round_products"],
            attrs["round_before_activation"], attrs["accumulation_order"] == "current_first",
            attrs["qk_norm_mode"] == "add", attrs["qk_norm_epsilon"], attrs["round_beta"],
        )
        self.tiled_heads = attrs["value_head_order"] == "tiled"

    def sequential_reference(self, count, *, parity=None):
        """Replay each layer's captured inputs with the ordinary one-row kernels."""
        from flagmega.codegen.triton.renderers.recurrent.gdn_sm120_kernels import (
            _gdn_prep_fused_q8_kernel, _gdn_state_core_q8_kernel,
        )
        source = 1 if parity is None else parity
        histories = self.banks[0][source].reshape(self.layers, 1280, 3, 8)
        states = self.banks[1][source].reshape(self.layers, 48, 128, 128)
        history = torch.empty_like(histories[0])
        state = torch.empty_like(states[0])
        conv = torch.empty((10240,), device=history.device, dtype=torch.float32)
        beta = torch.empty((48,), device=history.device, dtype=torch.float32)
        gate = torch.empty_like(beta)
        done = torch.empty((48,), device=history.device, dtype=torch.int32)
        scratch = torch.empty((6144,), device=history.device, dtype=torch.float32)
        z = torch.zeros((6144,), device=history.device, dtype=torch.bfloat16)
        gamma = torch.ones((128,), device=history.device, dtype=torch.float32)
        output = torch.empty((192, 36), device=history.device, dtype=torch.uint8)
        _, _, _, products, activation, current, norm_add, eps, round_beta = self.prep_constants
        for layer, (weight, wa, wb, dt, decay) in enumerate(self.weights):
            history.copy_(histories[layer])
            state.copy_(states[layer])
            qkv, projection = self.trace_tensors[2 * layer:2 * layer + 2]
            for row in range(count):
                _gdn_prep_fused_q8_kernel[(128,)](
                    history, qkv[row], weight, conv, projection[row], wa, wb, dt, decay,
                    beta, gate, done, 1, products, activation, current, norm_add, eps, True,
                    False, True, True, round_beta, ROWS=1,
                    num_warps=4, maxnreg=64, enable_fp_fusion=False)
                _gdn_state_core_q8_kernel[(48, 16)](
                    conv, beta, gate, state, scratch, done, z, gamma, output,
                    8, 4, True, 1e-6, self.tiled_heads, ROWS=1,
                    num_warps=4, maxnreg=128, enable_fp_fusion=False)
            yield layer, history, state

    def launch(self, count, *, parity=None, warmup=False):
        source = 1 if parity is None else parity
        history, recurrent = self.banks
        prep_grid = (128, self.layers)
        tile, warps, cap, order, cache = PREFIX_COMMIT_CORE
        axes = (128 // tile, 48) if order == 1 else (48, 128 // tile)
        core_grid = (*axes, self.layers)
        return self.prep.run(
            history[source], history[1 - source], self.traces, self.rdata, self.weight_offsets,
            self.normalized, self.beta, self.gate, self.rows, count, *self.prep_constants,
            grid=prep_grid, warmup=warmup, num_warps=4, maxnreg=64, enable_fp_fusion=False,
        ), self.commit.run(
            self.normalized, self.beta, self.gate, recurrent[source], recurrent[1 - source],
            self.rows, count, self.tiled_heads, TILE_V=tile, NUM_WARPS=warps,
            CTA_ORDER=order, BACKUP_CACHE=cache, grid=core_grid, warmup=warmup, num_warps=warps,
            maxnreg=cap, enable_fp_fusion=False,
        )


class Transaction:
    def __init__(self, session, verify, shared_rdata):
        self.verify = verify
        self.session = session
        self.ping_pong = GDN_STATE_OUT[0] in verify.values
        self.kv_only = session.draft_kv[1].runtime.manifest["metadata"].get("mtp_kv_only", False)
        parities = (0, 1) if self.ping_pong else (0,)
        self.prefix = GdnPrefixCommit(verify, shared_rdata, session.gdn_backup)
        self.args_for_parity = {}
        for parity in parities:
            values = dict(verify.values)
            if self.ping_pong:
                for key, output_key, banks in zip(GDN_STATE, GDN_STATE_OUT, session.gdn_backup, strict=True):
                    values[key], values[output_key] = banks[parity], banks[1 - parity]
            self.args_for_parity[parity] = tuple(values.values())
        self.tokens = torch.empty((2, verify.rows), dtype=verify.inputs.dtype, device=session.device)
        self.host_tokens = torch.empty_like(self.tokens, device="cpu", pin_memory=True)
        self.pending = torch.empty_like(session.draft.inputs)
        self.graphs = {p: self.capture_verification(p, check=False) for p in parities}
        self.check_graphs = {}
        self.commits = {p: {} for p in parities}
        for parity in parities:
            for count in range(1, verify.rows + 1):
                if count < verify.rows:
                    for kernel in self.prefix.launch(count, parity=parity if self.ping_pong else None, warmup=True):
                        kernel._init_handles()
                        if (kernel.n_spills or kernel.metadata.ptxas_spill_store_bytes
                                or kernel.metadata.ptxas_spill_load_bytes
                                or "ttg.convert_layout" in kernel.asm["ttgir"]):
                            raise RuntimeError(f"GDN prefix commit kernel violates the SM120 gate for count={count}")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    if count < verify.rows:
                        self.prefix.launch(count, parity=parity if self.ping_pong else None)
                        verify.values[LENGTH].copy_(session.draft_length_backup)
                        verify.values[LENGTH].add_(count + 1)
                    self.commit_draft(count)
                    session.h_prev.copy_(verify.hidden[count - 1])
                self.commits[parity][count] = graph

    def commit_draft(self, count):
        session, verify = self.session, self.verify
        if self.kv_only:
            if count == 1:
                session.draft.values[LENGTH].copy_(session.draft_length_backup).add_(1)
                session.draft.values[SLOT].copy_(session.draft_length_backup)
                return
            kv = session.draft_kv[count - 1]
            kv.values[LENGTH].copy_(session.draft_length_backup).add_(1)
            kv.inputs.copy_(verify.inputs[1:count])
            kv.hidden_input.copy_(verify.hidden[:count - 1].reshape_as(kv.hidden_input))
        else:
            kv = session.draft_kv[count]
            kv.values[LENGTH].copy_(session.draft_length_backup)
            kv.inputs.copy_(verify.inputs[:count])
            kv.hidden_input[:1].copy_(session.h_prev.reshape_as(kv.hidden_input[:1]))
            kv.hidden_input[1:].copy_(verify.hidden[:count - 1].reshape_as(kv.hidden_input[1:]))
        kv.launch()

    def commit(self, count):
        self.commits[self.session.gdn_parity][count].replay()
        if self.ping_pong:
            self.session.gdn_parity ^= 1

    def capture_verification(self, parity, *, check):
        session, verify = self.session, self.verify
        draft = session.draft
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if not self.ping_pong:
                for live, backup in session.gdn_backup:
                    backup.copy_(live)
            session.draft_length_backup.copy_(draft.values[LENGTH])
            draft.inputs.copy_(self.pending)
            verify.inputs[:1].copy_(self.pending)
            draft.hidden_input.copy_(session.h_prev.reshape_as(draft.hidden_input))
            for row in range(1, verify.rows):
                draft.launch()
                if check:
                    session.finite.logical_and_(torch.isfinite(draft.logits).all())
                verify.inputs[row:row + 1].copy_(draft.greedy.reshape(-1))
                if row + 1 < verify.rows:
                    draft.inputs.copy_(draft.greedy.reshape(-1))
                    draft.hidden_input.copy_(draft.hidden.reshape_as(draft.hidden_input))
            verify.launch(self.args_for_parity[parity])
            if check:
                session.finite.logical_and_(torch.isfinite(verify.logits).all())
            self.tokens[0].copy_(verify.inputs)
            self.tokens[1].copy_(verify.greedy.reshape(-1))
        return graph

    def propose_and_verify(self, pending, *, check):
        parity = self.session.gdn_parity
        if check and parity not in self.check_graphs:
            self.check_graphs[parity] = self.capture_verification(parity, check=True)
        self.pending.fill_(pending)
        (self.check_graphs if check else self.graphs)[parity].replay()
        self.host_tokens.copy_(self.tokens, non_blocking=True)
        torch.cuda.current_stream(self.session.device).synchronize()
        inputs, greedy = self.host_tokens.tolist()
        return tuple(inputs), tuple(greedy)

    def close(self):
        torch.cuda.synchronize(self.session.device)
        for graph in (*self.graphs.values(), *self.check_graphs.values(),
                      *(graph for commits in self.commits.values() for graph in commits.values())):
            graph.reset()


def snapshot(phase, positions):
    values = phase.values
    # The prompt fits in physical block zero with the identity block table.
    # Rows past seq_lens are overwritten before they can become visible.
    if positions > values[KV].shape[3]:
        raise ValueError("Prefill snapshot requires a prompt within the first page")
    prefix = values[KV][0, :, :, :positions]
    live = [values[key] for key in (*GDN_STATE, LENGTH, SLOT) if key in values]
    live.append(prefix)
    return [(tensor, tensor.clone()) for tensor in live]


@dataclass
class DecodeResult:
    tokens: list[int]
    steps: int
    accepted_tokens: int
    drafted_tokens: int
    committed_tokens: int
    elapsed_ms: float | None


class DecodeSession:
    def __init__(self, target, draft, prompt):
        self.target, self.draft = target, draft
        self.device = target.device
        self.prefill_length = len(prompt)
        self.finite = torch.ones((), dtype=torch.bool, device=self.device)
        for index, token in enumerate(prompt):
            target.run((token,), check=self.finite)
            if index + 1 < len(prompt):
                draft.run((prompt[index + 1],), hidden=target.hidden[0], check=self.finite)
        self.first_token, = target.read_tokens()
        self.check_finite("prefill")
        if self.first_token != FIRST_TOKEN:
            raise RuntimeError(f"Prefill first token {self.first_token} differs from reference {FIRST_TOKEN}")
        if (int(target.values[LENGTH].item()), int(draft.values[LENGTH].item())) != (len(prompt), len(prompt) - 1):
            raise RuntimeError("Prefill sequence lengths do not match target and shifted draft positions")
        self.prefill = snapshot(target, len(prompt)) + snapshot(draft, len(prompt) - 1)
        self.initial_hidden = target.hidden[0].clone()
        self.h_prev = torch.empty_like(self.initial_hidden)
        self.gdn_backup = [(target.values[key], torch.empty_like(target.values[key])) for key in GDN_STATE]
        self.gdn_parity = 0
        self.draft_length_backup = torch.empty_like(draft.values[LENGTH])
        self.draft_kv = {}
        self.transaction = None
        self.device_used_bytes = 0
        self.sample_device_memory()

    def sample_device_memory(self):
        free, total = torch.cuda.mem_get_info(self.device)
        self.device_used_bytes = max(self.device_used_bytes, total - free)

    def restore(self):
        self.gdn_parity = 0
        for live, saved in self.prefill:
            live.copy_(saved)
        self.h_prev.copy_(self.initial_hidden)
        self.finite.fill_(True)
        return self.first_token

    def check_finite(self, label):
        if not self.finite.item():
            raise RuntimeError(f"Non-finite logits during {label}")

    def check_final_logits(self, verify):
        for phase, label in ((verify, "verifier"), (self.target, "T1 target"), (self.draft, "draft")):
            if not torch.isfinite(phase.logits).all().item():
                raise RuntimeError(f"Non-finite final {label} logits for mtp={verify.rows - 1}")

    def plain_greedy(self, token_count):
        pending = self.restore()
        tokens = []
        for _ in range(token_count):
            self.target.run((pending,), check=self.finite)
            pending, = self.target.read_tokens()
            tokens.append(pending)
        self.check_finite("plain greedy")
        return tokens

    def replay_commit(self, verify, inputs, count, position, finite, *, separate_state=False):
        self.draft.values[LENGTH].copy_(self.draft_length_backup)
        if count == verify.rows:
            if separate_state:
                for live, output in self.gdn_backup:
                    live.copy_(output)
            for row, token in enumerate(inputs):
                previous = self.h_prev if row == 0 else verify.hidden[row - 1]
                self.draft.run((token,), hidden=previous, check=finite)
            self.h_prev.copy_(verify.hidden[-1])
        else:
            if not separate_state:
                for live, backup in self.gdn_backup:
                    live.copy_(backup)
            self.target.values[LENGTH].fill_(position)
            for token in inputs[:count]:
                self.target.run((token,), check=finite)
                self.draft.run((token,), hidden=self.h_prev, check=finite)
                self.h_prev.copy_(self.target.hidden[0])

    def audit_commit(self, verify, inputs, count, position, previous_hidden, finite, *, all_prefixes=False):
        position_end = position + count
        draft = self.draft.values
        target = self.target.values
        ping_pong = self.transaction.ping_pong
        source_parity = 1 - self.gdn_parity if ping_pong else None
        active_gdn = {key: banks[self.gdn_parity] for key, banks in zip(GDN_STATE, self.gdn_backup, strict=True)}
        observed = {
            **active_gdn,
            **{key: target[key] for key in (LENGTH, SLOT)},
            "target.kv_prefix": target[KV][0, :, :, position:position_end],
            "draft.seq_lens": draft[LENGTH],
            "draft.slot_mapping": draft[SLOT],
            "draft.kv_prefix": draft[KV][0, :, :, :position_end - 1],
            "h_prev": self.h_prev,
        }
        saved = {key: tensor.clone() for key, tensor in observed.items()}
        saved_source = [banks[source_parity].clone() for banks in self.gdn_backup] if ping_pong else ()
        differences = []
        diagnostics = {}

        def compare(key, actual, expected, threshold):
            if torch.equal(actual, expected):
                cosine = 1.0
            else:
                dot = torch.zeros((), dtype=torch.float64, device=self.device)
                actual_sq = torch.zeros_like(dot)
                expected_sq = torch.zeros_like(dot)
                for actual_chunk, expected_chunk in zip(actual.reshape(-1).split(2**19),
                                                        expected.reshape(-1).split(2**19), strict=True):
                    a, b = actual_chunk.double(), expected_chunk.double()
                    dot.add_(torch.dot(a, b))
                    actual_sq.add_(torch.dot(a, a))
                    expected_sq.add_(torch.dot(b, b))
                cosine = (dot / (actual_sq.sqrt() * expected_sq.sqrt())).item()
            diagnostics[key] = cosine
            if not cosine > threshold:
                differences.append(key)

        try:
            prefix = self.transaction.prefix
            counts = range(1, verify.rows) if all_prefixes else (count,)
            trace_differences = {}
            for prefix_count in counts:
                committed = saved
                if prefix_count != count:
                    prefix.launch(prefix_count, parity=source_parity)
                    committed = observed
                byte_differences = torch.zeros(len(GDN_STATE), dtype=torch.int64, device=self.device)
                for layer, *reference in prefix.sequential_reference(prefix_count, parity=source_parity):
                    for index, (key, expected) in enumerate(zip(GDN_STATE, reference, strict=True)):
                        actual = committed[key].reshape(prefix.layers, -1)[layer].view(torch.uint8)
                        expected = expected.reshape(-1).view(torch.uint8)
                        byte_differences[index].add_(torch.count_nonzero(actual != expected))
                trace_differences[prefix_count] = dict(zip(GDN_STATE, byte_differences.tolist(), strict=True))
                for key, differing in trace_differences[prefix_count].items():
                    if differing:
                        differences.append(f"{key}.trace_reference[{prefix_count}]")
            diagnostics["gdn_trace_differing_bytes"] = trace_differences
            self.draft.values[LENGTH].copy_(self.draft_length_backup)
            for row, token in enumerate(inputs[:count]):
                hidden = previous_hidden if row == 0 else verify.hidden[row - 1]
                self.draft.run((token,), hidden=hidden, check=finite)
            compare("draft.kv_prefix.trace_reference", observed["draft.kv_prefix"],
                    saved["draft.kv_prefix"], 0.99999)
            for key, expected in ((LENGTH, position_end), ("draft.seq_lens", position_end - 1)):
                if not saved[key].eq(expected).all().item() or not observed[key].eq(expected).all().item():
                    differences.append(key)
            self.h_prev.copy_(previous_hidden)
            if ping_pong:
                for (live, _), pre_step in zip(self.gdn_backup, saved_source, strict=True):
                    live.copy_(pre_step)
            self.replay_commit(verify, inputs, count, position, finite, separate_state=ping_pong)
            for key in (*GDN_STATE, "target.kv_prefix", "draft.kv_prefix", "h_prev"):
                actual = target[key] if key in GDN_STATE else observed[key]
                compare(key + ".replay", actual, saved[key], 0.999)
            return {"differences": differences, "diagnostics": diagnostics}

        finally:
            for key, tensor in observed.items():
                tensor.copy_(saved[key])
            if ping_pong:
                for banks, pre_step in zip(self.gdn_backup, saved_source, strict=True):
                    banks[source_parity].copy_(pre_step)

    def decode(self, verify, *, check=False, measure=False, max_steps=None, slow=False, audit=None):
        pending = self.restore()
        k = verify.rows - 1
        position = self.prefill_length
        steps = accepted_tokens = drafted_tokens = 0
        emitted = []
        transaction = None if slow else self.transaction
        separate_state = GDN_STATE_OUT[0] in verify.values
        finite = self.finite if check else None
        lengths_valid = torch.ones_like(finite) if check else None
        torch.cuda.synchronize(self.device)
        started = perf_counter_ns() if measure else None
        while len(emitted) < DECODE_TOKENS and (max_steps is None or steps < max_steps):
            if transaction is not None:
                inputs, greedy = transaction.propose_and_verify(pending, check=check)
                proposals = inputs[1:]
            else:
                if not separate_state:
                    for live, backup in self.gdn_backup:
                        backup.copy_(live)
                self.draft_length_backup.copy_(self.draft.values[LENGTH])
                proposals = []
                token, hidden = pending, self.h_prev
                for _ in range(k):
                    self.draft.run((token,), hidden=hidden, check=finite)
                    token, = self.draft.read_tokens()
                    proposals.append(token)
                    hidden = self.draft.hidden[0]
                inputs = (pending, *proposals)
                verify.run(inputs, check=finite)
                greedy = verify.read_tokens()
            accepted = longest_greedy_prefix(proposals, greedy)
            count = accepted + 1
            if transaction is not None:
                inspect = audit is not None and accepted < k
                before = self.h_prev.clone() if inspect else None
                transaction.commit(count)
                if inspect:
                    commit_audit = self.audit_commit(
                        verify, inputs, count, position, before, finite,
                        all_prefixes=verify.rows == max(DRAFT_COUNTS) + 1 and not audit,
                    )
                    audit.append({"step": steps + 1, "count": count, **commit_audit})
            else:
                self.replay_commit(verify, inputs, count, position, finite, separate_state=separate_state)

            pending = greedy[accepted]
            emitted.extend((*proposals[:accepted], pending))
            position += count
            steps += 1
            accepted_tokens += accepted
            drafted_tokens += k
            if lengths_valid is not None:
                lengths_valid.logical_and_(self.target.values[LENGTH].eq(position).all())
                lengths_valid.logical_and_(self.draft.values[LENGTH].eq(position - 1).all())
        torch.cuda.synchronize(self.device)
        elapsed_ms = None if started is None else (perf_counter_ns() - started) / 1e6
        if check:
            self.check_finite(f"draft, verification or commit for mtp={k}")
            if not lengths_valid.item():
                raise RuntimeError(f"Unexpected target or draft committed sequence length for mtp={k}")
        return DecodeResult(emitted[:DECODE_TOKENS], steps, accepted_tokens, drafted_tokens, len(emitted), elapsed_ms)


def verify_suite(suite):
    config = json.loads((suite / "suite.json").read_text())
    if config.get("build_status") == "failed":
        failure = config["build_failure"]
        raise RuntimeError(f"Build failed for {failure['artifact']}: {failure['error']}")
    if (config["target"], config["codegen_backend"]) != (TARGET, "triton"):
        raise ValueError(f"Expected a {TARGET} Triton suite")
    for name in (*ARTIFACT_NAMES, *(DRAFT_KV_NAMES if config.get("transactional_commit") else ())):
        verify_suite_artifact(suite / name, config)
    if suite.resolve() == BASELINE_SUITE:
        flagmega("artifact", "verify", BASELINE_T6)
    return config


def prefix_match(actual, expected):
    for index, (seen, wanted) in enumerate(zip(actual, expected)):
        if seen != wanted:
            return {"matched_tokens": index, "first_difference": {
                "token_after_prefill": index + 1, "actual": seen, "reference": wanted}}
    return {"matched_tokens": min(len(actual), len(expected)), "first_difference": None}


@contextmanager
def open_session(suite, config, device):
    prompt = read_prompt(HERE / "benchmark/prompts.json")
    shared_rdata = SharedReadonlyPool(config["shared_nbytes"], device=device)
    with (open_phase(suite / "verify_t1", device, shared_rdata) as target,
          open_phase(suite / "draft_mtp1", device, shared_rdata) as draft,
          ExitStack() as sync_phases):
        session = DecodeSession(target, draft, prompt)
        if config.get("transactional_commit"):
            session.draft_kv = {
                count: sync_phases.enter_context(open_phase(suite / name, device, shared_rdata,
                                                           shared_state=draft.values))
                for count, name in enumerate(DRAFT_KV_NAMES, 1)
            }
        print(json.dumps({"prompt_tokens": len(prompt), "first_token": session.first_token}), flush=True)
        yield session, shared_rdata


@contextmanager
def open_verifier(suite, session, shared_rdata, k):
    shared_state = {**session.target.values,
                    **{key: banks[1] for key, banks in zip(GDN_STATE_OUT, session.gdn_backup, strict=True)}}
    with open_phase(suite / f"verify_t{k + 1}", session.device, shared_rdata,
                    shared_state=shared_state) as verify:
        if verify.rows != k + 1:
            raise ValueError(f"mtp={k} requires {k + 1} verification rows")
        if session.draft_kv:
            session.transaction = Transaction(session, verify, shared_rdata)
        try:
            session.sample_device_memory()
            yield verify
        finally:
            if session.transaction is not None:
                session.transaction.close()
                session.transaction = None
    torch.cuda.empty_cache()


def numerical_gate(suite, session, shared_rdata, *, max_steps=8):
    if session.first_token != FIRST_TOKEN:
        raise RuntimeError(f"Unexpected first token {session.first_token}")
    transactional = bool(session.draft_kv)
    reference = session.plain_greedy(DECODE_TOKENS if transactional else
                                     min(DECODE_TOKENS, max_steps * (max(DRAFT_COUNTS) + 1)))
    cases = []
    for k in DRAFT_COUNTS:
        audit = [] if transactional else None
        with open_verifier(suite, session, shared_rdata, k) as verify:
            result = session.decode(verify, check=True, max_steps=max_steps, audit=audit)
            if transactional:
                fast = session.decode(verify, check=True)
                fast_repeat = session.decode(verify, check=True)
                slow = session.decode(verify, check=True, slow=True)
        case = {"mtp": k, "first_token": session.first_token, "logits_finite": True,
                "steps": result.steps, "accepted_tokens": result.accepted_tokens,
                "drafted_tokens": result.drafted_tokens, "token_ids": result.tokens,
                "prefix_vs_t1": prefix_match(result.tokens, reference)}
        if transactional:
            case.update(partial_commits=audit, full_prefix_vs_t1=prefix_match(fast.tokens, reference),
                        full_prefix_vs_replay=prefix_match(fast.tokens, slow.tokens),
                        full_transaction_tokens=fast.tokens, full_replay_tokens=slow.tokens,
                        deterministic=fast.tokens == fast_repeat.tokens,
                        non_degenerate=len(set(fast.tokens)) > 1)
        cases.append(case)
        print(json.dumps(case), flush=True)
    if transactional and any(
        not case["partial_commits"]
        or any(commit["differences"] for commit in case["partial_commits"])
        or not case["deterministic"] or not case["non_degenerate"]
        or any(case[key]["matched_tokens"] < 1 for key in ("full_prefix_vs_t1", "full_prefix_vs_replay"))
        for case in cases
    ):
        raise RuntimeError("Transactional MTP failed trace parity, replay similarity, or deterministic greedy gate")
    return {"numerics": "pass", "first_token": session.first_token,
            "t1_token_ids": reference, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    config = verify_suite(args.suite)
    seed_triton_cache()
    try:
        with torch.cuda.device(args.device), open_session(args.suite, config, args.device) as (session, shared):
            print(json.dumps(numerical_gate(args.suite, session, shared, max_steps=args.max_steps), indent=2))
    finally:
        save_triton_cache()


if __name__ == "__main__":
    main()
