# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate and benchmark the SM120 batch-one transactional state kernels."""

import argparse
import importlib.util
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import torch
import triton

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.runtime.backends.triton.kernels.nvidia.sm120 import verify_state as verify


WIDTH = 8192
THETA = 10_000_000.0
EPS = 1e-6
ROTARY_HALF = 32
PAGE_TABLE = (2, 0, 1)
BASELINE = "SM120 token_scan, convolution/PLE prefill, paged KV prefill and phased pooled index commit"


class Workload:
    def __init__(self, device, position):
        self.device = torch.device(device)
        self.generator = torch.Generator(device=device).manual_seed(431)
        self.state = self.randn((30, 32, 128, 128), scale=0.02)
        self.conv = self.randn((30, 1024, 3, 8))
        self.ple = self.randn((9, WIDTH))
        self.paged = torch.zeros((3, 10, 2, 264, 2, 256), dtype=torch.uint8, device=device)
        self.index = torch.zeros((3, 10, 1, 68, 1, 128), dtype=torch.bfloat16, device=device)
        self.index[PAGE_TABLE[0], :, 0, 64:67, 0] = self.randn((10, 3, 128), torch.bfloat16)
        self.paged_lengths = torch.tensor([position], dtype=torch.int32, device=device)
        self.index_lengths = self.paged_lengths.clone()
        self.table = torch.tensor(PAGE_TABLE, dtype=torch.int32, device=device)
        self.trace = verify.VerifyTraceArena(device=device)
        self.conv_weight = self.randn((30, WIDTH, 4), scale=0.4)
        self.a_log = self.randn((30, 32), scale=0.5)
        self.dt_bias = self.randn((30, 32), scale=0.5)
        self.norm = self.randn((30, 128), scale=0.4)
        self.index_norm = self.randn((10, 128), torch.bfloat16, scale=0.4)
        self.ple_weight = self.randn((WIDTH, 4), scale=0.4)
        self.conv_out = torch.empty((30, 8, WIDTH), device=device, dtype=torch.bfloat16)
        self.scan_out = torch.empty((30, 8, 4096), device=device, dtype=torch.bfloat16)
        self.ple_out = torch.empty((8, WIDTH), device=device)
        self.next_inputs()

    def randn(self, shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(shape, generator=self.generator, device=self.device) * scale).to(dtype)

    def next_inputs(self):
        self.raw = self.randn((30, 8, WIDTH), torch.bfloat16)
        self.z = self.randn((30, 8, 4096), torch.bfloat16)
        self.beta = self.randn((30, 8, 32))
        self.decay = self.randn((30, 8, 32))
        self.key = self.randn((10, 8, 2, 256), torch.bfloat16)
        self.value = self.randn((10, 8, 2, 256))
        self.raw_index = self.randn((10, 8, 128))
        self.normalized = self.randn((8, WIDTH))
        self.residual0 = self.randn((8, WIDTH))
        self.residual1 = self.randn((8, WIDTH))

    def run_verify(self):
        verify.gdn_verify_conv_m8(self.conv, self.raw, self.conv_weight, self.conv_out, self.trace)
        verify.gdn_verify_scan_m8(self.state, self.conv_out, self.z, self.beta, self.decay,
                                  self.a_log, self.dt_bias, self.norm, self.scan_out, self.trace)
        verify.qsa_verify_kv_update_m8(
            self.paged, self.paged_lengths, self.table, self.index, self.index_lengths, self.table,
            self.key, self.value, self.raw_index, self.index_norm, self.trace,
            rotary_half=ROTARY_HALF, theta=THETA, epsilon=EPS,
        )
        verify.ple_verify_conv_m8(
            self.ple, self.normalized, self.ple_weight, self.ple_out, self.trace,
            residual0=self.residual0, residual1=self.residual1,
        )

    def commit(self, **keep):
        verify.verify_commit_fused_960cta(
            self.state, self.conv, self.ple, self.paged_lengths, self.index, self.index_lengths,
            self.table, self.index_norm, self.trace, rotary_half=ROTARY_HALF, theta=THETA, epsilon=EPS, **keep,
        )


def _baseline_module(directory, workload):
    registry = TritonTemplateRegistry()
    sources = ["""import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.language.extra.cuda import libdevice

@triton.jit
def _flagmega_silu(value):
    return value * tl.sigmoid(value)
"""]

    def render(family, variant, warps, symbol, signature, **fields):
        call = dict(family=family, variant=variant, symbol=symbol, signature=signature, **fields)
        sources.append(registry.render_kernel(
            KernelTemplateSpec(family, variant, "nvidia", "sm120"),
            dict(render_calls=[call], platform="nvidia", num_warps=warps, distributed_entry=False, mesh_hierarchy=()),
        ).source)

    render(
        "gdn_convolution", "sm120_prefill", 4, "conv", "RAW, HISTORY, WEIGHT, OUT, TOKENS",
        qkv="RAW", state="HISTORY", weight="WEIGHT", result="OUT", tile=64, tokens="TOKENS",
        source_strides=(WIDTH, 1), result_strides=(WIDTH, 1), weight_strides=(4, 1),
        history_stride=8, current_first=True, round_products=False, round_before_activation=False,
    )
    render(
        "gdn_recurrent", "sm120_token_scan", 8, "scan",
        "STATE, QKV, Z, BETA, DECAY, A_LOG, DT_BIAS, NORM, OUT, TOKENS",
        state="STATE", state_strides=(16384, 128, 1), qkv="QKV", qkv_strides=(WIDTH, 1),
        z="Z", z_strides=(4096, 1), beta="BETA", beta_strides=(32, 1), decay="DECAY", decay_strides=(32, 1),
        a_log="A_LOG", a_log_strides=(1,), dt_bias="DT_BIAS", dt_bias_strides=(1,), norm="NORM",
        result="OUT", result_strides=(4096, 1), tokens="TOKENS", tiled_value_heads=False,
        qk_epsilon=EPS, epsilon=EPS,
    )
    render(
        "ple_short_conv", "prefill", 4, "ple", "NORMALIZED, HISTORY, WEIGHT, OUT, UPDATED, R0, R1, TOKENS",
        value="NORMALIZED", history="HISTORY", weight="WEIGHT", result="OUT", updated="UPDATED",
        width=WIDTH, rows=9, tile=256, channel_tiles=32, tokens="TOKENS", taps=4, first_tap=0, dilation=3,
        tap_major=False, residuals=("R0", "R1"), result_dtype="tl.float32",
    )
    for kind, name in enumerate(("key", "value")):
        render(
            "update_paged_attention_kv_cache", "sm120_prefill", 4, name, "SLOTS, CACHE, TABLE, BASE, LAYER, TOKENS",
            slots="SLOTS", kv_cache="CACHE", slot_mapping="BASE", block_table="TABLE", layer_id="LAYER",
            slot_strides=(512, 256, 1), slot_dim_stride=1, cache_strides=workload.paged.stride(),
            block_size=256, head_dim=256, num_kv_heads=2, scales_row_offset=256 * 512,
            kv_quant="int8_g64", pooled_ratio=None, paired=False, shared_kv=False, cache_index=kind,
            tokens="TOKENS",
        )
    for tail, name in ((False, "pool"), (True, "tail")):
        render(
            "update_paged_attention_kv_cache", "sm120_prefill", 4, name, "RAW, CACHE, TABLE, BASE, LAYER, TOKENS",
            slots="RAW", kv_cache="CACHE", slot_mapping="BASE", block_table="TABLE", layer_id="LAYER",
            slot_strides=(128, 128, 1), slot_dim_stride=1, cache_strides=workload.index.stride(),
            block_size=256, head_dim=128, pooled_ratio=4, cache_tail_phase=tail, tokens="TOKENS",
        )
    render(
        "qsa_indexer", "sm120_prefill", 4, "quantize_pool", "CACHE, TABLE, BASE, LAYER, NORM, TOKENS",
        cache="CACHE", table="TABLE", position="BASE", layer="LAYER", norm="NORM", active_tokens="TOKENS",
        page_size=256, ratio=4, dim=128, dim_tile=128, rotary_half=ROTARY_HALF, epsilon=EPS,
        theta=THETA, pooled_index=True, can_rank=True, qsa_phase="commit", cache_strides=workload.index.stride(),
    )
    path = directory / "transaction_baseline.py"
    path.write_text("\n\n".join(sources), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("transaction_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_equal(actual, expected, label):
    if actual.dtype != expected.dtype or not torch.equal(actual, expected):
        raise AssertionError(f"{label} differs from the baseline")
    if actual.is_floating_point():
        actual_bytes = actual.contiguous().view(torch.uint8)
        expected_bytes = expected.contiguous().view(torch.uint8)
        if not torch.equal(actual_bytes, expected_bytes):
            raise AssertionError(f"{label} has different floating-point bits")


def _assert_cache_equal(paged, index, expected_paged, expected_index, position):
    for logical_page, first in enumerate(range(0, position, 256)):
        page = PAGE_TABLE[logical_page]
        active = min(position - first, 256)
        actual = paged[page].view(10, 2, -1)
        expected = expected_paged[page].view(10, 2, -1)
        _assert_equal(actual[..., :active * 512], expected[..., :active * 512], "KV int8")
        _assert_equal(actual[..., 256 * 512:256 * 512 + active * 16],
                      expected[..., 256 * 512:256 * 512 + active * 16], "KV fp16 scales")
        groups = active // 4
        actual = index[page].view(torch.uint8).view(10, -1)
        expected = expected_index[page].view(torch.uint8).view(10, -1)
        _assert_equal(actual[:, :groups * 128], expected[:, :groups * 128], "pooled index int8")
        scales = 67 * 128 * 2
        _assert_equal(actual[:, scales:scales + groups * 4], expected[:, scales:scales + groups * 4],
                      "pooled index fp32 scales")
    _assert_equal(index[PAGE_TABLE[0], :, :, 64:67], expected_index[PAGE_TABLE[0], :, :, 64:67], "BF16 index tail")


def _run_reference(w, baseline, position, tokens, state, conv, ple, paged, index):
    conv_out = torch.empty_like(w.conv_out)
    scan_out = torch.empty_like(w.scan_out)
    ple_out = torch.empty_like(w.ple_out)
    ple_updated = torch.empty_like(ple)
    base = torch.tensor([position], device=w.device, dtype=torch.int64)
    for layer in range(30):
        baseline.conv[(128,)](w.raw[layer], conv[layer], w.conv_weight[layer], conv_out[layer], tokens, num_warps=4)
        baseline.scan[(32,)](
            state[layer], conv_out[layer].float(), w.z[layer].float(), w.beta[layer], w.decay[layer],
            w.a_log[layer], w.dt_bias[layer], w.norm[layer], scan_out[layer], tokens, num_warps=8, num_stages=1,
        )
    baseline.ple[((tokens + 9) * 32,)](
        w.normalized, ple, w.ple_weight, ple_out, ple_updated, w.residual0, w.residual1, tokens, num_warps=4,
    )
    for layer in range(10):
        baseline.key[(tokens,)](w.key[layer], paged, w.table, base, layer, tokens, num_warps=4)
        baseline.value[(tokens,)](w.value[layer], paged, w.table, base, layer, tokens, num_warps=4)
        baseline.pool[(2,)](w.raw_index[layer], index, w.table, base, layer, tokens, num_warps=4)
        baseline.tail[(1,)](w.raw_index[layer], index, w.table, base, layer, tokens, num_warps=4)
        baseline.quantize_pool[(2,)](index, w.table, base, layer, w.index_norm[layer], tokens, num_warps=4)
    return conv_out, scan_out, ple_out, ple_updated


def bit_exact_gate(device, *, initial=253, keeps=(1, 1, 1, 4, 8)):
    """Compare speculative outputs and every committed state with the existing templates."""
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("the transactional gate requires an SM120 GPU")
    w = Workload(device, initial)
    fields = ("state", "conv", "ple", "paged", "index")
    with tempfile.TemporaryDirectory(prefix="flagmega-verify-baseline-") as tmp:
        baseline = _baseline_module(Path(tmp), w)
        position = initial
        for round_idx, keep in enumerate(keeps):
            w.next_inputs()
            state = tuple(getattr(w, field).clone() for field in fields)
            expected_verify = tuple(tensor.clone() for tensor in state)
            w.run_verify()
            for field, old in zip(fields[:3], state[:3], strict=True):
                _assert_equal(getattr(w, field), old, f"non-mutating verify {field}")
            assert w.paged_lengths.item() == w.index_lengths.item() == position
            conv_out, scan_out, ple_out, _ = _run_reference(w, baseline, position, 8, *expected_verify)
            _assert_equal(w.conv_out, conv_out, "T=8 GDN convolution output")
            _assert_equal(w.scan_out, scan_out, "T=8 GDN recurrent output")
            _assert_equal(w.ple_out, ple_out, "T=8 PLE output")
            _assert_cache_equal(w.paged, w.index, *expected_verify[3:], position + 8)
            del expected_verify

            conv_out, scan_out, ple_out, ple_updated = _run_reference(w, baseline, position, keep, *state)
            if round_idx % 2:
                keep_ptr = torch.tensor(keep, dtype=torch.int32, device=device)
                w.commit(n_keep_ptr=keep_ptr)
            else:
                w.commit(n_keep=keep)
            position += keep
            assert w.paged_lengths.item() == w.index_lengths.item() == position
            _assert_equal(w.state, state[0], "committed GDN recurrent state")
            _assert_equal(w.conv, state[1], "committed GDN convolution history")
            _assert_equal(w.ple, ple_updated, "committed PLE history")
            _assert_cache_equal(w.paged, w.index, *state[3:], position)
            _assert_equal(w.conv_out[:, :keep], conv_out[:, :keep], "accepted GDN convolution output")
            _assert_equal(w.scan_out[:, :keep], scan_out[:, :keep], "accepted GDN recurrent output")
            _assert_equal(w.ple_out[:keep], ple_out[:keep], "accepted PLE output")


def _graph_runs(action, device, *, runs=5, iterations=100):
    # Eager warm-up resolves JIT compilation and initializes the launchers.
    action()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            action()
    graph.replay()
    samples = []
    for _ in range(runs):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) / iterations)
    return samples


def _metrics(runs, target):
    median = statistics.median(runs)
    return {"runs_ms": runs, "median_ms": median, "target_ms": target, "meets_target": median <= target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs-json", type=Path, required=True)
    args = parser.parse_args()
    with torch.cuda.device(args.device):
        bit_exact_gate(args.device)
        print("GPU bit-exact gate passed")
        # An empty initial index tail makes each verify replay independent of the previous replay.
        workload = Workload(args.device, 256)
        verify_runs = _graph_runs(workload.run_verify, args.device)
        commit_runs = {
            str(keep): _metrics(_graph_runs(lambda keep=keep: workload.commit(n_keep=keep), args.device), 0.36)
            for keep in (4, 8)
        }

    flagtree = Path(triton.__file__).resolve().parent
    payload = {
        "unit": "ms",
        "iterations_per_graph": 100,
        "measurement": "CUDA event time per iteration, excluding setup, graph capture and warm-up",
        "verify_boundary": "GDN convolution and scan (30 layers), QSA KV and index update (10), PLE convolution (1)",
        "commit_boundary": "one fused 960-CTA state commit",
        "initial_sequence_length": 256,
        "target": "nvidia-sm120",
        "gpu": torch.cuda.get_device_name(args.device),
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "flagmega_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True,
        ).strip(),
        "flagtree_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=flagtree, text=True,
        ).strip(),
        "flagtree_build": str(Path(triton.__file__).resolve()),
        "flagtree_worktree_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=flagtree, text=True,
        ).strip()),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).splitlines()[0],
        "baseline": BASELINE,
        "numerics": "pass",
        "verify": _metrics(verify_runs, 0.75),
        "commit": commit_runs,
    }
    args.runs_json.parent.mkdir(parents=True, exist_ok=True)
    args.runs_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
