# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest


_HARNESS = (Path(__file__).resolve().parents[4]
            / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g003_unit0_qsa_fp16.py")
_SPEC = importlib.util.spec_from_file_location("bench_s2_g003_unit0_qsa_fp16", _HARNESS)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


@pytest.fixture(scope="module", params=["float16", "bfloat16"])
def artifact(tmp_path_factory, request):
    dtype = request.param
    return bench.build_artifact(tmp_path_factory.mktemp(dtype), dtype), dtype


def test_ascend_qsa_cache_dtype_uses_cube(artifact):
    path, dtype = artifact
    manifest = json.loads((path / "artifact.json").read_text())
    assert manifest["target"] == "ascend-910"
    kernels = manifest["codegen"]["kernels"]
    partial, = (kernel for kernel in kernels if kernel["entry_symbol"].endswith("_gqa_split_kv_0_partial"))
    assert partial["grid"] == [24, 1, 1]
    assert partial["enable_ubuf_saving"]
    source = (path / "generated_kernels.py").read_text()
    assert f"_fm_query_fp32.to(tl.{dtype})" in source
    assert "tl.dot(" in source
    score, = (kernel for kernel in kernels if kernel["entry_symbol"].endswith("_qsa_0_score"))
    merge, = (kernel for kernel in kernels if kernel["entry_symbol"].endswith("_qsa_0"))
    assert score["grid"] == [48, 1, 1]
    assert merge["grid"] == [32, 1, 1]


@pytest.mark.gpu
def test_ascend_qsa_cache_dtype_matches_fp32(artifact):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382.")
    torch.set_num_threads(1)
    path, dtype = artifact
    bench.check_numerics(path, dtype, (160, 2047, 2080, 3072, 4351))
    bench.check_numerics(path, dtype, (2080,), ties=True)
