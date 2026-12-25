# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from math import prod
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flagmega import ir
from flagmega.abi.package.call_abi import describe_local_buffer_abi
from flagmega.codegen.triton.kernel_call_renderers import prepare_kernel_calls
from flagmega.errors import CodegenError, RuntimeContractError
from flagmega.runtime.programs.speculative import SpeculativeStep, speculative_step


def test_speculative_step_verifies_six_rows():
    candidates = (11, 12, 13, 14, 15)
    proposal = Mock(tokens=candidates)
    verification = Mock(greedy_tokens=(*candidates, 16))
    draft = Mock(propose=Mock(return_value=proposal))
    target = Mock(supports_batched_prefix_commit=True, verify_many=Mock(return_value=verification))

    assert speculative_step(target, draft, 10, k=5) == SpeculativeStep((*candidates, 16), 5, 5, 6)
    draft.propose.assert_called_once_with(10, 5)
    target.verify_many.assert_called_once_with((10, *candidates))
    proposal.prepare_commit.assert_called_once_with(verification, 6, 16)
    verification.commit_rows.assert_called_once_with(6)
    proposal.commit.assert_called_once_with()


@pytest.mark.parametrize("k", [0, 6])
def test_speculative_step_rejects_unsupported_draft_count(k):
    with pytest.raises(RuntimeContractError, match="MTP draft k"):
        speculative_step(SimpleNamespace(), SimpleNamespace(), 10, k=k)


def _parameter(name, dtype, shape):
    size = prod(shape) * dtype.itemsize
    strides = tuple(prod(shape[axis + 1:]) for axis in range(len(shape)))
    physical = ir.PhysicalBuffer(f"physical:{name}", "workspace", ir.dim(size), 16)
    buffer = ir.BufferDescriptor(name, dtype, shape, strides, "workspace", 16, ir.MemSpan(physical))
    binding = {"formal": name, "actual": name, "runtime_argument": name,
               "runtime_value_kind": "pointer", "abi": describe_local_buffer_abi(buffer)}
    return {"formal": name, "buffers": (binding,)}


def _render_call(family, rows):
    bf16 = ir.DType.BFLOAT16
    f32 = ir.DType.FLOAT32
    fp8 = ir.DType.FLOAT8_E4M3FN
    attrs = {"weight_block_n": 32, "weight_block_k": 32}
    if family == "interleaved_projection":
        attrs.update(weight_encoding="IQ4_XS", feature_shape=(2, 16))
        inputs = (_parameter("value", bf16, (rows, 256)),
                  _parameter("weight", ir.DType.UINT8, (64, 136)),
                  _parameter("weight_scale", f32, (2, 8)))
        outputs = tuple(_parameter(f"result_{field}", bf16, (rows, 2, 16)) for field in range(2))
    else:
        inputs = (_parameter("value", bf16, (rows, 64)),)
        if family == "matmul_glu":
            inputs += tuple(_parameter(f"{branch}_weight", fp8, (64, 64)) for branch in ("gate", "up"))
            inputs += tuple(_parameter(f"{branch}_scale", f32, (2, 2)) for branch in ("gate", "up"))
        else:
            inputs += (_parameter("weight", fp8, (64, 64)), _parameter("weight_scale", f32, (2, 2)))
        outputs = (_parameter("result", bf16, (rows, 64)),)
    raw = {"call": family, "family": family, "variant": "simt", "execution_kind": "local_shard",
           "parameters": {"tile_n": 16}, "semantic_attrs": attrs,
           "inputs": inputs, "outputs": outputs, "workspaces": ()}
    return prepare_kernel_calls((raw,), function_name="main")[0]


@pytest.mark.parametrize("family", ["block_fp8", "matmul_glu", "interleaved_projection"])
def test_simt_accepts_eight_owner_local_rows(family):
    assert _render_call(family, 8)["local_m"] == 8


@pytest.mark.parametrize("family", ["block_fp8", "matmul_glu", "interleaved_projection"])
def test_simt_rejects_nine_owner_local_rows(family):
    with pytest.raises(CodegenError, match="owner-local rows; got 9"):
        _render_call(family, 9)
