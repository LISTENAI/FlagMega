# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.stages import _prepare_distribution
from flagmega.targets import H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM, NvidiaSm90Target
from tests.codegen.triton.kernels.gdn_recurrent.recurrent_helpers import recurrent_module


# Hold the ISA and implementation catalog fixed while changing the topology.
TOPOLOGIES = (RTX_5060TI_36SM, H800_SXM_132SM, RTX_5090_170SM)


def _projection(n, k, *, encoding="IQ4_XS", tokens=1, metadata=None):
    class Projection(ir.Module):
        def forward(self):
            block_bytes, quantization = {
                "IQ4_XS": (136, "ggml_q8_1_fp32"),
                "Q5_K": (176, "ggml_q8_1_ds4"),
            }[encoding]
            x = self.input("x", ir.tensor_type("float32", (tokens, k)))
            w = self.input("w", ir.tensor_type("uint8", (n, k // 256 * block_bytes)))
            s = self.input("s", ir.tensor_type("float32", (n, k // 256)))
            y = ir.F.math.block_scaled_matmul(
                x, w, s, weight_encoding=encoding, weight_block_n=1, weight_block_k=256,
                activation_quantization=quantization, name="projection", metadata=metadata or {},
            )
            self.function("main", (x, w, s), (y,))

    return Projection(dialect="high_level", stage="decomposed", entry="main", metadata={}).build()


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("rows,width", [(4352, 2304), (640, 2304)])
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_row_task_crossover_uses_device_bandwidth(topology, rows, width, encoding):
    module = _projection(rows, width, encoding=encoding)
    assert module.metadata == {}
    prepared = _prepare_distribution(module, NvidiaSm90Target(topology=topology))
    selected = rows == 4352 or topology is RTX_5060TI_36SM or (
        topology is RTX_5090_170SM and encoding == "Q5_K"
    )
    assert node_execution_mesh(prepared.node_map["projection"]) == (
        ExecutionMesh.fixed((1,)) if selected else None
    )


def test_explicit_mesh_and_multiple_tokens_are_preserved():
    target = NvidiaSm90Target()
    pinned = ExecutionMesh.fixed((2,), axes=("b",))
    explicit = _projection(4352, 2304, metadata={"execution_mesh": pinned.to_data()})
    assert node_execution_mesh(_prepare_distribution(explicit, target).node_map["projection"]) == pinned
    multi = _projection(4352, 2304, tokens=2)
    assert node_execution_mesh(_prepare_distribution(multi, target).node_map["projection"]) is None


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("heads,width", [(16, 2304), (24, 2560)])
def test_recurrence_uses_declared_head_domain(topology, heads, width):
    key_heads, dim = heads // 2, 128
    state = GatedDeltaNetStateConfig(
        1, key_heads, heads, dim, dim, 4, width, activation_dtype=ir.DType.FLOAT32,
    )
    types = {"state": state.ref_type, **{
        name: ir.tensor_type(dtype, shape)
        for name, dtype, shape in (
            ("qkv", "float32", (1, (2 * key_heads + heads) * dim)),
            ("z", "float32", (1, heads * dim)),
            ("projection_input", "float32", (1, width)),
            ("b_weight", "uint8", (heads, width // 256 * 136)),
            ("a_weight", "uint8", (heads, width // 256 * 136)),
            ("a_log", "float32", (heads,)),
            ("dt_bias", "float32", (heads,)),
            ("norm_weight", "float32", (dim,)),
        )
    }}
    module = recurrent_module(types, {
        "num_key_heads": key_heads, "num_value_heads": heads, "key_head_dim": dim, "value_head_dim": dim,
        "epsilon": 1e-6, "qk_norm_mode": "add", "b_weight_encoding": "IQ4_XS", "a_weight_encoding": "IQ4_XS",
        "packed_projection_q8_1": True, "round_beta": False, "output_gate": "sigmoid",
        "value_head_order": "tiled", "norm_math_mode": "accurate",
    })
    assert module.metadata == {}
    prepared = _prepare_distribution(module, NvidiaSm90Target(topology=topology))
    assert node_execution_mesh(prepared.node_map["recurrent"]) == ExecutionMesh.fixed((1,), axes=("b",))
