# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.distributed.boxing import chip_local_bytes, chip_local_elements
from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.targets.core.topology import DeviceTopologyProfile, H800_SXM_132SM, cost_model_from_topology


def _node(type_):
    return fm.Node("value", "builtin.var", (), type_)


def test_ragged_block_cyclic_all_gather_prices_busiest_chip():
    mesh = fm.Placement((4,), "c", "c")
    tensor = fm.tensor_type("float32", (10,))
    source = fm.DistributedType(tensor, (fm.SBP.split_block_cyclic((0,), 4),), mesh)
    target = fm.DistributedType(tensor, (fm.SBP.broadcast(),), mesh)

    # Active elements by chip are 4, 4, 2, 0.
    assert chip_local_elements(source) == 4
    assert chip_local_bytes(source) == 16
    boxing = fm.get_definition("distributed.boxing")
    factors = boxing.cost_factors((_node(source),), {}, target)
    assert factors.inter_chip_load_bytes == 40
    assert factors.inter_chip_store_bytes == 40


def test_default_factors_and_non_dense_reshape():
    tensor = fm.tensor_type("float32", (4, 4))
    factors = fm.get_definition("math.silu").cost_factors((_node(tensor),), {}, tensor)
    assert factors.elementwise_operations > 0
    assert factors.cpu_cycles == 0
    assert factors.chip_global_memory_load_bytes == factors.chip_global_memory_store_bytes == 64
    assert factors.block_local_memory_load_bytes == factors.block_local_memory_store_bytes == 0

    strided = fm.tensor_type("float32", (4, 4), layout=fm.TensorLayout(strides=(1, 4)))
    reshape = fm.get_definition("tensors.reshape")
    attrs = {"shape": (2, 8)}
    inputs = (_node(strided),)
    factors = reshape.cost_factors(inputs, attrs, reshape.infer_type(inputs, attrs))
    assert factors == fm.OpCostFactors(block_local_memory_load_bytes=64, block_local_memory_store_bytes=64)


def test_topology_legacy_and_full_serialization():
    legacy = {
        "schema": "flagmega.device-topology/v1",
        "profile_id": "test",
        "sm_count": 4,
        "l2_cache_bytes": 1024,
        "dram_bandwidth_gbps": 12.5,
        "clock_mhz": 1000,
        "warpgroup_warps": 4,
        "simt_fma_per_sm_cycle": 32,
        "grid_sync_cycles": 20,
        "ordinary_launch_cycles": 40,
    }
    profile = DeviceTopologyProfile.from_data(legacy)
    assert profile.tensor_core_mac_per_sm_cycle == 2048
    assert profile.dp4a_mac_per_sm_cycle == 256
    full = dict(profile.to_data(), tensor_core_mac_per_sm_cycle=16,
                dp4a_mac_per_sm_cycle=8, inter_chip_bandwidth_gbps=14.5,
                inter_chip_collective_latency_cycles=0)
    assert DeviceTopologyProfile.from_data(full).to_data() == full
    with pytest.raises(IRSchemaError):
        DeviceTopologyProfile.from_data(dict(full, unknown=1))
    h800 = cost_model_from_topology(H800_SXM_132SM)
    assert h800.chip_global_read_bytes_per_cycle == 1908
    assert h800.inter_chip_read_bytes_per_cycle == 114


def test_compute_and_interconnect_overlap_on_a_chip_only_mesh():
    model = DistributedOperationCostModel(
        tensor_core_mac_per_cycle=8, dp4a_mac_per_cycle=4,
        inter_chip_read_bytes_per_cycle=10, inter_chip_write_bytes_per_cycle=5,
        inter_chip_collective_latency_cycles=21, physical_sm_count=4,
    )
    tensor = fm.tensor_type("float32", (16,))
    result = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0,), 4),),
                                fm.Placement((4,), "c", "c"))
    factors = fm.OpCostFactors(tensor_core_mac_operations=128, dp4a_mac_operations=64,
                               inter_chip_load_bytes=20, inter_chip_store_bytes=15,
                               inter_chip_synchronizations=2)
    assert model.get_latency(factors, result) == 50
    assert model.get_latency(factors, tensor) == 74
    network = fm.OpCostFactors(inter_chip_load_bytes=100, inter_chip_store_bytes=50,
                               inter_chip_synchronizations=1)
    assert model.get_latency(network, result) == 41


@pytest.mark.parametrize("level", ["b", "c", "d"])
def test_fixed_shape_boxing_transition_factors(level):
    mesh = fm.Placement((4,), "x", level)
    tensor = fm.tensor_type("float32", (16, 16))
    broadcast = fm.SBP.broadcast()
    broad = fm.DistributedType(tensor, (broadcast, broadcast), mesh)
    split = fm.SBP.split_contiguous((0,), 4)
    rows = fm.DistributedType(tensor, (split, broadcast), mesh)
    columns = fm.DistributedType(tensor, (broadcast, split), mesh)
    partial = fm.DistributedType(tensor, broad.axis_policies, mesh, partial=fm.SBP.partial((0,)))
    exclusive = replace(broad, exclusive=fm.SBP.exclusive((0,)))
    boxing = fm.get_definition("distributed.boxing")
    model = DistributedOperationCostModel(
        chip_global_read_bytes_per_cycle=32, chip_global_write_bytes_per_cycle=32,
        inter_chip_read_bytes_per_cycle=8, inter_chip_write_bytes_per_cycle=8,
        inter_chip_collective_latency_cycles=100, grid_synchronization_cycles=20,
    )
    pricing = DistributedReshardCostModel(operation_cost_model=model)
    for source, target, grid, remote in (
        (rows, rows, 0, 0), (tensor, rows, 0, 0), (rows, tensor, 1, 768),
        (partial, broad, 1, 1536), (partial, rows, 1, 768),
        (rows, broad, 1, 768), (broad, rows, 0, 0), (rows, columns, 1, 192),
        (exclusive, broad, 1, 1024),
    ):
        factors = boxing.cost_factors((_node(source),), {}, target)
        assert isinstance(factors, fm.OpCostFactors)
        assert factors.grid_synchronizations == grid
        expected_remote = 0 if level == "b" else remote
        assert factors.inter_chip_load_bytes == factors.inter_chip_store_bytes == expected_remote
        assert factors.inter_chip_synchronizations == bool(expected_remote)
        context = DistributedReshardRealizationContext(
            source_type=source, target_type=target, source_kind=DistributedReshardSourceKind.INTERNAL,
            usage_kind=DistributedReshardUsageKind.INTERNAL,
        )
        cost = pricing.realization_cost(context, DistributedReshardRealization.BOXING)
        assert cost == model.get_latency(factors, target)
        assert cost < 1024 * 100


def test_cross_placement_boxing_prices_a_block_repack():
    tensor = fm.tensor_type("float32", (16,))
    source = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0,), 4),), fm.Placement((4,), "x", "b"))
    target = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0,), 8),), fm.Placement((2,), "x", "b"))
    boxing = fm.get_definition("distributed.boxing")
    assert boxing.cost_factors((_node(source),), {"new_type": target}, target) == fm.OpCostFactors(
        chip_aggregate_memory_load_bytes=64,
        chip_aggregate_memory_store_bytes=64,
        grid_synchronizations=1,
    )


@pytest.mark.parametrize("policy", [FttDistributedReshardRealizationPolicy(), PyFttDistributedReshardRealizationPolicy()])
def test_reshard_policy_rejects_nonidentity_boxing_into_partial(policy):
    mesh = fm.Placement((2, 2), "yx", "bb")
    tensor = fm.tensor_type("float32", (16, 16))
    split, broadcast = fm.SBP.split_contiguous((0,), 8), fm.SBP.broadcast()
    source = fm.DistributedType(tensor, (split, broadcast), mesh, partial=fm.SBP.partial((1,)))
    target = replace(source, axis_policies=(broadcast, split))
    context = DistributedReshardRealizationContext(
        source, target, DistributedReshardSourceKind.INTERNAL, DistributedReshardUsageKind.INTERNAL,
    )
    assert policy.classify(context) is DistributedReshardRealization.UNSUPPORTED
    assert policy.classify(replace(context, source_type=fm.TupleType((tensor, source)),
                                   target_type=fm.TupleType((tensor, target)))) is DistributedReshardRealization.UNSUPPORTED
    boxing = fm.get_definition("distributed.boxing")
    assert boxing.cost_factors((_node(source),), {"new_type": target}, target) is None
    assert boxing.cost_factors((_node(source),), {"new_type": source}, source) == fm.OpCostFactors()


def test_vectorized_unary_prices_local_vectors_and_counts_each_lane_once():
    tensor = fm.tensor_type(fm.vector_type("bfloat16", (4,)), (2, 16))
    mesh = fm.Placement((4,), "x", "b")
    sharded = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0,), 4)), mesh)
    unary = fm.get_definition("math.vectorized_unary")
    assert unary.cost_factors((_node(sharded),), {"unary_op": "silu"}, sharded) == fm.OpCostFactors(
        cpu_cycles=8 * 8,
        elementwise_operations=8 * 4 * 4,
        block_local_memory_load_bytes=64,
        block_local_memory_store_bytes=64,
    )
    assert unary.cost(_node(tensor)).flops == 2 * 16 * 4 * 4


@pytest.mark.parametrize("op", ("ftt.paged_attention_combine", "ftt.paged_attention_gated_combine"))
@pytest.mark.parametrize("lanes", (1, 4))
def test_paged_attention_combine_prices_reduce_scatter_by_local_output_shard(op, lanes):
    mesh = fm.Placement((4,), "x", "b")
    broadcast = (fm.SBP.broadcast(),) * 3
    stats = fm.tensor_type("float32", (1, 16, 1))
    acc = fm.tensor_type("float32", (1, 16, 256))
    inputs = tuple(
        _node(fm.DistributedType(tensor, broadcast, mesh, partial=fm.SBP.partial((0,), reduction)))
        for tensor, reduction in zip((stats, stats, acc), (fm.ReduceOp.MAX, fm.ReduceOp.SUM, fm.ReduceOp.SUM))
    )
    dtype = "bfloat16" if lanes == 1 else fm.vector_type("bfloat16", (lanes,))
    tensor = fm.tensor_type(dtype, (1, 16, 256 // lanes))
    all_reduced = fm.DistributedType(tensor, broadcast, mesh)
    reduce_scattered = replace(
        all_reduced, axis_policies=(*broadcast[:2], fm.SBP.split_contiguous((0,), 64 // lanes)),
    )
    definition = fm.get_definition(op)
    gated = op == "ftt.paged_attention_gated_combine"
    model = cost_model_from_topology(H800_SXM_132SM)
    unit_model = DistributedOperationCostModel()
    latencies = []
    operations = []
    for output, local_dim in ((reduce_scattered, 64), (all_reduced, 256)):
        attrs = definition.normalize_attrs({
            "layout": ("seq", "head", "dim"), "hidden_size": 16 * 256,
            "output_data_type": dtype, "output_type": output, "split_hierarchy_axis": 0, "split_count": 4,
        })
        operands = (*inputs, _node(output)) if gated else inputs
        assert definition.infer_type(operands, attrs) == output
        factors = definition.cost_factors(operands, attrs, output)
        out_elements = 16 * local_dim
        assert factors.elementwise_operations == out_elements * (4 * 6 + (4 if gated else 0))
        local_output_bytes = out_elements * fm.DType.BFLOAT16.itemsize
        local_stats_bytes = 2 * 16 * fm.DType.FLOAT32.itemsize
        local_accumulator_bytes = out_elements * fm.DType.FLOAT32.itemsize
        local_reads = 4 * (local_stats_bytes + local_accumulator_bytes) + (local_output_bytes if gated else 0)
        assert factors.chip_global_memory_load_bytes == local_reads
        assert factors.chip_global_memory_store_bytes == local_output_bytes
        assert factors.chip_aggregate_memory_load_bytes == factors.chip_aggregate_memory_store_bytes == 0
        memory_only = replace(factors, elementwise_operations=0, grid_synchronizations=0)
        assert unit_model.get_latency(memory_only, output) == 4 * (local_reads + local_output_bytes)
        operations.append(factors.elementwise_operations)
        latencies.append(model.get_latency(factors, output))
    assert 4 * operations[0] == operations[1]
    assert latencies[0] < latencies[1]
