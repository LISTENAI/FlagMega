# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation contracts and selection for the SM120 decode norm kernels."""

from dataclasses import replace

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.candidates.norm.add_norm_stats import AddNormStatsCandidateProvider
from flagmega.codegen.triton.candidates.norm.normalization import NormApplyCandidateProvider, NormStatsCandidateProvider
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.dialects.hardware.nvidia.sm120.ops.norm_q8_symbols import native_norm_entry as native_norm_entry
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    activation_geometry,
    complete_operands,
    scale_matches_width,
    stats_type,
)
from flagmega.ir.core.model import TupleType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.types.dim_expr import DimConst, is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of

SM120_TUNED_WIDTH = 5120
def _activation_geometry(ir_type):
    geometry = activation_geometry(ir_type)
    if geometry is None or geometry[1] % 256 or not is_bounded_rows(DimConst(geometry[0]), max_rows=16):
        return None
    return geometry


def _implementation(family, variant):
    return TritonImplementation(
        f"tir.{family}.{variant}", family, variant, {},
        {"architecture": "sm120"},
        facts={"required_codegen_backend": "triton", "program_kind": "ordinary",
               "internal_grid_barriers": 0, "source_memory_scope": "chip", "result_memory_scope": "chip"},
    )


ADD_RMS_NORM_Q8 = _implementation("add_rms_norm_q8", "sm120_fused")
NORM_APPLY_Q8 = _implementation("norm_apply_q8", "sm120_fused")
ADD_NORM_STATS_FAST = _implementation("add_norm_stats", "sm120_fast")
NORM_STATS_FAST = _implementation("norm_stats", "sm120_fast")
NORM_APPLY_FAST = _implementation("norm_apply", "sm120_fast")

DUAL_RMS_NORM_Q8 = _implementation("dual_rms_norm_q8", "sm120_fused")

IMPLEMENTATIONS = (
    DUAL_RMS_NORM_Q8,
    ADD_RMS_NORM_Q8,
    NORM_APPLY_Q8,
    ADD_NORM_STATS_FAST,
    NORM_STATS_FAST,
    NORM_APPLY_FAST,
)
FUSED_OPS = {
    "nn.dual_rms_norm_q8_prepare": DUAL_RMS_NORM_Q8,
    "nn.add_rms_norm_q8_prepare": ADD_RMS_NORM_Q8,
    "nn.norm_apply_q8_prepare": NORM_APPLY_Q8,
}


_SINGLE_ROW_GEOMETRY = {
    "add_rms_norm_q8": dict(num_warps=16, keep_in_regs=True, num_stages=3),
    "norm_apply_q8": dict(num_warps=8, groups_per_warp=1, col_share=False, num_stages=3),
    "add_norm_stats": dict(num_warps=16, vec=8, num_stages=3),
}
_MULTI_ROW_GEOMETRY = {
    "add_rms_norm_q8": dict(num_warps=32, keep_in_regs=True, num_stages=1),
    "norm_apply_q8": dict(num_warps=4, groups_per_warp=1, col_share=False, num_stages=3),
    "add_norm_stats": dict(num_warps=16, vec=4, num_stages=1),
}
_STANDALONE_GEOMETRY = {
    "dual_rms_norm_q8": dict(num_warps=16, keep_in_regs=True, num_stages=1),
    "norm_stats": dict(num_warps=16, vec=8, num_stages=1),
    "norm_apply": dict(num_warps=4, vec=8, num_stages=1),
}


def norm_geometry(family, rows):
    geometries = _SINGLE_ROW_GEOMETRY if rows == 1 else _MULTI_ROW_GEOMETRY
    parameters = dict((geometries | _STANDALONE_GEOMETRY)[family])
    if "vec" in parameters:
        parameters["tile"] = parameters["num_warps"] * 32 * parameters["vec"]
    return parameters




class Sm120NormQ8CandidateProvider(AddNormStatsCandidateProvider):
    op_names = AddNormStatsCandidateProvider.op_names | FUSED_OPS.keys()

    def propose(self, node, context):
        implementation = FUSED_OPS.get(node.op)
        source = context.module.node_map[node.inputs[0]].type
        geometry = _activation_geometry(source)
        if implementation is not None:
            if geometry is None:
                return None
            rows, width = geometry
            return _native_proposal(context, implementation, rows, hidden_size=width)
        if _fast_stats_supported(node, context.module):
            implementation = ADD_NORM_STATS_FAST
            contract = vectorization_contract(replace(node, op="math.add", type=node.type.fields[0], attrs={}))
        if implementation is not None and geometry is not None:
            rows, width = geometry
            proposal = _native_proposal(context, implementation, rows, contract=contract, hidden_size=width)
            if proposal is not None:
                return proposal
        return super().propose(node, context) if node.op not in FUSED_OPS else None


def _native_proposal(context, implementation, rows, *, contract=None, **semantic):
    if context.codegen_backend not in (None, "triton"):
        return None
    configured = context.implementation_model.implementation(implementation.id)
    if configured is None:
        return None
    geometry = norm_geometry(implementation.family, rows)
    width = semantic["hidden_size"]
    if implementation.variant == "sm120_fused" and (width != SM120_TUNED_WIDTH or rows > 6):
        geometry["num_warps"] = 16 if width % 512 == 0 else 8
    geometry.update({key: configured.parameters[key] for key in geometry.keys() & configured.parameters.keys()})
    if contract is not None:
        if implementation is NORM_APPLY_FAST:
            semantic["vector_schedule"] = configured_vector_schedule(
                contract, lowering="local_elementwise", block_size=geometry["tile"])
        else:
            semantic["vector_schedule"] = configured_vector_schedule(
                contract, lowering="collective_output_tile", tile=geometry["tile"])
    candidate = context.configure_implementation(configured, semantic_parameters={**geometry, **semantic})
    return TritonCandidateProposal((candidate,), candidate.id)


def _rms_suffix(attrs):
    return (attrs["axis"] in (1, -1) and not attrs["use_mean"] and not has_ops(attrs)
            and attrs.get("compute_profile", "default") == "default")


def _fast_stats_supported(node, module):
    if not isinstance(node.type, TupleType) or len(node.type.fields) != 2 or not _rms_suffix(node.attrs):
        return False
    value, stats = node.type.fields
    source, addend = (module.node_map[key].type for key in node.inputs)
    geometry = _activation_geometry(value)
    return (source == addend == value and geometry is not None
            and tensor_of(stats) == stats_type(geometry[0]) and complete_operands(source, addend, stats))


class Sm120NormStatsCandidateProvider(NormStatsCandidateProvider):
    def propose(self, node, context):
        producer = context.module.node_map[node.inputs[0]]
        producer_root = producer
        while (producer_root.op in {"tensors.bitcast", "tensors.pack", "tensors.unpack"}
               and not has_ops(producer_root.attrs) and not producer_root.attrs.get("padding")):
            operand = context.module.node_map[producer_root.inputs[0]]
            if _activation_geometry(operand.type) != _activation_geometry(producer.type):
                break
            producer_root = operand
        if producer_root.op in {"nn.embedding", "math.iq4_xs_q8_1_matmul"}:
            return super().propose(node, context)
        source = producer.type
        geometry = _activation_geometry(source)
        attrs = node.attrs
        if (geometry is not None and _rms_suffix(attrs) and attrs.get("reduction_group_size", 1) == 1
                and attrs.get("reduction_order", "unspecified") == "unspecified"
                and tensor_of(node.type) == stats_type(geometry[0]) and complete_operands(source, node.type)):
            rows, width = geometry
            proposal = _native_proposal(context, NORM_STATS_FAST, rows, hidden_size=width, axis=1, use_mean=False)
            if proposal is not None:
                return proposal
        return super().propose(node, context)


class Sm120NormApplyCandidateProvider(NormApplyCandidateProvider):
    def propose(self, node, context):
        source, stats, scale, bias = (context.module.node_map[key].type for key in node.inputs)
        geometry = _activation_geometry(source)
        attrs = node.attrs
        if (geometry is not None and _rms_suffix(attrs) and attrs.get("math_mode", "fast") == "fast"
                and not attrs.get("round_before_scale") and source == node.type
                and attrs.get("input_dtype") in (None, "bfloat16")
                and attrs.get("output_dtype") in (None, "bfloat16")
                and tensor_of(stats) == stats_type(geometry[0]) and scale_matches_width(scale, geometry[1])
                and tensor_of(bias) == tensor_of(scale)
                and complete_operands(source, stats, scale, bias, node.type)):
            rows, width = geometry
            proposal = _native_proposal(context, NORM_APPLY_FAST, rows, hidden_size=width,
                                        contract=vectorization_contract(node),
                                        axis=1, use_mean=False, bias_mode="tensor")
            if proposal is not None:
                return proposal
        return super().propose(node, context)
