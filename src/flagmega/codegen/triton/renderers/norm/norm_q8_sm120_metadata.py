# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation contracts and selection for the SM120 decode norm kernels."""

from dataclasses import replace

from flagmega.codegen.triton.candidates.norm.add_norm_stats import AddNormStatsCandidateProvider
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.candidates.norm.normalization import NormApplyCandidateProvider, NormStatsCandidateProvider
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.abi.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import TupleType
from flagmega.ir.op_fusion import has_ops
from flagmega.ir.ops.nn.norm.add_rms_norm_q8_prepare import SCALES, activation_geometry, complete_operands, stats_type


SM120_TUNED_WIDTH = 5120
WIDTH = SM120_TUNED_WIDTH
SUPPORTED_ROWS = range(1, 7)


def activation_rows(ir_type):
    geometry = activation_geometry(ir_type)
    if geometry is None or geometry[1] != SM120_TUNED_WIDTH or geometry[0] not in SUPPORTED_ROWS:
        return None
    return geometry[0]


def _implementation(family, variant):
    dimensions = {"hidden_size": SM120_TUNED_WIDTH} if variant == "sm120_fast" else {}
    return TritonImplementation(
        f"tir.{family}.{variant}", family, variant, dimensions,
        {"architecture": "sm120", **dimensions},
        facts={"required_codegen_backend": "triton", "program_kind": "ordinary",
               "internal_grid_barriers": 0, "source_memory_scope": "chip", "result_memory_scope": "chip"},
    )


ADD_RMS_NORM_Q8 = _implementation("add_rms_norm_q8", "sm120_fused")
NORM_APPLY_Q8 = _implementation("norm_apply_q8", "sm120_fused")
ADD_NORM_STATS_FAST = _implementation("add_norm_stats", "sm120_fast")
NORM_STATS_FAST = _implementation("norm_stats", "sm120_fast")
NORM_APPLY_FAST = _implementation("norm_apply", "sm120_fast")

DUAL_RMS_NORM_Q8 = _implementation("dual_rms_norm_q8", "sm120_fused")

IMPLEMENTATIONS = (DUAL_RMS_NORM_Q8, ADD_RMS_NORM_Q8, NORM_APPLY_Q8, ADD_NORM_STATS_FAST, NORM_STATS_FAST, NORM_APPLY_FAST)
FUSED_OPS = {
    "nn.dual_rms_norm_q8_prepare": DUAL_RMS_NORM_Q8,
    "nn.add_rms_norm_q8_prepare": ADD_RMS_NORM_Q8,
    "nn.norm_apply_q8_prepare": NORM_APPLY_Q8,
}
ENTRY_SYMBOLS = {
    (DUAL_RMS_NORM_Q8.family, DUAL_RMS_NORM_Q8.variant): "flagmega_dual_rms_norm_q8_sm120",
    (ADD_RMS_NORM_Q8.family, ADD_RMS_NORM_Q8.variant): "flagmega_main_program_9_add_rms_norm_q8",
    (NORM_APPLY_Q8.family, NORM_APPLY_Q8.variant): "flagmega_main_program_1_norm_apply_q8",
    (ADD_NORM_STATS_FAST.family, ADD_NORM_STATS_FAST.variant): "flagmega_main_program_15_add_norm_stats_fast",
    (NORM_STATS_FAST.family, NORM_STATS_FAST.variant): "flagmega_norm_stats_sm120_fast",
    (NORM_APPLY_FAST.family, NORM_APPLY_FAST.variant): "flagmega_norm_apply_sm120_fast",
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


def native_norm_entry(parameters):
    return ENTRY_SYMBOLS.get((parameters.get("family"), parameters.get("variant")))


class Sm120NormQ8CandidateProvider(AddNormStatsCandidateProvider):
    op_names = AddNormStatsCandidateProvider.op_names | FUSED_OPS.keys()

    def propose(self, node, context):
        implementation = FUSED_OPS.get(node.op)
        source = context.module.node_map[node.inputs[0]].type
        rows = activation_rows(source)
        contract = None
        if implementation is not None:
            geometry = activation_geometry(source)
            if geometry is None or geometry[1] % 256:
                return None
            rows, width = geometry
            return _native_proposal(context, implementation, rows, hidden_size=width)
        if _fast_stats_supported(node, context.module):
            implementation = ADD_NORM_STATS_FAST
            contract = vectorization_contract(replace(node, op="math.add", type=node.type.fields[0], attrs={}))
        if implementation is not None:
            proposal = _native_proposal(context, implementation, rows, contract=contract)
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
    width = semantic.get("hidden_size", SM120_TUNED_WIDTH)
    if implementation.variant == "sm120_fused" and (width != SM120_TUNED_WIDTH or rows not in SUPPORTED_ROWS):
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
    rows = activation_rows(value)
    return (source == addend == value and rows is not None
            and tensor_of(stats) == stats_type(rows) and complete_operands(source, addend, stats))


class Sm120NormStatsCandidateProvider(NormStatsCandidateProvider):
    def propose(self, node, context):
        producer = context.module.node_map[node.inputs[0]]
        producer_root = producer
        while (producer_root.op in {"tensors.bitcast", "tensors.pack", "tensors.unpack"}
               and not has_ops(producer_root.attrs) and not producer_root.attrs.get("padding")):
            operand = context.module.node_map[producer_root.inputs[0]]
            if activation_rows(operand.type) is None or activation_rows(operand.type) != activation_rows(producer.type):
                break
            producer_root = operand
        if producer_root.op in {"nn.embedding", "math.iq4_xs_q8_1_matmul"}:
            return super().propose(node, context)
        source = producer.type
        rows = activation_rows(source)
        attrs = node.attrs
        if (rows is not None and _rms_suffix(attrs) and attrs.get("reduction_group_size", 1) == 1
                and attrs.get("reduction_order", "unspecified") == "unspecified"
                and tensor_of(node.type) == stats_type(rows) and complete_operands(source, node.type)):
            proposal = _native_proposal(context, NORM_STATS_FAST, rows, axis=1, use_mean=False)
            if proposal is not None:
                return proposal
        return super().propose(node, context)


class Sm120NormApplyCandidateProvider(NormApplyCandidateProvider):
    def propose(self, node, context):
        source, stats, scale, bias = (context.module.node_map[key].type for key in node.inputs)
        rows = activation_rows(source)
        attrs = node.attrs
        if (rows is not None and _rms_suffix(attrs) and attrs.get("math_mode", "fast") == "fast"
                and not attrs.get("round_before_scale") and source == node.type
                and attrs.get("input_dtype") in (None, "bfloat16")
                and attrs.get("output_dtype") in (None, "bfloat16")
                and tensor_of(stats) == stats_type(rows) and tensor_of(scale) in SCALES
                and tensor_of(bias) == tensor_of(scale)
                and complete_operands(source, stats, scale, bias, node.type)):
            proposal = _native_proposal(context, NORM_APPLY_FAST, rows, contract=vectorization_contract(node),
                                        axis=1, use_mean=False, bias_mode="tensor")
            if proposal is not None:
                return proposal
        return super().propose(node, context)
