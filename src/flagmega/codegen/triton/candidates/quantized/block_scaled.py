# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.abi.formats.q4_0.planar_layout import is_planar_q4_weight_candidate, planar_q4_0_weight_layout
from flagmega.abi.platforms.ascend.geometry import ascend_planar_q4_parameters
from flagmega.abi.programs.prefill_projection import hc8_affine_projection
from flagmega.codegen.block_scaled_precision import block_scaled_precision_supports_target
from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    _default_proposal,
    _proposal,
)
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Node, TupleType, VectorType
from flagmega.ir.formats.block_scaled import (
    block_scaled_mma_supports_precision,
)
from flagmega.ir.formats.quantized import supports_batched_q6_k
from flagmega.ir.ops.math.block_scaled_matmul import is_batched_hc8_projection
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import ceil_div, is_bounded_rows
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of


def _is_gguf_block_scaled(attrs):
    return any(attrs.get(key) is not None for key in (
        "weight_encoding", "gate_weight_encoding", "up_weight_encoding",
    ))


def _matches_block_scaled_storage(implementation, gguf, target, attrs):
    encodings = implementation.contract.get("weight_encodings")
    if encodings is not None and any(attrs[key] not in encodings for key in (
        "weight_encoding", "gate_weight_encoding", "up_weight_encoding",
    ) if attrs.get(key) is not None):
        return False
    storage = implementation.contract.get("weight_storage")
    if not gguf:
        return storage != "gguf"
    if storage == "int8":
        return False
    if implementation.variant == "q4_wmma":
        return bool(implementation.parameters.get("amd_q4_0x8_wmma")) and attrs.get("weight_encoding") == "Q4_0X8"
    if implementation.variant != "simt":
        return False
    # Preserve explicit NVIDIA plans written against the former shared SIMT
    # identity. Portable targets use the dedicated software-dequantized entry.
    return storage != "fp8" or getattr(target, "codegen_platform", None) == "nvidia"


class BlockFp8CandidateProvider:
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.packed_block_scaled_matmul",
    })

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        batched = _batched_q6_k_candidate(node, context)
        if batched is not None:
            return _proposal((batched,))
        if (is_batched_hc8_projection(node, context.module)
                and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()):
            implementations = context.implementations("block_fp8", architecture="sm120")
            for implementation in implementations:
                if implementation.variant == "hc8_mma":
                    rows, width = tensor_of(node.type).shape
                    width = width.fixed_value * prod(node.attrs.get("output_lanes", ()))
                    params = implementation.parameters
                    tasks = ceil_div(rows, params["tile_m"]) * (-(-width // params["tile_n"]))
                    recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
                    k = tensor_of(context.module.node_map[node.inputs[0]].type).shape[-1].fixed_value
                    unpack_tasks = -(-(width * k) // 1024) + -(-(rows.maximum * k) // 1024)
                    return _proposal((context.configure_implementation(
                        implementation, semantic_parameters={
                            "task_mapping": recipe.to_data(), "unpack_tasks": unpack_tasks,
                            **({"num_warps": 8} if rows.maximum >= 256 and hc8_affine_projection(width, k) else {}),
                        },
                    ),))
        nvfp4 = node.attrs.get("weight_encoding") == "NVFP4"
        gguf = _is_gguf_block_scaled(node.attrs) and not nvfp4
        if not block_scaled_precision_supports_target(
                node.attrs, getattr(context.target, "codegen_platform", None),
                getattr(context.target, "codegen_architecture", None)):
            detail = "NVFP4 GEMV requires NVIDIA SM120." if nvfp4 else (
                "SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
            raise CodegenError(detail)
        value_dtype = tensor_of(context.module.node_map[node.inputs[0]].type).dtype
        weight = tensor_of(context.module.node_map[node.inputs[1]].type)
        int8 = weight.dtype == DType.UINT8 and node.attrs.get("activation_quantization") == "none"
        paired_swiglu = node.attrs.get("paired_swiglu", False)
        q6_swiglu = paired_swiglu and node.attrs.get("weight_encoding") == "Q6_K"
        screen = node.attrs.get("int8_plane_screen", False)
        output = tensor_of(node.type)
        dynamic_rows = output.rank == 2 and not output.shape[0].is_fixed
        width = output.shape[-1].value
        if width is not None and isinstance(output.dtype, VectorType):
            width *= prod(output.dtype.lanes)
        mma_legal = block_scaled_mma_supports_precision(node.attrs, value_dtype,
                                                       block_k=int(node.attrs["weight_block_k"]))
        encoding = node.attrs.get("weight_encoding")
        k = tensor_of(context.module.node_map[node.inputs[0]].type).shape[-1].value
        wide_parameters = None
        if getattr(context.target, "codegen_platform", None) == "ascend":
            wide_parameters = {"ascend_vector_cores": context.target.capability.vector_core_num}
            weight = context.module.node_map[node.inputs[1]]
            if (getattr(context.target.capability, "supports_planar_q4", False)
                    and encoding == "Q4_0" and width is not None and k is not None and 0 < k <= 8192
                    and is_planar_q4_weight_candidate(context.module, weight.id)):
                wide_parameters.update(ascend_planar_q4_parameters(width, k, wide_parameters["ascend_vector_cores"]))
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters=(
                    _wmma_task_mapping(node, implementation) if implementation.parameters.get("amd_q4_0x8_wmma") else
                    wide_parameters if implementation.parameters.get("wide_schedule") == "proj" else
                    {"planar_q4_0_layout": planar_layout} if implementation.parameters.get("planar_q4_0") else None
                ),
                facts={"explicit_only": True}
                if gguf and implementation.contract.get("weight_storage") == "fp8"
                else None,
            )
            for implementation in context.implementations("block_fp8")
            if implementation.variant not in ("hc8_mma", "prefill_mma")
            and _matches_block_scaled_storage(implementation, gguf, context.target, node.attrs)
            and (not dynamic_rows or implementation.variant == "simt")
            and ("min_output_width" not in implementation.contract
                 or width is not None and width >= implementation.contract["min_output_width"])
            and ("max_output_width" not in implementation.contract
                 or width is not None and width <= implementation.contract["max_output_width"])
            and (implementation.parameters.get("wide_schedule") != "vocab"
                 or _supports_ascend_vocab_gemv(node, context))
            and (not implementation.parameters.get("planar_q4_0_split_k") or (
                value_dtype in (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32)
                and output.dtype == DType.FLOAT32
                and k is not None and k >= 256 and k & (k - 1) == 0
                and width is not None
                and width // implementation.parameters["tile_n"] >= context.target.capability.vector_core_num
            ))
            and (not implementation.parameters.get("planar_q4_0")
                 or (node.op == "math.block_scaled_matmul" and encoding == "Q4_0"
                     and value_dtype in (DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)
                     and k is not None and k % 32 == 0
                     and (planar_layout := planar_q4_0_weight_layout(
                         context.module, node.inputs[1], implementation.contract.get("weight_layout", "row"),
                         implementation.parameters["tile_n"],
                     )) is not None
                     and planar_layout == implementation.contract.get("weight_layout", "row")))
            and (implementation.contract.get("weight_storage") == "nvfp4") == nvfp4
            and (implementation.contract.get("weight_storage") != "int8" or int8)
            and (not paired_swiglu or implementation.parameters.get(
                "prequantize_q8_1" if q6_swiglu else "int8_chunk_k"))
            and (not screen or implementation.parameters.get("int8_reuse_rows"))
            and (implementation.variant != "mma" or mma_legal)
            and (not implementation.parameters.get("iq4_xs_dp4a")
                 or _supports_iq4_xs_dp4a(node, context, implementation.parameters))
            and (not implementation.parameters.get("q6_k_dp4a") or _supports_q6_k_dp4a(node, context))
            and (not implementation.parameters.get("prequantize_q8_1")
                 or (_supports_prepared_q6_k(node, context)
                     and (implementation.parameters.get("tile_n") != 4 or paired_swiglu)))
            and (not implementation.parameters.get("q5_k_dp4a")
                 or _supports_q5_k_dp4a(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v2")
                 or _supports_q5_k_dp4a_v2(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v3")
                 or _supports_q5_k_dp4a_v3(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v4")
                 or _supports_q5_k_dp4a_v4(node, context, implementation.parameters))
            and (not (implementation.parameters.get("amd_q4_k_dp4a") or implementation.parameters.get("amd_q6_k_dp4a"))
                 or _supports_amd_dp4a(node, context, implementation))
            and (bool(implementation.parameters.get("amd_q4_0x8_wmma")) == _supports_amd_wmma(node, context)
                 or not _supports_amd_wmma(node, context) and not implementation.parameters.get("amd_q4_0x8_wmma"))
            and (not implementation.parameters.get("amd_q4_0x8_wmma")
                 or (implementation.parameters["tile_n"] == 272) == (width is not None and 256 < width <= 272))
            and (not implementation.contract.get("requires_chip_projection_blocks", False)
                 or _supports_chip_projection_blocks(node, context)))
        if not candidates:
            return None
        reuse_rows = screen or context.module.metadata.get("sm120_int8_reuse_rows", False)
        tuned = next((candidate.id for candidate in candidates
                      if candidate.parameters.get("int8_chunk_k")
                      and candidate.parameters.get("int8_reuse_rows", False) == reuse_rows), None)
        return _proposal(candidates, tuned or context.choose_default("block_fp8", candidates, node=node))


def _batched_q6_k_candidate(node, context):
    if (node.op != "math.block_scaled_matmul" or node.attrs.get("weight_encoding") != "Q6_K"
            or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic()):
        return None
    operands = tuple(context.module.node_map[name].type for name in node.inputs)
    value, result = tensor_of(operands[0]), tensor_of(node.type)
    if (not supports_batched_q6_k(value, result, node.attrs)
            or any(isinstance(t, DistributedType) and not all_broadcast(t) for t in (*operands, node.type))):
        return None
    impl = next((i for i in context.implementations("block_fp8") if i.variant == "prefill_mma"), None)
    if impl is None:
        return None
    n = result.shape[1].fixed_value * prod(node.attrs.get("output_lanes", ()))
    paired = node.attrs.get("paired_swiglu", False)
    columns = impl.parameters["tile_n"] // (2 if paired else 1)
    tasks = ceil_div(value.shape[0], impl.parameters["tile_m"]) * (-(-n // columns))
    recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
    k = value.shape[1].fixed_value
    weight_rows = n * (2 if paired else 1)
    unpack_tasks = -(-weight_rows // 8) * (k // 256) + -(-(value.shape[0].maximum * k) // 1024)
    binding = context.module.metadata.get(BINDING_KEY, {})
    verify_m8 = binding.get("role") == SPECULATIVE_VERIFY_ROLE and is_bounded_rows(value.shape[0], max_rows=MAX_SMALL_T)
    return context.configure_implementation(
        impl, semantic_parameters={"task_mapping": recipe.to_data(), "unpack_tasks": unpack_tasks,
                                   **({"verify_m8": True} if verify_m8 else {})},
    )


class GatedBlockFp8CandidateProvider:
    op_names = frozenset({"nn.gated_block_scaled_matmul"})

    def propose(self, node, context):
        candidates = tuple(context.configure_implementation(implementation)
                           for implementation in context.implementations("gated_block_fp8")
                           if not implementation.parameters.get("iq4_xs_dp4a")
                           or _supports_iq4_xs_dp4a(node, context, implementation.parameters))
        return _default_proposal(context, node, "gated_block_fp8", candidates)


def _supports_ascend_vocab_gemv(node, context):
    result = tensor_of(node.type)
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    if result.rank != 2 or value.rank != 2 or result.shape[0].value != 1 or value.shape[0].value != 1:
        return False
    for operand in (node.type, *(context.module.node_map[name].type for name in node.inputs)):
        if isinstance(operand, DistributedType) and operand.placement.physical_level_size("b") != 1:
            return False
    # The persistent loop keeps the full activation row resident in UB.
    k = value.shape[1]
    lanes = value.dtype.lanes if isinstance(value.dtype, VectorType) else ()
    return k.is_fixed and 0 < k.fixed_value * prod(lanes) <= 4096


def _supports_iq4_xs_dp4a(node, context, parameters):
    from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "IQ4_XS"
            or node.attrs.get("activation_quantization") != "ggml_q8_1_fp32"
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value, weight = (tensor_of(context.module.node_map[i].type) for i in node.inputs[:2])
    if any(len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, weight)):
        return False
    rows, k = (dim.fixed_value for dim in value.shape)
    width = weight.shape[0].fixed_value
    tile = parameters["dp4a_tile_n"]
    if rows != 1 or value.dtype != DType.FLOAT32 or width <= tile or width % tile:
        return False
    from flagmega.codegen.triton.programs.kernel_programs import iq4_schedule_supports_k

    if node.attrs.get("weight_block_k") != 256 or not iq4_schedule_supports_k(parameters, k):
        return False

    if node.op == "nn.interleaved_projection":
        return (k == 2048 and isinstance(node.type, TupleType)
                and node.attrs.get("output_data_type") == "float32"
                and len(node.attrs["feature_shape"]) == 2
                and node.attrs["feature_shape"][-1] % tile == 0)
    result = tensor_of(node.type)
    dtype = result.dtype
    if parameters.get("iq4_schedule") and isinstance(dtype, VectorType):
        dtype = dtype.elem_type
    return len(result.shape) == 2 and all(d.is_fixed for d in result.shape) and dtype == DType.FLOAT32


def _supports_amd_wmma(node, context):
    """FP16-operand Q4_0X8 rows of a prefill chunk, one ordinary CTA per 128x128 output tile."""
    if (node.attrs.get("weight_encoding") != "Q4_0X8" or node.attrs.get("activation_quantization") != "fp16_operands"
            or node.attrs.get("weight_block_k") != 256 or node.attrs.get("paired_swiglu", False)
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC:
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    if any(len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, result)):
        return False
    return value.shape[1].fixed_value % 64 == 0 and value.shape[0].fixed_value == result.shape[0].fixed_value


def _wmma_task_mapping(node, implementation):
    """One ordinary task per tile of the [M, N] result."""
    result = tensor_of(node.type)
    rows, width = (dim.fixed_value for dim in result.shape)
    if isinstance(result.dtype, VectorType):
        width *= prod(result.dtype.lanes)
    tile = implementation.parameters
    return {"task_mapping": TaskLaunchRecipe(
        -(-rows // tile["tile_m"]) * -(-width // tile["tile_n"]), 1, "ordinary").to_data()}


def _supports_amd_dp4a(node, context, implementation):
    params = implementation.parameters
    expected = implementation.contract["weight_encoding"]
    if (node.attrs.get("weight_encoding") != expected
            or node.attrs.get("activation_quantization") not in (
                ("ggml_q8_1", "none") if expected == "Q4_0X8" else ("ggml_q8_1",)
            )
            or node.attrs.get("weight_block_k") != 256
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    if any(len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, result)):
        return False
    rows, width = (d.fixed_value for d in result.shape)
    k = value.shape[1].fixed_value
    tile = params["dp4a_tile_n"]
    min_n = implementation.contract.get("min_n")
    max_n = implementation.contract.get("max_n")
    if min_n is not None and width < min_n:
        return False
    if max_n is not None and width > max_n:
        return False
    return (rows == value.shape[0].fixed_value == 1 and width > tile and width % tile == 0
            and k in (256, 512, 1024, 2048, 4096, 8192))


def _supports_q6_k_dp4a(node, context):
    from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "Q6_K"
            or node.attrs.get("activation_quantization") != "ggml_q8_1"
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    if any(len(tensor.shape) != 2 or not all(dim.is_fixed for dim in tensor.shape)
           for tensor in (value, result)):
        return False
    rows, width = (dim.fixed_value for dim in result.shape)
    width *= prod(node.attrs.get("output_lanes", ()))
    return (rows == value.shape[0].fixed_value == 1 and width > 8 and width % 8 == 0
            and value.shape[1].fixed_value % 512 == 0)


def _supports_prepared_q6_k(node, context):
    from flagmega.ir.core.model import DistributedType
    from flagmega.ir.types.distributed_inference import all_broadcast

    source = context.module.node_map[node.inputs[0]].type
    value = tensor_of(source)
    output_dtype = tensor_of(node.type).dtype
    if isinstance(output_dtype, VectorType):
        output_dtype = output_dtype.elem_type
    return (value.dtype == output_dtype == DType.FLOAT32
            and value.shape[1].fixed_value > 0
            and (not isinstance(source, DistributedType) or all_broadcast(source)))


def _supports_q5_k_dp4a(node, context, tile, *, allow_packed=False):
    from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "Q5_K"
            or node.attrs.get("activation_quantization") != "ggml_q8_1_ds4"
            or node.attrs.get("weight_block_k") != 256
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    dtype = result.dtype
    lanes = 1
    if allow_packed and isinstance(dtype, VectorType):
        lanes = dtype.lane_count
        dtype = dtype.elem_type
    if dtype != DType.FLOAT32 or any(
            len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, result)):
        return False
    rows, width = (d.fixed_value for d in result.shape)
    _, k = (d.fixed_value for d in value.shape)
    width *= lanes
    return rows == value.shape[0].fixed_value == 1 and width > tile and width % tile == 0 and k > 0 and k % 256 == 0


def _supports_q5_k_dp4a_v2(node, context, tile):
    return (_supports_q5_k_dp4a(node, context, tile)
            and tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value % 512 == 0)


def _supports_q5_k_dp4a_v3(node, context, tile):
    return (_supports_q5_k_dp4a(node, context, tile)
            and tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value in (512, 2048))


def _supports_q5_k_dp4a_v4(node, context, parameters):
    from flagmega.codegen.triton.programs.kernel_programs import q5_v4_geometry_supports_k

    tile = parameters["dp4a_tile_n"]
    allow_packed = tile == 4 and node.metadata.get("kernel_program_kind") == "ordinary"
    return (_supports_q5_k_dp4a(node, context, tile, allow_packed=allow_packed)
            and q5_v4_geometry_supports_k(parameters, tensor_of(
                context.module.node_map[node.inputs[0]].type).shape[1].fixed_value))


def _supports_chip_projection_blocks(node, context):
    from flagmega.codegen.triton.renderers.quantized.block_fp8.geometry import cooperative_block_geometry

    return cooperative_block_geometry(dict(zip(
        ("value", "weight", "weight_scale"),
        (context.module.node_map[value].type for value in node.inputs), strict=True,
    )), node.type, node.attrs) is not None


class MatmulGluCandidateProvider:
    op_names = frozenset({"nn.matmul_glu", "nn.packed_matmul_glu"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        if not block_scaled_precision_supports_target(
                node.attrs, getattr(context.target, "codegen_platform", None),
                getattr(context.target, "codegen_architecture", None)):
            raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
        gguf = _is_gguf_block_scaled(node.attrs)
        output = tensor_of(node.type)
        dynamic_rows = output.rank == 2 and not output.shape[0].is_fixed
        candidates = tuple(
            context.configure_implementation(
                implementation,
                facts={"explicit_only": True}
                if gguf and implementation.contract.get("weight_storage") == "fp8"
                else None,
            )
            for implementation in context.implementations("matmul_glu")
            if _matches_block_scaled_storage(implementation, gguf, context.target, node.attrs)
            and (not dynamic_rows or implementation.variant == "simt")
            and (not implementation.contract.get("requires_chip_glu_blocks", False)
                 or _supports_chip_glu_blocks(node, context)))
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("matmul_glu", candidates, node=node))


def _supports_chip_glu_blocks(node, context):
    from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul_glu_geometry import cooperative_glu_geometry
    from flagmega.ir.ops.core import get_definition

    return cooperative_glu_geometry({
        parameter.name: context.module.node_map[node.inputs[index]].type
        for index, parameter in enumerate(get_definition(node.op).input_parameters)
    }, node.type, node.attrs) is not None
