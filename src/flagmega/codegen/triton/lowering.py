# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected high-level IR to Triton-oriented first-class TIR realization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.package.distribution import requires_distributed_grid
from flagmega.abi.package.vectorization import require_vector_schedule
from flagmega.abi.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.abi.programs.kernel_materialization import materialize_kernel_definitions
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.layout.single_owner import COREX_ELEMENTWISE_IR_OPS
from flagmega.codegen.triton.microkernels.materialization import (
    materialize_shared_workspace_buffers,
    validate_transfer_pipeline,
)
from flagmega.codegen.triton.programs.q8_epilogue import fuse_q8_epilogues
from flagmega.codegen.triton.programs.verify_projections import fuse_projections
from flagmega.codegen.triton.renderers.moe.sparse_common import COREX_EXPERT_OPS, COREX_ROUTE_OPS
from flagmega.dialects.ftt.ops.packed_projection_argmax import PackedProjectionArgmax
from flagmega.dialects.quantized.q6_k_q8_1.ops.prepare import Q6KQ8_1Prepare
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import IRModule, Node, Placement, TIRMicroKernelSelection, TupleType, kernel_dispatch_of
from flagmega.ir.ops.tensors.pack import normalize_axes
from flagmega.ir.ops.tensors.unpack import Unpack
from flagmega.ir.schemas.entry_abi import redirect_entry_abi
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh, placement_for_execution_mesh
from flagmega.ir.schemas.launch_geometry import LaunchGeometry
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import placement_from_data

_VECTORIZABLE_SEMANTIC_OPS = frozenset({
    "math.add",
    "math.matmul",
    "math.mul",
    "math.vectorized_matmul",
    "math.div",
    "math.sigmoid",
    "math.signed_root_sigmoid",
    "math.scale",
    "math.packed_dense_matmul",
    "math.silu",
    "math.vectorized_binary",
    "math.vectorized_unary",
    "nn.rms_norm",
    "nn.norm_apply",
    "nn.gated_norm_apply",
    "ftt.matmul_norm_stats",
    "ftt.add_norm_stats",
    "ftt.vectorized_add_norm_stats",
    "ftt.packed_matmul",
    "ftt.vectorized_cast",
    "tensors.cast"})


def codegen_template_target_metadata(target) -> dict[str, object]:
    """Build the target-owned template namespace written into TIR metadata.

    The calling convention is a platform fact, not a per-model one, so it is not
    serialized here: readers derive it from the template target's ``platform``
    and ``architecture`` through ``abi.platforms``. Keeping it out of metadata
    means a target that does not need a non-default convention keeps byte-identical
    IR, cache keys and artifact identity, and a new model on an existing platform
    inherits the convention without restating it.
    """
    return {
        "platform": target.codegen_platform,
        "architecture": target.codegen_architecture,
    }


def _apply_corex_task_launch(module, node, target, placement_data, parameters, launch_metadata):
    corex_owner = (
        getattr(target, "single_cta_diagnostic", False)
        and placement_data is not None
        and placement_from_data(placement_data) == Placement((1,), "x", "b")
    )
    corex_ple_gate = node.op == "nn.ple_gate" and parameters.get("variant") == "prefill" and corex_owner
    corex_expert = node.op in (COREX_EXPERT_OPS | COREX_ROUTE_OPS) and "task_mapping" in parameters
    corex_projection = (
        getattr(target, "single_cta_diagnostic", False)
        and (node.op, parameters.get("variant")) in {
            ("ftt.packed_matmul", "packed_k_major_gemv"),
            ("math.vectorized_matmul", "gemv"),
        }
        and "task_mapping" in parameters
    )
    corex_hc = node.op == "math.reduce_sum" and parameters.get("corex_hc_tiles") is True
    corex_gdn = (node.op in ("nn.gdn_convolution", "nn.gdn_recurrent_core")
                 and parameters.get("corex_gdn_tiles") is True)
    corex_dsa = node.op == "nn.dsa_paged_attention" and parameters.get("corex_decode_heads") is True
    corex_tensor = (node.op in ("tensors.broadcast_to", "tensors.concat", "tensors.slice")
                    and parameters.get("corex_tensor_tiles") is True)
    corex_elementwise = (node.op in COREX_ELEMENTWISE_IR_OPS
                         and parameters.get("corex_elementwise_tiles") is True)
    corex_norm_stats = node.op == "nn.norm_stats" and parameters.get("corex_norm_stats_tiles") is True
    corex_norm_apply = node.op == "nn.norm_apply" and parameters.get("corex_norm_apply_tiles") is True
    corex_staged_routing = (
        node.op == "nn.staged_routing" and parameters.get("corex_staged_routing_tiles") is True
    )
    if not (
        corex_ple_gate or corex_expert or corex_projection or corex_hc
        or corex_gdn or corex_dsa or corex_tensor or corex_elementwise
        or corex_norm_stats or corex_norm_apply or corex_staged_routing
    ):
        return
    mesh = effective_execution_mesh(module, node)
    if (
        not corex_owner or "task_mapping" not in parameters
        or node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or (mesh is not None and mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()))
        or launch_metadata
    ):
        raise IRVerificationError("CoreX output tiles require an ordinary task launch.", node_id=node.id)
    launch_metadata.update(execution_mesh=ExecutionMesh.dynamic().to_data(), kernel_program_kind="ordinary")


class TritonTirLoweringPolicy:
    def lower(self, module: IRModule, target) -> IRModule:
        module, projection_owners = _lower_projection_argmax_boundaries(module)
        selection_points = {point.id: point for point in module.selection_points}
        selections = module.selection_map
        nodes: list[Node] = []
        aliases: dict[str, str] = {}
        distribution_metadata = module.metadata.get("auto_distribution")
        placement_data = (
            dict(distribution_metadata["placement"])
            if isinstance(distribution_metadata, Mapping) and "placement" in distribution_metadata
            else None
        )
        distribution_adapters: list[dict[str, object]] = []

        def resolve(node_id: str) -> str:
            while node_id in aliases:
                node_id = aliases[node_id]
            return node_id

        for node in module.nodes:
            from flagmega.codegen.triton.layout.fusion import require_fusion
            require_fusion(node, tuple(module.node_map[value] for value in node.inputs))
            inputs = tuple(resolve(input_id) for input_id in node.inputs)
            if _lower_structural_node(node, nodes, inputs, module, distribution_adapters):
                continue
            semantic_op = node.op
            semantic_inputs = inputs
            semantic_attrs = dict(node.attrs)
            selection_owner = projection_owners.get(node.id, node.id)
            point_id = f"tir.{selection_owner}"
            parameters: dict[str, object]
            facts: dict[str, object]
            semantic_tir_candidate = False
            if point_id in selection_points:
                try:
                    candidate_id = selections[point_id].candidate_id
                except KeyError as error:
                    raise IRVerificationError(
                        f"TIR selection point {point_id!r} has no applied selection.",
                        stage=module.stage,
                        node_id=node.id,
                    ) from error
                candidate = next(
                    candidate for candidate in selection_points[point_id].candidates if candidate.id == candidate_id)
                parameters = dict(candidate.parameters)
                facts = dict(candidate.facts)
                semantic_tir_candidate = (
                    selection_points[point_id].kind == "semantic_tir"
                )
            else:
                raise IRVerificationError(
                    f"No reviewed Triton TIR candidate was proposed for op {semantic_op!r}; "
                    "generic kernel fabrication is not permitted.",
                    stage=module.stage,
                    node_id=node.id,
                )
            if semantic_op in _VECTORIZABLE_SEMANTIC_OPS:
                require_vector_schedule(parameters, node.id)
            if placement_data is not None:
                node_placement = placement_for_execution_mesh(
                    placement_from_data(placement_data), effective_execution_mesh(module, node))
                parameters["distribution"] = {
                    "placement": node_placement.to_data(),
                    "input_types": tuple(
                        module.node_map[input_id].type for input_id in node.inputs
                    ),
                    "output_type": node.type,
                }
            launch_metadata: dict[str, object] = {}
            launch_point_id = f"launch.{selection_owner}"
            from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import VARIANTS as LM_HEAD_VARIANTS
            warp_row_lm_head = parameters.get("variant") in LM_HEAD_VARIANTS
            if warp_row_lm_head:
                # The Q8 graph records the baseline's launch before TIR selection.
                node = replace(node, metadata={key: value for key, value in node.metadata.items()
                                               if key not in {"kernel_num_warps", "kernel_maxnreg"}})
            if launch_point_id in selection_points:
                launch_metadata = _apply_launch_geometry(
                    module,
                    node,
                    selection_points[launch_point_id],
                    selections,
                    candidate_id,
                    parameters,
                )
            if warp_row_lm_head:
                from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import apply_launch
                apply_launch(semantic_attrs["logical_n"], parameters, launch_metadata)
            from flagmega.abi.formats.iq4_xs_q8_1.contract import ORDINARY_VARIANTS
            if parameters.get("variant") in ORDINARY_VARIANTS:
                launch_metadata.update(
                    execution_mesh=ExecutionMesh.dynamic().to_data(),
                    kernel_program_kind="ordinary",
                    kernel_enable_static_shared=bool(parameters.get("enable_static_shared", False)),
                )
            _apply_corex_task_launch(module, node, target, placement_data, parameters, launch_metadata)
            if parameters.get("prequantize_q8_1"):
                source = module.node_map[inputs[0]]
                value = tensor_of(source.type)
                k = value.shape[1].fixed_value
                prep_attrs = {"k": k}
                prep_type = Q6KQ8_1Prepare.infer_type((source,), prep_attrs)
                prep = implementation_catalog_for(target).implementation("tir.q6_k_q8_1_prepare.simt")
                prep_id = f"{node.id}.q8_prepare"
                mesh_metadata = {key: node.metadata[key] for key in ("execution_mesh",) if key in node.metadata}
                nodes.append(Node(
                    id=prep_id,
                    op="tir.kernel",
                    inputs=(inputs[0],),
                    type=prep_type,
                    effect=Q6KQ8_1Prepare.infer_effect((source,), prep_attrs),
                    attrs={
                        "semantic_op": "math.q6_k_q8_1_prepare",
                        "semantic_attrs": prep_attrs,
                        "candidate": prep.id,
                        "parameters": {"family": prep.family, "variant": prep.variant, **prep.parameters},
                        "facts": dict(prep.facts),
                    },
                    metadata={
                        **mesh_metadata,
                        "lowered_from": "math.q6_k_q8_1_prepare",
                        "kernel_program_kind": "ordinary",
                        "kernel_num_warps": prep.parameters["num_warps"],
                    },
                ))
                semantic_inputs = (prep_id, *inputs[1:])
                semantic_attrs["output_data_type"] = "float32"
                if "distribution" in parameters:
                    distribution = parameters["distribution"]
                    parameters["distribution"] = {
                        **distribution, "input_types": (prep_type, *distribution["input_types"][1:]),
                    }
            dispatch_attrs = {
                "semantic_op": semantic_op,
                "semantic_attrs": semantic_attrs,
            }
            if semantic_tir_candidate:
                dispatch_attrs.update({
                    "semantic_candidate": candidate_id,
                    "semantic_parameters": parameters,
                    "semantic_facts": facts,
                })
            else:
                dispatch_attrs.update({
                    "candidate": candidate_id,
                    "parameters": parameters,
                    "facts": facts,
                })
            nodes.append(replace(
                node,
                op="tir.kernel",
                inputs=semantic_inputs,
                attrs=dispatch_attrs,
                metadata={
                    **dict(node.metadata),
                    "lowered_from": semantic_op,
                    **launch_metadata,
                },
            ))
        # Logical broadcast does not imply one CTA: an implementation can
        # partition a complete chip tensor internally and publish chip writes.
        # Keep that selected execution requirement separate from SBP ownership.
        distributed_grid = requires_distributed_grid(
            module,
            singleton_axes_are_replicated=bool(getattr(
                getattr(getattr(target, "machine", None), "capability", None),
                "singleton_mesh_axis_is_static",
                False,
            )),
        )
        cooperative_grid = distributed_grid or any(
            "cooperative_grid" in node.attrs.get("facts", node.attrs.get("semantic_facts", {})).get("requires", ())
            for node in nodes if node.op == "tir.kernel"
        )
        launch_parameters = target.plan_launch(
            module, tuple(node for node in nodes if node.op == "tir.kernel")
        )
        metadata = {
            **dict(module.metadata),
            "target": target.name,
            "target_backend": getattr(target, "backend_name", target.name),
            "target_machine": getattr(target, "machine_name", target.name),
            "target_machine_policy": getattr(
                target, "machine_policy_version", target.policy_version
            ),
            "target_policy": target.policy_version,
            "target_capability": (
                target.capability.to_snapshot() if hasattr(target.capability, "to_snapshot")
                else target.capability.to_data()
            ),
            "target_options": target.options.to_data(),
            "target_implementation_model": dict(
                implementation_catalog_for(target).snapshot()
            ),
            **getattr(target, "execution_metadata", lambda: {})(),
            "codegen_template_target": codegen_template_target_metadata(target),
            "launch_contract": {
                "kind":
                "single_prepared_entry",
                "entry":
                f"flagmega_{module.entry}",
                "ordinary_launch_allowed":
                False,
                "cooperative_grid":
                cooperative_grid,
                # A local implementation with grid barriers still needs a
                # physical launch mesh. Its undistributed data has one owner.
                "grid_mesh": (Placement((1, ), "x", "b").to_data() if cooperative_grid and not distributed_grid
                              and placement_data is None else placement_data),
                **launch_parameters,
            },
            "tir_distribution": {
                "schema": "flagmega.tir-distribution/v1",
                "placement": placement_data,
                "adapters": distribution_adapters,
            },
        }
        functions = tuple(
            replace(function, outputs=tuple(resolve(output_id) for output_id in function.outputs))
            for function in module.functions
        )
        # Alias resolution renames entry outputs, so a published entry ABI must
        # follow them.  The check turns a missed redirect into a codegen-time
        # failure rather than an artifact that only fails at runtime load.
        entry = next(function for function in functions if function.name == module.entry)
        metadata = dict(redirect_entry_abi(
            metadata,
            {output_id: resolve(output_id)
             for function in module.functions if function.name == module.entry
             for output_id in function.outputs if resolve(output_id) != output_id},
            known_values={*(str(value) for value in entry.parameters), *(str(value) for value in entry.outputs)},
            stage=module.stage,
        ))
        lowered = tuple(nodes)
        if target.name == "nvidia-sm120":
            lowered, functions = fuse_q8_epilogues(lowered, functions, module.entry)
        selected = _fuse_sm120_projections(
            replace(module, nodes=lowered, functions=functions, metadata=metadata), target,
        )
        selected = materialize_kernel_definitions(selected)
        selected = _materialize_direct_implementation_resources(selected, target)
        dispatches = tuple(
            dispatch
            for function in selected.kernel_callable_map.values()
            if (dispatch := kernel_dispatch_of(function)) is not None
        )
        if not all(dispatch.microkernel is not None for dispatch in dispatches):
            return selected
        package_plan = target.plan_codegen_package(selected, selected_kernel_nodes(selected))
        return replace(
            selected,
            metadata={
                **dict(selected.metadata),
                "codegen_package_plan": package_plan,
            },
        )


def _fuse_sm120_projections(module, target):
    from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

    if target.name != "nvidia-sm120":
        return module
    nodes, functions = fuse_projections(
        module.nodes, module.functions, module.entry, verify=is_transactional_verify(module.metadata),
        hc8_tensor_cores=True,
    )
    remaining = {node.id: node.op for node in nodes}
    retired = {node.id for node in module.nodes if remaining.get(node.id) != node.op}
    points = tuple(point for point in module.selection_points if point.owner not in retired)
    point_ids = {point.id for point in points}
    return replace(module, nodes=nodes, functions=functions, selection_points=points,
                   selections=tuple(record for record in module.selections if record.point_id in point_ids))


def _lower_structural_node(node, nodes, inputs, module, distribution_adapters):
    if node.op in {"nn.gdn_state_slice", "nn.ple_state_slice", "tir.ref_slice"}:
        from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type

        attrs = {"length": int(node.attrs.get("length", 1)), **node.attrs}
        if node.op == "nn.gdn_state_slice" and is_ragged_gdn_type(node.type):
            attrs["passthrough_fields"] = ("state_slots", "query_start_loc")
        # A reference view is address computation, never a compute
        # kernel or a fresh state allocation. Bufferize owns its spans.
        nodes.append(
            replace(node, op="tir.ref_slice", inputs=inputs, attrs=attrs,
                    metadata={**node.metadata, "lowered_from": node.op}))
        return True
    if node.op in {"distributed.sharded_view", "distributed.boxing"}:
        if len(inputs) != 1:
            raise IRVerificationError(
                f"Distributed adapter {node.id!r} must have exactly one input.",
                stage=module.stage,
                node_id=node.id,
            )
        source_type = module.node_map[node.inputs[0]].type
        distribution_adapters.append({
            "id": node.id,
            "op": node.op,
            "input": node.inputs[0],
            "source_type": source_type,
            "target_type": node.type,
            "consumer": node.metadata.get("consumer"),
            "realization": node.metadata.get("realization"),
        })
        if node.op == "distributed.sharded_view":
            # A sharded view changes only the logical coordinate map.
            # Keep it in graph TIR so bufferization can attach a typed
            # alias to the source MemSpan; executable boxing continues
            # through ordinary candidate lowering below.
            nodes.append(replace(node, inputs=inputs))
            return True
    if node.op == "builtin.call":
        nodes.append(replace(
            node,
            op="tir.call",
            inputs=inputs,
            metadata={**dict(node.metadata), "lowered_from": "builtin.call"},
        ))
        return True
    if node.op == "control.for":
        # Structured graph control is lowered after distribution and
        # preserved as a region marker.  Its body is represented by a
        # reusable function; bufferization/codegen consume the same
        # marker rather than unrolling it into per-iteration calls.
        nodes.append(replace(node, inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "control.for"}))
        return True
    if node.op == "control.bank_get":
        nodes.append(replace(node, op="tir.bank_get", inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "control.bank_get"}))
        return True
    if node.op == "builtin.parameter_bank":
        nodes.append(replace(node, op="tir.parameter_bank", inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "builtin.parameter_bank"}))
        return True
    if node.op == "shapes.dim_as_tensor":
        # A dimension expression stays an expression through TIR; the
        # runtime binding resolves its symbols at the use site.
        nodes.append(replace(node, inputs=inputs))
        return True
    if node.op == "builtin.scalar_const":
        nodes.append(replace(
            node,
            op="tir.scalar_const",
            inputs=inputs,
            metadata={
                **dict(node.metadata),
                "lowered_from": "builtin.scalar_const",
            },
        ))
        return True
    if node.op == "tensors.bitcast":
        # Bitcast is defined as a byte-preserving storage view.  It
        # must share the source MemSpan; proposing a compute kernel
        # here would contradict both its IR semantics and nncase's
        # UnpackToBitcast canonicalization.
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.bitcast",
            },
        ))
        return True
    if node.op == "tensors.unpack" and _is_zero_copy_unpack(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.unpack",
            },
        ))
        return True
    if node.op == "tensors.pack" and _is_zero_copy_pack(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.pack",
            },
        ))
        return True
    if node.op == "tensors.reshape" and _is_zero_copy_reshape(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "reshape"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.reshape",
            },
        ))
        return True
    if node.op.startswith("builtin."):
        nodes.append(replace(node, inputs=inputs))
        return True
    return False


def _lower_projection_argmax_boundaries(module):
    """Bind both graph results to the selected projection dispatch."""
    replacements = {}
    omitted = set()
    owners = {}
    occupied = set(module.node_map)
    for point in module.selection_points:
        if point.kind != "tir" or point.id not in module.selection_map:
            continue
        selected = module.selection_map[point.id].candidate_id
        candidate = next(candidate for candidate in point.candidates if candidate.id == selected)
        parameters = candidate.parameters
        if parameters.get("epilogue") != "cast_logits_argmax":
            continue

        producer = module.node_map[point.owner]
        logits = module.node_map[parameters["logits_output"]]
        sampler = module.node_map[parameters["sampler"]]
        cast = parameters["logits_cast"]
        lhs, rhs, absent, _ = producer.inputs
        scale = bias = stats = absent
        norm_attrs = {}
        norm_id = parameters["lhs_norm"]
        if norm_id is not None:
            norm = module.node_map[norm_id]
            omitted.update((norm_id, *parameters["lhs_norm_views"]))
            if norm.op == "nn.rms_norm":
                lhs, scale = norm.inputs
                norm_attrs = {"kind": "direct", "epsilon": norm.attrs["epsilon"],
                              "weight_bias": norm.attrs.get("weight_bias", 1.0), "round_before_scale": True}
            else:
                stats, lhs, scale, affine_bias = norm.inputs
                if norm.attrs["has_bias"]:
                    bias = affine_bias
                norm_attrs = {
                    "kind": "partial",
                    "epsilon": norm.attrs["epsilon"],
                    "round_before_scale": norm.attrs["round_before_scale"],
                    "has_bias": norm.attrs["has_bias"],
                }

        # Retain the original projection value for zero-copy views of a
        # folded cast. An explicit cast gets its FP32 result directly.
        fused_id = producer.id
        if cast is None:
            fused_id += ".argmax"
            while fused_id in occupied:
                fused_id += "_"
            occupied.add(fused_id)
            owners[fused_id] = producer.id
        result_type = TupleType((producer.type if cast is None else logits.type, sampler.type))
        fused = replace(
            producer, id=fused_id, op=PackedProjectionArgmax.op_name,
            inputs=(lhs, rhs, scale, bias, stats), type=result_type,
            attrs={"result_type": result_type, "norm": norm_attrs, "round_logits": cast is not None},
        )

        def field(original, index, fused_id=fused_id):
            return replace(original, op="builtin.get_item", inputs=(fused_id,), attrs={"index": index})

        replacements[sampler.id] = (field(sampler, 1),)
        if cast is None:
            replacements[producer.id] = (fused, field(producer, 0))
        else:
            replacements[producer.id] = (fused,)
            replacements[logits.id] = (field(logits, 0),)
            omitted.update({cast, *parameters["projection_adapters"]} - {logits.id})

    if not replacements:
        return module, owners
    points = tuple(point for point in module.selection_points if point.owner not in omitted)
    point_ids = {point.id for point in points}
    return replace(
        module,
        nodes=tuple(value for node in module.nodes if node.id not in omitted
                    for value in replacements.get(node.id, (node,))),
        selection_points=points,
        selections=tuple(selection for selection in module.selections if selection.point_id in point_ids),
    ), owners


def _materialize_direct_implementation_resources(module: IRModule, target) -> IRModule:
    """Attach catalog-owned resources to legacy direct implementation choices.

    Most semantic TIR families select their physical microkernel in the later
    ``select-microkernels`` stage.  Existing dense-matmul families still expose
    the concrete implementation in the earlier TIR selection point.  The
    selected candidate already carries a verified catalog identity, but the
    compatibility constructor cannot serialize typed Shared workspaces or a
    transfer pipeline through ``Candidate``.  Materialize those target-owned
    resources here rather than weakening verification or reconstructing them
    in codegen.
    """

    functions = []
    changed = False
    model = implementation_catalog_for(target)
    for function in module.kernel_callable_map.values():
        dispatch = kernel_dispatch_of(function)
        selection = None if dispatch is None else dispatch.microkernel
        implementation = (
            None
            if selection is None
            else model.implementation(selection.implementation)
        )
        if (
            dispatch is None
            or selection is None
            or implementation is None
            or (
                not implementation.shared_workspaces
                and implementation.transfer_pipeline is None
            )
        ):
            functions.append(function)
            continue
        if selection.shared_workspaces or selection.transfer_pipeline is not None:
            if (
                selection.shared_workspaces != implementation.shared_workspaces
                or selection.transfer_pipeline != implementation.transfer_pipeline
            ):
                raise IRVerificationError(
                    f"PrimFunction @{function.name} direct microkernel resources "
                    "differ from the active implementation catalog.",
                    stage=module.stage,
                )
            validate_transfer_pipeline(function, dispatch, selection, stage=module.stage)
            functions.append(function)
            continue
        materialized = TIRMicroKernelSelection(
            implementation=selection.implementation,
            family=selection.family,
            variant=selection.variant,
            parameters=selection.parameters,
            facts=selection.facts,
            requires=selection.requires,
            shared_workspaces=implementation.shared_workspaces,
            transfer_pipeline=implementation.transfer_pipeline,
        )
        validate_transfer_pipeline(
            function,
            dispatch,
            materialized,
            stage=module.stage,
        )
        rewritten = replace(
            dispatch,
            microkernel=materialized,
            shared_workspace_buffers=materialize_shared_workspace_buffers(
                function, materialized
            ),
        )
        functions.append(replace_kernel_dispatch(function, rewritten))
        changed = True
    return module if not changed else replace_kernel_callables(module, functions)


def _is_zero_copy_unpack(node: Node, module: IRModule) -> bool:
    """Prove that Unpack is a dense trailing-lane reinterpretation.

    Moving vector lanes into an earlier tensor axis requires a real
    permutation/copy and deliberately falls through to reviewed candidate
    selection.  Only trailing-axis lane folding preserves byte order.
    """

    if len(node.inputs) != 1:
        return False
    source_node = module.node_map[node.inputs[0]]
    source = tensor_of(source_node.type)
    if not isinstance(source.dtype, VectorType):
        return False
    if "axes" in node.attrs:
        raw_axes = tuple(int(value) for value in node.attrs["axes"])
    elif "axis" in node.attrs:
        raw_axes = (int(node.attrs["axis"]),) * len(source.dtype.lanes)
    else:
        return False
    try:
        axes = normalize_axes(raw_axes, source.rank)
        inferred = Unpack.infer_type((source_node,), node.attrs)
    except Exception:
        return False
    return (
        bool(axes)
        and all(axis == source.rank - 1 for axis in axes)
        and inferred == node.type
    )


def _is_zero_copy_pack(node: Node, module: IRModule) -> bool:
    """Prove that Pack only groups dense lanes on the trailing axis."""

    if len(node.inputs) != 1:
        return False
    source = tensor_of(module.node_map[node.inputs[0]].type)
    target = tensor_of(node.type)
    if isinstance(source.dtype, VectorType) or not isinstance(target.dtype, VectorType):
        return False
    raw_axes = node.attrs.get("axes")
    if raw_axes is None:
        raw_axis = node.attrs.get("axis")
        if raw_axis is None:
            return False
        raw_axes = (int(raw_axis),) * len(target.dtype.lanes)
    try:
        axes = normalize_axes(tuple(int(value) for value in raw_axes), source.rank)
    except Exception:
        return False
    return (
        bool(axes)
        and all(axis == source.rank - 1 for axis in axes)
        and source.dtype == target.dtype.elem_type
    )


def _is_zero_copy_reshape(node: Node, module: IRModule) -> bool:
    from flagmega.ir.ops.tensors.reshape import Reshape

    return Reshape.zero_copy_input_index(
        tuple(module.node_map[value] for value in node.inputs), node.attrs, node.type,
    ) == 0


def _apply_launch_geometry(module, node, point, selections, candidate_id, parameters):
    """Apply one selected launch variant after data ownership is frozen.

    The launch surface is separate from ``tir.<node>``: a geometry records
    the TIR candidate it was proposed for and only changes launch knobs.
    """
    try:
        record = selections[point.id]
    except KeyError as error:
        raise IRVerificationError(
            f"Launch selection point {point.id!r} has no applied selection.",
            stage=module.stage,
            node_id=node.id,
        ) from error
    if record.candidate_id == "default":
        return {}
    candidate = next((value for value in point.candidates if value.id == record.candidate_id), None)
    if candidate is None:
        raise IRVerificationError(
            f"Launch selection point {point.id!r} has no candidate {record.candidate_id!r}.",
            stage=module.stage,
            node_id=node.id,
        )
    try:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
    except (KeyError, IRSchemaError) as error:
        raise IRVerificationError(
            f"Launch candidate {record.candidate_id!r} has no valid geometry.",
            stage=module.stage,
            node_id=node.id,
        ) from error
    if geometry.base_candidate is not None and geometry.base_candidate != candidate_id:
        base_selection = selections.get(f"tir.{node.id}")
        if (record.origin == "default-policy" and base_selection is not None
                and base_selection.origin != "default-policy"):
            # The base override takes precedence over an automatic geometry.
            return {}
        raise IRVerificationError(
            f"Launch geometry {record.candidate_id!r} was proposed for candidate "
            f"{geometry.base_candidate!r}, but {point.id!r} resolves to {candidate_id!r}.",
            stage=module.stage,
            node_id=node.id,
        )
    if geometry.num_warps is not None:
        required = parameters.get("compute_num_warps", 1)
        required = required if type(required) is int and required > 0 else 1
        if geometry.num_warps < required:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} uses {geometry.num_warps} warps, "
                f"below the {required} required by candidate {candidate_id!r}.",
                stage=module.stage,
                node_id=node.id,
            )
    updates: dict[str, object] = {}
    if geometry.num_warps is not None:
        updates["kernel_num_warps"] = geometry.num_warps
    if geometry.maxnreg is not None:
        updates["kernel_maxnreg"] = geometry.maxnreg
    if parameters.get("variant") in ("warp_row_v1", "warp_row_m_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import parameters as warp_row_parameters

        parameters.update(warp_row_parameters(
            parameters["family"], node.attrs, rows=parameters.get("token_rows", 1),
            variant=parameters["variant"],
            num_warps=geometry.num_warps or parameters["num_warps"],
            maxnreg=geometry.maxnreg or parameters["maxnreg"],
        ))
    for key, value in updates.items():
        if key in node.metadata and node.metadata[key] != value:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} conflicts with kernel metadata "
                f"{key}={node.metadata[key]!r}.",
                stage=module.stage,
                node_id=node.id,
            )
    _apply_task_mapping_contract(geometry, module, node, parameters, record)
    return updates


def _apply_task_mapping_contract(geometry, module, node, parameters, record):
    if geometry.task_mapping is not None:
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        mesh = effective_execution_mesh(module, node)
        if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC:
            raise IRVerificationError(
                "A task-mapping launch geometry requires a dynamic execution mesh.",
                stage=module.stage,
                node_id=node.id,
            )
        current = parameters.get("task_mapping")
        if not isinstance(current, Mapping):
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} changes a task mapping the "
                "selected implementation does not own.",
                stage=module.stage,
                node_id=node.id,
            )
        base_mapping = {key: value for key, value in current.items() if key != "max_ctas"}
        variant_mapping = {key: value for key, value in geometry.task_mapping.items() if key != "max_ctas"}
        if base_mapping != variant_mapping:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} changes more than the CTA cap.",
                stage=module.stage,
                node_id=node.id,
            )
        if set(geometry.task_mapping) != {"schema", "program_kind", "max_ctas", "ctas_per_sm"}:
            try:
                recipe = TaskLaunchRecipe.from_data(geometry.task_mapping)
            except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                raise IRVerificationError(
                    f"Launch geometry {record.candidate_id!r} has an invalid task mapping.",
                    stage=module.stage,
                    node_id=node.id,
                ) from error
            if type(recipe) is not TaskLaunchRecipe:
                raise IRVerificationError(
                    f"Launch geometry {record.candidate_id!r} does not refine the base task mapping.",
                    stage=module.stage,
                    node_id=node.id,
                )
        parameters["task_mapping"] = dict(geometry.task_mapping)


__all__ = ["TritonTirLoweringPolicy"]
