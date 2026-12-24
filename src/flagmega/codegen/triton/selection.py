# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry-driven Triton TIR candidate selection."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.abi.package.distribution import requires_distributed_grid
from flagmega.codegen.triton.candidates import (
    TritonCandidateContext,
    TritonCandidateProposal,
    TritonCandidateProviderRegistry,
    default_triton_candidate_registry,
)
from flagmega.codegen.triton.cost_model import choose_best_launch_geometry, shared_memory_legal_candidates
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, IRModule, LaunchGeometry, SelectionPoint
from flagmega.ir.core.graph_walk import reusable_function_node_ids
from flagmega.ir.fusion.norm_consumer import find_norm_consumer_matches
from flagmega.ir.fusion.projection_logits_argmax import find_projection_logits_argmax_matches
from flagmega.ir.fusion.projection_residual_norm import find_projection_residual_norm_matches
from flagmega.ir.ops.compute_profile import compute_profile_supports_target

WorkspaceAnnotator = Callable[..., tuple[Candidate, ...]]


def _admitted_implementation_model(target):
    """The target's implementation model, admitted against the live template resolver.

    FP8 MMA variants are offered only where a Triton template renders them.
    The check runs here, when candidates are proposed, with the same
    replaceable resolver packaging uses, so a template an extension installs
    after the target was built stays selectable. The check applies to every
    codegen backend: the C++ backend has no FP8 MMA template of its own.
    """
    model = implementation_catalog_for(target)
    platform = getattr(target, "codegen_platform", None)
    architecture = getattr(target, "codegen_architecture", None)
    if platform is None or architecture is None:
        return model
    from flagmega.codegen.triton.catalogs.core import without_untemplated_fp8_mma

    return without_untemplated_fp8_mma(model, platform, architecture)


class TritonTirSelectionPolicy:
    """Orchestrate independent candidate-family providers.

    Providers own semantic-op recognition and candidate construction. This
    policy owns only graph analyses, workspace annotation, selection-point
    construction, and target capability filtering.
    """

    def __init__(
        self,
        workspace_annotator: WorkspaceAnnotator,
        registry: TritonCandidateProviderRegistry | None = None,
    ) -> None:
        self.workspace_annotator = workspace_annotator
        self.registry = registry or default_triton_candidate_registry()

    @property
    def op_names(self) -> frozenset[str]:
        return self.registry.op_names

    def propose(self, module: IRModule, target) -> IRModule:
        existing_points = {point.id: point for point in module.selection_points}
        existing = set(existing_points)
        context = TritonCandidateContext(
            module=module,
            target=target,
            projection_norm_matches=find_projection_residual_norm_matches(module),
            projection_logits_matches=find_projection_logits_argmax_matches(module),
            norm_consumer_matches=find_norm_consumer_matches(module),
            reusable_node_ids=reusable_function_node_ids(module),
            cooperative_grid=requires_distributed_grid(
                module,
                singleton_axes_are_replicated=bool(getattr(
                    getattr(getattr(target, "machine", None), "capability", None),
                    "singleton_mesh_axis_is_static",
                    False,
                )),
            ),
            implementation_model=_admitted_implementation_model(target),
            codegen_backend=getattr(target, "codegen_backend", None),
        )
        mesh_hierarchy = target.distributed_placements(module)[0].hierarchy
        points: list[SelectionPoint] = []
        for node in module.nodes:
            if not compute_profile_supports_target(node.attrs, getattr(target, "codegen_platform", None),
                                                    getattr(target, "codegen_architecture", None)):
                raise CodegenError(f"{node.op} has a native compute profile unsupported by this target.")
            from flagmega.codegen.triton.layout.fusion import require_fusion
            require_fusion(node, tuple(module.node_map[value] for value in node.inputs))
            point_id = f"tir.{node.id}"
            if point_id in existing:
                prior = existing_points[point_id]
                launch_point = self._launch_geometry_point(
                    target, module, node, prior.candidates, prior.default_candidate)
                if launch_point is not None and launch_point.id not in existing:
                    points.append(launch_point)
                continue
            provider = self.registry.provider_for(node.op)
            if provider is None:
                from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
                    propose as propose_warp_row,
                )
                proposal = propose_warp_row(node, context)
            else:
                proposal = provider.propose(node, context)
            if proposal is None:
                continue
            for candidate in proposal.candidates:
                require_fusion(node, tuple(module.node_map[value] for value in node.inputs),
                               family=candidate.parameters.get("family"))
            candidates = self.workspace_annotator(
                node,
                proposal.candidates,
                module,
                mesh_hierarchy=mesh_hierarchy,
            )
            candidates = shared_memory_legal_candidates(target, candidates)
            default = proposal.default_candidate
            if default not in {candidate.id for candidate in candidates}:
                implementation = context.implementation_model.implementation(default)
                default = context.choose_default(implementation.family, candidates, node=node,
                                                 portable_fallback=candidates[0].id)
            # Validate callbacks at the policy boundary. A target may annotate
            # facts, but may not silently remove the provider's default.
            proposal = TritonCandidateProposal(
                candidates,
                default,
                proposal.selection_kind,
            )
            points.append(SelectionPoint(
                point_id,
                proposal.selection_kind,
                proposal.candidates,
                proposal.default_candidate,
                owner=node.id,
            ))
            launch_point = self._launch_geometry_point(
                target, module, node, proposal.candidates, proposal.default_candidate)
            if launch_point is not None and launch_point.id not in existing:
                points.append(launch_point)
        return target.add_default_selections(
            module,
            tuple(points),
            (
                "Prefer resource-feasible Triton kernel variants supported "
                "by the active target."
            ),
            policy_version=target.policy_version,
        )

    def _launch_geometry_point(
        self,
        target,
        module: IRModule,
        node,
        candidates,
        default_candidate: str,
    ) -> SelectionPoint | None:
        hook = getattr(target, "launch_geometry_candidates", None)
        if hook is None:
            return None
        geometries = tuple(hook(module, node, candidates, default_candidate))
        if not geometries:
            return None
        values = [Candidate("default", {}, {"owner": "implementation"})]
        seen = {"default"}
        for geometry in geometries:
            if not isinstance(geometry, LaunchGeometry):
                raise CodegenError(
                    f"Target launch geometry hook returned {type(geometry).__name__} "
                    f"for {node.id!r}.")
            identifier = geometry.candidate_id(geometry.base_candidate or default_candidate)
            if identifier in seen:
                raise CodegenError(
                    f"Target launch geometry hook proposed duplicate candidate {identifier!r}.")
            seen.add(identifier)
            values.append(
                Candidate(
                    identifier,
                    {"geometry": geometry.to_data()},
                    {"owner": "launch-geometry"},
                ))
        base = next(candidate for candidate in candidates if candidate.id == default_candidate)
        default_launch = "default"
        if getattr(implementation_catalog_for(target), "use_cost_model", False) and base.facts.get("launch_geometry"):
            default_launch = choose_best_launch_geometry(module, node, target, base, values)
        return SelectionPoint(
            f"launch.{node.id}",
            "launch",
            tuple(values),
            default_launch,
            owner=node.id,
        )


__all__ = ["TritonTirSelectionPolicy", "WorkspaceAnnotator"]



def rebind_selection_policy(policy, previous_annotator, workspace_annotator):
    if type(policy) is TritonTirSelectionPolicy and policy.workspace_annotator == previous_annotator:
        return TritonTirSelectionPolicy(workspace_annotator, policy.registry)
    return policy
