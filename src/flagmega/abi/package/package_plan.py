# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serialized target-owned package-plan contract."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from flagmega.abi.programs.kernel_dispatch import selected_kernel_node as selected_kernel_node
from flagmega.abi.programs.kernel_dispatch import selected_kernel_nodes as selected_kernel_nodes
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import DistributedType, TupleType, local_tensor_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, node_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_type import placement_from_data

PACKAGE_PLAN_SCHEMA = "flagmega.triton-package-plan/v1"


def require_package_plan(module, kind: str) -> Mapping[str, object]:
    plan = module.metadata.get("codegen_package_plan")
    if not isinstance(plan, Mapping):
        raise CodegenError(
            "Selected TIR has no target-owned codegen package plan.",
            stage=module.stage,
        )
    if plan.get("schema") != PACKAGE_PLAN_SCHEMA or plan.get("kind") != kind:
        raise CodegenError(
            f"Codegen package plan is {plan.get('schema')!r}/{plan.get('kind')!r}; "
            f"expected {PACKAGE_PLAN_SCHEMA!r}/{kind!r}.",
            stage=module.stage,
        )
    return plan


def plain_package_value(value):
    """Convert frozen checkpoint values into JSON-safe descriptor data."""

    from flagmega.ir.fusion.model import Fusion
    if isinstance(value, Fusion):
        return {"$fusion": plain_package_value(value.to_data())}
    if isinstance(value, Mapping):
        return {
            str(key): plain_package_value(item) for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [plain_package_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [plain_package_value(item) for item in sorted(value, key=str)]
    to_data = getattr(value, "to_data", None)
    if callable(to_data):
        return plain_package_value(to_data())
    if isinstance(value, Enum):
        return plain_package_value(value.value)
    return value


__all__ = [
    "PACKAGE_PLAN_SCHEMA",
    "plain_package_value",
    "require_package_plan",
    "selected_kernel_node",
    "selected_kernel_nodes",
    "selected_task_recipe",
    "task_recipe",
    "verify_program_mesh",
]


def selected_task_recipe(node):
    return task_recipe(node.attrs.get('parameters', {}), node.type, node_id=node.id)

def task_recipe(parameters, result_type, *, node_id=None):
    mapping = parameters.get('task_mapping')
    if mapping is None:
        return None
    # Implementations may own an explicit task domain independently of the
    # public tensor representation (for example scalar rows of packed GEMV).
    if isinstance(mapping, Mapping) and 'work_size' in mapping:
        return TaskLaunchRecipe.from_data(mapping)
    if (not isinstance(mapping, Mapping) or set(mapping) != {'schema', 'program_kind', 'max_ctas', 'ctas_per_sm'}
            or mapping.get('schema') != 'flagmega.independent-linear-tiles/v1'):
        raise IRVerificationError('Selected task mapping has an unsupported contract.', node_id=node_id)
    tensor = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if any(not dim.is_fixed for dim in tensor.shape):
        raise IRVerificationError('Selected linear tiles require statically bounded task coverage.', node_id=node_id)
    from flagmega.abi.package.vectorization import elementwise_work_size
    work_size = elementwise_work_size(tensor, parameters['vector_schedule']['contract'])
    tile = parameters['vector_schedule']['physical']['elements_per_program']
    return TaskLaunchRecipe(work_size, tile, mapping['program_kind'], mapping['max_ctas'], mapping['ctas_per_sm'])

def verify_program_mesh(module, request):
    """A request cannot merge dynamic calls or reinterpret stale owner types."""
    from flagmega.abi.programs.attention_mesh import ATTENTION_HEADS, ATTENTION_MESH
    from flagmega.ir.schemas.execution_mesh import execution_mesh
    mesh = execution_mesh(request['execution_mesh'])
    domain = placement_from_data(request['data_placement'])
    if mesh.kind is ExecutionMeshKind.DYNAMIC and len(request['calls']) != 1:
        raise IRVerificationError('Dynamic programs never fuse with other kernel calls.', stage=module.stage)
    if 'launch_recipe' in request:
        recipe = TaskLaunchRecipe.from_data(request['launch_recipe'])
        if (
                mesh.kind is not ExecutionMeshKind.DYNAMIC or recipe.program_kind.value != request['program_kind']
                or tuple(request.get('grid', ())) != recipe.grid_upper_bound
                or domain.physical_level_size('b') != 1):
            raise IRVerificationError(
                "Dynamic launch recipe differs from its program/data contract.", stage=module.stage
            )
    # The attention program adds a task axis to the execution mesh while
    # its callees and allocated data retain the original context owners.
    owner_mesh = mesh
    if mesh == ATTENTION_MESH and request.get("tasks_per_owner") == ATTENTION_HEADS:
        owner_mesh = ExecutionMesh.fixed(mesh.shape[:-1], axes=mesh.axes[:-1])
    if mesh.kind is ExecutionMeshKind.FIXED and domain.physical_level_size('b') != owner_mesh.fixed_size:
        raise IRVerificationError('Program data mapping differs from its fixed execution mesh.', stage=module.stage)

    def placements(value):
        if isinstance(value, DistributedType):
            return (value.placement,)
        if isinstance(value, TupleType):
            return tuple(p for field in value.fields for p in placements(field))
        return ()

    if mesh.kind is ExecutionMeshKind.FIXED and mesh.mapping == 'x-fast':
        expected = (*mesh.shape, *(1 for _ in range(3-len(mesh.shape))))
        if not 1 <= len(mesh.shape) <= 3 or tuple(request.get('grid', ())) != expected:
            raise IRVerificationError('x-fast program grid differs from its fixed mesh.',stage=module.stage)
    function_name = request.get('function', module.entry)
    if function_name not in module.function_map:
        raise IRVerificationError('Execution program references an unknown function scope.', stage=module.stage)
    owned = function_nodes(module, module.function_map[function_name])
    owned_ids = {n.id for n in owned}
    for call in request['calls']:
        node = module.node_map.get(call)
        if node is None:
            node = next((n for n in owned
                         if n.op == 'control.for' and call == f'{function_name}.{n.id}_iv'), None)
        if node is None or node.id not in owned_ids:
            raise IRVerificationError('Execution program references an unknown scoped call.', stage=module.stage)
        explicit = node_execution_mesh(node)
        if explicit is not None and explicit != owner_mesh:
            raise IRVerificationError('Program mesh differs from its call policy; resume before distribution.',
                                      stage=module.stage, node_id=call)
        kind = node.metadata.get('kernel_program_kind')
        if kind is not None and kind != request['program_kind']:
            raise IRVerificationError(
                "Program kind differs from its explicit call policy.", stage=module.stage, node_id=call
            )
        if any(p != domain for p in placements(node.type)):
            raise IRVerificationError('Program owner ABI is stale; resume before distribution and allocation.',
                                      stage=module.stage, node_id=call)
    return mesh, domain
