from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.memory import (
    AllocationPolicy, AllocationStrategy, MemoryAllocationScope, MemorySharingScope, MemorySpace,
)
from flagmega.passes.tir import materialize_kernel_prim_functions
from flagmega.passes.tir.bufferize import BufferizationOptions, BufferPlanner


def test_registered_auxiliary_workspace_is_planned():
    from flagmega.ir.tir import register_auxiliary_workspace_memory_space

    space = MemorySpace(
        "test_aux_workspace", "device", 256, 4096, AllocationStrategy.REUSE,
        AllocationPolicy.GRANULARITY_ALIGNED, MemoryAllocationScope.FUNCTION, MemorySharingScope.CHIP,
    )
    assert register_auxiliary_workspace_memory_space(space) is space
    assert register_auxiliary_workspace_memory_space(space) is space
    with pytest.raises(IRSchemaError, match="different contract"):
        register_auxiliary_workspace_memory_space(replace(space, granularity=512))

    builder = ir.IRBuilder(dialect="semantic_tir", stage="selected_tir")
    value_type = ir.tensor_type("bfloat16", (1, 16))
    x = builder.var("x", value_type, id="x")
    value = builder.call("tir.kernel", (x,), value_type, id="kernel", attrs={
        "semantic_op": "math.silu", "candidate": "tir.unary.aux_workspace",
        "parameters": {"family": "unary", "variant": "aux_workspace", "workspaces": ({
            "name": "scratch", "type": ir.tensor_type("float32", (32,)),
            "memory_space": space.name, "alignment": 256, "lifetime": "function",
        },)},
        "facts": {}, "semantic_attrs": {},
    })
    builder.function("main", (x,), (value,))
    module = materialize_kernel_prim_functions(builder.build(entry="main"))
    planner = BufferPlanner(module, BufferizationOptions.generic())
    assert planner.options.memory_space_map[space.name] == space
    plan = planner.run()
    scratch = plan.resolve_kernel_workspace("kernel", "scratch")
    assert scratch.mem_span.buffer.memory_space == space.name
    assert plan.function_memory_space_bytes("main", space.name) == 256
