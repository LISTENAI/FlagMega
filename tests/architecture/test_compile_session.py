# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler sessions resolve registered policies without mutating their target."""

from dataclasses import FrozenInstanceError

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.hosting import CompilerHost
from flagmega.stages import Stage


def test_host_compiles_with_a_target_without_a_triton_catalog():
    host = CompilerHost()
    contexts = []

    class Target:
        name = "session-test"
        supports_symbolic_checkpoints = True
        execution_domain_policy = None

        def implementation_catalog(self, backend_name=None):
            return None

        def verify(self, module):
            pass

    def factory(context):
        contexts.append(context)
        return Target()

    class Graph(ir.Module):
        def forward(self):
            value = self.input("x", ir.tensor_type("float32", (1,)))
            self.function("main", (value,), (value,))

    host.register_target("session-test", factory)
    host.register_stage(Stage("copy-entry", "imported", "canonical", lambda module, target: module))
    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    compiler = Compiler(CompileOptions(target="session-test"), host=host)
    baseline = compiler.target
    assert compiler.run_stage(module, "copy-entry").module.stage == "canonical"
    assert compiler.target is baseline
    assert contexts[0].module_profile is None
    assert contexts[1].module_profile.module is module
    assert contexts[1].module_profile.ops == frozenset({"builtin.var"})
    with pytest.raises(AttributeError):
        compiler.target = Target()
    with pytest.raises(FrozenInstanceError):
        contexts[1].module_profile.token_dimension = ir.DimConst(2)
