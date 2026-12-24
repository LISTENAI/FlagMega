# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.abi.package.distribution import is_non_replicated_type, requires_distributed_grid


def _distributed_type(*, hierarchy, policy, partial=None):
    placement = fm.Placement(hierarchy, "x" if len(hierarchy) == 1 else "xy", "b" * len(hierarchy))
    return fm.DistributedType(
        fm.tensor_type("float32", (16, )),
        (policy, ),
        placement,
        partial=partial,
    )


def _module(value_type):
    value = fm.Node("value", "builtin.var", (), value_type)
    return fm.IRModule(dialect="distributed", stage="distributed", nodes=(value, ), functions=(), entry="main")


def test_single_owner_partial_is_replicated_only_when_target_opts_in():
    value_type = _distributed_type(
        hierarchy=(1, ),
        policy=fm.SBP.broadcast(),
        partial=fm.SBP.partial((0, )),
    )

    module = _module(value_type)
    assert is_non_replicated_type(value_type)
    assert requires_distributed_grid(module)
    assert not is_non_replicated_type(value_type, singleton_axes_are_replicated=True)
    assert not requires_distributed_grid(module, singleton_axes_are_replicated=True)


def test_single_owner_split_is_replicated_only_when_target_opts_in():
    value_type = _distributed_type(
        hierarchy=(1, ),
        policy=fm.SBP.split_contiguous((0, )),
    )

    module = _module(value_type)
    assert is_non_replicated_type(value_type)
    assert requires_distributed_grid(module)
    assert not is_non_replicated_type(value_type, singleton_axes_are_replicated=True)
    assert not requires_distributed_grid(module, singleton_axes_are_replicated=True)


def test_multi_owner_partial_and_split_require_a_distributed_grid():
    partial_type = _distributed_type(
        hierarchy=(1, 2),
        policy=fm.SBP.broadcast(),
        partial=fm.SBP.partial((0, 1)),
    )
    split_type = _distributed_type(
        hierarchy=(2, ),
        policy=fm.SBP.split_contiguous((0, )),
    )

    assert requires_distributed_grid(_module(partial_type))
    assert requires_distributed_grid(_module(split_type))
