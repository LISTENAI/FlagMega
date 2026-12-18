# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A template counter is granted only to a call whose executions are grid-fenced."""

from types import SimpleNamespace

import pytest

from flagmega.abi.programs.counter_lifetime import counter_call_is_grid_fenced
from flagmega.ir.types.dim_expr import DimVar, dim
from flagmega.ir.tir.nodes.barrier import Barrier
from flagmega.ir.tir.execution.execution_function import ExecutionFunction
from flagmega.ir.tir.nodes.for_loop import For, LoopMode
from flagmega.ir.tir.kernels.kernel_invoke import KernelInvoke
from flagmega.ir.tir.nodes.range import Range
from flagmega.ir.tir.nodes.sequential import Sequential


def _call(name):
    return KernelInvoke(name, f"kernel_{name}")


def _module(body, *, entry="main", function="layer"):
    """An entry ``main`` and a callee ``layer`` whose body is ``body``."""
    functions = {
        "main": ExecutionFunction("main", (), (), Sequential((_call("head"), ))),
        function: ExecutionFunction(function, (), (), Sequential(tuple(body))),
    }
    return SimpleNamespace(entry=entry, execution_function_map=functions)


def _loop(*body):
    return For(DimVar("layer_index"), Range(dim(0), dim(4)), LoopMode.SERIAL, Sequential(tuple(body)))


def test_a_call_followed_by_a_grid_barrier_that_orders_it_is_fenced():
    module = _module([_call("glu"), Barrier("chip", ("glu", ), "down"), _call("down")])
    assert counter_call_is_grid_fenced(module, "layer", "glu")


def test_a_device_barrier_also_fences():
    module = _module([_call("glu"), Barrier("device", ("glu", ), "down"), _call("down")])
    assert counter_call_is_grid_fenced(module, "layer", "glu")


@pytest.mark.parametrize("body", [
    # Nothing orders the call before the function can run it again.
    [_call("glu"), _call("down")],
    # A block barrier synchronizes one block, not the grid.
    [_call("glu"), Barrier("block", ("glu", ), "down"), _call("down")],
    # A chip barrier over an axis group leaves other groups running.
    [_call("glu"), Barrier("chip", ("glu", ), "down", axis_group_axes=(1, )), _call("down")],
    # A barrier that does not order this call.
    [_call("glu"), Barrier("chip", ("other", ), "down"), _call("down")],
    # A barrier before the call orders the previous work, not this call.
    [Barrier("chip", ("head", ), "glu"), _call("glu"), _call("down")],
])
def test_calls_without_a_grid_barrier_after_them_are_not_fenced(body):
    assert not counter_call_is_grid_fenced(_module(body), "layer", "glu")


def test_a_barrier_after_a_loop_does_not_fence_the_loop_iterations():
    # Iteration i + 1 of the loop may claim before iteration i finished.
    module = _module([_loop(_call("glu"), _call("down")), Barrier("chip", ("glu", ), "tail"), _call("tail")])
    assert not counter_call_is_grid_fenced(module, "layer", "glu")


def test_a_barrier_inside_the_loop_fences_every_iteration():
    module = _module([_loop(_call("glu"), Barrier("chip", ("glu", ), "down"), _call("down"))])
    assert counter_call_is_grid_fenced(module, "layer", "glu")


def test_a_top_level_entry_call_runs_once_per_launch():
    module = _module([_call("glu"), _call("down")], function="main")
    assert counter_call_is_grid_fenced(module, "main", "glu")
    # The same body in a callee may run more than once per launch.
    assert not counter_call_is_grid_fenced(_module([_call("glu"), _call("down")]), "layer", "glu")


def test_an_entry_call_inside_a_loop_is_not_once_per_launch():
    module = _module([_loop(_call("glu"), _call("down"))], function="main")
    assert not counter_call_is_grid_fenced(module, "main", "glu")


def test_an_unknown_function_or_call_is_not_fenced():
    module = _module([_call("glu"), Barrier("chip", ("glu", ), "down"), _call("down")])
    assert not counter_call_is_grid_fenced(module, "missing", "glu")
    assert not counter_call_is_grid_fenced(module, "layer", "missing")


def _published(body, function="layer"):
    from flagmega.abi.programs.counter_lifetime import call_writes_published_before_next_statement

    return call_writes_published_before_next_statement(_module(body, function=function), function, "glu")


@pytest.mark.parametrize("body", [
    [_call("glu"), Barrier("chip", ("glu", ), "down"), _call("down")],
    # Only barriers may come before the grid barrier; any grid barrier publishes every earlier write.
    [_call("glu"), Barrier("block", ("glu", ), "z"), Barrier("device", ("other", ), "z"), _call("z")],
])
def test_a_grid_barrier_before_the_next_statement_publishes_the_writes(body):
    assert _published(body)


@pytest.mark.parametrize("body", [
    # The next call may read a row another block has not written yet.
    [_call("glu"), _call("cast")],
    [_call("glu"), Barrier("block", ("glu", ), "cast"), _call("cast"), Barrier("chip", ("cast", ), "down")],
    [_call("glu"), Barrier("chip", ("glu", ), "cast", axis_group_axes=(1, )), _call("cast")],
    # The caller may read the result right after this function returns.
    [_call("glu")],
])
def test_writes_are_not_published_without_a_grid_barrier_first(body):
    assert not _published(body)


def test_the_end_of_the_entry_publishes_its_last_call():
    assert _published([_call("head"), _call("glu")], function="main")
    assert not _published([_call("glu"), _call("cast")], function="main")
