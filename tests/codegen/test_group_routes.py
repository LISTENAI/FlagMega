# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagmega.errors import IRSchemaError
from flagmega.evaluator.providers.nn.moe import evaluate_group_routes
from flagmega.ir import tensor_type
from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes, group_layout, grouped_routes, ungroup

EXPERTS, TOKENS, TOP = 256, 64, 8


def _skewed_ids():
    """Every token picks expert 3, the rest is spread: distinct experts per token."""
    others = torch.stack([torch.randperm(EXPERTS - 4)[:TOP - 1] + 4 for _ in range(TOKENS)])
    return torch.cat((torch.full((TOKENS, 1), 3), others), dim=1).reshape(1, -1)


@pytest.mark.parametrize("rows", [64, 128])
def test_tiles_cover_every_route_once(rows):
    ids = _skewed_ids()
    attrs = {"experts": EXPERTS, "rows": rows}
    source = SimpleNamespace(id="ids", type=tensor_type("int64", (1, TOKENS * TOP)))
    node = SimpleNamespace(inputs=("ids",), attrs=attrs, type=GroupRoutes.infer_type((source,), attrs))
    grouped = evaluate_group_routes(GroupRoutes, node, (ids,), SimpleNamespace(torch=torch))
    table, order, length, tiles = group_layout(TOKENS * TOP, EXPERTS, rows)
    assert node.type == tensor_type("int32", (1, length)) and grouped.shape == (1, length)
    assert grouped_routes(length, EXPERTS, rows) == TOKENS * TOP
    assert torch.equal(ungroup(grouped, EXPERTS, rows), ids[0])
    flat, seen = grouped[0].tolist(), []
    assert flat[EXPERTS] == TOKENS * TOP and 0 < flat[table - 1] <= tiles
    for entry in flat[table:table + flat[table - 1]]:
        expert, part = entry >> 16, entry & 0xFFFF
        first = flat[expert] + part * rows
        routes = flat[order + first:order + min(first + rows, flat[expert + 1])]
        assert 0 < len(routes) <= rows and all(ids[0, route] == expert for route in routes)
        seen += routes
    assert sorted(seen) == list(range(TOKENS * TOP))


def test_partial_tiles_of_routes_are_rejected():
    source = SimpleNamespace(id="ids", type=tensor_type("int64", (1, 100)))
    with pytest.raises(IRSchemaError):
        GroupRoutes.infer_type((source,), {"experts": EXPERTS, "rows": 64})
