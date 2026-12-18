# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common call-boundary traversal for one layout rewrite iteration."""

from __future__ import annotations


def selected_call_results(nodes, node_map, layouts):
    """Yield calls and tuple field projections in node order.

    A tuple call with selected outputs yields a layout and no field. The
    distributed pass can then preserve the tuple's logical view if needed.
    """
    for node in nodes:
        if node.op == "builtin.call":
            layout = layouts.get(str(node.attrs["callee"]))
            if layout is None:
                continue
            if len(layout.function.outputs) != 1:
                if layout.outputs:
                    yield node, layout, None
                continue
            index = 0
        elif node.op == "builtin.get_item" and len(node.inputs) == 1:
            producer = node_map[node.inputs[0]]
            if producer.op != "builtin.call":
                continue
            layout = layouts.get(str(producer.attrs["callee"]))
            if layout is None:
                continue
            index = int(node.attrs["index"])
        else:
            continue
        output = layout.outputs.get(index)
        if output is not None:
            yield node, layout, output
