# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Share readonly assets across independently optimized bucket graphs."""

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module
from flagmega.ir.schemas.constant_recipe import constant_recipe_fingerprint

_READONLY = {"builtin.weight", "builtin.const_asset"}


def _recipe_nodes(recipe, outputs):
    required = set(outputs)
    nodes = []
    for node in reversed(recipe.nodes):
        if node.id in required:
            required.update(node.inputs)
            nodes.append(node)
    return tuple(reversed(nodes))


def _signature(node, recipes):
    if node.op == "builtin.const_asset":
        recipe = recipes[node.attrs["recipe"]]
        output = (node.attrs["output"],)
        payload = constant_recipe_fingerprint(_recipe_nodes(recipe, output), output)
    else:
        payload = node.attrs
    return node.op, node.type, node.metadata.get("rdata_group"), payload


def share_bucket_readonly(modules):
    roots = {}
    signatures = {}
    recipes = {}
    rewritten = []
    recipe_occupied = set()
    non_assets = {node.id for module in modules for node in module.nodes if node.op not in _READONLY}
    occupied = {node.id for module in modules for node in module.nodes}
    for index, module in enumerate(modules):
        suffix = f".bucket{index}"
        local_recipes = {recipe.id: recipe for recipe in module.constant_recipes}
        assets = [node for node in module.nodes if node.op in _READONLY]
        local_signatures = {node.id: _signature(node, local_recipes) for node in assets}
        conflicts = {node.id for node in assets
                     if node.id in non_assets
                     or (node.id in roots and local_signatures[node.id] != signatures[node.id])}
        groups = {module.node_map[name].metadata["rdata_group"]["name"] for name in conflicts
                  if module.node_map[name].metadata.get("rdata_group")}
        redirects = {}
        new_outputs = {}
        for node in assets:
            group = node.metadata.get("rdata_group")
            rename_group = group is not None and group["name"] in groups
            if node.id in conflicts or rename_group or (node.id not in roots and node.id in recipe_occupied):
                name = node.id + suffix
                if name in occupied:
                    raise IRVerificationError(f"Bucket readonly asset name {name!r} is already in use.",
                                              stage=module.stage)
                occupied.add(name)
                redirects[node.id] = name
                if rename_group:
                    node = replace(node, metadata={**node.metadata, "rdata_group": {
                        **group, "name": group["name"] + suffix,
                    }})
                node = replace(node, id=name)
            if node.id in roots:
                continue
            signatures[node.id] = _signature(node, local_recipes)
            if node.op == "builtin.const_asset":
                recipe_id = node.attrs["recipe"]
                new_outputs.setdefault(recipe_id, set()).add(node.attrs["output"])
                if index or redirects.get(node.attrs["output"]):
                    output = node.attrs["output"]
                    node = replace(node, attrs={**node.attrs, "recipe": (recipe_id + suffix if index else recipe_id),
                                                "output": redirects.get(output, output)})
            roots[node.id] = node
        for recipe_id, outputs in new_outputs.items():
            recipe = local_recipes[recipe_id]
            if index or redirects.keys() & outputs:
                retained = tuple(value for value in recipe.outputs if value in outputs)
                required = _recipe_nodes(recipe, retained)
                recipe_names = {
                    node.id: (
                        redirects.get(node.id, node.id) if node.id in outputs else f"{node.id}{suffix}.{recipe_id}"
                    ) for node in required
                }
                recipe = replace(
                    recipe, id=recipe_id + suffix if index else recipe_id,
                    outputs=tuple(recipe_names[value] for value in retained),
                    nodes=tuple(replace(node, id=recipe_names[node.id],
                                        inputs=tuple(recipe_names[value] for value in node.inputs))
                                for node in required),
                )
            recipes[recipe.id] = recipe
            recipe_occupied.update(node.id for node in recipe.nodes)
        rewritten.append(replace(
            module,
            nodes=tuple(
                replace(node, inputs=tuple(redirects.get(value, value) for value in node.inputs))
                if redirects.keys() & set(node.inputs) else node
                for node in module.nodes if node.op not in _READONLY
            ),
            functions=tuple(replace(function, outputs=tuple(redirects.get(value, value) for value in function.outputs))
                            for function in module.functions),
            selection_points=tuple(replace(point, owner=redirects[point.owner]) if point.owner in redirects else point
                                   for point in module.selection_points),
        ))
    return tuple(verify_module(replace(module, nodes=(*roots.values(), *module.nodes),
                                       constant_recipes=tuple(recipes.values()))) for module in rewritten)
