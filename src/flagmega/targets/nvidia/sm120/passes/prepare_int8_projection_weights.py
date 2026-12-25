# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepack constant four-stream projection weights before outlining recipes."""

from collections import defaultdict
from dataclasses import replace

from flagmega.abi.programs.prefill_projection import hc8_affine_projection
from flagmega.ir.ops.math.block_scaled_matmul import is_batched_hc8_projection
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.core.constants import ConstnessAnalysis
from flagmega.rules.neutral.helpers.utility import make_node


def _projections(module):
    for node in module.nodes:
        if len(node.inputs) != 3 or not is_batched_hc8_projection(node, module):
            continue
        source, weight, scale = (module.node_map[name] for name in node.inputs)
        norm = module.node_map[source.inputs[0]] if source.op == "builtin.get_item" else source
        rows, k = tensor_of(source.type).shape
        n = tensor_of(weight.type).shape[0].value
        if norm.op == "nn.hc_pre_norm" and rows.maximum >= 256 and hc8_affine_projection(n, k.value):
            yield node, weight, scale


class _ConstantWeightPacks:
    def __init__(self, module):
        self.module = module
        self.constants = ConstnessAnalysis.analyze(module)
        self.packs = {}
        self.insert = defaultdict(list)
        self.extra_inputs = defaultdict(list)
        self.extra_formals = defaultdict(list)
        self.callers = defaultdict(list)
        self.owner = {arg: fn for fn in module.functions if fn.name != module.entry for arg in fn.parameters}
        for node in module.nodes:
            if node.op == "builtin.call":
                self.callers[node.attrs["callee"]].append(node)
        self.positions = {node.id: index for index, node in enumerate(module.nodes)}

    def bind(self, node, weight, scale):
        if self.constants.is_constant(weight) and self.constants.is_constant(scale):
            return self.pack(node, weight, scale)
        fn = self.owner.get(weight.id)
        if fn is None or fn != self.owner.get(scale.id):
            return None
        wi, si = fn.parameters.index(weight.id), fn.parameters.index(scale.id)
        bindings = [(call, *(self.module.node_map[call.inputs[i]] for i in (wi, si))) for call in self.callers[fn.name]]
        if not bindings or not all(
            self.constants.is_constant(w) and self.constants.is_constant(s) for _, w, s in bindings
        ):
            return None
        actuals = [(call, self.pack(call, w, s)) for call, w, s in bindings]
        name = node.id + ".packed_weight_arg"
        formal = replace(weight, id=name, attrs={"name": name}, type=actuals[0][1].type, metadata={})
        self.insert[node.id].append(formal)
        self.extra_formals[fn.name].append(name)
        for call, packed in actuals:
            self.extra_inputs[call.id].append(packed.id)
        return formal

    def pack(self, consumer, weight, scale):
        key = (weight.id, scale.id)
        prior = self.packs.get(key)
        if prior is not None:
            packed, anchor = prior
            if self.positions[consumer.id] < self.positions[anchor]:
                self.insert[anchor].remove(packed)
                self.insert[consumer.id].append(packed)
                self.packs[key] = packed, consumer.id
            return packed
        name = consumer.id + f".packed_weight_{len(self.packs)}"
        packed = make_node("math.pack_int8_projection_weight", name, (weight, scale), {}, {})
        self.insert[consumer.id].append(packed)
        self.packs[key] = packed, consumer.id
        return packed

    def apply(self):
        nodes = []
        for node in self.module.nodes:
            nodes.extend(self.insert.get(node.id, ()))
            if extra := self.extra_inputs.get(node.id):
                node = replace(node, inputs=(*node.inputs, *extra))
            nodes.append(node)
        functions = tuple(
            replace(fn, parameters=(*fn.parameters, *self.extra_formals.get(fn.name, ())))
            for fn in self.module.functions
        )
        return replace(self.module, nodes=tuple(nodes), functions=functions)


def prepare_int8_weights(module):
    projections = tuple(_projections(module))
    if not projections:
        return module
    packs = _ConstantWeightPacks(module)
    for node, weight, scale in projections:
        if packed := packs.bind(node, weight, scale):
            packs.extra_inputs[node.id].append(packed.id)
    return packs.apply() if packs.packs else module
