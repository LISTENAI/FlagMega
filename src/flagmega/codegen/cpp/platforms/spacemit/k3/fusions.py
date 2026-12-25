# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ABI-preserving fusions for the SpacemiT K3 call graph."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import partial

BROADCAST = "tensors.broadcast_to"
SLICE = "tensors.slice"
MUL = "math.mul"
ADD = "math.add"
SIGMOID = "math.sigmoid"
SILU = "math.silu"
SUM = "math.reduce_sum"
NORM = "nn.norm_apply"
STATS = "nn.norm_stats"
ROPE = "nn.rms_norm_rope"
CONCAT = "tensors.concat"
QMATMUL = "math.block_scaled_matmul"
MATMUL = "math.matmul"
ROUTED_UP = "nn.routed_bank_gate_up"
ROUTED_DOWN = "nn.routed_bank_down"
ATTENTION = "nn.dsa_paged_attention_gated"
ROUTING = "nn.staged_routing"


class NoMatchError(Exception):
    """A pattern or its memory constraints were not satisfied."""


def _require(condition):
    if not condition:
        raise NoMatchError


def _edges(call, kind):
    return tuple(edge for param in call[kind] for edge in param["buffers"])


def _shape(edge):
    return tuple(map(str, edge["abi"]["active_shape_expressions"]))


def _strides(edge):
    return tuple(edge["abi"]["scalar_storage_strides"])


def _dense(edge, dtype=("float32",)):
    abi = edge["abi"]
    _require(edge["runtime_value_kind"] == "pointer" and abi["owner_count"] == 1
             and abi["scalar_dtype"] in dtype and not abi["scalar_lane_shape"])
    stride = 1
    for axis, step in zip(reversed(_shape(edge)), reversed(_strides(edge)), strict=True):
        _require(axis == "1" or step == stride)
        if axis != "1":
            stride = stride * int(axis) if axis.isdecimal() else None


def _broadcastable(edge, target):
    _dense(edge)
    shape = _shape(edge)
    _require(len(shape) <= len(target)
             and all(a in ("1", b) for a, b in zip(reversed(shape), reversed(target), strict=False)))


def _physical(edge):
    return edge["runtime_argument"], edge["abi"]["physical_buffer"]


def _base(edge):
    abi = edge["abi"]
    _require(not abi.get("view_byte_offset_expression"))
    linear = abi.get("pool_byte_offset_linear") or {}
    return abi["pool_byte_offset"], linear.get("symbol"), linear.get("stride_bytes", 0)


def _view(edge, layout, strides, offset=0):
    abi = dict(edge["abi"], active_shape_expressions=_shape(layout),
               scalar_storage_strides=strides, pool_byte_offset=edge["abi"]["pool_byte_offset"] + offset)
    return dict(edge, abi=abi)


def _slice_attrs(call, axis, start):
    attrs = call.attrs
    _require(tuple(attrs.get("axes", ())) in ((axis,), (axis - len(_shape(call.inputs[0])),))
             and tuple(attrs.get("starts", ())) == (start,) and tuple(attrs.get("steps", ())) == (1,))


@dataclass
class Call:
    index: int
    name: str
    op: str
    attrs: dict
    inputs: tuple
    outputs: tuple

    @property
    def output(self):
        _require(len(self.outputs) == 1)
        return self.outputs[0]


class Graph:
    def __init__(self, events, calls, binding, compact_buffers=(), compact_formals=()):
        self.compact_buffers = compact_buffers
        self.compact_formals = compact_formals
        self.calls = {}
        self.reads = Counter()
        self.users = Counter()
        self.definitions = {}
        self.bounds = binding.get("dim_bounds", {})
        self.results = {
            v[key] for v in binding.get("values", ()) if v["role"] == "result" for key in ("buffer", "value")
        }
        writers = {}
        for index, event in enumerate(events):
            name = event["call"]
            if event["kind"] == "kernel_call":
                call = calls[name]
                site = Call(index, name, call["semantic_op"], call["semantic_attrs"],
                            _edges(call, "inputs"), _edges(call, "outputs"))
            else:
                def from_frame(edge):
                    return dict(edge, abi=edge["actual_abi"], runtime_argument=edge["actual_runtime_argument"])

                site = Call(index, name, "", {}, tuple(map(from_frame, event.get("arguments", ()))),
                            tuple(map(from_frame, event.get("results", ()))))
            self.calls[index] = site
            for edge in site.inputs:
                self.reads[edge["actual"]] += 1
                if (writer := writers.get(_physical(edge))) is not None:
                    self.definitions[index, edge["actual"]] = writer
                    self.users[writer] += 1
            for edge in site.outputs:
                writers[_physical(edge)] = index

    def find(self, edge, reader, op):
        index = self.definitions.get((reader.index, edge["actual"]))
        if index is not None and self.calls[index].op == op:
            return self.calls[index]
        return None

    def span(self, edge):
        start, symbol, step = _base(edge)
        if symbol in self.bounds and self.bounds[symbol][0] == self.bounds[symbol][1]:
            start += step * self.bounds[symbol][0]
            symbol, step = None, 0
        abi = edge["abi"]
        _require(abi["owner_count"] == 1)
        item = abi["scalar_itemsize"]
        end = start + item
        end_step = step
        shape = (*_shape(edge), *map(str, abi["scalar_lane_shape"]))
        strides = (*_strides(edge), *self.lane_strides(abi["scalar_lane_shape"]))
        for axis, stride in zip(shape, strides, strict=True):
            _require(stride >= 0)
            if axis.isdecimal():
                _require(int(axis) > 0)
                end += (int(axis) - 1) * stride * item
            else:
                # Routed intermediates flatten token and route into one axis.
                match = re.fullmatch(r"\(?([a-zA-Z_]\w*)(?: *\* *([1-9]\d*))?\)?", axis)
                _require(match)
                dim, factor = match.groups()
                _require(dim in self.bounds and symbol in (None, dim))
                if self.bounds[dim][0] == self.bounds[dim][1]:
                    end += (self.bounds[dim][0] * int(factor or 1) - 1) * stride * item
                else:
                    symbol = dim
                    end -= stride * item
                    end_step += int(factor or 1) * stride * item
        return start, step, end, end_step, symbol

    @staticmethod
    def lane_strides(shape):
        stride = 1
        result = []
        for dim in reversed(shape):
            result.append(stride)
            stride *= dim
        return tuple(reversed(result))

    def overlaps(self, a, b):
        if a["runtime_argument"] != b["runtime_argument"]:
            # Distinct workspace pools have disjoint storage by the runner ABI.
            # Physical identity still takes precedence for aliased formals.
            return a["abi"]["physical_buffer"] == b["abi"]["physical_buffer"]
        a0, ad, a1, ae, sym_a = self.span(a)
        b0, bd, b1, be, sym_b = self.span(b)
        _require(not sym_a or not sym_b or sym_a == sym_b)
        limits = self.bounds.get(sym_a or sym_b, (0, 0))
        return not (all(a1 + ae * t <= b0 + bd * t for t in limits)
                    or all(b1 + be * t <= a0 + ad * t for t in limits))

    def same_address(self, a, b):
        return (a["runtime_argument"] == b["runtime_argument"]
                and a["abi"]["scalar_dtype"] == b["abi"]["scalar_dtype"]
                and self.span(a) == self.span(b))

    def same(self, a, b):
        return _physical(a) == _physical(b) and self.same_address(a, b)

    def same_view(self, a, b):
        # GDN state carries a layer-dependent byte offset on both edges.
        offset_a, offset_b = (edge["abi"].get("view_byte_offset_expression") for edge in (a, b))
        if not (offset_a or offset_b):
            return self.same(a, b)
        keys = ("pool_byte_offset", "pool_byte_offset_linear", "scalar_lane_shape",
                "scalar_storage_strides", "scalar_dtype", "owner_count")
        return (_physical(a) == _physical(b) and offset_a == offset_b and _shape(a) == _shape(b)
                and all(a["abi"].get(key) == b["abi"].get(key) for key in keys))

    def possibly_overlaps(self, a, b):
        if a["runtime_argument"] == b["runtime_argument"] and any(
                edge["abi"].get("view_byte_offset_expression") for edge in (a, b)):
            return True
        return self.overlaps(a, b)

    def validate(self, removed, last, inputs, in_place, *, hc_post=False, staging=None, redirect=None,
                 lane_zero=False, retained=None, shared_branch=None):
        outputs = (*last.outputs, retained.output) if retained else last.outputs
        _require(removed and all(call.index < last.index for call in removed))
        removed_indices = {call.index for call in removed}
        indices = removed_indices | {last.index}
        local = Counter()
        local_actual = Counter()
        for index in indices:
            site = self.calls[index]
            for edge in site.inputs:
                producer = self.definitions.get((index, edge["actual"]))
                if producer in indices:
                    local[producer] += 1
                    local_actual[producer, edge["actual"]] += 1
        for call in removed:
            result = call.output
            if call is retained:
                continue
            _require(result["abi"]["storage"] == "workspace" and result["actual"] not in self.results
                     and local[call.index] == self.users[call.index])
            # HC injection reads its beta and branch once per stream lane.
            beta = hc_post and call.op == MUL and _shape(result) == (*_shape(outputs[-1])[:-1], "4")
            fanout = beta or call is shared_branch
            _require(local[call.index] == 1 or (fanout and local[call.index] == 4))
            for edge in call.inputs:
                _require(not self.overlaps(edge, result)
                         or (call.op in {MUL, ADD, SILU, SIGMOID, NORM}
                             and self.same_address(edge, result) and _shape(edge) == _shape(result)))
            for (producer, actual), count in local_actual.items():
                if producer == call.index:
                    _require(self.reads[actual] == count and actual not in self.results)
        for edge in inputs:
            if not redirect or edge is not redirect[1]:
                _require(all(self.definitions.get((i, edge["actual"])) not in removed_indices for i in indices))
            if staging is edge:
                continue
            if edge is in_place and lane_zero:
                continue  # The HC matcher has proved the single-row lane-zero alias.
            for output in outputs:
                _require(not self.overlaps(edge, output)
                         or (edge is in_place and self.same_address(edge, output) and _shape(edge) == _shape(output)))
        for i, output in enumerate(outputs):
            _require(all(not self.overlaps(output, other) for other in outputs[:i]))

        self.validate_gap(removed, last, inputs, indices, redirect, retained)

    def validate_gap(self, removed, last, inputs, indices, redirect, retained):
        # The skipped outputs may reuse scratch within the pattern. Across
        # unrelated calls, prove the skipped writes and delayed reads are safe.
        begin = min(indices)
        for index in range(begin, last.index):
            if index in indices:
                continue
            site = self.calls[index]
            _require(site.op and all(not self.overlaps(edge, call.output)
                     for edge in site.inputs if edge["runtime_value_kind"] == "pointer"
                     for call in removed if call.index < index))
            if retained and retained.index < index:
                _require(all(not self.overlaps(retained.output, dest) for dest in site.outputs))
            for edge in inputs:
                uses = [i for i in indices if any(_physical(source) == _physical(edge)
                                                 for source in self.calls[i].inputs)]
                if uses and min(uses) < index:
                    destinations = (redirect[1],) if redirect and redirect[0] == index else site.outputs
                    _require(all(not self.overlaps(edge, dest) for dest in destinations))

    def validate_super(self, last, fusion):
        # These kernels use private scratch for intermediate values and commit
        # retained outputs at the final call's ordinal.
        indices = {last.index, *(call.index for call in fusion.removed)}
        removed = indices - {last.index}
        _require(all(i < last.index for i in removed))
        for call in fusion.removed:
            for edge in call.outputs:
                if any(edge is output for output in (*fusion.outputs, *fusion.passthrough)):
                    continue
                self.validate_private_output(call, edge, indices)
        for index, output in enumerate(fusion.outputs):
            _require(all(not self.possibly_overlaps(output, other) for other in fusion.outputs[:index]))
            for source in fusion.inputs:
                if self.possibly_overlaps(source, output):
                    _require(any(source is src and output is dst for src, dst in fusion.aliases))

        for index in range(min(indices), last.index):
            if index in indices:
                continue
            site = self.calls[index]
            _require(site.op)
            delayed = [edge for call in fusion.removed if call.index < index for edge in call.outputs]
            self.validate_delayed_access(site, delayed, fusion, indices)

    def readers_of(self, call, output):
        for site in self.calls.values():
            if site.index <= call.index:
                continue
            for edge in site.inputs:
                if (self.definitions.get((site.index, edge["actual"])) == call.index
                        and _physical(edge) == _physical(output)):
                    yield site.index

    def is_result(self, edge):
        return edge["actual"] in self.results or edge["abi"].get("buffer") in self.results

    def validate_private_output(self, call, output, indices):
        _require(output["abi"]["storage"] == "workspace" and not self.is_result(output)
                 and all(reader in indices for reader in self.readers_of(call, output)))

    def validate_delayed_access(self, site, delayed, fusion, indices):
        for edge in site.inputs:
            if edge["runtime_value_kind"] == "pointer":
                _require(all(not self.possibly_overlaps(edge, output) for output in delayed))
        for dest in site.outputs:
            _require(all(not self.possibly_overlaps(dest, output) for output in delayed
                         if any(output is retained for retained in fusion.outputs)))
            for source in fusion.inputs:
                if any(any(_physical(edge) == _physical(source) for edge in self.calls[i].inputs)
                       for i in indices if i < site.index):
                    _require(not self.possibly_overlaps(source, dest))

    def slice_view(self, reader, edge, start, width):
        shape = _shape(edge)
        _require(len(shape) == 2 and shape[1] == str(width))
        source_shape = (shape[0], "260")
        call = self.find(edge, reader, SLICE)
        if call:
            _slice_attrs(call, 1, start)
            _require(len(call.inputs) == 1 and self.same(edge, call.output))
            source = call.inputs[0]
            _dense(source)
            _dense(edge)
            _require(_shape(source) == source_shape)
            return [call], _view(source, edge, _strides(source), start * 4)
        # Static decode can already carry a cropped view of the HC panel.
        index = self.definitions.get((reader.index, edge["actual"]))
        _require(index is not None)
        source = self.calls[index].output
        _dense(source)
        base, symbol, step = _base(source)
        _require(_shape(source) == source_shape and _base(edge) == (base + start * 4, symbol, step)
                 and _strides(edge)[-1] == 1 and (shape[0] == "1" or _strides(edge) == _strides(source)))
        return [], edge


def _unary(graph, edge, reader, op):
    call = graph.find(edge, reader, op)
    _require(call and len(call.inputs) == 1 and graph.same(edge, call.output))
    _dense(call.inputs[0])
    _dense(call.output)
    _require(op == BROADCAST or _shape(call.inputs[0]) == _shape(call.output))
    return call, call.inputs[0]


def _binary(graph, call, op):
    _require(len(call.inputs) == 2)
    for i, edge in enumerate(call.inputs):
        if producer := graph.find(edge, call, op):
            _require(graph.same(edge, producer.output))
            return producer, edge, call.inputs[1 - i]
    raise NoMatchError


def _scale(graph, call, edge, target):
    if graph.find(edge, call, BROADCAST):
        broadcast, source = _unary(graph, edge, call, BROADCAST)
        _require(_shape(edge) == target)
        _broadcastable(source, target)
        return [broadcast], source
    _broadcastable(edge, target)
    return [], edge


def _rms_norm_mul(graph, last):
    norm, result, scale = _binary(graph, last, NORM)
    _require(len(norm.inputs) in (3, 4))
    x, stat, *affine = norm.inputs
    stats, source = _unary_stats(graph, norm, stat)
    shape = _shape(x)
    _require(len(shape) >= 2 and _shape(result) == _shape(last.output) == shape
             and graph.same(x, source) and _shape(source) == shape)
    _dense(source)
    _dense(norm.output)
    for call in (norm, stats):
        _require(call.attrs.get("axis") in (-1, len(shape) - 1) and call.attrs.get("use_mean") is False)
    _require(isinstance(norm.attrs.get("epsilon"), (int, float)))
    for edge in affine:
        _dense(edge, ("float32", "bfloat16"))
        _require(_shape(edge) == shape[-1:])
    for edge in (x, result, last.output):
        _dense(edge)
    extra, scale = _scale(graph, last, scale, shape)
    return [stats, norm, *extra], (x, scale, *affine), x


def _unary_stats(graph, norm, edge):
    call = graph.find(edge, norm, STATS)
    _require(call and len(call.inputs) == 1 and graph.same(edge, call.output))
    _dense(edge)
    shape = _shape(call.inputs[0])
    _require(tuple(dim for dim in _shape(edge) if dim != "1") == tuple(dim for dim in shape[:-1] if dim != "1"))
    return call, call.inputs[0]


def _rms_norm_mul_q8_hc_down(graph, last):
    _require(len(last.inputs) in (2, 3) and last.attrs.get("weight_encoding") == "Q8_0"
             and last.attrs.get("activation_quantization") == "q8_0_rne_f32")
    activation, weight = last.inputs[:2]
    _dense(activation)
    _dense(weight, ("uint8",))
    _dense(last.output)
    _require(_shape(activation) == ("1", "8192"))
    weight_shape = _shape(weight)
    _require(len(weight_shape) == 2 and weight_shape[0] in ("256", "260", "288")
             and weight_shape[1] == "8704" and _shape(last.output) == ("1", weight_shape[0]))
    mul = graph.find(activation, last, MUL)
    _require(mul and graph.same(activation, mul.output)
             and _shape(mul.output) in (("1", "4", "2048"), ("1", "8192"))
             and graph.reads[activation["actual"]] == 1 and activation["actual"] not in graph.results)
    removed, affine, _ = _rms_norm_mul(graph, mul)
    retain = None
    if graph.users[mul.index] != 1:
        # The flat projection input is single-use. When the 3-D alias
        # also feeds HC-up, publish that view while preparing activation.
        _require(graph.users[mul.index] == 2 and _shape(mul.output) == ("1", "4", "2048")
                 and mul.output["abi"]["storage"] == "workspace"
                 and mul.output["actual"] not in graph.results)
        for site in graph.calls.values():
            if site.index <= last.index or site.op not in (MUL, SUM):
                continue
            try:
                chain, (streams, *_), _ = _hc_up_pre_mix(graph, site, op=QMATMUL, activate=True)
                _require(graph.same(streams, mul.output) and any(
                    graph.definitions.get((call.index, streams["actual"])) == mul.index for call in chain))
                _require(any(graph.definitions.get((call.index, edge["actual"])) == last.index
                             for call in chain for edge in call.inputs))
            except NoMatchError:
                continue
            retain = mul
            break
        _require(retain)
    return [*removed, mul], (weight, *affine), None, retain


def _hc_pre_mix_reduce(graph, last, *, private_gate=False):
    if last.op == MUL:
        reduction, result, scale = _binary(graph, last, SUM)
        _require(_shape(result) == _shape(last.output))
        _dense(result)
        extra, scale = _scale(graph, last, scale, _shape(last.output))
        extra += [reduction]
    else:
        reduction, extra, scale = last, [], None
    _require(_shape(reduction.output) == _shape(last.output)
             and len(reduction.inputs) == 1 and tuple(reduction.attrs.get("axes", ())) in ((1,), (-2,))
             and not reduction.attrs.get("keep_dims"))
    product = graph.find(reduction.inputs[0], reduction, MUL)
    _require(product and graph.same(reduction.inputs[0], product.output))
    sigmoid, expanded, x = _binary(graph, product, SIGMOID)
    _require(len(sigmoid.inputs) == 1)
    gate = sigmoid.inputs[0]
    out_shape = _shape(last.output)
    _require(len(out_shape) == 2)
    rows = out_shape[0]
    shape = (rows, "4", "2048")
    _require(_shape(last.output) == (rows, "2048") and _shape(x) == _shape(expanded) == _shape(product.output) == shape
             and _shape(gate) == _shape(sigmoid.output) == (rows, "8192"))
    for edge in (x, expanded, product.output, gate, sigmoid.output, last.output):
        _dense(edge)
    removed = [sigmoid, product, *extra]
    inputs = (x, gate, *((scale,) if scale else ()))
    in_place = None
    if graph.overlaps(x, last.output):
        _require(last.op == MUL and (rows == "1" or graph.bounds.get(rows) in ([1, 1], (1, 1)))
                 and x["runtime_argument"] == last.output["runtime_argument"]
                 and _base(x) == _base(last.output)
                 and (private_gate or not graph.overlaps(gate, last.output))
                 and not graph.overlaps(scale, last.output))
        in_place = x
    return removed, inputs, in_place


def _hc_up_pre_mix(graph, last, *, op, activate):
    removed, (streams, gate, *mix_scale), in_place = _hc_pre_mix_reduce(graph, last, private_gate=True)
    _require(_shape(last.output) == ("1", "2048"))
    projection = graph.find(gate, removed[0], op)
    _require(projection and graph.same(gate, projection.output))
    attrs = projection.attrs
    _require(not any(attrs.get(key) for key in ("round_product", "pre_ops", "post_ops"))
             and attrs.get("reduction_order", "relaxed") == "relaxed")
    if op == QMATMUL:
        _require(len(projection.inputs) in (2, 3)
                 and attrs.get("weight_encoding") == "Q8_0"
                 and attrs.get("activation_quantization") == "q8_0_rne_f32")
        _require(_shape(projection.inputs[1]) == ("8192", "272"))
        _dense(projection.inputs[1], ("uint8",))
    else:
        _require(len(projection.inputs) == 2 and attrs.get("transpose_b") is True
                 and not attrs.get("transpose_a") and _shape(projection.inputs[1]) == ("8192", "256"))
        weight = projection.inputs[1]
        compact = (weight["runtime_argument"] in graph.compact_formals
                   or weight["abi"]["physical_buffer"] in graph.compact_buffers)
        _dense(weight, ("bfloat16", "float32") if compact else ("bfloat16",))
    x, weight = projection.inputs[:2]
    _require(_shape(x) == ("1", "256"))
    _dense(x)
    _dense(projection.output)
    if activate:
        silu = graph.find(x, projection, SILU)
        _require(silu and graph.same(x, silu.output))
        slice_removed, (x, slice_scale), _ = _slice_scale_silu(graph, silu)
        return [*slice_removed, silu, projection, *removed], (streams, x, weight, slice_scale, *mix_scale), in_place
    return [projection, *removed], (streams, x, weight, *mix_scale), in_place


def _silu_mul(graph, last):
    silu, edge, up = _binary(graph, last, SILU)
    _, x = _unary(graph, edge, last, SILU)
    shape = _shape(x)
    _require(len(shape) >= 2 and _shape(edge) == _shape(up) == _shape(last.output) == shape)
    for tensor in (edge, up, last.output):
        _dense(tensor)
    return [silu], (x, up), x


def _redirect_silu_up(graph, last, silu, inputs):
    x, up = inputs
    if not graph.overlaps(x, up):
        return None
    # The intervening projection can reuse the now-dead activation slot.
    # Keep its ordinal and preserve the original gate input for silu_mul.
    projection = graph.find(up, last, "math.block_scaled_matmul")
    target = silu.output
    _require(projection and silu.index + 1 == projection.index == last.index - 1
             and graph.same(up, projection.output) and graph.same_address(x, up)
             and graph.users[projection.index] == graph.reads[up["actual"]] == 1
             and up["abi"]["storage"] == "workspace" and up["actual"] not in graph.results
             and not graph.overlaps(x, target)
             and all(not graph.overlaps(edge, target) for edge in projection.inputs))
    return projection.index, target


def _q8_pair_inputs(graph, first, second):
    _require(first.op == second.op == QMATMUL and len(first.inputs) in (2, 3) and len(second.inputs) in (2, 3))
    attrs = second.attrs
    _require({k: v for k, v in first.attrs.items() if k != "output_lanes"}
             == {k: v for k, v in attrs.items() if k != "output_lanes"}
             and attrs.get("weight_encoding") == "Q8_0"
             and attrs.get("activation_quantization") == "q8_0_rne_f32")
    x, weight = first.inputs[:2]
    scale = first.inputs[2] if len(first.inputs) == 3 else weight
    other, other_weight = second.inputs[:2]
    other_scale = second.inputs[2] if len(second.inputs) == 3 else other_weight
    _dense(x)
    shape = _shape(x)
    _require(len(shape) == 2 and shape[1] == "2048" and _shape(other) == shape
             and graph.same(x, other)
             and graph.definitions.get((first.index, x["actual"]))
             == graph.definitions.get((second.index, other["actual"])))
    for call in (first, second):
        out = call.output
        layouts = {(shape[0], "512"): (), (shape[0], "64"): (8,)}
        lanes = layouts.get(_shape(out))
        _require(lanes is not None and tuple(out["abi"]["scalar_lane_shape"]) == lanes)
        if lanes:
            layout = dict(out["abi"], active_shape_expressions=(shape[0], "512"), scalar_lane_shape=(),
                          scalar_storage_strides=(out["abi"]["scalar_storage_strides"][0], 1))
            _require(out["abi"]["scalar_storage_strides"][-1] == 8)
            out = dict(out, abi=layout)
        _dense(out)
    return x, weight, scale, other_weight, other_scale


def _q8_gate_up_silu(graph, last):
    absorbed, (raw, up), _ = _silu_mul(graph, last)
    silu = absorbed[0]
    gate = graph.find(raw, silu, QMATMUL)
    projection = graph.find(up, last, QMATMUL)
    _require(gate and projection and graph.same(raw, gate.output) and graph.same(up, projection.output))
    inputs = _q8_pair_inputs(graph, gate, projection)
    return [gate, silu, projection], inputs, None


def _shared_moe_mlp(graph, last):
    _require(len(last.inputs) in (2, 3) and _shape(last.output) == ("1", "2048")
             and last.attrs.get("weight_encoding") == "Q8_0"
             and last.attrs.get("activation_quantization") == "q8_0_rne_f32")
    hidden, weight = last.inputs[:2]
    _require(_shape(hidden) == ("1", "512") and _shape(weight) == ("2048", "544"))
    _dense(hidden)
    _dense(last.output)
    gate_up = graph.find(hidden, last, MUL)
    _require(gate_up and graph.same(hidden, gate_up.output))
    removed, inputs, _ = _q8_gate_up_silu(graph, gate_up)
    # Q8_0 carries the scale in each packed weight block.
    return [*removed, gate_up], (*inputs, weight), None


def _q8_pair_statements(graph, first, second, *, staged):
    inputs = _q8_pair_inputs(graph, first, second)
    for out in (first.output, second.output):
        _require(all(not graph.overlaps(edge, out) for edge in inputs))
    if staged:
        # The value can reuse the key slot after key normalization and cache
        # update. Compute it early into scratch and publish it at its old slot.
        sequence = [graph.calls[i] for i in range(first.index + 1, second.index)]
        _require([call.op for call in sequence] == [ROPE, "nn.update_paged_attention_kv_cache"]
                 and sequence[-1].attrs.get("cache_kind") == "key"
                 and all(not graph.overlaps(edge, dest) for edge in inputs
                         for call in sequence for dest in call.outputs))
    else:
        _require(not graph.overlaps(first.output, second.output))
    args = ['"Q8_0"', '"q8_0_rne_f32"']

    def statement(kernel, sources, outputs):
        return {"kernel": kernel, "operands": (sources, outputs), "attributes": args}

    if staged:
        return {
            first.name: statement("quantized_matmul_pair_staged", inputs, (first.output,)),
            second.name: statement("quantized_matmul_pair_finish", (inputs[0], *inputs[3:]), second.outputs),
        }
    return {
        first.name: statement("quantized_matmul_pair", inputs, (first.output, second.output)),
        second.name: {"kernel": "empty_operator", "operands": (), "attributes": []},
    }


def _sigmoid_scale_add(graph, last):
    product, result, moe = _binary(graph, last, MUL)
    shape = _shape(last.output)
    _require(len(shape) == 2 and _shape(result) == _shape(moe) == shape and len(product.inputs) == 2)
    for i, edge in enumerate(product.inputs):
        extra, control = _scale(graph, product, edge, shape)
        reader = extra[0] if extra else product
        if graph.find(control, reader, SIGMOID):
            sigmoid, gate = _unary(graph, control, reader, SIGMOID)
            shared = product.inputs[1 - i]
            _require(_shape(gate) == (shape[0], "1") and _shape(shared) == shape)
            for tensor in (result, moe, shared, last.output):
                _dense(tensor)
            return [sigmoid, *extra, product], (moe, shared, gate), moe
    raise NoMatchError


def _sigmoid_scale_add_dot(graph, last):
    removed, (moe, shared, gate), in_place = _sigmoid_scale_add(graph, last)
    matmul = graph.find(gate, removed[0], MATMUL)
    _require(matmul and len(matmul.inputs) == 2 and graph.same(gate, matmul.output)
             and matmul.attrs.get("transpose_b") is True and not matmul.attrs.get("transpose_a"))
    x, weights = matmul.inputs
    for tensor in (gate, x, weights):
        _dense(tensor)
    shape = _shape(x)
    _require(len(shape) == 2 and _shape(gate) == (shape[0], "1") and _shape(weights) == ("1", shape[1]))
    return [matmul, *removed], (moe, shared, x, weights), in_place


def _router_logits_top_k(graph, last):
    _require(len(last.inputs) == 1 and len(last.outputs) == 2 and last.attrs.get("k") == 8
             and last.attrs.get("axis", -1) in (-1, 1)
             and last.attrs.get("arithmetic", "standard") == "standard"
             and last.attrs.get("scoring") in ("sigmoid", "softmax"))
    logits, = last.inputs
    projection = graph.find(logits, last, MATMUL)
    _require(projection and len(projection.inputs) == 2 and graph.same(logits, projection.output))
    attrs = projection.attrs
    _require(attrs.get("transpose_b") is True and not attrs.get("transpose_a")
             and not any(attrs.get(key) for key in ("round_product", "pre_ops", "post_ops"))
             and attrs.get("reduction_order", "relaxed") == "relaxed"
             and not any(last.attrs.get(key) for key in ("pre_ops", "post_ops")))
    x, weight = projection.inputs
    scores, ids = last.outputs
    _require(len(_shape(x)) == 2 and _shape(x)[0] == "1"
             and _shape(weight) == ("256", _shape(x)[1])
             and _shape(logits) == _shape(projection.output) == ("1", "256")
             and _shape(scores) == _shape(ids) == ("1", "8"))
    for edge in (x, weight, logits, scores):
        _dense(edge)
    _dense(ids, ("int32", "int64"))
    return [projection], (x, weight), None


def _shared_moe_epilogue(graph, last):
    removed, (moe, shared, x, gate), in_place = _sigmoid_scale_add_dot(graph, last)
    _require(_shape(x) == _shape(shared) == ("1", "2048"))
    product = removed[-1]
    mlp = graph.find(shared, product, QMATMUL)
    _require(mlp and graph.same(shared, mlp.output))
    mlp_removed, mlp_inputs, _ = _shared_moe_mlp(graph, mlp)
    mlp_x = mlp_inputs[0]
    gate_projection, gate_input = removed[0], mlp_removed[0]
    _require(graph.same(x, mlp_x)
             and graph.definitions.get((gate_projection.index, x["actual"]))
             == graph.definitions.get((gate_input.index, mlp_x["actual"])))
    return [*mlp_removed, mlp, *removed], (*mlp_inputs, moe, gate), in_place


def _shared_moe_mlp_add_inject(graph, last):
    removed, (streams, branch, injection, s1, s2), in_place = _hc_post_inject_add(graph, last)
    _require(_shape(branch) == ("1", "2048"))
    concat = next(call for call in removed if call.op == CONCAT)
    products = [graph.find(edge, concat, MUL) for edge in concat.inputs]
    definitions = [graph.find(next(edge for edge in product.inputs if graph.same(edge, branch)), product, ADD)
                   for product in products]
    epilogue = definitions[0]
    _require(epilogue and all(call is epilogue for call in definitions) and graph.same(branch, epilogue.output))
    mlp_removed, mlp_inputs, _ = _shared_moe_epilogue(graph, epilogue)
    return [*mlp_removed, epilogue, *removed], (*mlp_inputs, streams, injection, s1, s2), in_place, epilogue


def _prefer_shared_moe_injection(graph, post):
    try:
        removed, inputs, in_place, branch = _shared_moe_mlp_add_inject(graph, post)
        graph.validate(removed, post, inputs, in_place, hc_post=True, shared_branch=branch)
    except NoMatchError:
        return False
    return True


def _hc_post_inject_rms_norm(graph, last):
    norm_removed, (x, *affine), _ = _rms_norm_mul(graph, last)
    stats, norm = norm_removed[:2]
    post = graph.find(x, stats, ADD)
    _require(post and graph.find(x, norm, ADD) is post and graph.same(x, post.output)
             and len(_shape(x)) == 3 and _shape(x)[1:] == ("4", "2048")
             and _shape(post.output) == (_shape(x)[0], "8192"))
    _require(not _prefer_shared_moe_injection(graph, post))
    post_removed, post_inputs, in_place = _hc_post_inject_add(graph, post)
    return [*post_removed, post, *norm_removed], (*post_inputs, *affine), in_place, post


def _routed_moe_mlp(graph, last):
    _require(len(last.inputs) == 4)
    hidden, ids, down, scores = last.inputs
    producer = graph.find(hidden, last, ROUTED_UP)
    _require(producer and len(producer.inputs) == 4 and graph.same(hidden, producer.output))
    x, up_ids, gate, up = producer.inputs
    _require(graph.same(ids, up_ids) and _shape(ids) == _shape(up_ids) and _strides(ids) == _strides(up_ids))
    _require(producer.attrs.get("weight_encoding") == last.attrs.get("weight_encoding") == "Q4_K"
             and producer.attrs.get("activation_quantization") == last.attrs.get("activation_quantization"))
    for tensor in (hidden, producer.output, x, scores, last.output):
        _dense(tensor)
    _require(_shape(hidden) == _shape(producer.output))
    _dense(ids, ("int32", "int64"))
    for bank in (gate, up, down):
        _dense(bank, ("uint8",))
    route_shape, x_shape, out_shape = _shape(ids), _shape(x), _shape(last.output)
    _require(len(route_shape) == len(x_shape) == len(out_shape) == len(_shape(hidden)) == 2
             and _shape(scores) == route_shape and route_shape[0] == x_shape[0] == out_shape[0])
    _require(len(_shape(gate)) == len(_shape(down)) == 3 and _shape(gate) == _shape(up)
             and _shape(gate)[:2] == (_shape(down)[0], _shape(hidden)[1])
             and _shape(down)[1] == out_shape[1])
    return [producer], (x, ids, gate, up, down, scores), None


def _slice_scale_silu(graph, last):
    _require(len(last.inputs) == 1)
    product = graph.find(last.inputs[0], last, MUL)
    _require(product and graph.same(last.inputs[0], product.output) and len(product.inputs) == 2)
    shape = _shape(last.output)
    _require(len(shape) == 2 and shape[-1] == "256" and _shape(product.output) == shape)
    _dense(last.output)
    _dense(product.output)
    for i, edge in enumerate(product.inputs):
        try:
            slices, view = graph.slice_view(product, edge, 0, 256)
        except NoMatchError:
            continue
        extra, scale = _scale(graph, product, product.inputs[1 - i], shape)
        return [*slices, *extra, product], (view, scale), None
    raise NoMatchError


def _hc_post_inject_add(graph, last):
    concat, assembled, streams = _binary(graph, last, CONCAT)
    shape = _shape(last.output)
    _require(len(shape) == 2 and shape[1] == "8192" and _shape(streams) == _shape(assembled) == shape
             and concat.attrs.get("axis") in (-1, 1) and len(concat.inputs) == 4)
    rows = shape[0]
    branch_shape, beta_shape, lane_shape = (rows, "2048"), (rows, "4"), (rows, "1")
    removed = [concat]
    branch = beta = None
    for i, part in enumerate(concat.inputs):
        product = graph.find(part, concat, MUL)
        _require(product and graph.same(part, product.output) and _shape(part) == branch_shape)
        broadcast, expanded, values = _binary(graph, product, BROADCAST)
        _, lane = _unary(graph, expanded, product, BROADCAST)
        _require(_shape(expanded) == _shape(values) == branch_shape and _shape(lane) == lane_shape)
        for edge in (part, expanded, values, lane):
            _dense(edge)
        removed += [product, broadcast]
        slice_call = graph.find(lane, broadcast, SLICE)
        if slice_call:
            _slice_attrs(slice_call, 1, i)
            _require(len(slice_call.inputs) == 1 and graph.same(lane, slice_call.output))
            control = slice_call.inputs[0]
            reader = slice_call
            removed.append(slice_call)
        else:
            # Singleton lanes are already views of the four-wide result.
            producer = graph.find(lane, broadcast, MUL)
            _require(producer)
            control = producer.output
            base, symbol, step = _base(control)
            _require(_base(lane) == (base + 4 * i, symbol, step)
                     and (rows == "1" or _strides(lane)[0] == _strides(control)[0]))
            reader = broadcast
        beta_call = graph.find(control if slice_call else lane, reader, MUL)
        _require(beta_call and _shape(control) == beta_shape and graph.same(control, beta_call.output))
        _require(branch is None or graph.same(branch, values))
        _require(beta is None or beta.index == beta_call.index)
        branch, beta = values, beta_call
    sigmoid, edge, s2 = _binary(graph, beta, SIGMOID)
    _, scaled = _unary(graph, edge, beta, SIGMOID)
    alpha = graph.find(scaled, sigmoid, MUL)
    _require(alpha and graph.same(scaled, alpha.output) and len(alpha.inputs) == 2)
    _require(_shape(scaled) == _shape(edge) == beta_shape)
    _dense(alpha.output)
    for i, source in enumerate(alpha.inputs):
        try:
            slices, view = graph.slice_view(alpha, source, 256, 4)
        except NoMatchError:
            continue
        before, s1 = _scale(graph, alpha, alpha.inputs[1 - i], beta_shape)
        after, s2 = _scale(graph, beta, s2, beta_shape)
        for tensor in (streams, last.output, concat.output, beta.output):
            _dense(tensor)
        return [*slices, *before, alpha, sigmoid, *after, beta, *removed], (streams, branch, view, s1, s2), streams
    raise NoMatchError


def _qg_view(graph, last, index, lane):
    edge = last.inputs[index]
    sliced = graph.find(edge, last, SLICE)
    _require(sliced and len(sliced.inputs) == 1 and graph.same(edge, sliced.output))
    _slice_attrs(sliced, 2, lane)
    source = sliced.inputs[0]
    _require(len(_shape(edge)) == 3)
    rows = _shape(edge)[0]
    _require(_shape(edge) == (rows, "16", "256") and _shape(sliced.output) == (rows, "16", "1", "256")
             and _shape(source) == (rows, "16", "2", "256"))
    for operand in (edge, sliced.output, source):
        _dense(operand)
    aliases = graph.overlaps(source, last.output)
    if aliases:
        # A decode bucket can recycle the first half of QG for the attention result.
        # The native attention path stages this result until all gate reads finish.
        _require(lane == 1 and rows == "1" and _shape(last.output) == _shape(edge) and
                 _base(source) == _base(last.output) and _physical(source) != _physical(last.output) and
                 source["runtime_argument"] == last.output["runtime_argument"] and
                 source["abi"]["storage"] == last.output["abi"]["storage"] == "workspace")
        _dense(last.output)
    view = _view(source, edge, (8192, 512, 1), lane * 256 * 4)
    inputs = (*last.inputs[:index], view, *last.inputs[index + 1:])
    return [sliced], inputs, view if aliases else None


def _query_view(graph, last):
    _require(len(last.inputs) == 4)
    return _qg_view(graph, last, 0, 0)


def _attention_gate_view(graph, last):
    _require(len(last.inputs) == 9)
    return _qg_view(graph, last, 8, 1)


def _hc_projection(graph, last):
    _require(len(last.inputs) == 1)
    reduced = last.inputs[0]
    product = graph.find(reduced, last, MUL)
    _require(product and graph.same(reduced, product.output))
    broadcast, expanded, weights = _binary(graph, product, BROADCAST)
    _, x = _unary(graph, expanded, product, BROADCAST)
    shape = _shape(weights)
    _require(len(shape) == 2 and _shape(x) == ("1", shape[-1])
             and _shape(broadcast.output) == _shape(expanded) == shape
             and _shape(product.output) == _shape(reduced) == shape and _shape(last.output) == shape[:1]
             and tuple(last.attrs.get("axes", ())) in ((1,), (-1,)))
    for edge in (x, expanded, weights, product.output, reduced, last.output):
        _dense(edge)
    _require(not graph.overlaps(x, last.output) and not graph.overlaps(weights, last.output))
    return [broadcast, product], (x, weights), None


@dataclass
class SuperFusion:
    removed: tuple
    inputs: tuple
    outputs: tuple
    aliases: tuple = ()
    attribute_calls: tuple = ()
    attributes: tuple = ()
    passthrough: tuple = ()


def _same_source(graph, first, x, second, y):
    return (graph.same(x, y) and graph.definitions.get((first.index, x["actual"]))
            == graph.definitions.get((second.index, y["actual"])))


def _bf16_weight(graph, weight, shape):
    compact = (weight["runtime_argument"] in graph.compact_formals
               or weight["abi"]["physical_buffer"] in graph.compact_buffers)
    _dense(weight, ("bfloat16", "float32") if compact else ("bfloat16",))
    _require(_shape(weight) == shape)


def _decode_projection(graph, call, width, cols, *, quantized=False):
    _require(call and len(call.inputs) in ((2, 3) if quantized else (2,)))
    x, weight = call.inputs[:2]
    attrs = call.attrs
    _dense(x)
    _dense(call.output)
    _require(_shape(x) == ("1", str(width)) and _shape(call.output) == ("1", str(cols))
             and not any(attrs.get(key) for key in ("round_product", "pre_ops", "post_ops", "output_lanes"))
             and attrs.get("reduction_order", "relaxed") == "relaxed")
    if quantized:
        _require(attrs.get("weight_encoding") == "Q8_0"
                 and attrs.get("activation_quantization") == "q8_0_rne_f32"
                 and _shape(weight) == (str(cols), str(width // 32 * 34)))
        _dense(weight, ("uint8",))
    else:
        _require(attrs.get("transpose_b") is True and not attrs.get("transpose_a"))
        _bf16_weight(graph, weight, (str(cols), str(width)))
    return x, weight


def _moe_super_block(graph, last):
    shared_removed, shared, _, branch = _shared_moe_mlp_add_inject(graph, last)
    x, gate, _, up, _, down, moe, shared_gate, streams, injection, s1, s2 = shared
    routed = graph.find(moe, branch, ROUTED_DOWN)
    _require(routed and graph.same(moe, routed.output))
    routed_removed, (routed_x, ids, bank_gate, bank_up, bank_down, scores), _ = _routed_moe_mlp(graph, routed)
    routing = graph.find(scores, routed, ROUTING)
    _require(routing and len(routing.outputs) == 2 and graph.same(scores, routing.outputs[0])
             and graph.same(ids, routing.outputs[1]) and graph.find(ids, routed, ROUTING) is routing
             and graph.find(ids, routed_removed[0], ROUTING) is routing)
    router_removed, (router_x, router), _ = _router_logits_top_k(graph, routing)
    _require(_shape(x) == ("1", "2048") and _shape(bank_gate) == ("256", "512", "1152")
             and _shape(bank_down) == ("256", "2048", "288")
             and routed.attrs.get("activation_quantization") == "q8_1_rne_hp"
             and graph.same(ids, routed_removed[0].inputs[1]))
    shared_first = shared_removed[0]
    _require(_same_source(graph, shared_first, x, routed_removed[0], routed_x)
             and _same_source(graph, shared_first, x, router_removed[0], router_x))
    aliases = ((streams, last.output),) if graph.same_address(streams, last.output) else ()
    return SuperFusion(
        (*router_removed, routing, *routed_removed, routed, *shared_removed),
        (x, router, bank_gate, bank_up, bank_down, gate, up, down, shared_gate, streams, injection, s1, s2),
        last.outputs, aliases, (routing,),
        ("true" if ids["abi"]["scalar_dtype"] == "int64" else "false",),
    )


def _hc_super_block(graph, last, *, quantized):
    op = QMATMUL if quantized else MATMUL
    up_removed, (streams, crop, up, slice_scale, *mix_scale), _ = _hc_up_pre_mix(
        graph, last, op=op, activate=True)
    down = next((call for call in up_removed if call.op == SLICE and
                 graph.find(call.inputs[0], call, op)), None)
    if down:
        down = graph.find(down.inputs[0], down, op)
    else:
        down = next((graph.find(edge, call, op) for call in up_removed for edge in call.inputs
                     if graph.same(crop, edge) and graph.find(edge, call, op)), None)
    activation, weight = _decode_projection(graph, down, 8192, 260, quantized=quantized)
    norm = graph.find(activation, down, MUL)
    _require(norm and _shape(norm.output) == ("1", "4", "2048")
             and graph.same(norm.output, activation) and graph.same(norm.output, streams)
             and any(graph.find(edge, call, MUL) is norm and graph.same(edge, streams)
                     for call in up_removed for edge in call.inputs))
    retained = (down.output,)
    aliases = ()
    if quantized:
        norm_removed, norm_inputs, _ = _rms_norm_mul(graph, norm)
        # Publish the normalized value if the plan has additional consumers.
        if graph.users[norm.index] > 2 or graph.is_result(norm.output):
            retained += (norm.output,)
    else:
        norm_removed, norm_inputs, _, injected = _hc_post_inject_rms_norm(graph, norm)
        retained += (injected.output,)
        streams_in, branch, injection = norm_inputs[:3]
        # Injection finishes before either projection publishes its result.
        aliases = ((branch, last.output), (injection, down.output))
        if graph.same_address(streams_in, injected.output):
            aliases += ((streams_in, injected.output),)
    epsilon = next(call.attrs["epsilon"] for call in norm_removed if call.op == NORM)
    return SuperFusion(
        (*norm_removed, norm, down, *up_removed),
        (weight, up, slice_scale, *mix_scale, *norm_inputs),
        (*last.outputs, *retained), aliases, attributes=(repr(float(epsilon)), "true" if mix_scale else "false"),
    )


def _gdn_conv_recurrent_out(graph, last):
    qkv_out, weight = _decode_projection(graph, last, 4096, 2048, quantized=True)
    rec = graph.find(qkv_out, last, "nn.gdn_recurrent_core")
    _require(rec and len(rec.inputs) == 10 and len(rec.outputs) == 3
             and graph.same(qkv_out, rec.outputs[0]))
    conv = graph.find(rec.inputs[2], rec, "nn.gdn_convolution")
    _require(conv and len(conv.inputs) == 4 and len(conv.outputs) == 3
             and graph.same(rec.inputs[2], conv.outputs[0])
             and graph.same_view(rec.inputs[0], conv.outputs[1])
             and graph.same_view(rec.inputs[1], conv.outputs[2])
             and graph.same_view(conv.outputs[2], conv.inputs[2])
             and graph.same_view(rec.outputs[1], conv.outputs[1])
             and tuple(graph.readers_of(conv, conv.outputs[0])) == (rec.index,)
             and tuple(graph.readers_of(rec, rec.outputs[0])) == (last.index,))
    conv_next, rec_next = conv.outputs[1], rec.outputs[2]
    inputs = (*conv.inputs, *rec.inputs[:2], *rec.inputs[3:], weight)
    state_pairs = ((conv.inputs[1], conv_next), (rec.inputs[0], conv_next),
                   (conv.inputs[2], rec_next), (rec.inputs[1], rec_next))
    aliases = tuple((source, dest) for source, dest in state_pairs if graph.same_view(source, dest))
    return SuperFusion((conv, rec), inputs, (conv_next, rec_next, last.output), aliases,
                       (conv, rec), passthrough=(conv.outputs[2], rec.outputs[1]))


def _qsa_bf16_pair_cached(graph, last):
    x, query_weight = _decode_projection(graph, last, 2048, 512)
    cache = graph.calls.get(last.index - 1)
    _require(cache and cache.op == "nn.update_paged_attention_kv_cache"
             and len(cache.inputs) == 8 and len(cache.outputs) == 5
             and cache.attrs.get("cache_kind") == "key"
             and tuple(cache.attrs.get("layout", ("seq", "head", "dim"))) == ("seq", "head", "dim"))
    slots = cache.inputs[0]
    raw = graph.find(slots, cache, MATMUL)
    raw_x, raw_weight = _decode_projection(graph, raw, 2048, 128)
    _require((_shape(slots), tuple(slots["abi"]["scalar_lane_shape"]), _strides(slots)[-1:])
             in ((("1", "1", "16"), (8,), (8,)), (("1", "1", "128"), (), (1,)))
             and graph.same(slots, raw.output)
             and _same_source(graph, raw, raw_x, last, x)
             and all(graph.same(src, dst) for src, dst in zip(cache.inputs[1:6], cache.outputs, strict=True)))
    return SuperFusion((raw, cache), (x, raw_weight, query_weight, *cache.inputs[1:]),
                       (*last.outputs, *cache.outputs),
                       tuple(zip(cache.inputs[1:6], cache.outputs, strict=True)), (cache,))


_HC_SUPER_BLOCKS = (
    (partial(_hc_super_block, quantized=True), "attn_hc_pre_block"),
    (partial(_hc_super_block, quantized=False), "mlp_hc_pre_block"),
)


_HC_UP_PRE_MIX = tuple(
    (partial(_hc_up_pre_mix, op=op, activate=activate), f"hc_up_pre_mix_{encoding}")
    for op, encoding in ((QMATMUL, "q8"), (MATMUL, "bf16"))
    for activate in (True, False)
)


_MATCHERS = {
    ADD: ((_moe_super_block, "moe_super_block"), (_shared_moe_mlp_add_inject, "shared_moe_mlp_add_inject"),
          (_hc_post_inject_add, "hc_post_inject_add"), (_shared_moe_epilogue, "shared_moe_mlp_add_gate"),
          (_sigmoid_scale_add_dot, "sigmoid_scale_add_dot"),
          (_sigmoid_scale_add, "sigmoid_scale_add")),
    MUL: ((_hc_post_inject_rms_norm, "hc_post_inject_rms_norm"), (_rms_norm_mul, "rms_norm_mul"),
          *_HC_SUPER_BLOCKS, *_HC_UP_PRE_MIX, (_hc_pre_mix_reduce, "hc_pre_mix_reduce"),
          (_q8_gate_up_silu, "quantized_matmul_gate_up_silu"), (_silu_mul, "silu_mul")),
    SILU: ((_slice_scale_silu, "slice_scale_silu"),),
    SUM: ((_hc_projection, "hc_projection"), *_HC_SUPER_BLOCKS, *_HC_UP_PRE_MIX,
          (_hc_pre_mix_reduce, "hc_pre_mix_reduce")),
    MATMUL: ((_qsa_bf16_pair_cached, "qsa_bf16_pair_cached"),),
    QMATMUL: ((_gdn_conv_recurrent_out, "gdn_conv_recurrent_out"),
              (_rms_norm_mul_q8_hc_down, "rms_norm_mul_q8_hc_down"),
              (_shared_moe_mlp, "shared_moe_mlp")),
    ROPE: ((_query_view, "norm_rope"),),
    ROUTED_DOWN: ((_routed_moe_mlp, "routed_moe_mlp"),),
    ATTENTION: ((_attention_gate_view, "attention"),),
    ROUTING: ((_router_logits_top_k, "router_logits_top_k"),),
}


def _try_q8_pair(graph, last, result):
    for distance in (1, 3):
        first = graph.calls.get(last.index - distance)
        if first is None or first.name in result:
            continue
        try:
            return _q8_pair_statements(graph, first, last, staged=distance == 3)
        except NoMatchError:
            continue
    return {}


def _record_fusion(result, last, kernel, inputs, outputs, attributes, removed):
    result[last.name] = {"kernel": kernel, "operands": (inputs, outputs), "attributes": attributes}
    for call in removed:
        result[call.name] = {"kernel": "empty_operator", "operands": (), "attributes": []}


def fuse_calls(events, calls, binding, describe_kernel, *, compact_buffers=(), compact_formals=()):
    graph = Graph(events, calls, binding, compact_buffers, compact_formals)
    result = {}
    for last in reversed(tuple(graph.calls.values())):
        if last.name in result:
            continue
        if last.op == QMATMUL:
            result.update(_try_q8_pair(graph, last, result))
        for matcher, kernel in _MATCHERS.get(last.op, ()):
            try:
                match = matcher(graph, last)
                if isinstance(match, SuperFusion):
                    _require(all(call.name not in result for call in match.removed))
                    graph.validate_super(last, match)
                    attributes = [attr for site in match.attribute_calls
                                  for attr in describe_kernel(calls[site.name])["attributes"]]
                    _record_fusion(result, last, kernel, match.inputs, match.outputs,
                                   [*attributes, *match.attributes], match.removed)
                    break
                removed, inputs, in_place, *retained = match
                companion = retained[0] if retained else None
                post = companion if kernel == "hc_post_inject_rms_norm" else None
                normalized = companion if kernel == "rms_norm_mul_q8_hc_down" else None
                shared_branch = companion if kernel == "shared_moe_mlp_add_inject" else None
                _require(all(call.name not in result for call in removed))
                staging = in_place if kernel == "attention" else None
                if kernel == "hc_pre_mix_reduce" and graph.overlaps(inputs[1], last.output):
                    # An affine prefill plan can recycle the tail of the gate
                    # allocation for this output. A private scratch buffer
                    # keeps all gate reads ahead of the overlapping store.
                    gate = inputs[1]
                    _require(gate["runtime_argument"] == last.output["runtime_argument"]
                             and gate["abi"]["storage"] == last.output["abi"]["storage"] == "workspace"
                             and _physical(gate) != _physical(last.output)
                             and last.output["abi"].get("pool_byte_offset_linear"))
                    staging = gate
                    kernel = "hc_pre_mix_reduce_staged"
                redirect = _redirect_silu_up(graph, last, removed[0], inputs) if kernel == "silu_mul" else None
                if redirect:
                    index, target = redirect
                    projection = graph.calls[index]
                    _require(projection.name not in result)
                    inputs = (inputs[0], target)
                lane_zero = kernel.startswith(("hc_pre_mix_reduce", "hc_up_pre_mix_")) and in_place is not None
                graph.validate(removed, last, inputs, in_place, hc_post=kernel.startswith("hc_post_inject") or
                               shared_branch is not None, retained=post or normalized, staging=staging,
                               redirect=redirect, lane_zero=lane_zero, shared_branch=shared_branch)
            except NoMatchError:
                continue
            if redirect:
                redirected = describe_kernel(calls[projection.name])
                redirected["operands"] = (redirected["operands"][0], (target,))
                result[projection.name] = redirected
            attributes = []
            if kernel in {"rms_norm_mul", "hc_post_inject_rms_norm", "rms_norm_mul_q8_hc_down"}:
                norm = next(call for call in removed if call.op == NORM)
                attributes.append(repr(float(norm.attrs["epsilon"])))
            if kernel in {"norm_rope", "routed_moe_mlp", "attention", "router_logits_top_k"}:
                attributes.extend(describe_kernel(calls[last.name])["attributes"])
            if kernel == "attention" and staging is not None:
                attributes.append("true")
            if kernel in {"quantized_matmul_gate_up_silu", "shared_moe_mlp", "shared_moe_mlp_add_gate",
                          "shared_moe_mlp_add_inject"}:
                attributes.extend(['"Q8_0"', '"q8_0_rne_f32"'])
            if kernel.startswith("hc_up_pre_mix_"):
                attributes.append("true" if any(call.op == SILU for call in removed) else "false")
            outputs = (post.output, *last.outputs) if post else last.outputs
            outputs = (*outputs, normalized.output) if normalized else outputs
            _record_fusion(result, last, kernel, inputs, outputs, attributes, removed)
            break
    return result
