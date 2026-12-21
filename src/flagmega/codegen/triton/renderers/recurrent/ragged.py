# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one-owner ragged kernels to bufferized scalar storage."""

from math import prod

from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer, _static_shape, _triton_dtype
from flagmega.errors import CodegenError


def _input(raw, name, index=0):
    return _buffer(raw, "inputs", name, index)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _pointers(raw, names):
    return {name: _pointer(_input(raw, name)) for name in names}


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _dtype(buffer):
    return _triton_dtype(buffer["abi"]["scalar_dtype"])


def _gdn_state(raw, index):
    source = _input(raw, "state", index)
    outputs = next((parameter for parameter in raw["inputs"] if parameter["formal"] == "state_out"), {})
    target = _input(raw, "state_out", index) if outputs.get("buffers") else source
    return {
        "state": _pointer(source), "state_out": _pointer(target),
        "slots": _pointer(_input(raw, "state", 2)), "offsets": _pointer(_input(raw, "state", 3)),
        "slot_extent": _shape(source)[1],
    }


def ragged_gdn_convolution_call(raw):
    attrs = raw["semantic_attrs"]
    qkv = _input(raw, "qkv")
    channels = _shape(qkv)[1]
    history = attrs["conv_kernel_size"] - 1
    return {
        **_gdn_state(raw, 0), **_pointers(raw, ("qkv", "conv_weight")),
        "output": _pointer(_output(raw, "result_0")), "channels": channels, "history": history,
        "lanes": int(_input(raw, "state", 0)["abi"]["scalar_lane_count"]),
        "tile": 64, "tiles": (channels + 63) // 64, "dtype": _dtype(qkv),
        "round_products": attrs["round_products"], "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
    }


def ragged_gdn_recurrent_call(raw):
    attrs = raw["semantic_attrs"]
    encodings = tuple(attrs.get(f"{gate}_weight_encoding") for gate in ("a", "b"))
    if any(encoding not in (None, "Q4_0", "Q8_0", "Q4_K", "IQ4_XS") for encoding in encodings):
        raise CodegenError("Ragged GDN recurrent gate encoding is unsupported.")
    value_dim, key_dim = attrs["value_head_dim"], attrs["key_head_dim"]
    norm = _input(raw, "norm_weight")
    projection = _input(raw, "projection_input")
    z = _input(raw, "z")
    return {
        **_gdn_state(raw, 1),
        **_pointers(raw, ("qkv", "z", "projection_input", "a_weight", "b_weight", "a_log", "dt_bias", "norm_weight")),
        "output": _pointer(_output(raw, "result_0")), "key_heads": attrs["num_key_heads"],
        "value_heads": attrs["num_value_heads"], "key_dim": key_dim, "value_dim": value_dim,
        "key_tile": _next_power_of_two(key_dim), "value_tile": _next_power_of_two(value_dim),
        "projection_width": _shape(projection)[1],
        "projection_tile": min(128, _next_power_of_two(_shape(projection)[1])),
        "a_encoding": encodings[0], "b_encoding": encodings[1],
        "fast_gate": attrs.get("gate_math_mode") == "fast",
        "projection_dtype": _dtype(projection), "gate_dtype": _dtype(_input(raw, "b_weight")),
        "qkv_dtype": _dtype(_input(raw, "qkv")), "output_dtype": _dtype(z),
        "norm_per_head": prod(_shape(norm)) != value_dim,
        "epsilon": repr(attrs["epsilon"]), "qk_epsilon": repr(attrs["qk_norm_epsilon"]),
        "qk_norm_add": attrs["qk_norm_mode"] == "add",
        "tiled_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "round_qk": attrs["round_normalized_qk"], "round_beta": attrs["round_beta"],
        "round_core": attrs["round_core"], "preprojected": attrs.get("preprojected_gates", False),
        "sigmoid_output": attrs.get("output_gate", "silu") == "sigmoid",
    }


