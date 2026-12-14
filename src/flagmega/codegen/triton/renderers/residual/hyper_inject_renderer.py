# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical buffer bindings for stream injection."""

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def hyper_inject_call(raw):
    from flagmega.codegen.triton.renderers.common import (
        _buffer,
        _next_power_of_two,
        _pointer,
        _scalar_last_axis_domain,
        _static_shape,
    )
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    streams, value, injection = (_buffer(raw, "inputs", name) for name in ("streams", "value", "injection"))
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    value_abi = value["abi"]
    tokens, gates = dense_row_abi(injection["abi"], "float32")
    value_tokens, width = _static_shape(value_abi, "logical_shape")
    width *= int(value_abi.get("scalar_lane_count", 1))
    source = _scalar_last_axis_domain(streams["abi"], "lane", owner="HyperInject streams", row_coordinate="token")
    output = _scalar_last_axis_domain(result_abi, "lane", owner="HyperInject output", row_coordinate="token")
    contribution = _scalar_last_axis_domain(value_abi, f"(global_lane % {width})", owner="HyperInject value",
                                            row_coordinate="token")
    if (tokens != value_tokens or width != contribution["capacity"]
            or source["capacity"] != output["capacity"] or source["global_scalar"] != output["global_scalar"]):
        raise CodegenError("HyperInject must use one replicated value row and matching stream/output owners.")
    tile = min(_next_power_of_two(output["capacity"]), int(raw["parameters"]["elements_per_program"]))
    return {
        **{name: _pointer(binding) for name, binding in
           (("streams", streams), ("value", value), ("injection", injection), ("result", result))},
        "tokens": tokens, "gates": gates, "width": width, "local_width": output["capacity"], "tile": tile,
        "global_lane": output["global_scalar"], "active": output["active"],
        "stream_offset": source["offset"], "value_offset": contribution["offset"], "result_offset": output["offset"],
        "writer_active": _canonical_writer_active(result_abi),
    }
