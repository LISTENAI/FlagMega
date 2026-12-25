# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable FP32 softmax over a materialized local axis."""

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.renderers.common import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.types.axis import normalize_axis


def softmax_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_type = _tensor_type(source["abi"])
    from flagmega.codegen.triton.layout.fusion import decode_fusion_attrs, softmax_program
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if Softmax.infer_type((Node("source", "builtin.var", (), input_type), ), attrs) != _tensor_type(result["abi"]):
        raise CodegenError("Softmax result ABI disagrees with its materialized axis contract.")
    axis = normalize_axis(attrs["axis"], len(source["abi"]["local_capacity_shape"]))
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=raw.get("corex_dynamic", False))
    return {
        **softmax_program(raw),
        **domain,
        "source": _pointer(source),
        "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
        "result": _pointer(result),
        "result_offset": emit_local_scalar_offset(result["abi"], domain["coordinates"]),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
