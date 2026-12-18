# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Semantic contracts for IQ4 weights and Q8 activation records."""
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, DType, TupleType, tensor_type
from flagmega.ir.formats.iq4_xs_q8_1 import ABI as ABI
from flagmega.ir.formats.iq4_xs_q8_1 import INTERFACE as INTERFACE
from flagmega.ir.formats.iq4_xs_q8_1 import NUM as NUM
from flagmega.ir.formats.iq4_xs_q8_1 import NUMERICAL_PROFILE
from flagmega.ir.formats.iq4_xs_q8_1 import OPS as OPS
from flagmega.ir.formats.iq4_xs_q8_1 import PLAN as PLAN
from flagmega.ir.formats.iq4_xs_q8_1 import SCHEMA as SCHEMA
from flagmega.ir.ops.core import OpDefinition, attribute_parameter
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of


class Q8Contract(OpDefinition):
    graph_schema = attribute_parameter(default=SCHEMA)
    plan_hash = attribute_parameter(default=PLAN)
    numerical_profile = attribute_parameter(default=NUMERICAL_PROFILE)
    numerical_profile_hash = attribute_parameter(default=NUM)
    native_interface = attribute_parameter(default=INTERFACE)
    q8_abi = attribute_parameter(default=ABI)
    logical_k = attribute_parameter()
    padded_k = attribute_parameter()
    group_size = attribute_parameter(default=32)
    group_count = attribute_parameter()
    record_bytes = attribute_parameter(default=36)
    source_dtype = attribute_parameter()
    source_version_key = attribute_parameter()
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        a = super().normalize_attrs(attributes)
        frozen = dict(
            graph_schema=SCHEMA,
            plan_hash=PLAN,
            numerical_profile=NUMERICAL_PROFILE,
            numerical_profile_hash=NUM,
            native_interface=INTERFACE,
            q8_abi=ABI,
            group_size=32,
            record_bytes=36,
        )
        if any(a[k] != v for k, v in frozen.items()):
            raise IRSchemaError(f"Q8 semantic identity does not match {SCHEMA.rsplit('/', 1)[-1]}/{NUMERICAL_PROFILE}.")
        for k in ('logical_k','padded_k','group_count'):
            if type(a[k]) is not int or a[k] <= 0:
                raise IRSchemaError(f"Q8 {k} must be a positive integer.")
        if a["padded_k"] != 32 * ((a["logical_k"] + 31) // 32) or a["group_count"] * 32 != a["padded_k"]:
            raise IRSchemaError("Q8 K/Kp/G disagree.")
        if (
            a["source_dtype"] not in ("bfloat16", "float32")
            or not isinstance(a["source_version_key"], str)
            or not a["source_version_key"]
        ):
            raise IRSchemaError("Q8 needs explicit ready dtype and source version.")
        return a

class Q8Consumer(Q8Contract):
    weight_encoding = attribute_parameter(default='IQ4_XS')
    weight_block_n = attribute_parameter()
    weight_block_k = attribute_parameter()
    output_data_type = attribute_parameter()
    output_lanes = attribute_parameter(default=())
    logical_n = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        a = super().normalize_attrs(attributes)
        if a['weight_encoding'] != 'IQ4_XS' or a['logical_k'] % 256 or a['padded_k'] != a['logical_k']:
            raise IRSchemaError('Q8 consumer requires frozen IQ4_XS full K.')
        for k in ('logical_n','weight_block_n','weight_block_k'):
            if type(a[k]) is not int or a[k] <= 0:
                raise IRSchemaError(f'Invalid Q8 {k}.')
        if a['output_data_type'] not in ('bfloat16','float32'):
            raise IRSchemaError('Invalid Q8 result dtype.')
        lanes = tuple(a['output_lanes'])
        if cls.op_name != 'nn.iq4_xs_q8_1_interleaved_projection':
            if any(type(lane) is not int or lane <= 0 for lane in lanes) or a['logical_n'] % prod(lanes):
                raise IRSchemaError('Invalid Q8 output lanes.')
        else:
            feature_shape = a["feature_shape"]
            if (not isinstance(feature_shape, (list, tuple)) or len(feature_shape) != 2
                    or not all(type(v) is int for v in feature_shape)):
                raise IRSchemaError("Q8 interleaved feature_shape requires two integers (heads, width).")
            a["feature_shape"] = tuple(feature_shape)
            lanes = tuple(tuple(lane) for lane in lanes)
        a['output_lanes'] = lanes
        return a

    @classmethod
    def infer_type(cls, inputs, a):
        kinds = tuple(n.type for n in inputs)
        q8 = tensor_of(kinds[0])
        # Only the leading token axis may exceed one; weights, scales and the
        # per-row Q8 record stay frozen at the single-row contract.
        rows = q8.shape[0] if q8.rank == 3 else 1
        if q8 != tensor_type(DType.UINT8, (rows, a["group_count"], 36)):
            raise IRSchemaError("Q8 requires UINT8 scalar [T,G,36], no VectorType.")
        n, k = a["logical_n"], a["logical_k"]
        for w, s in zip(inputs[1::2], inputs[2::2], strict=True):
            if tensor_of(w.type) != tensor_type(DType.UINT8, (n, 136 * (k // 256))):
                raise IRSchemaError("Q8 IQ4 weight byte extent disagrees with explicit N/K.")
            if tensor_of(s.type) != tensor_type(
                DType.FLOAT32,
                (
                    (n + a["weight_block_n"] - 1) // a["weight_block_n"],
                    (k + a["weight_block_k"] - 1) // a["weight_block_k"],
                ),
            ):
                raise IRSchemaError("Q8 placeholder scale shape/type disagrees with logical N/K.")
        dtype = DType(a["output_data_type"])
        lanes = a["output_lanes"]
        if cls.op_name == "nn.iq4_xs_q8_1_interleaved_projection":
            heads, width = a["feature_shape"]
            if (heads < 1 or width < 8 or width % 8
                    or (a["field_count"], lanes, n, dtype) != (2, ((8,), (8,)), 2 * heads * width, DType.BFLOAT16)):
                raise IRSchemaError("Q8 interleaved needs two BF16 vec8 whole-head fields.")
            field = tensor_type(VectorType(dtype, (8,)), (rows, heads, width // 8))
            output = TupleType((field, field))
        else:
            if cls.op_name == 'nn.iq4_xs_q8_1_glu' and dtype != DType.BFLOAT16:
                raise IRSchemaError('Q8 GLU output must retain BF16.')
            output=tensor_type(VectorType(dtype,lanes) if lanes else dtype,(rows,n//prod(lanes)))
        if not any(isinstance(t,DistributedType) for t in kinds):
            return output
        if (
            not all(isinstance(t, DistributedType) and all_broadcast(t) for t in kinds)
            or len({t.placement for t in kinds}) != 1
        ):
            raise IRSchemaError("Single-chip Q8 requires complete broadcast operands; split K/half-head rejected.")
        return broadcast_ir_type(output,kinds[0].placement)

def bind_q8_attributes(cls):
    """Give each concrete OpDefinition its own schema descriptors."""
    from copy import copy

    from flagmega.ir.ops.core import ParameterInfo
    for base in reversed(cls.__mro__[1:]):
        for name,value in base.__dict__.items():
            if isinstance(value,ParameterInfo) and name not in cls.__dict__:
                parameter=copy(value)
                parameter.owner=None
                setattr(cls,name,parameter)
    return cls
