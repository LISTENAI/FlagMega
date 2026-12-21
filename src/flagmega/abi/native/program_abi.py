# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Closed native serial program ABI; shared by codegen and ctypes runtime."""
import ctypes
import enum
import hashlib
import json
import struct

from flagmega.errors import RuntimeContractError
from flagmega.ir.types.dim_expr import Dimension, dim_min, dim_select

PROGRAM_SCHEMA = 'flagmega.cpp-programs/v1'
ABI_VERSION = 3


class ArgTag(enum.IntEnum):
    POINTER = 1
    BOOL = 2
    I32 = 3
    U32 = 4
    I64 = 5
    U64 = 6
    F32 = 7


SCALAR_TAGS = {'bool': ArgTag.BOOL, 'int32': ArgTag.I32, 'uint32': ArgTag.U32,
               'int64': ArgTag.I64, 'uint64': ArgTag.U64, 'float32': ArgTag.F32}
C_TYPES = {ArgTag.POINTER: 'void *', ArgTag.BOOL: 'bool', ArgTag.I32: 'int32_t',
           ArgTag.U32: 'uint32_t', ArgTag.I64: 'int64_t', ArgTag.U64: 'uint64_t', ArgTag.F32: 'float'}


class ArgSlot(ctypes.Structure):
    _fields_ = [('tag', ctypes.c_uint32), ('reserved', ctypes.c_uint32), ('payload', ctypes.c_uint64)]


class ResourceRecord(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        'version', 'record_bytes', 'entry_id', 'device', 'cc_major', 'cc_minor',
        'sm_count', 'warp_size', 'registers_per_thread', 'max_threads_per_block',
        'block_threads', 'resident_blocks_per_sm', 'cooperative_supported', 'reserved')]
    _fields_ += [(name, ctypes.c_uint64) for name in ('static_shared_bytes', 'dynamic_shared_bytes', 'local_bytes')]


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def slot(tag, value):
    """No tensor conversion or device scalar reads; exact closed scalar domain."""
    tag = ArgTag(tag)
    if tag == ArgTag.BOOL:
        if type(value) is not bool:
            raise RuntimeContractError('Native BOOL requires a Python bool.')
        bits = int(value)
    elif tag == ArgTag.F32:
        if type(value) is not float:
            raise RuntimeContractError('Native F32 requires a Python float.')
        try:
            bits = struct.unpack('<I', struct.pack('<f', value))[0]
        except (OverflowError, struct.error) as error:
            raise RuntimeContractError('Native F32 is out of range.') from error
    else:
        if type(value) is not int:
            raise RuntimeContractError('Native integer/pointer requires a Python int.')
        signed = tag in (ArgTag.I32, ArgTag.I64)
        width = 32 if tag in (ArgTag.I32, ArgTag.U32) else 64
        if not (-(1 << (width-1)) if signed else 0) <= value < (1 << (width-1) if signed else 1 << width):
            raise RuntimeContractError('Native argument is out of range.')
        bits = value & ((1 << width)-1)
    return ArgSlot(int(tag), 0, bits)


def runtime_dimension_formal(name, bounds):
    """Transport dimensions in signed host slots and narrow at the device boundary."""
    low, high = bounds
    return dict(name=name, tag=int(ArgTag.I64), c_type="int32_t", pointer=False,
                runtime_dim_bounds=[max(0, low or 0), min(high if high is not None else 2**31 - 1, 2**31 - 1)])


def external_span_expression(edge, itemsize):
    """Describe the addressable bytes of a compact runtime view in scalar bytes."""
    shape = tuple(Dimension.from_data(axis) for axis in edge["logical_shape"])
    if not any(not axis.is_fixed for axis in shape):
        return None
    span = (1 + sum((size - 1) * stride for size, stride in zip(shape, edge["strides"], strict=True))) * itemsize
    if any(axis.minimum is None or axis.minimum == 0 for axis in shape):
        span = dim_select(dim_min(*shape), 0, 0, span)
    return span.to_data()


def runtime_dimension_values(values, signature):
    """Decode the declared dimension slots for native preflight and view spans."""
    result = {}
    for value, formal in zip(values, signature, strict=True):
        if "runtime_dim_bounds" in formal:
            low, high = formal["runtime_dim_bounds"]
            if not low <= value <= high:
                raise RuntimeContractError(f"Native runtime dimension {formal['name']!r} is outside [{low}, {high}].")
            result[formal["name"].removeprefix("dim_")] = value
    return result


def validate_slots(slots, signature):
    if len(slots) != len(signature):
        raise RuntimeContractError('Native argument count mismatch.')
    for value, formal in zip(slots, signature, strict=True):
        if value.reserved or value.tag != formal['tag']:
            raise RuntimeContractError('Native argument tag/reserved mismatch.')
        if (value.tag == ArgTag.BOOL and value.payload > 1 or
                value.tag in (ArgTag.I32, ArgTag.U32, ArgTag.F32) and value.payload >> 32):
            raise RuntimeContractError('Native argument has noncanonical payload bits.')
    if any("runtime_dim_bounds" in formal for formal in signature):
        runtime_dimension_values((ctypes.c_int64(value.payload).value for value in slots), signature)


assert ctypes.sizeof(ArgSlot) == 16
assert ctypes.sizeof(ResourceRecord) == 80


COUNTER_EPOCH_ABI_VERSION = 1


class ProgramRow(ctypes.Structure):
    _fields_ = [('args', ctypes.POINTER(ArgSlot)), ('arg_count', ctypes.c_uint32),
                ('reserved', ctypes.c_uint32)]


class PlanStage(enum.IntEnum):
    PREVALIDATE = 1
    RESET = 2
    LAUNCH = 3
    COMPLETE = 4


class PlanResult(ctypes.Structure):
    _fields_ = [('version', ctypes.c_uint32), ('record_bytes', ctypes.c_uint32),
                ('ordinal', ctypes.c_uint32), ('stage', ctypes.c_uint32),
                ('status', ctypes.c_int32), ('submitted', ctypes.c_uint32),
                ('reserved0', ctypes.c_uint32), ('reserved1', ctypes.c_uint32)]


assert ctypes.sizeof(ProgramRow) == 16
assert ctypes.sizeof(PlanResult) == 32


CPP_RENDERER_VERSION = "flagmega-cpp-renderer/v3"

CPP_PACKAGE_DESCRIPTOR_SCHEMA = "flagmega.cpp-package-descriptor/v1"
