# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NumPy semantics of the routed SM120 stages, with explicit CUDA fast-math oracles."""

from functools import lru_cache

import numpy as np

from flagmega.errors import EvaluationError
from flagmega.ir.ops.nn.moe.routed_experts import (
    BLOCK_BYTES,
    ENCODING_IDS,
    STAGE_SLOT_BYTES,
    gather_extent,
)
from flagmega.ir.ops.nn.moe.routed_experts import ordered_combine as ordered_combine

_IQ4_CODES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int32)
_LANES = np.arange(32)
_F32_MIN_NORMAL = np.finfo(np.float32).tiny
_SCALE_RECIPROCAL = np.uint32(0x3C010204).view(np.float32)


def _ftz(x):
    return np.where(np.abs(x) < _F32_MIN_NORMAL, np.copysign(np.float32(0), x), x)


def _xor_sum(values, *, ftz=False):
    for shift in (16, 8, 4, 2, 1):
        values = np.add(values, values[..., _LANES ^ shift], dtype=np.float32)
        if ftz:
            values = _ftz(values)
    return values[..., 0]


def prepare_q8(values, reciprocal):
    """The CUDA input-sum profile. The oracle maps vector FP32 d to rcp.approx.ftz(d)."""
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] % 32 or not np.isfinite(x).all():
        raise EvaluationError("Q8_1 preparation requires finite FP32 rows of complete K32 groups.")
    groups = _ftz(x.reshape(x.shape[0], -1, 32))
    maximum = np.max(np.abs(groups), axis=-1)
    d = _ftz(maximum * _SCALE_RECIPROCAL)
    active = maximum != 0
    q = np.zeros_like(groups, dtype=np.int8)
    if np.any(active):
        if reciprocal is None or np.any(d[active] == 0):
            raise EvaluationError("Q8_1 nonzero groups require an in-domain pinned CUDA reciprocal.")
        r = np.asarray(reciprocal(d[active]), dtype=np.float32)
        if r.shape != d[active].shape or not np.isfinite(r).all():
            raise EvaluationError("Invalid pinned CUDA reciprocal result.")
        quotient = _ftz(groups[active] * r[:, None])
        magnitude = np.abs(quotient)
        exact = magnitude.astype(np.float64) + 0.5
        rounded = exact.astype(np.float32)
        toward_zero = np.where(rounded > exact, np.nextafter(rounded, np.float32(0)), rounded)
        integer = np.copysign(np.trunc(toward_zero), quotient)
        if not np.isfinite(integer).all() or np.any(np.abs(integer) > 127):
            raise EvaluationError("Q8_1 signed byte is outside the qualified domain.")
        q[active] = integer.astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore"):
        header = np.stack((d, _xor_sum(groups, ftz=True)), axis=-1).astype("<f2")
    if not np.isfinite(header).all():
        raise EvaluationError("Q8_1 requires finite FP16 headers.")
    return np.concatenate((header.view(np.uint8), q.view(np.uint8)), axis=-1)


def swiglu(gate_up, silu):
    if silu is None:
        raise EvaluationError("Routed SwiGLU requires the pinned CUDA fast FP32 SiLU oracle.")
    g, u = gate_up
    return _ftz(_ftz(np.asarray(silu(g), dtype=np.float32)) * _ftz(u))


def _half(data):
    return np.ascontiguousarray(data).view("<f2")[..., 0].astype(np.float32)


def decode_groups(rows, encoding, grid):
    """Return signed K32 codes, per-code integer scales, and FP32 block scales."""
    weights = np.asarray(rows, dtype=np.uint8)
    blocks = weights.reshape(*weights.shape[:-1], -1, BLOCK_BYTES[encoding])
    prefix = blocks.shape[:-1]
    group = np.arange(8)
    if encoding == "IQ3_S":
        if grid is None:
            raise EvaluationError("IQ3_S requires the pinned grid.")
        lut = np.ascontiguousarray(grid, dtype="<i4").view(np.uint8).reshape(512, 4)
        qs = blocks[..., 2:66].reshape(*prefix, 8, 8)
        qh = blocks[..., 66:74].astype(np.int32)
        indices = qs | (((qh[..., None] >> group) & 1) << 8)
        magnitudes = lut[indices].reshape(*prefix, 8, 32).astype(np.int32)
        signs = blocks[..., 74:106].reshape(*prefix, 8, 4)
        codes = np.where((signs[..., _LANES // 8] >> (_LANES % 8)) & 1, -magnitudes, magnitudes)
        scale_bytes = blocks[..., 106:110]
        scale = 1 + 2 * ((scale_bytes[..., group // 2] >> (4 * (group % 2))) & 15)
        delta = _half(blocks[..., :2])
    elif encoding == "IQ4_XS":
        qs = blocks[..., 8:136].reshape(*prefix, 8, 16)
        codes = _IQ4_CODES[np.concatenate((qs & 15, qs >> 4), axis=-1)]
        low = (blocks[..., 4:8][..., group // 2] >> (4 * (group % 2))) & 15
        high = blocks[..., 2].astype(np.int32) | (blocks[..., 3].astype(np.int32) << 8)
        scale = (low | (((high[..., None] >> (2 * group)) & 3) << 4)) - 32
        delta = _half(blocks[..., :2])
    else:
        g = group[:, None]
        low = (blocks[..., 64 * (g // 4) + 32 * (g % 2) + _LANES] >> (4 * ((g % 4) // 2))) & 15
        high = (blocks[..., 128 + 32 * (g // 4) + _LANES] >> (2 * (g % 4))) & 3
        codes = ((high << 4) | low) - 32
        scale = blocks[..., 192:208].view(np.int8)[..., 2 * g + _LANES // 16]
        delta = _half(blocks[..., 208:210])
        return codes, scale, delta
    return codes, scale[..., None], delta


def project_rows(weights, packets, encoding, grid=None):
    """Return the scaled INT32 group dots and the ABI's FP32 row reduction."""
    codes, scale, dw = decode_groups(weights, encoding, grid)
    q = np.asarray(packets, dtype=np.uint8).reshape(-1, 8, 36)
    dx = _half(q[..., :2])
    x = q[..., 4:].view(np.int8)
    integer = np.sum(codes * x * scale, axis=-1, dtype=np.int32)
    values = ((dw[..., None] * dx) * integer.astype(np.float32)).reshape(weights.shape[0], -1)
    lanes = np.zeros((weights.shape[0], 32), dtype=np.float32)
    initial = values[:, :32]
    lanes[:, :initial.shape[1]] = initial
    for start in range(32, values.shape[1], 32):
        groups = values[:, start:start + 32]
        lanes[:, :groups.shape[1]] += groups
    return integer, _xor_sum(lanes)


def validate_ids(ids, num_experts):
    ids = np.asarray(ids).reshape(-1)
    if (np.any(ids < 0) or np.any(ids >= num_experts) or len(np.unique(ids)) != ids.size):
        raise EvaluationError(f"Routed expert IDs must be distinct and in [0, {num_experts}).")
    return ids


def _routes(layer, descriptors, offsets, ids, slot, expected_extent=None):
    desc = descriptors[layer]
    extent = int(desc[1])
    if (desc[0] not in (1, 2) or not 0 < extent <= slot or extent % 4
            or expected_extent is not None and extent != expected_extent):
        raise EvaluationError("Invalid routed expert layer descriptor.")
    for rank, expert in enumerate(validate_ids(ids, offsets.shape[1])):
        resident, cold = offsets[layer, expert]
        if resident >= 0 and cold == -1:
            if resident + extent > desc[3]:
                raise EvaluationError("Resident expert exceeds its layer window.")
            yield rank, True, int(desc[2]) + int(resident)
        elif resident == -1 and cold >= 0:
            if cold + extent > desc[5]:
                raise EvaluationError("Cold expert exceeds its layer window.")
            yield rank, False, int(desc[4]) + int(cold)
        else:
            raise EvaluationError("Expert tier pair requires one valid offset and one -1 sentinel.")


def _span(arena, offset, extent):
    if offset < 0 or offset + extent > len(arena):
        raise EvaluationError("Expert span is outside its root.")
    return arena[offset:offset + extent]


def gather(cold, descriptors, offsets, ids, layer, *, stage_slot_bytes=STAGE_SLOT_BYTES, expected_extent=None):
    extent = int(descriptors[layer, 1])
    stage = np.empty(ids.size * stage_slot_bytes, dtype=np.uint8)
    for rank, hit, source in _routes(layer, descriptors, offsets, ids, stage_slot_bytes, expected_extent):
        if not hit:
            _span(stage, rank * stage_slot_bytes, extent)[:] = _span(cold, source, extent)
    return stage


def project(resident, stage, descriptors, offsets, ids, packets, layer, *, gate_up, encoding, rows, grid=None):
    k = packets.shape[1] * 32
    planes = (0, 1) if gate_up else (2,)
    stride = (k // 256) * BLOCK_BYTES[encoding]
    result = np.empty((len(planes), ids.size, rows), dtype=np.float32)
    slot = len(stage) // ids.size
    extent = int(descriptors[layer, 1])
    for rank, hit, source in _routes(layer, descriptors, offsets, ids, slot):
        arena, start = (resident, source) if hit else (stage, rank * slot)
        for i, plane in enumerate(planes):
            offset, size, row_bytes, fmt = map(int, descriptors[layer, 6 + 4 * plane:10 + 4 * plane])
            if ((size, row_bytes, fmt) != (rows * stride, stride, ENCODING_IDS[encoding])
                    or offset < 0 or offset + size > extent):
                raise EvaluationError("Projection encoding or shape disagrees with the layer descriptor.")
            weights = _span(arena, start + offset, size).reshape(rows, stride)
            _, result[i, rank] = project_rows(weights, packets[0 if gate_up else rank], encoding, grid)
    return result if gate_up else result[0]


def project_nvfp4(resident, stage, descriptors, offsets, ids, activation, layer, *, gate_up, rows,
                  preactivated=False):
    from flagmega.ir.bufferization.memory_pool import NVFP4_ENCODING_ID, NVFP4_GROUP_SIZE, NVFP4ExpertLayout
    from flagmega.ir.formats.host_fp8 import _e4m3fn_values

    width = activation.shape[-1]
    planes = (0, 1) if gate_up else (2,)
    row_bytes = width // 2
    code_bytes = rows * row_bytes
    scale_bytes = rows * (width // NVFP4_GROUP_SIZE)
    component_bytes = NVFP4ExpertLayout.component_bytes(rows, width)
    size = int(descriptors[layer, 1])
    if descriptors[layer, 0] != 2:
        raise EvaluationError("NVFP4 projection requires a ModelOpt layer descriptor.")
    result = np.empty((len(planes), ids.size, rows), dtype=np.float32)
    slot = len(stage) // ids.size
    magnitudes = np.asarray((0, 0.5, 1, 1.5, 2, 3, 4, 6), dtype=np.float32)
    for rank, hit, source in _routes(layer, descriptors, offsets, ids, slot):
        arena, start = (resident, source) if hit else (stage, rank * slot)
        for i, plane in enumerate(planes):
            offset, nbytes, stride, fmt = map(int, descriptors[layer, 6 + 4 * plane:10 + 4 * plane])
            if ((nbytes, stride, fmt) != (component_bytes, row_bytes, NVFP4_ENCODING_ID)
                    or offset < 0 or nbytes > size - offset):
                raise EvaluationError("NVFP4 component differs from its projection geometry.")
            raw = _span(arena, start + offset, nbytes)
            codes = raw[:code_bytes].reshape(rows, row_bytes)
            nibbles = np.stack((codes & 15, codes >> 4), axis=-1).reshape(rows, width)
            decoded = np.where(nibbles & 8, -1.0, 1.0).astype(np.float32) * magnitudes[nibbles & 7]
            scales = _e4m3fn_values()[raw[code_bytes:code_bytes + scale_bytes]].reshape(rows, -1)
            global_scale, = raw[code_bytes + scale_bytes:code_bytes + scale_bytes + 4].view("<f4")
            weights = decoded * np.repeat(scales, NVFP4_GROUP_SIZE, axis=1) * global_scale
            x = activation[0] if gate_up else activation[0, rank]
            if not gate_up and activation.shape[0] == 2:
                x = x / (1.0 + np.exp(-x)) * activation[1, rank]
            result[i, rank] = (weights * x).sum(axis=1)
    if gate_up and preactivated:
        gate, up = result
        return (gate / (1.0 + np.exp(-gate)) * up)[None, ...]
    return result if gate_up else result[0]


@lru_cache(maxsize=2)
def _cuda_primitive(name):
    from torch.cuda.jiterator import _create_jit_fn

    body = 'asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(out) : "f"(x));' if name == "reciprocal" else r"""
        float arg, exp2, den;
        asm("mul.rn.ftz.f32 %0,%1,0fBFB8AA3B;" : "=f"(arg) : "f"(x));
        asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(exp2) : "f"(arg));
        asm("add.rn.ftz.f32 %0,%1,0f3F800000;" : "=f"(den) : "f"(exp2));
        asm("div.approx.ftz.f32 %0,%1,%2;" : "=f"(out) : "f"(x), "f"(den));
        """
    return _create_jit_fn(f"template<typename T> T flagmega_routed_{name}(T value) {{ "
                          f"float x = (float)value, out; {body} return (T)out; }}")


def _evaluate_cuda_primitive(context, name, values):
    cuda = context.torch.cuda
    if not cuda.is_available() or cuda.get_device_capability() != (12, 0):
        raise EvaluationError("Routed fast FP32 evaluation requires SM120 or an explicit pinned CUDA oracle.")
    device_values = context.torch.from_numpy(np.ascontiguousarray(values)).to("cuda")
    return _cuda_primitive(name)(device_values).cpu().numpy()


def evaluate(node, arguments, context):
    stage = node.op.removeprefix("nn.routed_experts_")
    bf16_parts = stage == "combine" and getattr(arguments[0], "dtype", None) == context.torch.bfloat16
    if bf16_parts:
        arguments = (arguments[0].float(), *arguments[1:])
    args = tuple(x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x) for x in arguments)
    reciprocal = getattr(context, "routed_q8_rcp_approx_ftz", None)
    if reciprocal is None:
        def reciprocal(values):
            return _evaluate_cuda_primitive(context, "reciprocal", values)
    layer = node.attrs.get("layer_id")
    if stage == "hidden_q8":
        result = prepare_q8(args[0], reciprocal)
    elif stage == "swiglu_q8":
        silu = getattr(context, "routed_cuda_silu", None)
        if silu is None:
            def silu(values):
                return _evaluate_cuda_primitive(context, "silu", values)
        result = prepare_q8(swiglu(args[0], silu), reciprocal)
    elif stage == "gather":
        slot = node.attrs.get("stage_slot_bytes", STAGE_SLOT_BYTES)
        extent = gather_extent(node.attrs) if node.attrs.get("gate_weight_encoding") is not None else None
        result = gather(*args, layer, stage_slot_bytes=slot, expected_extent=extent)
    elif stage == "combine":
        result = ordered_combine(*args, zero_start=bf16_parts)
    elif stage in ("nvfp4_gate_up", "nvfp4_down"):
        gate_up = stage == "nvfp4_gate_up"
        rows = node.attrs["intermediate_dim" if gate_up else "hidden_dim"]
        result = project_nvfp4(*args, layer, gate_up=gate_up, rows=rows,
                               preactivated=node.attrs.get("preactivated", False))
    else:
        gate_up = stage == "gate_up"
        encoding = node.attrs["gate_weight_encoding" if gate_up else "down_weight_encoding"]
        rows = node.attrs.get("intermediate_dim", 512) if gate_up else node.attrs.get("hidden_dim", 2048)
        result = project(*args[:6], layer, gate_up=gate_up, encoding=encoding, rows=rows,
                         grid=args[6] if gate_up else None)
    return context.torch.from_numpy(result)
