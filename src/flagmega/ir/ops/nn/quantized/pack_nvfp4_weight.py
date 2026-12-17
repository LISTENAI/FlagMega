# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline weight-only NVFP4 packing with an implicit FP32 tensor scale."""

from functools import lru_cache

from flagmega.errors import EvaluationError, IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, get_definition, input_parameter, op_definition
from flagmega.ir.ops.nn.quantized.nvfp4 import quantize_activation
from flagmega.ir.type_pattern import is_tensor


NVFP4_BLOCK_K = 16
NVFP4_GLOBAL_SCALE = 2**-10


def nvfp4_weight_types(weight):
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // 2)), tensor_type(DType.UINT8, (n, k // NVFP4_BLOCK_K))


@lru_cache(maxsize=1)
def _error_table():
    import numpy as np

    bf16 = (np.arange(0x7F80, dtype=np.uint32) << 16).view(np.float32)
    fp8_codes = np.arange(127, dtype=np.int32)
    exponent = fp8_codes >> 3
    fraction = (fp8_codes & 7).astype(np.float32) / 8
    scales = np.where(exponent, np.ldexp(1 + fraction, exponent - 7), fraction * 2**-6)
    scales *= NVFP4_GLOBAL_SCALE
    magnitudes = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float32)
    midpoints = ((magnitudes[:-1] + magnitudes[1:]) / 2)[None, :] * scales[:, None]
    codes = np.zeros((len(scales), len(bf16)), dtype=np.uint8)
    for index, boundary in enumerate(midpoints.T):
        comparison = np.greater_equal if index % 2 else np.greater
        codes += comparison(bf16[None, :], boundary[:, None])
    codes[0] = 0
    with np.errstate(over="ignore"):
        errors = np.square(bf16[None, :] - magnitudes[codes] * scales[:, None])
    return scales, codes, errors


def _pack_min_error(weight, torch):
    import numpy as np

    n, k = weight.shape
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scale_codes = np.empty((n, k // NVFP4_BLOCK_K), dtype=np.uint8)
    scales, codes, errors = _error_table()
    rows = max(1, (1 << 18) // k)
    for first in range(0, n, rows):
        last = min(n, first + rows)
        raw = weight[first:last].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        raw = raw.reshape(last - first, -1, NVFP4_BLOCK_K)
        magnitude = raw & 0x7FFF
        max_bits = magnitude.max(axis=-1)
        if max_bits.max() >= 0x7F80:
            raise EvaluationError("PackNvfp4Weight requires finite weights for MSE scale fitting.")
        maximum = (max_bits.astype(np.uint32) << 16).view(np.float32)
        nominal = np.searchsorted(scales, maximum / 6).clip(0, 126)
        best = nominal.copy()
        loss = errors[best[..., None], magnitude].sum(axis=-1)
        # A nearby smaller scale may clip the largest value while improving the
        # whole block. Keep the best representable scale and round codes to even.
        for offset in (-7, -5, -3, -2, -1, 1, 2):
            trial = (nominal + offset).clip(0, 126)
            trial_loss = errors[trial[..., None], magnitude].sum(axis=-1)
            better = trial_loss < loss
            best = np.where(better, trial, best)
            loss = np.where(better, trial_loss, loss)
        selected = codes[best[..., None], magnitude] | (raw >> 15).astype(np.uint8) << 3
        packed[first:last] = (selected[..., ::2] | selected[..., 1::2] << 4).reshape(last - first, -1)
        scale_codes[first:last] = best
    return torch.from_numpy(packed).to(weight.device), torch.from_numpy(scale_codes).to(weight.device)


@op_definition("nn.pack_nvfp4_weight", namespace="nn", functional_name="pack_nvfp4_weight",
               display_name="NN.PackNvfp4Weight")
class PackNvfp4Weight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())
    scale_policy = attribute_parameter(default="amax")

    @classmethod
    def normalize_attrs(cls, attrs):
        result = super().normalize_attrs(attrs)
        if result["scale_policy"] == "amax":
            del result["scale_policy"]
        elif result["scale_policy"] != "mse":
            raise IRSchemaError("PackNvfp4Weight scale_policy must be amax or mse.")
        return result

    @classmethod
    def infer_type(cls, inputs, attrs):
        weight = cls.weight.type_of(inputs)
        if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
                or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
                or weight.shape[-1].fixed_value % NVFP4_BLOCK_K):
            raise IRSchemaError("PackNvfp4Weight requires a fixed BF16 matrix with complete groups of 16.")
        return TupleType(nvfp4_weight_types(weight))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackNvfp4Weight requires a constant weight source.", node_id=node.id)

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        weight = cls.weight.read(arguments)
        if node.attrs.get("scale_policy") == "mse":
            return _pack_min_error(weight, torch)
        n, k = weight.shape
        codes = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
        scales = torch.empty((n, k // NVFP4_BLOCK_K), dtype=torch.uint8, device=weight.device)
        amax = torch.full((), 2688.0 * NVFP4_GLOBAL_SCALE, dtype=torch.float32, device=weight.device)
        rows = max(1, (1 << 20) // k)
        for first in range(0, n, rows):
            last = min(n, first + rows)
            packed, block_scales, _ = quantize_activation(weight[first:last], amax)
            codes[first:last].copy_(packed)
            scales[first:last].copy_(block_scales)
        return codes, scales
