# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose a fused RMSNorm + RoPE as NormStats/NormApply and RoPE dataflow."""

from __future__ import annotations

from flagmega.ir import DType, IRModule, Node, tensor_type
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor
from flagmega.rules import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import decomposition_metadata, make_node


def _matches_rms_norm_rope(node: Node, module: IRModule) -> bool:
    if (
        node.op != "nn.rms_norm_rope"
        or node.attrs.get("value_window") is not None
        or getattr(scalar_tensor(module.node_map[node.inputs[0]].type).dtype, "lanes", ())
    ):
        return False
    attrs = node.attrs
    value_type = scalar_tensor(module.node_map[node.inputs[0]].type)
    cos_type = scalar_tensor(module.node_map[node.inputs[2]].type)
    rotary_dim = attrs.get("rotary_dim")
    expected_cos_dim = int(rotary_dim) if rotary_dim is not None else (
        value_type.shape[-1].fixed_value if value_type.shape[-1].is_fixed else None
    )
    if expected_cos_dim is not None:
        if not cos_type.shape[-1].is_fixed or cos_type.shape[-1].fixed_value != expected_cos_dim:
            return False
    elif cos_type.shape[-1] != value_type.shape[-1]:
        return False
    effective_input_dtype = (
        DType(attrs["input_round_dtype"]) if "input_round_dtype" in attrs else value_type.dtype
    )
    result_dtype = DType(attrs.get("output_dtype") or value_type.dtype)
    rope_dtype = DType(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result_dtype)
    if rope_dtype not in {DType.BFLOAT16, DType.FLOAT32}:
        return False
    if attrs.get("compute_profile") == "ggml_f32_v1" and (
        effective_input_dtype != DType.FLOAT32
        or rope_dtype != DType.FLOAT32
        or attrs.get("math_mode", "fast") != "fast"
    ):
        return False
    return not (
        effective_input_dtype != rope_dtype
        and (
            rope_dtype != DType.FLOAT32
            or effective_input_dtype not in {DType.BFLOAT16, DType.FLOAT16}
            or bool(attrs.get("round_before_scale", False))
            or attrs.get("compute_profile", "default") != "default"
        )
    )


def decompose_rms_norm_rope_rule() -> RewriteRule:
    """For targets without a whole-head ``nn.rms_norm_rope`` kernel."""

    def rewrite(source: Node, module: IRModule) -> RewriteResult:
        value, weight, cos, sin, *bias = (module.node_map[item] for item in source.inputs)
        attrs = source.attrs
        metadata = decomposition_metadata(source, "DecomposeRMSNormRoPE")
        prefix: list[Node] = []

        def emit(op, suffix, inputs, node_attrs):
            node = make_node(op, f"{source.id}.decomposed.{suffix}", inputs, node_attrs, metadata)
            prefix.append(node)
            return node

        def cast(node, dtype, suffix):
            if node.type.dtype == dtype:
                return node
            return emit("tensors.cast", suffix, (node,), {"dtype": dtype.value})

        result_dtype = DType(attrs.get("output_dtype") or value.type.dtype)
        rope_dtype = DType(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result_dtype)
        if "input_round_dtype" in attrs:
            value = cast(value, DType(attrs["input_round_dtype"]), "input")
        scale = cast(weight, DType.FLOAT32, "weight")
        affine_type = tensor_type("float32", scale.type.shape)
        if attrs.get("weight_bias", 0.0):
            offset = emit("builtin.splat_const", "scale_offset", (),
                          {"result_type": affine_type, "value": float(attrs["weight_bias"])})
            scale = emit("math.add", "scale", (scale, offset), {})
        offset = (cast(bias[0], DType.FLOAT32, "affine_bias") if bias else
                  emit("builtin.splat_const", "bias", (), {"result_type": affine_type, "value": 0.0}))
        profile = (
            {"compute_profile": attrs["compute_profile"]}
            if attrs.get("compute_profile", "default") != "default"
            else {}
        )
        math_mode = {"math_mode": attrs["math_mode"]} if attrs.get("math_mode") == "accurate" else {}
        input_dtype = (
            {"input_dtype": "float32"}
            if rope_dtype == DType.FLOAT32 and value.type.dtype != DType.FLOAT32 and not profile
            else {}
        )
        stats = emit("nn.norm_stats", "stats", (value,), {"axis": -1, "use_mean": False, **profile})
        norm = emit("nn.norm_apply", "norm", (value, stats, scale, offset),
                    {"axis": -1, "epsilon": float(attrs["epsilon"]), "use_mean": False,
                     "round_before_scale": attrs.get("round_before_scale", False),
                     "output_dtype": rope_dtype.value, **input_dtype, **math_mode, **profile})
        stages = [("nn.rope", "rope", (cos, sin), {"rotary_dim": attrs.get("rotary_dim")})]
        if rope_dtype != result_dtype:
            stages.append(("tensors.cast", "cast", (), {"dtype": result_dtype.value}))
        if attrs.get("output_lanes"):
            stages.append(("tensors.pack", "pack", (), {"lanes": tuple(attrs["output_lanes"]), "axis": -1}))
        current = norm
        for op, suffix, extra, node_attrs in stages[:-1]:
            current = emit(op, suffix, (current, *extra), node_attrs)
        op, _, extra, node_attrs = stages[-1]
        replacement = make_node(op, source.id, (current, *extra), node_attrs, metadata)
        if replacement.type != source.type:
            raise TypeError(f"DecomposeRMSNormRoPE changed the type of {source.id!r}.")
        return RewriteResult(replacement, tuple(prefix))

    return RewriteRule("DecomposeRMSNormRoPE", _matches_rms_norm_rope, rewrite)


__all__ = ["decompose_rms_norm_rope_rule"]
