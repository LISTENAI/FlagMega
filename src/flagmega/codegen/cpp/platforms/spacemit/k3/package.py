# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 runner ABI."""

import json
from dataclasses import asdict
from math import prod

from flagmega.abi.native.program_abi import CPP_PACKAGE_DESCRIPTOR_SCHEMA, runtime_dimension_formal
from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.codegen.cpp.expressions import cpp_scalar_type, translate
from flagmega.codegen.cpp.platforms.spacemit.k3.fusions import fuse_calls
from flagmega.errors import CodegenError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.schemas.shape_bucket import BINDING_KEY

TARGET = "spacemit-k3"
LIBRARY_NAME = "libflagmega_generated.so"
RUNNER_SCHEMA_V1 = "flagmega.spacemit-k3-runner/v1"
RUNNER_SCHEMA = "flagmega.spacemit-k3-runner/v2"
RUNNER_TEMPLATE = "entrypoints/platforms/spacemit/k3/launch.cpp.jinja"

_OPERATIONS = {
    "math.add": ("add", ()),
    "math.block_scaled_matmul": ("quantized_matmul", ("weight_encoding", "activation_quantization")),
    "math.matmul": ("matmul", ("transpose_a", "transpose_b")),
    "math.mul": ("mul", ()),
    "math.reduce_sum": ("reduce_sum", ("axes",)),
    "math.sigmoid": ("sigmoid", ()),
    "math.silu": ("silu", ()),
    "nn.dsa_paged_attention_gated": ("attention", ("scale",)),
    "nn.embedding": ("embedding", ("weight_encoding",)),
    "nn.gdn_convolution": ("gdn_convolution", ("conv_kernel_size", "accumulation_order")),
    "nn.gdn_recurrent_core": ("gdn_recurrent", (
        "num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim", "qk_norm_epsilon",
        "epsilon", "value_head_order", "output_gate", "qk_norm_mode", "preprojected_gates",
    )),
    "nn.greedy_sample": ("greedy", ()),
    "nn.norm_apply": ("norm_apply", ("axis", "epsilon", "use_mean")),
    "nn.norm_stats": ("norm_stats", ("axis", "use_mean")),
    "nn.ple_gate": ("ple_gate", ()),
    "nn.ple_gated_norm": ("ple_gated_norm", ("epsilon",)),
    "nn.ple_grouped_gate": ("ple_grouped_gate", ("key_epsilon", "query_epsilon", "dot_scale")),
    "nn.ple_short_conv": ("ple_short_conv", ("dilation",)),
    "nn.qsa_indexer": ("qsa", ("compress_ratio", "token_budget", "rotary_dim", "theta", "epsilon")),
    "nn.rms_norm_rope": ("norm_rope", ("epsilon", "rotary_dim", "weight_bias")),
    "nn.rotary_embedding": ("rotary", ("head_dim", "theta", "attention_scaling")),
    "nn.routed_bank_down": ("routed_down", ("weight_encoding", "activation_quantization")),
    "nn.routed_bank_gate_up": ("routed_gate_up", ("weight_encoding", "activation_quantization")),
    "nn.staged_routing": ("routing", ("k", "scaling", "scoring", "normalize")),
    "nn.update_paged_attention_kv_cache": ("cache_update", ("cache_kind",)),
    "tensors.broadcast_to": ("broadcast", ()),
    "tensors.concat": ("concat", ("axis",)),
    "tensors.slice": ("slice", ("axes", "starts", "steps")),
    "tensors.cast": ("broadcast", ()),
}
_PACKED_OP_CANONICAL = {
    "spacemit_k3.packed_matmul": ("math.matmul", (1,)),
    "spacemit_k3.packed_block_scaled_matmul": ("math.block_scaled_matmul", (1,)),
    "spacemit_k3.packed_routed_bank_gate_up": ("nn.routed_bank_gate_up", (2, 3)),
    "spacemit_k3.packed_routed_bank_down": ("nn.routed_bank_down", (2,)),
    "spacemit_k3.packed_gdn_convolution": ("nn.gdn_convolution", (2,)),
}
_PANEL_KIND_CPP = {
    "q4_panel_v2": "Direct",
    "q8_panel_v2": "Direct",
    "q8_panel_v2_tail": "Q8Tail",
    "bf16_ime2": "Bf16Ime2",
    "bf16_ime2_dual_q8": "Bf16Ime2",
    "bf16_outer": "Bf16Outer",
    "bf16_panel_v2": "Direct",
    "f32_panel": "Direct",
    "dense_q8": "DenseQ8",
    "dense_q8_tail": "DenseQ8Tail",
    "gdn_conv": "Direct",
}
_DEFAULTS = {
    "activation_quantization": "", "weight_encoding": "", "weight_bias": 0.0,
    "preprojected_gates": False,
}
_DTYPES = {
    "float32": "f32", "bfloat16": "bf16", "float16": "f16", "int32": "i32",
    "int64": "i64", "uint8": "u8", "bool": "boolean",
}


def _dense_strides(shape):
    stride = 1
    strides = []
    for extent in reversed(shape):
        strides.insert(0, stride)
        stride *= int(extent)
    return strides


def _normalize_packed_call(call):
    """Map spacemit_k3.packed_* calls to their canonical op + logical weight ABI for fusion."""
    op = call["semantic_op"]
    mapping = _PACKED_OP_CANONICAL.get(op)
    if mapping is None:
        return call
    canonical_op, weight_indices = mapping
    attrs = dict(call["semantic_attrs"])
    panel_kind = attrs["panel_kind"]
    logical_shape = attrs.get("weight_shape")
    logical_dtype = attrs.get("weight_dtype")
    if logical_dtype is None:
        logical_dtype = "float32" if canonical_op == "nn.gdn_convolution" else "uint8"
    inputs = list(call["inputs"])
    for idx in weight_indices:
        param = dict(inputs[idx])
        buffers = []
        for edge in param["buffers"]:
            abi = dict(edge["abi"], panel_kind=panel_kind)
            if logical_shape is not None:
                shape_ints = [int(d) for d in logical_shape]
                abi.update(
                    active_shape_expressions=[str(d) for d in shape_ints],
                    scalar_storage_strides=_dense_strides(shape_ints),
                    scalar_lane_shape=[],
                    scalar_dtype=logical_dtype,
                )
            buffers.append({**edge, "abi": abi})
        param["buffers"] = buffers
        inputs[idx] = param
    return {**call, "semantic_op": canonical_op, "semantic_attrs": attrs, "inputs": inputs}


def runner_layout(module, descriptor, plan):
    binding = descriptor["runtime_binding"]
    arguments = []
    entry = module.function_map[module.entry]
    roles = {"parameter": entry.parameters, "result": entry.outputs}
    for argument in binding["arguments"]:
        buffer = plan.buffer_map[argument["buffer"]]
        arguments.append({
            **argument, "value_index": roles[argument["role"]].index(argument["value"]),
            "dtype": buffer.dtype.value, "nbytes": buffer.mem_span.nbytes,
            "alignment": max(8, buffer.alignment), "shape": list(buffer.shape), "strides": list(buffer.strides),
        })
    for pool in binding["pools"]:
        if pool.get("chip_sharded") or pool.get("scope_count", 1) != 1 or pool.get("expert_bank"):
            raise CodegenError("SpacemiT K3 requires a single local allocation per memory pool.")
        arguments.append({"role": "pool", "alignment": plan.alignment, **pool})
    return {
        "schema": RUNNER_SCHEMA,
        "arguments": arguments,
        "operators": descriptor["operators"],
        "runtime_dimensions": descriptor["native_runtime_dimensions"],
    }


def _uniform_splats(module, plan):
    """Map readonly physical buffer IDs whose recipe is a pure scalar splat to its float expression."""
    recipes = {out: recipe for recipe in module.constant_recipes for out in recipe.outputs}
    splats = {}
    for buffer in plan.buffers:
        if buffer.storage != "rdata" or buffer.weight_key not in recipes:
            continue
        recipe = recipes[buffer.weight_key]
        node = recipe.node_map[buffer.weight_key]
        while len(node.inputs) == 1 and node.op in {"distributed.sharded_view", "tensors.reshape", "tensors.cast"}:
            node = recipe.node_map[node.inputs[0]]
        if node.op == "builtin.splat_const":
            splats[buffer.physical_id] = f"float({float(node.attrs['value'])!r})"
    return splats


def describe(module, abi, config):
    launch = abi.package_plan["launch"]
    if abi.cooperative_grid or tuple(launch["grid"]) != (1, 1, 1) or config.block_threads not in (None, 1):
        raise CodegenError("SpacemiT K3 requires a serial single-owner call graph.")
    if abi.package_plan.get("programs"):
        raise CodegenError("SpacemiT K3 cannot lower a partitioned device program plan.", stage=module.stage)
    data = abi.to_data()
    bindings = data["runtime_bindings"]
    root = bindings[abi.entry]
    dimensions = runtime_dimension_arguments(root)
    operators = []
    _operators(bindings, abi.entry, (), operators)
    plan = verify_buffer_plan(module)
    referenced_buffers = {plan.buffer_map[value["buffer"]].physical_id for value in root["values"]}
    readonly_splats = _uniform_splats(module, plan)
    names = (*abi.reachable_functions, abi.entry)
    token_range = module.metadata.get(BINDING_KEY, {}).get("ranges", {}).get("tokens", (1, 1))
    functions = [
        _function(name, bindings, dimensions, referenced_buffers, readonly_splats,
                  admits_decode=token_range[0] <= 1 <= token_range[1])
        for name in names
    ]
    descriptor = {
        "schema": CPP_PACKAGE_DESCRIPTOR_SCHEMA,
        "platform": "spacemit",
        "target_architecture": "k3",
        "symbol": abi.launch_contract["entry"],
        "grid": list(launch["grid"]),
        "num_warps": 1,
        "block_threads": 1,
        "warp_size": 1,
        "launch_admission": "native-k3/v1",
        "runtime_binding": root,
        "signature_arguments": [*root["signature"], *dimensions.values()],
        "dynamic_argument_indices": [
            *range(len(root["arguments"])), *range(len(root["signature"]), len(root["signature"]) + len(dimensions)),
        ],
        "native_runtime_dimensions": [
            runtime_dimension_formal(name, root["dim_bounds"][symbol]) for symbol, name in dimensions.items()
        ],
        "cpp_codegen_config": asdict(config),
        "entry_template": RUNNER_TEMPLATE,
        "entry_function": abi.entry,
        "device_functions": functions,
        "operators": operators,
    }
    descriptor["native_runner"] = runner_layout(module, descriptor, plan)
    return descriptor


def _operators(bindings, name, path, result):
    abi = bindings[name]["call_abi"]
    calls = {call["call"]: call for call in abi["kernel_calls"]}
    for event in abi["events"]:
        site = (*path, event["call"])
        if event["kind"] == "function_call":
            _operators(bindings, event["callee"], site, result)
        else:
            call = calls[event["call"]]
            canonical = _PACKED_OP_CANONICAL.get(call["semantic_op"])
            op = canonical[0] if canonical is not None else call["semantic_op"]
            result.append({"call": "/".join(site), "op": op, "kernel": call["implementation"]})


# Decode kernels with collective dispatch and synchronized serial phases.
# Nested frames inherit the eligibility of every callee.
_A100_TEAM_KERNELS = {
    "add", "attention", "attn_hc_pre_block", "broadcast", "cache_update", "concat", "embedding", "empty_operator",
    "gdn_convolution", "gdn_conv_recurrent_out", "gdn_recurrent", "greedy", "hc_post_inject_add",
    "hc_post_inject_rms_norm", "hc_pre_mix_reduce",
    "hc_pre_mix_reduce_staged", "hc_projection", "hc_up_pre_mix_bf16", "hc_up_pre_mix_q8",
    "matmul", "mlp_hc_pre_block", "moe_super_block", "mul", "norm_apply", "norm_rope",
    "norm_stats", "ple_gate", "ple_gated_norm", "ple_grouped_gate", "ple_short_conv", "qsa", "qsa_bf16_pair_cached",
    "quantized_matmul", "quantized_matmul_gate_up_silu", "quantized_matmul_pair", "shared_moe_mlp",
    "quantized_matmul_pair_finish", "quantized_matmul_pair_staged", "reduce_sum", "rms_norm_mul",
    "rms_norm_mul_q8_hc_down",
    "rotary", "routed_down", "routed_gate_up", "routed_moe_mlp", "router_logits_top_k", "routing",
    "shared_moe_mlp_add_gate", "shared_moe_mlp_add_inject", "sigmoid",
    "sigmoid_scale_add", "sigmoid_scale_add_dot", "silu", "silu_mul", "slice", "slice_scale_silu",
}


def _rms_affine_start(kernel, attributes):
    if kernel in {"attn_hc_pre_block", "mlp_hc_pre_block"}:
        # A mix scale is an optional leading operand before the norm inputs.
        return (5 if kernel == "attn_hc_pre_block" else 9) + (attributes[1] == "true")
    return {"rms_norm_mul": 2, "hc_post_inject_rms_norm": 6, "rms_norm_mul_q8_hc_down": 3}.get(kernel)


def _function(name, bindings, dimensions, referenced_buffers=None, readonly_splats=None, *,
              admits_decode=True, compact_buffers=(), compact_formals=()):
    binding = bindings[name]
    abi = binding["call_abi"]
    calls = {call["call"]: _normalize_packed_call(call) for call in abi["kernel_calls"]}
    statements = []
    slots = {}
    events = abi["events"]
    fused = fuse_calls(events, calls, binding, _kernel,
                       compact_buffers=compact_buffers, compact_formals=compact_formals)
    for event in events:
        if event.get("loop_carries") or event.get("loop"):
            raise CodegenError("SpacemiT K3 does not support loop-carried call frames.")
        if event["kind"] == "function_call":
            nested = _nested(event, bindings[event["callee"]], binding, referenced_buffers, slots)
            statements.append({"nested": True, **nested})
        elif event["kind"] == "kernel_call":
            call = event["call"]
            statement = fused[call] if call in fused else _kernel(calls[call])
            if statement["kernel"] == "empty_operator":
                if statements and statements[-1].get("empty_count"):
                    statements[-1]["empty_count"] += 1
                else:
                    statements.append({"kernel": "empty_operator", "empty_count": 1, "nested": False})
                continue
            # Render only the final operands so dropped inputs and absorbed calls add no references.
            values = ["{" + ", ".join(_tensor(edge, binding, referenced_buffers, slots) for edge in group) + "}"
                      for group in statement["operands"]]
            attributes = statement["attributes"]
            affine_start = _rms_affine_start(statement["kernel"], attributes)
            if affine_start is not None and readonly_splats:
                affine = statement["operands"][0][affine_start:]
                facts = [_readonly_splat(edge, binding, readonly_splats, value)
                         for edge, value in zip(affine, ("float(1.0)", "float(0.0)"), strict=False)]
                attributes = [*attributes, *facts]
            statements.append({"nested": False, "kernel": statement["kernel"], "values": values + attributes})
        else:
            raise CodegenError(f"Unsupported SpacemiT K3 event {event['kind']!r}.")
    scalar = {arg["name"]: arg["scalar_dtype"] for arg in binding["arguments"] if "scalar_dtype" in arg}
    team_safe = "false"
    if admits_decode and all(s["nested"] or s["kernel"] in _A100_TEAM_KERNELS for s in statements):
        callees = dict.fromkeys(s["callee"] for s in statements if s["nested"])
        team_safe = " && ".join(f"a100_safe_{callee}" for callee in callees) or "true"
    return {"name": name, "arguments": binding["signature"], "scalar": scalar,
            "dimensions": dimensions, "statements": statements, "team_safe": team_safe,
            "binding_slots": [expression for expression, _ in slots],
            "dynamic_bindings": any(dynamic for _, dynamic in slots) or any(s.get("dynamic_frame") for s in statements)}


def _readonly_splat(edge, binding, splats, expression):
    abi = edge["abi"]
    return "true" if (abi["storage"] == "rdata" and abi["scalar_dtype"] == "float32"
                      and splats.get(abi["physical_buffer"]) == expression
                      and any(pool["name"] == edge["runtime_argument"] and pool["storage"] == "rdata"
                              for pool in binding["pools"])) else "false"


def _offset(abi, binding):
    terms = [str(abi["pool_byte_offset"])]
    if affine := abi.get("pool_byte_offset_linear"):
        terms.append(f"std::int64_t(dim_{affine['symbol']}) * {affine['stride_bytes']}")
    if expression := abi.get("view_byte_offset_expression"):
        scalar_types = {arg["name"]: cpp_scalar_type(arg["scalar_dtype"])
                        for arg in binding["arguments"] if "scalar_dtype" in arg}
        terms.append(translate(expression, scalar_types=scalar_types))
    return " + ".join(terms)


def _slot(slots, statement, abi):
    key = statement, bool(abi.get("view_byte_offset_expression"))
    return f"slots[{slots.setdefault(key, len(slots))}]"


def _address(argument, abi, binding, referenced_buffers, slots=None):
    if referenced_buffers is not None:
        referenced_buffers.add(abi["physical_buffer"])
    offset = _offset(abi, binding)
    if any(pool["name"] == argument and pool["storage"] == "rdata" for pool in binding["pools"]):
        if slots is not None:
            return _slot(slots, f"cache.bind_readonly(SLOT_REF, {offset})", abi) + ".data"
        return f"context.readonly_at({offset})"
    return f"{argument} + ({offset})" if offset != "0" else argument


def _nested(event, child, binding, referenced_buffers=None, slots=None):
    by_formal = {edge["formal"]: edge for edge in (*event["arguments"], *event["results"])}
    frames = {frame["memory_space"]: frame for frame in event["memory_pools"]}
    values = []
    dynamic_frame = False
    for arg in child["arguments"]:
        edge = by_formal[arg["buffer"]]
        actual = edge["actual_runtime_argument"]
        if arg.get("runtime_value_kind") != "scalar":
            abi = edge["actual_abi"]
            actual = _address(actual, abi, binding, referenced_buffers, slots)
            dynamic_frame |= bool(abi.get("view_byte_offset_expression"))
        if actual in ("True", "False"):
            actual = actual.lower()
        values.append(actual)
    parents = {pool["storage"]: pool["name"] for pool in binding["pools"]}
    for pool in child["pools"]:
        storage = pool["storage"]
        parent = parents[storage]
        if storage != "rdata":
            frame = frames[storage]
            offset = frame["offset"]
            if affine := frame.get("offset_linear"):
                offset = f"{offset} + std::int64_t(dim_{affine['symbol']}) * {affine['stride_bytes']}"
            parent = f"{parent} + ({offset})"
        values.append(parent)
    return {"callee": event["callee"], "values": values, "dynamic_frame": dynamic_frame}


def _tensor(edge, binding, referenced_buffers, slots):
    abi = edge["abi"]
    if edge["runtime_value_kind"] != "pointer":
        value = edge["runtime_argument"]
        return f"Tensor::scalar({value.lower() if value in ('True', 'False') else value})"
    if abi["owner_count"] != 1 or abi["scalar_dtype"] not in _DTYPES:
        raise CodegenError(f"Unsupported SpacemiT K3 tensor {edge['actual']!r}.")
    dims = [*(translate(axis) for axis in abi["active_shape_expressions"]), *map(str, abi["scalar_lane_shape"])]
    lanes = abi["scalar_lane_shape"]
    strides = [*abi["scalar_storage_strides"], *(prod(lanes[i + 1:]) for i in range(len(lanes)))]
    address = _address(edge["runtime_argument"], abi, binding, referenced_buffers)
    dtype = _DTYPES[abi["scalar_dtype"]]
    shape = f'{{{", ".join(dims)}}}, {{{", ".join(map(str, strides))}}}'
    panel_kind = abi.get("panel_kind")
    if panel_kind is not None:
        cpp_kind = _PANEL_KIND_CPP[panel_kind]
        raw_dims = [*map(str, abi["active_shape_expressions"]), *map(str, abi["scalar_lane_shape"])]
        rows = int(raw_dims[-2]) if len(raw_dims) >= 2 and raw_dims[-2].isdigit() else 0
        cols = int(raw_dims[-1]) if len(raw_dims) >= 1 and raw_dims[-1].isdigit() else 0
        if address.startswith("context.readonly_at("):
            offset = _offset(abi, binding)
            stmt = (f"cache.bind_packed_readonly(SLOT_REF, {offset}, Type::{dtype}, "
                    f"PackedPanelKind::{cpp_kind}, {rows}, {cols})")
            return _slot(slots, stmt, abi) + f".tensor({shape})"
        stmt = f"cache.bind_packed(SLOT_REF, {address}, Type::{dtype}, PackedPanelKind::{cpp_kind}, {rows}, {cols})"
        return _slot(slots, stmt, abi) + f".tensor({shape})"
    if address.startswith("context.readonly_at("):
        offset = _offset(abi, binding)
        return _slot(slots, f"cache.bind_readonly(SLOT_REF, {offset}, Type::{dtype})", abi) + f".tensor({shape})"
    return f"Tensor({address}, Type::{dtype}, {shape})"


def _kernel(call):
    op = call["semantic_op"]
    if op not in _OPERATIONS:
        raise CodegenError(f"SpacemiT K3 has no native kernel for {op}.")
    name, keys = _OPERATIONS[op]
    attrs = call["semantic_attrs"]
    inputs = [edge for param in call["inputs"] for edge in param["buffers"]]
    if (name == "quantized_matmul" and attrs.get("weight_encoding") == "Q8_0"
            and attrs.get("activation_quantization") == "q8_0_rne_f32"):
        inputs = inputs[:2]
    outputs = [edge for param in call["outputs"] for edge in param["buffers"]]
    attributes = []
    for key in keys:
        value = attrs.get(key, _DEFAULTS.get(key))
        if value is None:
            raise CodegenError(f"SpacemiT K3 kernel {op} requires {key}.")
        if key in {"axes", "starts", "steps"}:
            attributes.append("{" + ", ".join(map(str, value)) + "}")
        else:
            attributes.append(json.dumps(value))
    return {"kernel": name, "operands": (inputs, outputs), "attributes": attributes}
