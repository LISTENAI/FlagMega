# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower eligible SpacemiT K3 constant weights to compile-time packed panels.

Runs in ``prepare_constant_cse`` (before ``ConstantCSE``,
``LiftConstantParameterExpressions``, and ``FreezeConstantIslands``) so every
hardware panel becomes an ordinary IR ``constant_recipe`` allocated by
``BufferPlan`` and materialized into standard ``flagmega.rdata-index/v4``
``assets/rdata.bin``.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.dialects.hardware.spacemit.k3.ops.pack_panel import (
    Q4_BLOCK_BYTES,
    Q8_BLOCK_BYTES,
    select_bf16_panel_kind,
    select_f32_panel_kind,
    select_q8_panel_kind,
)
from flagmega.ir import DistributedType, DType, IRModule, Node, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.passes.functions.lift_constant_expressions import _constant_values
from flagmega.rules.rewriter import _remove_unused


def _is_broadcast(value_type) -> bool:
    return not isinstance(value_type, DistributedType) or all_broadcast(value_type)


def _calls_by_callee(module: IRModule) -> dict[str, list[Node]]:
    calls: dict[str, list[Node]] = {f.name: [] for f in module.functions if f.name != module.entry}
    for node in module.nodes:
        if node.op == "builtin.call" and node.attrs["callee"] in calls:
            calls[node.attrs["callee"]].append(node)
    return calls


def _weight_keys_for_value(value_id: str, module: IRModule, calls_by_callee: dict[str, list[Node]]) -> set[str]:
    node_map = module.node_map
    param_owner = {
        param: (fn.name, idx)
        for fn in module.functions
        for idx, param in enumerate(fn.parameters)
    }
    keys: set[str] = set()
    visited: set[str] = set()
    stack = [value_id]
    while stack:
        cur_id = stack.pop()
        if cur_id in visited:
            continue
        visited.add(cur_id)
        node = node_map[cur_id]
        if node.op == "builtin.weight":
            keys.add(str(node.attrs["key"]))
            continue
        if node.op == "builtin.var" and cur_id in param_owner:
            callee, idx = param_owner[cur_id]
            stack.extend(call.inputs[idx] for call in calls_by_callee.get(callee, ()))
            continue
        stack.extend(node.inputs)
    return keys


def _is_token_embedding(value_id: str, module: IRModule, calls_by_callee: dict[str, list[Node]]) -> bool:
    return any("token_embd" in key for key in _weight_keys_for_value(value_id, module, calls_by_callee))


def _bf16_cast_source(node: Node, node_map: dict[str, Node]) -> Node | None:
    cur = node
    while len(cur.inputs) == 1 and cur.op in {"distributed.sharded_view", "tensors.reshape"}:
        cur = node_map[cur.inputs[0]]
    if cur.op != "tensors.cast" or len(cur.inputs) != 1 or tensor_of(cur.type).dtype != DType.FLOAT32:
        return None
    src = node_map[cur.inputs[0]]
    src_tensor = tensor_of(src.type)
    if src_tensor.dtype != DType.BFLOAT16 or src_tensor.shape != tensor_of(node.type).shape:
        return None
    return src


def _make_node(identity: str, op: str, inputs: tuple[Node, ...], attrs: dict[str, object],
               metadata: dict[str, object] | None = None) -> Node:
    definition = get_definition(op)
    normalized = definition.normalize_attrs(attrs)
    return Node(
        identity,
        op,
        tuple(item.id for item in inputs),
        definition.infer_call_type(inputs, normalized),
        attrs=definition.ir_attrs(normalized),
        metadata=metadata or {},
    )


def _strip_candidate_metadata(node: Node) -> dict[str, object]:
    return {k: v for k, v in node.metadata.items() if k != "distributed_candidate"}


def _is_eligible_matmul_user(user: Node, param_id: str) -> bool:
    return (
        user.op == "math.matmul" and len(user.inputs) == 2
        and user.inputs[1] == param_id and user.inputs[0] != param_id
        and not has_ops(user.attrs)
        and user.attrs.get("transpose_b") is True and not user.attrs.get("transpose_a")
        and user.attrs.get("reduction_order", "relaxed") == "relaxed"
        and not user.attrs.get("round_product") and not user.attrs.get("output_lanes")
    )


def _uniform_bf16_call_sources(invocations: list[Node], idx: int, node_map: dict[str, Node]):
    call_sources: dict[str, Node] = {}
    bf16_type = None
    for call in invocations:
        src = _bf16_cast_source(node_map[call.inputs[idx]], node_map)
        if src is None or not _is_broadcast(src.type):
            return None, None
        if bf16_type is None:
            bf16_type = src.type
        elif src.type != bf16_type:
            return None, None
        call_sources[call.id] = src
    return bf16_type, call_sources


def _collect_bf16_cast_params(module: IRModule, constant_ids: set[str]):
    node_map = module.node_map
    calls_by_callee = _calls_by_callee(module)
    param_users: dict[str, list[Node]] = {}
    for node in module.nodes:
        for inp in node.inputs:
            param_users.setdefault(inp, []).append(node)

    rewritten: dict[tuple[str, int], tuple[Node, dict[str, Node]]] = {}
    for fn in module.functions:
        invocations = calls_by_callee.get(fn.name, [])
        if fn.name == module.entry or not invocations:
            continue
        for idx, param_id in enumerate(fn.parameters):
            if param_id not in constant_ids:
                continue
            param_node = node_map[param_id]
            ptensor = tensor_of(param_node.type)
            users = param_users.get(param_id, ())
            if (ptensor.dtype != DType.FLOAT32 or ptensor.rank != 2 or not _is_broadcast(param_node.type)
                    or not users or not all(_is_eligible_matmul_user(u, param_id) for u in users)):
                continue
            bf16_type, call_sources = _uniform_bf16_call_sources(invocations, idx, node_map)
            if bf16_type is not None:
                rewritten[(fn.name, idx)] = (replace(param_node, type=bf16_type), call_sources)
    return rewritten


def _unlift_bf16_cast_parameters(module: IRModule, constant_ids: set[str]) -> IRModule:
    rewritten_params = _collect_bf16_cast_params(module, constant_ids)
    if not rewritten_params:
        return module
    occupied = set(module.node_map)

    def fresh(prefix: str) -> str:
        name, i = prefix, 0
        while name in occupied:
            i += 1
            name = f"{prefix}.{i}"
        occupied.add(name)
        return name

    param_replacements: dict[str, Node] = {}
    local_casts: dict[str, Node] = {}
    for (callee, idx), (new_param, _) in rewritten_params.items():
        old_id = module.function_map[callee].parameters[idx]
        param_replacements[old_id] = new_param
        local_casts[old_id] = _make_node(fresh(f"{old_id}.k3_cast"), "tensors.cast", (new_param,), {"dtype": "float32"})

    new_nodes: list[Node] = []
    for node in module.nodes:
        if node.id in param_replacements:
            new_nodes.extend((param_replacements[node.id], local_casts[node.id]))
        elif node.op == "builtin.call":
            callee = str(node.attrs["callee"])
            inputs = tuple(
                rewritten_params[(callee, i)][1][node.id].id if (callee, i) in rewritten_params else inp
                for i, inp in enumerate(node.inputs)
            )
            new_nodes.append(replace(node, inputs=inputs) if inputs != node.inputs else node)
        elif any(inp in local_casts for inp in node.inputs):
            inputs = tuple(local_casts[inp].id if inp in local_casts else inp for inp in node.inputs)
            new_nodes.append(replace(node, inputs=inputs))
        else:
            new_nodes.append(node)
    return _remove_unused(replace(module, nodes=tuple(new_nodes)))


class _K3Packer:
    def __init__(self, module: IRModule, constant_ids: set[str]) -> None:
        self.module = module
        self.node_map = module.node_map
        self.constant_ids = constant_ids
        self.calls_by_callee = _calls_by_callee(module)
        self.user_counts: dict[str, int] = {}
        for node in module.nodes:
            for inp in node.inputs:
                self.user_counts[inp] = self.user_counts.get(inp, 0) + 1
        self.occupied = set(self.node_map)
        self.pack_cache: dict[tuple[str, str], Node] = {}
        self.out: list[Node] = []
        self.changed = False

    def fresh(self, prefix: str) -> str:
        name, i = prefix, 0
        while name in self.occupied:
            i += 1
            name = f"{prefix}.{i}"
        self.occupied.add(name)
        return name

    def emit_pack(self, src: Node, panel_kind: str) -> Node:
        key = (src.id, panel_kind)
        if key not in self.pack_cache:
            packed = _make_node(self.fresh(f"{src.id}.{panel_kind}"), "spacemit_k3.pack_panel", (src,),
                                {"panel_kind": panel_kind})
            self.pack_cache[key] = packed
            self.out.append(packed)
        return self.pack_cache[key]

    def _try_block_scaled_matmul(self, node: Node) -> Node | None:
        encoding = node.attrs.get("weight_encoding")
        if (has_ops(node.attrs) or encoding not in ("Q4_K", "Q8_0")
                or node.attrs.get("paired_swiglu") or node.attrs.get("int8_plane_screen")
                or node.attrs.get("output_data_type") not in (None, "float32")):
            return None
        a_node, w_node = self.node_map[node.inputs[0]], self.node_map[node.inputs[1]]
        a_tensor, w_tensor = tensor_of(a_node.type), tensor_of(w_node.type)
        if (w_node.id not in self.constant_ids
                or not all(_is_broadcast(n.type) for n in (a_node, w_node, node))
                or a_tensor.dtype != DType.FLOAT32 or w_tensor.dtype != DType.UINT8
                or w_tensor.rank != 2 or not all(d.is_fixed for d in w_tensor.shape)
                or _is_token_embedding(w_node.id, self.module, self.calls_by_callee)):
            return None
        rows, stride = w_tensor.shape[0].fixed_value, w_tensor.shape[1].fixed_value
        block_bytes = Q4_BLOCK_BYTES if encoding == "Q4_K" else Q8_BLOCK_BYTES
        if stride <= 0 or stride % block_bytes:
            return None
        kind = "q4_panel_v2" if encoding == "Q4_K" else select_q8_panel_kind(rows, stride)
        packed = self.emit_pack(w_node, kind)
        attrs: dict[str, object] = {
            "weight_encoding": encoding,
            "activation_quantization": node.attrs.get("activation_quantization", "ggml_q8_1"),
            "weight_shape": (rows, stride),
            "panel_kind": kind,
        }
        output_lanes = node.attrs.get("output_lanes")
        if output_lanes:
            attrs["output_lanes"] = tuple(output_lanes)
        return _make_node(
            node.id, "spacemit_k3.packed_block_scaled_matmul", (a_node, packed),
            attrs,
            metadata=_strip_candidate_metadata(node),
        )

    def _try_routed_gate_up(self, node: Node) -> Node | None:
        if has_ops(node.attrs) or node.attrs.get("weight_encoding") != "Q4_K":
            return None
        val_n, ids_n, gate_n, up_n = (self.node_map[i] for i in node.inputs)
        gt, ut = tensor_of(gate_n.type), tensor_of(up_n.type)
        if (gate_n.id not in self.constant_ids or up_n.id not in self.constant_ids
                or not all(_is_broadcast(n.type) for n in (val_n, ids_n, gate_n, up_n, node))
                or gt.dtype != DType.UINT8 or gt != ut or gt.rank != 3
                or not all(d.is_fixed for d in gt.shape) or gt.shape[2].fixed_value % Q4_BLOCK_BYTES):
            return None
        shape = tuple(d.fixed_value for d in gt.shape)
        return _make_node(
            node.id, "spacemit_k3.packed_routed_bank_gate_up",
            (val_n, ids_n, self.emit_pack(gate_n, "q4_panel_v2"), self.emit_pack(up_n, "q4_panel_v2")),
            {
                "weight_encoding": "Q4_K",
                "activation_quantization": node.attrs.get("activation_quantization", "ggml_q8_1"),
                "weight_shape": shape,
                "panel_kind": "q4_panel_v2",
            },
            metadata=_strip_candidate_metadata(node),
        )

    def _try_routed_down(self, node: Node) -> Node | None:
        if has_ops(node.attrs) or node.attrs.get("weight_encoding") != "Q4_K":
            return None
        val_n, ids_n, down_n, scores_n = (self.node_map[i] for i in node.inputs)
        dt = tensor_of(down_n.type)
        if (down_n.id not in self.constant_ids
                or not all(_is_broadcast(n.type) for n in (val_n, ids_n, down_n, scores_n, node))
                or dt.dtype != DType.UINT8 or dt.rank != 3
                or not all(d.is_fixed for d in dt.shape) or dt.shape[2].fixed_value % Q4_BLOCK_BYTES):
            return None
        shape = tuple(d.fixed_value for d in dt.shape)
        return _make_node(
            node.id, "spacemit_k3.packed_routed_bank_down",
            (val_n, ids_n, self.emit_pack(down_n, "q4_panel_v2"), scores_n),
            {
                "weight_encoding": "Q4_K",
                "activation_quantization": node.attrs.get("activation_quantization", "ggml_q8_1"),
                "weight_shape": shape,
                "panel_kind": "q4_panel_v2",
            },
            metadata=_strip_candidate_metadata(node),
        )

    def _try_matmul(self, node: Node) -> Node | None:
        if (has_ops(node.attrs) or node.attrs.get("transpose_b") is not True or node.attrs.get("transpose_a")
                or node.attrs.get("reduction_order", "relaxed") != "relaxed"
                or node.attrs.get("round_product") or node.attrs.get("output_lanes")):
            return None
        a_node, b_node = self.node_map[node.inputs[0]], self.node_map[node.inputs[1]]
        a_tensor, b_tensor = tensor_of(a_node.type), tensor_of(b_node.type)
        if (b_node.id not in self.constant_ids
                or not all(_is_broadcast(n.type) for n in (a_node, b_node, node))
                or a_tensor.dtype != DType.FLOAT32 or a_tensor.rank != 2
                or b_tensor.rank != 2 or not all(d.is_fixed for d in b_tensor.shape)
                or _is_token_embedding(b_node.id, self.module, self.calls_by_callee)):
            return None
        rows, width = b_tensor.shape[0].fixed_value, b_tensor.shape[1].fixed_value
        bf16_src = b_node if b_tensor.dtype == DType.BFLOAT16 else _bf16_cast_source(b_node, self.node_map)
        if bf16_src is not None:
            kind = select_bf16_panel_kind(rows, width)
            return _make_node(
                node.id, "spacemit_k3.packed_matmul", (a_node, self.emit_pack(bf16_src, kind)),
                {
                    "transpose_a": False, "transpose_b": True,
                    "weight_shape": (rows, width), "weight_dtype": "bfloat16", "panel_kind": kind,
                },
                metadata=_strip_candidate_metadata(node),
            )
        if b_tensor.dtype == DType.FLOAT32:
            kind = select_f32_panel_kind(rows, width)
            if kind is not None:
                return _make_node(
                    node.id, "spacemit_k3.packed_matmul", (a_node, self.emit_pack(b_node, kind)),
                    {
                        "transpose_a": False, "transpose_b": True,
                        "weight_shape": (rows, width), "weight_dtype": "float32", "panel_kind": kind,
                    },
                    metadata=_strip_candidate_metadata(node),
                )
        return None

    def _try_gdn_conv(self, node: Node) -> Node | None:
        if has_ops(node.attrs) or node.attrs.get("conv_kernel_size") != 4:
            return None
        qkv_n, state_n, w_n = (self.node_map[i] for i in node.inputs[:3])
        extra_n = tuple(self.node_map[i] for i in node.inputs[3:])
        wt = tensor_of(w_n.type)
        if (w_n.id not in self.constant_ids or not _is_broadcast(w_n.type)
                or wt.dtype != DType.FLOAT32 or not all(d.is_fixed for d in wt.shape)
                or wt.shape[0].fixed_value % 8
                or not ((wt.rank == 2 and wt.shape[1].fixed_value == 4)
                        or (wt.rank == 3 and wt.shape[1].fixed_value == 1 and wt.shape[2].fixed_value == 4))):
            return None
        return _make_node(
            node.id, "spacemit_k3.packed_gdn_convolution", (qkv_n, state_n, self.emit_pack(w_n, "gdn_conv"), *extra_n),
            {
                "conv_kernel_size": 4,
                "round_products": node.attrs.get("round_products", True),
                "round_before_activation": node.attrs.get("round_before_activation", True),
                "accumulation_order": node.attrs.get("accumulation_order", "current_first"),
                "panel_kind": "gdn_conv",
            },
            metadata=_strip_candidate_metadata(node),
        )

    def _try_reduce_sum_gemv(self, node: Node) -> Node | None:
        """Lower fixed-M=1 broadcast-mul-reduce_sum GEMV over constant BF16 weights to packed_matmul."""
        if (has_ops(node.attrs) or tuple(node.attrs.get("axes", ())) != (-1,)
                or node.attrs.get("keep_dims")):
            return None
        mul_node = self.node_map[node.inputs[0]]
        if mul_node.op != "math.mul" or has_ops(mul_node.attrs) or len(mul_node.inputs) != 2:
            return None
        if self.user_counts.get(mul_node.id, 0) != 1:
            return None
        lhs, rhs = self.node_map[mul_node.inputs[0]], self.node_map[mul_node.inputs[1]]
        if lhs.op == "tensors.broadcast_to" and rhs.id in self.constant_ids:
            bcast_node, w_node = lhs, rhs
        elif rhs.op == "tensors.broadcast_to" and lhs.id in self.constant_ids:
            bcast_node, w_node = rhs, lhs
        else:
            return None
        if self.user_counts.get(bcast_node.id, 0) != 1 or len(bcast_node.inputs) != 1:
            return None
        x_node = self.node_map[bcast_node.inputs[0]]
        x_tensor, w_tensor = tensor_of(x_node.type), tensor_of(w_node.type)
        if (not all(_is_broadcast(n.type) for n in (x_node, bcast_node, w_node, mul_node, node))
                or x_tensor.dtype != DType.FLOAT32 or x_tensor.rank != 2
                or not x_tensor.shape[0].is_fixed or x_tensor.shape[0].fixed_value != 1
                or not x_tensor.shape[1].is_fixed
                or w_tensor.rank != 2 or not all(d.is_fixed for d in w_tensor.shape)
                or w_tensor.shape[1].fixed_value != x_tensor.shape[1].fixed_value
                or _is_token_embedding(w_node.id, self.module, self.calls_by_callee)):
            return None
        rows, width = w_tensor.shape[0].fixed_value, w_tensor.shape[1].fixed_value
        if rows < 32 or width < 32:
            return None
        bf16_src = w_node if w_tensor.dtype == DType.BFLOAT16 else _bf16_cast_source(w_node, self.node_map)
        if bf16_src is None:
            return None
        kind = select_bf16_panel_kind(rows, width)
        mm = _make_node(
            self.fresh(f"{node.id}.k3_packed_gemv"),
            "spacemit_k3.packed_matmul",
            (x_node, self.emit_pack(bf16_src, kind)),
            {
                "transpose_a": False, "transpose_b": True,
                "weight_shape": (rows, width), "weight_dtype": "bfloat16", "panel_kind": kind,
            },
            metadata=_strip_candidate_metadata(node),
        )
        self.out.append(mm)
        return _make_node(
            node.id, "tensors.reshape", (mm,), {"shape": (rows,)},
            metadata=_strip_candidate_metadata(node),
        )

    def run(self) -> IRModule:
        handlers = {
            "math.block_scaled_matmul": self._try_block_scaled_matmul,
            "nn.routed_bank_gate_up": self._try_routed_gate_up,
            "nn.routed_bank_down": self._try_routed_down,
            "math.matmul": self._try_matmul,
            "math.reduce_sum": self._try_reduce_sum_gemv,
            "nn.gdn_convolution": self._try_gdn_conv,
        }
        for node in self.module.nodes:
            handler = handlers.get(node.op)
            rewritten = handler(node) if handler is not None else None
            if rewritten is not None:
                self.out.append(rewritten)
                self.changed = True
            else:
                self.out.append(node)
        if not self.changed:
            return self.module
        rewritten_ids = {n.id for n in self.out if n.op.startswith("spacemit_k3.packed_")}
        invalid = {point.id for point in self.module.selection_points if point.owner in rewritten_ids}
        updated = replace(
            self.module,
            nodes=tuple(self.out),
            selection_points=tuple(point for point in self.module.selection_points if point.id not in invalid),
            selections=tuple(selection for selection in self.module.selections if selection.point_id not in invalid),
        )
        return verify_module(_remove_unused(updated))


def pack_k3_weights(module: IRModule) -> IRModule:
    """Rewrite constant K3 weights into ``spacemit_k3.pack_panel`` + packed consumer ops."""
    constant_ids = _constant_values(module)
    if not constant_ids:
        return module
    module = _unlift_bf16_cast_parameters(module, constant_ids)
    return _K3Packer(module, _constant_values(module)).run()
