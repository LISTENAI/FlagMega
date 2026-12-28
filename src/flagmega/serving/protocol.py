# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-call / thinking parsing and Anthropic Messages API protocol translation."""

from __future__ import annotations

import decimal
import json
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_CONTROL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>")
_XML_FUNCTION_RE = re.compile(r"<function=([^<>/\s]+)>\s*(.*)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL)
_XML_FN_PREFIX = "<function="
_XML_FN_CLOSE = "</function>"
_XML_PARAM_PREFIX = "<parameter="
_XML_PARAM_CLOSE = "</parameter>"
_JSON_WHITESPACE = " \t\r\n"
_JSON_DIGITS = "0123456789"
_JSON_NUM_CONT = ".eE+"
_JSON_BAREWORDS = ("true", "false", "null", "NaN", "Infinity")

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


@dataclass(frozen=True)
class ParsedToolCall:
    """One structured tool invocation extracted from model output."""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False, allow_nan=False),
            },
        }

    def to_ollama(self) -> dict[str, Any]:
        return {
            "function": {
                "name": self.name,
                "arguments": dict(self.arguments),
            }
        }

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": dict(self.arguments),
        }


@dataclass(frozen=True)
class ParsedAssistantOutput:
    """Structured assistant turn split into thinking, visible content, and tool calls."""

    content: str
    thinking: str = ""
    tool_calls: tuple[ParsedToolCall, ...] = ()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def strict_json_loads(raw: str) -> Any:
    """Decode strict RFC 8259 JSON, rejecting NaN/Infinity and overflowing floats."""
    return json.loads(
        raw,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )


def _resolve_local_schema_ref(ref: str, root: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(root, Mapping) or not ref.startswith("#/"):
        return None
    node: Any = root
    for segment in ref[2:].split("/"):
        key = segment.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None


def _json_value_schema_type(value: Any) -> str | None:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return None


def _infer_types_from_values(schema: Mapping[str, Any]) -> set[str]:
    types: set[str] = set()
    if "const" in schema:
        inferred = _json_value_schema_type(schema["const"])
        if inferred is not None:
            types.add(inferred)
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes, bytearray)):
        for item in enum_vals:
            inferred = _json_value_schema_type(item)
            if inferred is not None:
                types.add(inferred)
    return types


def _expand_numeric_subtype(types: frozenset[str]) -> frozenset[str]:
    return types | {"integer"} if "number" in types else types


def _intersect_schema_types(
    lhs: frozenset[str] | None,
    rhs: frozenset[str] | None,
) -> frozenset[str] | None:
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return _expand_numeric_subtype(lhs) & _expand_numeric_subtype(rhs)


def _schema_allowed_types(
    schema: Mapping[str, Any] | None,
    *,
    root: Mapping[str, Any] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> frozenset[str] | None:
    """Infer the allowed JSON Schema primitive types, or ``None`` if unconstrained."""
    if not isinstance(schema, Mapping):
        return None
    allowed: frozenset[str] | None = None
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in _seen:
        target = _resolve_local_schema_ref(ref, root)
        if target is not None:
            allowed = _intersect_schema_types(
                allowed,
                _schema_allowed_types(target, root=root, _seen=_seen | {ref}),
            )
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        allowed = _intersect_schema_types(allowed, frozenset({raw_type}))
    elif isinstance(raw_type, Sequence) and not isinstance(raw_type, (str, bytes, bytearray)):
        allowed = _intersect_schema_types(
            allowed, frozenset(entry for entry in raw_type if isinstance(entry, str)),
        )
    value_types = _infer_types_from_values(schema)
    if value_types:
        allowed = _intersect_schema_types(allowed, frozenset(value_types))
    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes, bytearray)):
            branch_union = _union_variant_types(variants, root=root, _seen=_seen)
            allowed = _intersect_schema_types(allowed, branch_union)
    all_of = schema.get("allOf")
    if isinstance(all_of, Sequence) and not isinstance(all_of, (str, bytes, bytearray)):
        for variant in all_of:
            if isinstance(variant, Mapping):
                allowed = _intersect_schema_types(
                    allowed, _schema_allowed_types(variant, root=root, _seen=_seen),
                )
    if schema.get("nullable") is True and allowed:
        allowed = allowed | {"null"}
    return allowed


def _union_variant_types(
    variants: Sequence[Any],
    *,
    root: Mapping[str, Any] | None,
    _seen: frozenset[str],
) -> frozenset[str] | None:
    combined: set[str] = set()
    saw_mapping = False
    for variant in variants:
        if not isinstance(variant, Mapping):
            continue
        saw_mapping = True
        branch = _schema_allowed_types(variant, root=root, _seen=_seen)
        if branch is None:
            return None
        combined.update(branch)
    return frozenset(combined) if saw_mapping else None


def _matches_schema_type(value: Any, declared: frozenset[str]) -> bool:
    if value is None:
        return "null" in declared
    if isinstance(value, bool):
        return "boolean" in declared
    if isinstance(value, int):
        return "integer" in declared or "number" in declared
    if isinstance(value, float):
        return "number" in declared or ("integer" in declared and value.is_integer())
    if isinstance(value, list):
        return "array" in declared
    if isinstance(value, dict):
        return "object" in declared
    if isinstance(value, str):
        return "string" in declared
    return False


def _parse_exact_integral_json_number(candidate: str) -> int | None:
    """Parse an exact integer from a finite JSON decimal/scientific string without float64 loss."""
    try:
        dec = decimal.Decimal(candidate)
    except decimal.InvalidOperation:
        return None
    if dec.is_zero():
        return 0
    sign, digits, exp = dec.as_tuple()
    if not isinstance(exp, int):
        return None
    if exp >= 0:
        if len(digits) + exp > 310:
            return None
        value = int("".join(str(d) for d in digits)) * (10**exp)
        return -value if sign else value
    frac_len = -exp
    if frac_len >= len(digits) or any(d != 0 for d in digits[-frac_len:]):
        return None
    value = int("".join(str(d) for d in digits[:-frac_len]))
    return -value if sign else value


def _coerce_parsed_schema_value(
    parsed: Any,
    declared: frozenset[str],
    raw: str,
    candidate: str,
) -> Any:
    if isinstance(parsed, float) and "integer" in declared and "number" not in declared:
        exact = _parse_exact_integral_json_number(candidate)
        return exact if exact is not None else raw
    if not _matches_schema_type(parsed, declared):
        return raw
    return parsed


def _merge_property_schema(
    target: dict[str, Mapping[str, Any]],
    key: str,
    schema: Mapping[str, Any],
) -> None:
    existing = target.get(key)
    target[key] = schema if existing is None else {"allOf": [existing, schema]}


def _extract_object_properties(
    schema: Mapping[str, Any] | None,
    *,
    root: Mapping[str, Any],
    _seen: frozenset[str] = frozenset(),
) -> dict[str, Mapping[str, Any]]:
    """Extract parameter properties, resolving root ``$ref`` and ``allOf`` compositions."""
    if not isinstance(schema, Mapping):
        return {}
    props: dict[str, Mapping[str, Any]] = {}
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in _seen:
        target = _resolve_local_schema_ref(ref, root)
        if target is not None:
            for key, value in _extract_object_properties(target, root=root, _seen=_seen | {ref}).items():
                _merge_property_schema(props, key, value)
    all_of = schema.get("allOf")
    if isinstance(all_of, Sequence) and not isinstance(all_of, (str, bytes, bytearray)):
        for variant in all_of:
            if isinstance(variant, Mapping):
                for key, value in _extract_object_properties(variant, root=root, _seen=_seen).items():
                    _merge_property_schema(props, key, value)
    direct = schema.get("properties")
    if isinstance(direct, Mapping):
        for key, value in direct.items():
            if isinstance(value, Mapping):
                _merge_property_schema(props, str(key), value)
    return props


def _build_tool_param_schemas(
    tools: Sequence[Mapping[str, Any]] | None,
) -> dict[str, tuple[Mapping[str, Any], dict[str, Mapping[str, Any]]]]:
    schemas: dict[str, tuple[Mapping[str, Any], dict[str, Mapping[str, Any]]]] = {}
    for item in normalize_tools(tools):
        fn = item.get("function")
        if not isinstance(fn, Mapping):
            continue
        name = str(fn.get("name") or "").strip()
        params = fn.get("parameters") or fn.get("input_schema")
        if not name or not isinstance(params, Mapping):
            continue
        props = _extract_object_properties(params, root=params)
        if props:
            schemas[name] = (params, props)
    return schemas


def _coerce_xml_value(
    raw: str,
    schema: Mapping[str, Any] | None = None,
    *,
    schema_root: Mapping[str, Any] | None = None,
) -> Any:
    if not raw:
        return ""
    declared = _schema_allowed_types(schema, root=schema_root)
    if declared is not None:
        if not declared or declared == frozenset({"string"}):
            return raw
        if "string" not in declared:
            candidate = raw.strip()
            if not candidate:
                return raw
            try:
                parsed = strict_json_loads(candidate)
            except ValueError:
                return raw
            return _coerce_parsed_schema_value(parsed, declared, raw, candidate)
        non_string = declared - {"string"}
        if raw == raw.strip() and (raw[0] in "{[0123456789-" or raw in {"true", "false", "null"}):
            try:
                parsed = strict_json_loads(raw)
            except ValueError:
                return raw
            return _coerce_parsed_schema_value(parsed, non_string, raw, raw)
        return raw
    if raw == raw.strip() and (raw[0] in "{[0123456789-" or raw in {"true", "false", "null"}):
        try:
            return strict_json_loads(raw)
        except ValueError:
            return raw
    return raw


def _strip_single_wrapper_newline(raw: str) -> str:
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _normalize_json_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = strict_json_loads(raw_args)
        except ValueError:
            return {"raw": raw_args}
        if isinstance(parsed, Mapping):
            return dict(parsed)
        return {"raw": raw_args}
    return {"raw": raw_args}


def _parse_xml_parameters(
    inner: str,
    tool_props: Mapping[str, Mapping[str, Any]],
    schema_root: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Parse XML parameters strictly, rejecting any non-whitespace stray text or tags between them."""
    args: dict[str, Any] = {}
    pos = 0
    for param_match in _XML_PARAM_RE.finditer(inner):
        if inner[pos:param_match.start()].strip():
            return None
        key = param_match.group(1).strip()
        val_raw = _strip_single_wrapper_newline(param_match.group(2))
        args[key] = _coerce_xml_value(val_raw, tool_props.get(key), schema_root=schema_root)
        pos = param_match.end()
    if inner[pos:].strip():
        return None
    return args


def _parse_single_tool_call(
    body: str,
    *,
    id_prefix: str = "toolu_",
    param_schemas: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Mapping[str, Any]]]] | None = None,
) -> ParsedToolCall | None:
    stripped = body.strip()
    if not stripped:
        return None
    # Format 1: Qwen4 XML <function=NAME><parameter=KEY>VAL</parameter></function>
    fn_match = _XML_FUNCTION_RE.fullmatch(stripped)
    if fn_match is not None:
        name = fn_match.group(1).strip()
        inner = fn_match.group(2)
        schema_entry = param_schemas.get(name) if param_schemas else None
        schema_root, tool_props = schema_entry if schema_entry is not None else (None, {})
        args = _parse_xml_parameters(inner, tool_props, schema_root)
        if name and args is not None:
            return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args)

    # Format 2: JSON {"name": ..., "arguments": {...}}
    try:
        obj = strict_json_loads(stripped)
    except ValueError:
        return None
    if not isinstance(obj, Mapping):
        return None
    name = str(obj.get("name") or "").strip()
    if not name:
        return None
    raw_args = obj.get("arguments", obj.get("input", {}))
    args_dict = _normalize_json_tool_arguments(raw_args)
    return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args_dict)


def _is_relaxed_json_tool_call(body: str) -> bool:
    """Whether ``body`` is a syntactically complete JSON tool call rejected only for non-finite numbers."""
    stripped = body.strip()
    if not stripped.startswith("{"):
        return False
    try:
        obj = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(obj, Mapping) and bool(str(obj.get("name") or "").strip())


def parse_assistant_output(
    raw_text: str,
    *,
    starts_in_thinking: bool = False,
    id_prefix: str = "toolu_",
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> ParsedAssistantOutput:
    """Split raw decoded assistant text into thinking, visible text, and tool calls."""
    splitter = StreamingOutputSplitter(
        lambda _kind, _delta: None,
        starts_in_thinking=starts_in_thinking,
        id_prefix=id_prefix,
        tools=tools,
    )
    splitter.feed(raw_text)
    splitter.finish()
    return splitter.parsed()


def _trailing_tag_prefix_len(text: str, tags: Sequence[str]) -> int:
    hold = 0
    for tag in tags:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                hold = max(hold, length)
                break
    return hold


def _find_first_tag(text: str, tags: Sequence[str]) -> tuple[int, str] | None:
    found: tuple[int, str] | None = None
    for tag in tags:
        pos = text.find(tag)
        if pos != -1 and (found is None or pos < found[0]):
            found = (pos, tag)
    return found


def _scan_json_string_states(
    chunk: str,
    *,
    in_string: bool,
    escape: bool,
) -> list[bool]:
    """Return whether each character of ``chunk`` starts inside a JSON string literal."""
    states: list[bool] = []
    for ch in chunk:
        states.append(in_string)
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
    return states


def _find_first_json_delimiter(
    window: str,
    window_in_string: Sequence[bool],
) -> tuple[int, str] | None:
    """Find the first control token or ``</tool_call>`` outside a JSON string in one pass."""
    ctrl = _find_first_tag(window, _CONTROL_TOKENS)
    limit = ctrl[0] if ctrl is not None else len(window)
    offset = 0
    while offset < limit:
        pos = window.find(_TOOL_CLOSE, offset, limit)
        if pos == -1:
            break
        if not window_in_string[pos]:
            return pos, _TOOL_CLOSE
        offset = pos + len(_TOOL_CLOSE)
    return ctrl


class StreamingOutputSplitter:
    """Shared state machine splitting raw model text into thinking, text, and tool calls."""

    _THINKING_TAGS = (_THINK_CLOSE, _TOOL_OPEN, *_CONTROL_TOKENS)
    _TOOL_TAGS = (_TOOL_CLOSE, *_CONTROL_TOKENS)
    _XML_BETWEEN_TAGS = (_XML_PARAM_PREFIX, _XML_FN_CLOSE, *_CONTROL_TOKENS)
    _XML_PARAM_TAGS = (_XML_PARAM_CLOSE, *_CONTROL_TOKENS)
    _TOOL_SCAN_OVERLAP = max(len(tag) for tag in (*_TOOL_TAGS, _XML_PARAM_CLOSE)) - 1
    _TEXT_TAGS = (_THINK_OPEN, _TOOL_OPEN, *_CONTROL_TOKENS)

    def __init__(
        self,
        emit: Callable[[str, str], None],
        *,
        starts_in_thinking: bool = False,
        id_prefix: str = "toolu_",
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._emit = emit
        self._id_prefix = id_prefix
        self._param_schemas = _build_tool_param_schemas(tools)
        self._state = "thinking" if starts_in_thinking else "text"
        self._strip_leading_think = bool(starts_in_thinking)
        self._buf = ""
        self._tool_chunks: list[str] = []
        self._tool_tail = ""
        self._tool_tail_in_string: list[bool] = []
        self._tool_kind: str | None = None
        self._tool_opener_confirmed = False
        self._xml_phase = ""
        self._xml_tag_buf = ""
        self._xml_name_len = 0
        self._xml_param_tail = ""
        self._json_phase = ""
        self._json_depth = 0
        self._json_bracket_depth = 0
        self._json_in_string = False
        self._json_escape = False
        self._json_in_number = False
        self._json_word = ""
        self._json_tag_buf = ""
        # Buffered segments after a candidate <tool_call>...</tool_call> inside a thinking
        # block, held until </think> (keep verbatim as thinking) or output end (recover tools).
        self._pending: list[tuple[str, str, ParsedToolCall | None]] = []
        self._thinking_blocks: list[list[str]] = [[]]
        self._visible_parts: list[str] = []
        self._tool_calls: list[ParsedToolCall] = []

    def _reset_tool_state(self) -> None:
        self._tool_chunks = []
        self._tool_tail = ""
        self._tool_tail_in_string = []
        self._tool_kind = None
        self._tool_opener_confirmed = False
        self._xml_phase = ""
        self._xml_tag_buf = ""
        self._xml_name_len = 0
        self._xml_param_tail = ""
        self._json_phase = ""
        self._json_depth = 0
        self._json_bracket_depth = 0
        self._json_in_string = False
        self._json_escape = False
        self._json_in_number = False
        self._json_word = ""
        self._json_tag_buf = ""

    def _advance_xml_name_char(self, ch: str, *, forbid_slash: bool) -> str:
        if ch == ">":
            if self._xml_name_len == 0:
                return "invalid"
            self._xml_phase = "between_params" if forbid_slash else "in_param"
            self._xml_param_tail = ""
            return "ok"
        if ch == "<":
            self._xml_phase = "ctrl_only"
            self._xml_tag_buf = "<"
            return "ok"
        if ch.isspace() or (forbid_slash and ch == "/"):
            return "invalid"
        self._xml_name_len += 1
        return "ok"

    def _advance_xml_tag_char(self, ch: str) -> str:
        phase = self._xml_phase
        if phase == "fn_open":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf == _XML_FN_PREFIX:
                self._tool_opener_confirmed = True
                self._xml_tag_buf = ""
                self._xml_name_len = 0
                self._xml_phase = "fn_name"
                return "ok"
            return "ok" if _XML_FN_PREFIX.startswith(self._xml_tag_buf) else "invalid"
        if phase == "fn_name":
            return self._advance_xml_name_char(ch, forbid_slash=True)
        if phase == "param_name":
            return self._advance_xml_name_char(ch, forbid_slash=False)
        if phase == "between_params":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf == _XML_PARAM_PREFIX:
                self._xml_tag_buf = ""
                self._xml_name_len = 0
                self._xml_phase = "param_name"
                return "ok"
            if self._xml_tag_buf == _XML_FN_CLOSE:
                self._xml_tag_buf = ""
                self._xml_phase = "after_fn"
                return "ok"
            if self._xml_tag_buf in _CONTROL_TOKENS:
                return "hit"
            return "ok" if any(t.startswith(self._xml_tag_buf) for t in self._XML_BETWEEN_TAGS) else "invalid"
        if phase == "after_fn":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf in self._TOOL_TAGS:
                return "hit"
            return "ok" if any(t.startswith(self._xml_tag_buf) for t in self._TOOL_TAGS) else "invalid"
        # phase == "ctrl_only"
        self._xml_tag_buf += ch
        if self._xml_tag_buf in _CONTROL_TOKENS:
            return "hit"
        return "ok" if any(t.startswith(self._xml_tag_buf) for t in _CONTROL_TOKENS) else "invalid"

    def _scan_xml_param_body(
        self,
        chunk: str,
        cursor: int,
        ctrl_state: list[tuple[int, str] | None],
    ) -> tuple[str, int, tuple[str, str, str] | None]:
        """Scan XML parameter body in O(N) for ``</parameter>`` or control tokens, ignoring ``</tool_call>``."""
        if cursor == 0:
            tail_len = len(self._xml_param_tail)
            window = self._xml_param_tail + chunk
            match = _find_first_tag(window, self._XML_PARAM_TAGS)
            if match is None:
                self._xml_param_tail = window[-self._TOOL_SCAN_OVERLAP:]
                return "pending", len(chunk), None
            pos, tag = match
            if tag != _XML_PARAM_CLOSE:
                full = "".join(self._tool_chunks) + chunk
                abs_pos = len(full) - len(window) + pos
                return "hit", len(chunk), (full[:abs_pos], tag, full[abs_pos + len(tag):])
            self._xml_param_tail = ""
            self._xml_phase = "between_params"
            return "continue", pos + len(_XML_PARAM_CLOSE) - tail_len, None
        if not ctrl_state:
            ctrl_state.append(_find_first_tag(chunk, _CONTROL_TOKENS))
        ctrl = ctrl_state[0]
        limit = ctrl[0] if (ctrl is not None and ctrl[0] >= cursor) else len(chunk)
        ppos = chunk.find(_XML_PARAM_CLOSE, cursor, limit)
        if ppos != -1:
            self._xml_param_tail = ""
            self._xml_phase = "between_params"
            return "continue", ppos + len(_XML_PARAM_CLOSE), None
        if ctrl is not None and ctrl[0] >= cursor:
            full = "".join(self._tool_chunks) + chunk
            abs_pos = len(full) - len(chunk) + ctrl[0]
            return "hit", len(chunk), (full[:abs_pos], ctrl[1], full[abs_pos + len(ctrl[1]):])
        self._xml_param_tail = chunk[cursor:][-self._TOOL_SCAN_OVERLAP:]
        return "pending", len(chunk), None

    def _process_xml_chunk(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        """Incremental XML tool-call scanner; recognizes ``</tool_call>`` only after ``</function>``."""
        cursor = 0
        chunk_len = len(chunk)
        ctrl_state: list[tuple[int, str] | None] = []
        while cursor < chunk_len:
            if self._xml_phase == "in_param":
                step, cursor, hit = self._scan_xml_param_body(chunk, cursor, ctrl_state)
                if step == "hit":
                    return "hit", hit
                if step == "pending":
                    break
                continue
            step = self._advance_xml_tag_char(chunk[cursor])
            if step == "invalid":
                return "invalid", None
            if step == "hit":
                tag = self._xml_tag_buf
                full = "".join(self._tool_chunks) + chunk
                abs_end = len(full) - chunk_len + cursor + 1
                abs_start = abs_end - len(tag)
                return "hit", (full[:abs_start], tag, full[abs_end:])
            cursor += 1
        self._tool_chunks.append(chunk)
        return "pending", None

    def _advance_json_string_char(self, ch: str) -> bool:
        if ord(ch) < 0x20:
            return False
        if self._json_escape:
            self._json_escape = False
        elif ch == "\\":
            self._json_escape = True
        elif ch == '"':
            self._json_in_string = False
        return True

    def _advance_json_punctuation(self, ch: str) -> bool:
        self._json_in_number = False
        if ch == "{":
            self._json_depth += 1
        elif ch == "}":
            self._json_depth -= 1
            if self._json_depth == 0:
                if self._json_bracket_depth != 0:
                    return False
                self._json_phase = "after_root"
        elif ch == "[":
            self._json_bracket_depth += 1
        elif ch == "]":
            if self._json_bracket_depth == 0:
                return False
            self._json_bracket_depth -= 1
        return True

    def _advance_json_confirmed_char(self, ch: str) -> bool:
        if self._json_in_string:
            return self._advance_json_string_char(ch)
        if self._json_word:
            if ch.isalpha():
                self._json_word += ch
                return any(w.startswith(self._json_word) for w in _JSON_BAREWORDS)
            if self._json_word not in _JSON_BAREWORDS:
                return False
            self._json_word = ""
        if ch in _JSON_WHITESPACE:
            self._json_in_number = False
            return True
        if ch == '"':
            if self._json_in_number:
                return False
            self._json_in_string = True
            return True
        if ch in "{}[]:,":
            return self._advance_json_punctuation(ch)
        if ch == "-" or ch in _JSON_DIGITS:
            self._json_in_number = True
            return True
        if ch in _JSON_NUM_CONT:
            return self._json_in_number
        if ch.isalpha():
            if self._json_in_number and ch != "I":
                return False
            self._json_in_number = False
            self._json_word = ch
            return any(w.startswith(ch) for w in _JSON_BAREWORDS)
        return False

    def _advance_json_char(self, ch: str) -> bool:
        """Validate one JSON tool-call character incrementally; return False on prose/syntax mismatch."""
        phase = self._json_phase
        if not self._json_in_string and (
            self._json_tag_buf or (phase != "leading_lbrace" and ch == "<")
        ):
            self._json_tag_buf += ch
            return any(tag.startswith(self._json_tag_buf) for tag in self._TOOL_TAGS)
        if phase == "confirmed":
            return self._advance_json_confirmed_char(ch)
        if phase == "after_root":
            return ch.isspace()
        if phase == "first_key":
            if not self._advance_json_string_char(ch):
                return False
            if not self._json_in_string:
                self._json_phase = "after_first_key"
            return True
        if phase == "leading_lbrace":
            if ch == "{":
                self._json_phase = "after_lbrace"
                self._json_depth = 1
                return True
            return ch.isspace()
        if ch in _JSON_WHITESPACE:
            return True
        if phase == "after_lbrace" and ch == '"':
            self._json_in_string = True
            self._json_phase = "first_key"
            return True
        if phase == "after_first_key" and ch == ":":
            self._json_phase = "confirmed"
            self._tool_opener_confirmed = True
            return True
        return False

    def _process_json_chunk(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        """Quote-aware linear scan + incremental syntax validation for a JSON tool-call chunk."""
        char_in_string = _scan_json_string_states(
            chunk, in_string=self._json_in_string, escape=self._json_escape,
        )
        window = self._tool_tail + chunk
        window_in_string = self._tool_tail_in_string + char_in_string
        match = _find_first_json_delimiter(window, window_in_string)
        valid_len = len(chunk) if match is None else max(0, match[0] - len(self._tool_tail))
        for ch in chunk[:valid_len]:
            if not self._advance_json_char(ch):
                return "invalid", None
        if match is not None:
            pos, tag = match
            overlap_in_tail = max(0, len(self._tool_tail) - pos)
            if not self._json_in_string and len(self._json_tag_buf) != overlap_in_tail:
                return "invalid", None
            full = "".join(self._tool_chunks) + chunk
            abs_pos = len(full) - len(window) + pos
            return "hit", (full[:abs_pos], tag, full[abs_pos + len(tag):])
        self._tool_chunks.append(chunk)
        self._tool_tail = window[-self._TOOL_SCAN_OVERLAP:]
        self._tool_tail_in_string = window_in_string[-self._TOOL_SCAN_OVERLAP:]
        return "pending", None

    def _process_tool_chunk(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        """Validate tool-call opener/syntax and scan for delimiters in bounded memory."""
        if not chunk:
            return "pending", None
        if self._tool_kind is None:
            stripped = chunk.lstrip()
            if not stripped:
                self._tool_chunks.append(chunk)
                self._tool_tail = (self._tool_tail + chunk)[-self._TOOL_SCAN_OVERLAP:]
                return "pending", None
            first = stripped[0]
            if first == "{":
                self._tool_kind = "json"
                self._json_phase = "leading_lbrace"
                self._tool_tail_in_string = [False] * len(self._tool_tail)
            elif first == "<":
                self._tool_kind = "xml"
                self._xml_phase = "fn_open"
            else:
                return "invalid", None
        if self._tool_kind == "json":
            return self._process_json_chunk(chunk)
        return self._process_xml_chunk(chunk)

    @property
    def tool_calls(self) -> tuple[ParsedToolCall, ...]:
        return tuple(self._tool_calls)

    def parsed(self) -> ParsedAssistantOutput:
        """Return the structured batch representation matching emitted stream deltas."""
        thinking = "\n".join(
            part for block in self._thinking_blocks if (part := "".join(block).strip())
        )
        visible = "".join(self._visible_parts).strip()
        return ParsedAssistantOutput(
            content=visible,
            thinking=thinking,
            tool_calls=tuple(self._tool_calls),
        )

    def feed(self, chunk: str) -> None:
        if not chunk or self._state == "done":
            return
        self._buf += chunk
        self._drain(final=False)

    def finish(self) -> None:
        self._drain(final=True)

    def _record_emit(self, kind: str, delta: str) -> None:
        if not delta:
            return
        if kind == "thinking":
            self._thinking_blocks[-1].append(delta)
        else:
            self._visible_parts.append(delta)
        self._emit(kind, delta)

    def _emit_thinking(self, text: str) -> None:
        if not text:
            return
        if self._pending:
            self._pending.append(("raw", text, None))
        else:
            self._record_emit("thinking", text)

    def _flush_pending_as_thinking(self) -> None:
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        for _, raw, _ in pending:
            if raw:
                self._record_emit("thinking", raw)

    def _resolve_pending_at_end(self) -> bool:
        if not self._pending:
            return False
        has_tool = any(kind == "tool" and call is not None for kind, _, call in self._pending)
        pending = self._pending
        self._pending = []
        if not has_tool:
            for _, raw, _ in pending:
                if raw:
                    self._record_emit("thinking", raw)
            return False
        for kind, raw, call in pending:
            if kind == "tool" and call is not None:
                self._tool_calls.append(call)
            elif raw:
                self._record_emit("thinking", raw)
        return True

    def _close_thinking(self) -> None:
        self._flush_pending_as_thinking()
        self._state = "text"
        if self._thinking_blocks[-1]:
            self._thinking_blocks.append([])

    def _drain_thinking(self, *, final: bool) -> bool:
        if self._strip_leading_think:
            if self._buf.startswith(_THINK_OPEN):
                self._buf = self._buf[len(_THINK_OPEN):]
                self._strip_leading_think = False
                return True
            if not final and _THINK_OPEN.startswith(self._buf):
                return False
            self._strip_leading_think = False

        tags = self._THINKING_TAGS
        match = _find_first_tag(self._buf, tags)
        if match is not None:
            pos, tag = match
            if pos > 0:
                self._emit_thinking(self._buf[:pos])
            if tag == _THINK_CLOSE:
                self._buf = self._buf[pos + len(_THINK_CLOSE):]
                self._close_thinking()
                return True
            if tag == _TOOL_OPEN:
                self._buf = self._buf[pos + len(_TOOL_OPEN):]
                self._reset_tool_state()
                self._state = "thinking_tool"
                return True
            self._resolve_pending_at_end()
            self._buf = ""
            self._state = "done"
            return False
        if final:
            self._emit_thinking(self._buf)
            self._resolve_pending_at_end()
            self._buf = ""
            self._state = "done"
            return False
        hold = _trailing_tag_prefix_len(self._buf, tags)
        safe = len(self._buf) - hold
        if safe > 0:
            self._emit_thinking(self._buf[:safe])
            self._buf = self._buf[safe:]
        return False

    def _drain_thinking_tool(self, *, final: bool) -> bool:
        chunk = self._buf
        self._buf = ""
        status, hit = self._process_tool_chunk(chunk)
        if status == "invalid":
            # Prose "<tool_call>" inside thinking that cannot open an XML or JSON call.
            full = "".join(self._tool_chunks) + chunk
            self._reset_tool_state()
            self._emit_thinking(_TOOL_OPEN)
            self._buf = full
            self._state = "thinking"
            return True

        if hit is not None:
            body, tag, remainder = hit
            self._reset_tool_state()
            if tag == _TOOL_CLOSE:
                parsed = _parse_single_tool_call(
                    body, id_prefix=self._id_prefix, param_schemas=self._param_schemas,
                )
                if parsed is not None:
                    self._pending.append(("tool", _TOOL_OPEN + body + _TOOL_CLOSE, parsed))
                    self._buf = remainder
                    self._state = "thinking"
                    return True
                if _is_relaxed_json_tool_call(body):
                    self._emit_thinking(_TOOL_OPEN + body + _TOOL_CLOSE)
                    self._buf = remainder
                    self._state = "thinking"
                    return True
                close_think = body.find(_THINK_CLOSE)
                inner_tool = body.find(_TOOL_OPEN)
                if inner_tool != -1 and (close_think == -1 or inner_tool < close_think):
                    self._emit_thinking(_TOOL_OPEN + body[:inner_tool])
                    self._buf = body[inner_tool:] + _TOOL_CLOSE + remainder
                    self._state = "thinking"
                    return True
                if close_think != -1:
                    self._emit_thinking(_TOOL_OPEN + body[:close_think])
                    self._close_thinking()
                    self._buf = body[close_think + len(_THINK_CLOSE):] + _TOOL_CLOSE + remainder
                    return True
                self._emit_thinking(_TOOL_OPEN + body + _TOOL_CLOSE)
                self._buf = remainder
                self._state = "thinking"
                return True
            # Control token reached before </tool_call>.
            return self._finish_unclosed_thinking_tool(body, tag + remainder)

        if final:
            body = "".join(self._tool_chunks)
            self._reset_tool_state()
            return self._finish_unclosed_thinking_tool(body, "")
        return False

    def _finish_unclosed_thinking_tool(self, body: str, tail: str) -> bool:
        close_think = body.find(_THINK_CLOSE)
        if close_think != -1:
            self._emit_thinking(_TOOL_OPEN + body[:close_think])
            self._close_thinking()
            self._buf = body[close_think + len(_THINK_CLOSE):] + tail
            return True
        recovered = self._resolve_pending_at_end()
        if not recovered:
            self._emit_thinking(_TOOL_OPEN + body)
        self._buf = ""
        self._state = "done"
        return False

    def _drain_tool(self, *, final: bool) -> bool:
        chunk = self._buf
        self._buf = ""
        status, hit = self._process_tool_chunk(chunk)
        if status == "invalid":
            # Literal "<tool_call>" in visible text that cannot open an XML or JSON call.
            full = "".join(self._tool_chunks) + chunk
            self._reset_tool_state()
            self._record_emit("text", _TOOL_OPEN)
            self._buf = full
            self._state = "text"
            return True

        if hit is not None:
            body, tag, remainder = hit
            confirmed = self._tool_opener_confirmed
            self._reset_tool_state()
            if tag == _TOOL_CLOSE:
                self._state = "text"
                parsed = _parse_single_tool_call(
                    body, id_prefix=self._id_prefix, param_schemas=self._param_schemas,
                )
                if parsed is not None:
                    self._tool_calls.append(parsed)
                    self._buf = remainder
                else:
                    inner_tool = body.find(_TOOL_OPEN)
                    if inner_tool != -1:
                        self._record_emit("text", _TOOL_OPEN + body[:inner_tool])
                        self._buf = body[inner_tool:] + _TOOL_CLOSE + remainder
                    else:
                        self._record_emit("text", _TOOL_OPEN + body + _TOOL_CLOSE)
                        self._buf = remainder
                return True
            if not confirmed:
                self._record_emit("text", _TOOL_OPEN + body)
            self._buf = ""
            self._state = "done"
            return False
        if final:
            body = "".join(self._tool_chunks)
            confirmed = self._tool_opener_confirmed
            self._reset_tool_state()
            if not confirmed:
                self._record_emit("text", _TOOL_OPEN + body)
            self._buf = ""
            self._state = "done"
            return False
        return False

    def _drain_text(self, *, final: bool) -> bool:
        match = _find_first_tag(self._buf, self._TEXT_TAGS)
        if match is not None:
            pos, tag = match
            if pos > 0:
                self._record_emit("text", self._buf[:pos])
            if tag == _THINK_OPEN:
                self._buf = self._buf[pos + len(_THINK_OPEN):]
                self._state = "thinking"
                return True
            if tag == _TOOL_OPEN:
                self._buf = self._buf[pos + len(_TOOL_OPEN):]
                self._reset_tool_state()
                self._state = "tool"
                return True
            # Control token like <|im_end|>: stop emitting remaining raw tokens.
            self._buf = ""
            self._state = "done"
            return False
        if final:
            self._record_emit("text", self._buf)
            self._buf = ""
            self._state = "done"
            return False
        hold = _trailing_tag_prefix_len(self._buf, self._TEXT_TAGS)
        safe = len(self._buf) - hold
        if safe > 0:
            self._record_emit("text", self._buf[:safe])
            self._buf = self._buf[safe:]
        return False

    def _drain(self, *, final: bool) -> None:
        while self._buf or (final and (self._state in {"thinking_tool", "tool"} or bool(self._pending))):
            if self._state == "done":
                self._buf = ""
                return
            if self._state == "thinking":
                if not self._drain_thinking(final=final):
                    return
            elif self._state == "thinking_tool":
                if not self._drain_thinking_tool(final=final):
                    return
            elif self._state == "tool":
                if not self._drain_tool(final=final):
                    return
            elif not self._drain_text(final=final):
                return


def normalize_tools(raw_tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize Anthropic, OpenAI, or bare tool definitions into standard function schemas."""
    if not raw_tools:
        return []
    result: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), Mapping):
            fn = dict(item["function"])
            result.append({"type": "function", "function": fn})
            continue
        if "function" in item and isinstance(item["function"], Mapping):
            result.append({"type": "function", "function": dict(item["function"])})
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        params = item.get("input_schema") or item.get("parameters") or {"type": "object", "properties": {}}
        fn_def: dict[str, Any] = {
            "name": name,
            "description": str(item.get("description") or ""),
            "parameters": dict(params) if isinstance(params, Mapping) else {"type": "object", "properties": {}},
        }
        result.append({"type": "function", "function": fn_def})
    return result


def _flatten_content_blocks(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif "content" in item:
                    parts.append(_flatten_content_blocks(item["content"]))
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False, allow_nan=False)


def normalize_chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI/Ollama messages so Jinja chat templates always receive dict tool arguments."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        entry = dict(msg)
        if "tool_calls" in entry and isinstance(entry["tool_calls"], Sequence):
            fixed_calls = []
            for call in entry["tool_calls"]:
                if not isinstance(call, Mapping):
                    continue
                call_copy = dict(call)
                fn = call_copy.get("function")
                if isinstance(fn, Mapping):
                    fn_copy = dict(fn)
                    fn_copy["arguments"] = _normalize_json_tool_arguments(fn_copy.get("arguments"))
                    call_copy["function"] = fn_copy
                fixed_calls.append(call_copy)
            entry["tool_calls"] = fixed_calls
        if entry.get("content") is None:
            entry["content"] = ""
        normalized.append(entry)
    return normalized


def _anthropic_assistant_message(content: Sequence[Any]) -> dict[str, Any]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "thinking":
            thinking_parts.append(str(block.get("thinking") or ""))
        elif btype == "tool_use":
            raw_input = block.get("input")
            args = dict(raw_input) if isinstance(raw_input, Mapping) else {}
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:20]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": args,
                    },
                }
            )
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if thinking_parts:
        assistant_msg["reasoning_content"] = "\n".join(thinking_parts)
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    return assistant_msg


def _anthropic_user_messages(role: str, content: Sequence[Any]) -> list[dict[str, Any]]:
    messages_out: list[dict[str, Any]] = []
    user_text_parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            user_text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "")
        if btype == "tool_result":
            tool_text = _flatten_content_blocks(block.get("content"))
            if block.get("is_error"):
                tool_text = f"Error: {tool_text}" if tool_text else "Error"
            tool_msg: dict[str, Any] = {"role": "tool", "content": tool_text}
            if block.get("tool_use_id"):
                tool_msg["tool_call_id"] = str(block["tool_use_id"])
            messages_out.append(tool_msg)
        elif btype == "text":
            user_text_parts.append(str(block.get("text") or ""))
    if user_text_parts:
        messages_out.append({"role": role, "content": "\n".join(user_text_parts)})
    return messages_out


def anthropic_to_chat_messages(
    system: Any,
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Anthropic Messages API system + messages into Jinja-compatible chat messages."""
    result: list[dict[str, Any]] = []
    sys_text = _flatten_content_blocks(system).strip()
    if sys_text:
        result.append({"role": "system", "content": sys_text})

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str) or content is None:
            result.append({"role": role, "content": "" if content is None else content})
        elif not isinstance(content, Sequence):
            result.append({"role": role, "content": _flatten_content_blocks(content)})
        elif role == "assistant":
            result.append(_anthropic_assistant_message(content))
        else:
            result.extend(_anthropic_user_messages(role, content))
    return result


def anthropic_stop_reason(done_reason: str, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_use"
    if done_reason == "length":
        return "max_tokens"
    if done_reason == "stop":
        return "stop_sequence"
    return "end_turn"


def anthropic_usage(input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> dict[str, int]:
    usage = {"input_tokens": int(input_tokens - cached_tokens), "output_tokens": int(output_tokens)}
    if cached_tokens:
        usage["cache_read_input_tokens"] = int(cached_tokens)
    return usage


def anthropic_message_response(
    msg_id: str,
    model: str,
    parsed: ParsedAssistantOutput,
    *,
    done_reason: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Build a complete Anthropic Messages API non-streaming response."""
    blocks: list[dict[str, Any]] = []
    if parsed.thinking:
        blocks.append({"type": "thinking", "thinking": parsed.thinking})
    if parsed.content or not parsed.tool_calls:
        blocks.append({"type": "text", "text": parsed.content})
    for call in parsed.tool_calls:
        blocks.append(call.to_anthropic())
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": anthropic_stop_reason(done_reason, bool(parsed.tool_calls)),
        "stop_sequence": None,
        "usage": anthropic_usage(input_tokens, output_tokens, cached_tokens),
    }


def anthropic_error_payload(error_type: str, message: str) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }


__all__ = [
    "ParsedAssistantOutput",
    "ParsedToolCall",
    "StreamingOutputSplitter",
    "anthropic_error_payload",
    "anthropic_message_response",
    "anthropic_stop_reason",
    "anthropic_to_chat_messages",
    "normalize_chat_messages",
    "normalize_tools",
    "parse_assistant_output",
    "strict_json_loads",
]
