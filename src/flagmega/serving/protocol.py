# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-call / thinking parsing and Anthropic Messages API protocol translation."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_CONTROL_TOKEN_RE = re.compile(r"<\|(?:im_end|im_start|endoftext|eot_id)\|>.*$", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)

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
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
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


def _coerce_xml_value(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if text[0] in '{["0123456789-' or text in {"true", "false", "null"}:
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def _parse_single_tool_call(body: str, *, id_prefix: str = "toolu_") -> ParsedToolCall | None:
    stripped = body.strip()
    if not stripped:
        return None
    # Format 1: Qwen4 XML <function=NAME><parameter=KEY>VAL</parameter></function>
    fn_match = _XML_FUNCTION_RE.search(stripped)
    if fn_match is not None:
        name = fn_match.group(1).strip()
        inner = fn_match.group(2)
        args: dict[str, Any] = {}
        for param_match in _XML_PARAM_RE.finditer(inner):
            key = param_match.group(1).strip()
            val_raw = param_match.group(2)
            # Preserve exact string content when it is not a JSON literal/object.
            if val_raw.startswith("\n"):
                val_raw = val_raw[1:]
            if val_raw.endswith("\n"):
                val_raw = val_raw[:-1]
            args[key] = _coerce_xml_value(val_raw)
        if name:
            return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args)

    # Format 2: JSON {"name": ..., "arguments": {...}}
    try:
        obj = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(obj, Mapping):
        return None
    name = str(obj.get("name") or "").strip()
    if not name:
        return None
    raw_args = obj.get("arguments", obj.get("input", {}))
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except ValueError:
            raw_args = {"raw": raw_args}
    args_dict = dict(raw_args) if isinstance(raw_args, Mapping) else {}
    return ParsedToolCall(id=f"{id_prefix}{uuid.uuid4().hex[:20]}", name=name, arguments=args_dict)


def parse_assistant_output(
    raw_text: str,
    *,
    starts_in_thinking: bool = False,
    id_prefix: str = "toolu_",
) -> ParsedAssistantOutput:
    """Split raw decoded assistant text into thinking, visible text, and tool calls."""
    cleaned = _CONTROL_TOKEN_RE.sub("", raw_text)
    thinking_parts: list[str] = []
    rest = cleaned

    if starts_in_thinking:
        if rest.startswith(_THINK_OPEN):
            rest = rest[len(_THINK_OPEN):]
        close_idx = rest.find(_THINK_CLOSE)
        if close_idx != -1:
            thinking_parts.append(rest[:close_idx].strip())
            rest = rest[close_idx + len(_THINK_CLOSE):]
        else:
            # Output hit max_tokens before closing </think>; treat as thinking only if no tool call appeared.
            if _TOOL_OPEN not in rest:
                return ParsedAssistantOutput(content="", thinking=rest.strip(), tool_calls=())
    else:
        while _THINK_OPEN in rest:
            open_idx = rest.find(_THINK_OPEN)
            close_idx = rest.find(_THINK_CLOSE, open_idx + len(_THINK_OPEN))
            if close_idx == -1:
                thinking_parts.append(rest[open_idx + len(_THINK_OPEN):].strip())
                rest = rest[:open_idx]
                break
            thinking_parts.append(rest[open_idx + len(_THINK_OPEN):close_idx].strip())
            rest = rest[:open_idx] + rest[close_idx + len(_THINK_CLOSE):]

    tool_calls: list[ParsedToolCall] = []

    def _collect(match: re.Match[str]) -> str:
        parsed = _parse_single_tool_call(match.group(1), id_prefix=id_prefix)
        if parsed is not None:
            tool_calls.append(parsed)
            return ""
        return match.group(0)

    visible = _TOOL_CALL_BLOCK_RE.sub(_collect, rest).strip()
    thinking = "\n".join(part for part in thinking_parts if part)
    return ParsedAssistantOutput(content=visible, thinking=thinking, tool_calls=tuple(tool_calls))


def _trailing_tag_prefix_len(text: str, tags: Sequence[str]) -> int:
    hold = 0
    for tag in tags:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                hold = max(hold, length)
                break
    return hold


class StreamingOutputSplitter:
    """Incrementally split raw model text into ('thinking'|'text', delta) while buffering tool calls."""

    def __init__(
        self,
        emit: Callable[[str, str], None],
        *,
        starts_in_thinking: bool = False,
    ) -> None:
        self._emit = emit
        self._state = "thinking" if starts_in_thinking else "text"
        self._buf = ""

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        self._buf += chunk
        self._drain(final=False)

    def finish(self) -> None:
        self._drain(final=True)

    def _drain(self, *, final: bool) -> None:
        while self._buf:
            if self._state == "done":
                self._buf = ""
                return
            if self._state == "thinking":
                idx = self._buf.find(_THINK_CLOSE)
                if idx != -1:
                    if idx > 0:
                        self._emit("thinking", self._buf[:idx])
                    self._buf = self._buf[idx + len(_THINK_CLOSE):]
                    self._state = "text"
                    continue
                if final:
                    self._emit("thinking", self._buf)
                    self._buf = ""
                    return
                hold = _trailing_tag_prefix_len(self._buf, (_THINK_CLOSE,))
                safe = len(self._buf) - hold
                if safe > 0:
                    self._emit("thinking", self._buf[:safe])
                    self._buf = self._buf[safe:]
                return

            if self._state == "tool":
                idx = self._buf.find(_TOOL_CLOSE)
                if idx != -1:
                    # Drop raw XML tool block from text stream; structured tool_calls are emitted at block boundary.
                    self._buf = self._buf[idx + len(_TOOL_CLOSE):]
                    self._state = "text"
                    continue
                if final:
                    self._buf = ""
                return

            # state == "text"
            think_idx = self._buf.find(_THINK_OPEN)
            tool_idx = self._buf.find(_TOOL_OPEN)
            ctrl_idx = self._buf.find("<|")
            candidates = [(i, k) for i, k in ((think_idx, "think"), (tool_idx, "tool"), (ctrl_idx, "ctrl")) if i != -1]
            if candidates:
                pos, kind = min(candidates, key=lambda item: item[0])
                if pos > 0:
                    self._emit("text", self._buf[:pos])
                if kind == "think":
                    self._buf = self._buf[pos + len(_THINK_OPEN):]
                    self._state = "thinking"
                    continue
                if kind == "tool":
                    self._buf = self._buf[pos + len(_TOOL_OPEN):]
                    self._state = "tool"
                    continue
                # Control token like <|im_end|>: stop emitting remaining raw tokens.
                self._buf = ""
                self._state = "done"
                return
            if final:
                self._emit("text", self._buf)
                self._buf = ""
                return
            hold = _trailing_tag_prefix_len(self._buf, (_THINK_OPEN, _TOOL_OPEN, "<|im_end|>", "<|endoftext|>"))
            safe = len(self._buf) - hold
            if safe > 0:
                self._emit("text", self._buf[:safe])
                self._buf = self._buf[safe:]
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
    return json.dumps(content, ensure_ascii=False)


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
                    raw_args = fn_copy.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            fn_copy["arguments"] = parsed if isinstance(parsed, Mapping) else {"value": parsed}
                        except ValueError:
                            fn_copy["arguments"] = {"raw": raw_args}
                    elif raw_args is None:
                        fn_copy["arguments"] = {}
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
]
