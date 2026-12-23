# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for tool calling, thinking parsing, and Anthropic Messages API (/v1/messages)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.manager import ModelManager, ServeConfig
from flagmega.serving.protocol import (
    StreamingOutputSplitter,
    anthropic_to_chat_messages,
    normalize_chat_messages,
    normalize_tools,
    parse_assistant_output,
)
from flagmega.serving.server import OllamaServer
from flagmega.serving.store import ModelStore
from tests.serving.conftest import FakeBackend
from tests.serving.test_hub_and_store import _make_fake_executable_artifact, _make_tokenizer_dir


def _http_request(url: str, *, method: str = "POST", body: dict[str, Any] | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read().decode("utf-8")


def _parse_anthropic_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data_line = line[len("data: "):].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


class _QwenStyleTokenizer:
    """Mock tokenizer mirroring Qwen4's special-token behavior (<think>, <tool_call>, etc.)."""

    chat_template = "qwen-style"
    SPECIAL_IDS = {100, 101, 102, 103, 104}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._id_to_text = {
            100: "<|im_start|>assistant\n<think>\n",
            101: "</think>",
            102: "<tool_call>",
            103: "</tool_call>",
            104: "<|im_end|>",
            1: "Need ",
            2: "weather.",
            3: "\n",
            4: "<function=get_weather>\n",
            5: "<parameter=city>\nBeijing\n</parameter>\n",
            6: "<parameter=days>\n3\n</parameter>\n",
            7: "</function>\n",
            8: "Checking ",
            9: "now.",
            10: "Beijing is sunny, 24C.",
            11: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            12: "plain ",
            13: "token ",
        }

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [12, 13]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> list[int]:
        # Verify tool_calls arguments were normalized to dict (as Qwen4's Jinja template requires).
        for msg in messages:
            for call in msg.get("tool_calls") or []:
                assert isinstance(call["function"]["arguments"], dict)
        self.calls.append({
            "messages": messages,
            "tools": tools,
            "enable_thinking": enable_thinking,
        })
        base = [12] * max(2, len(messages) + (len(tools) if tools else 0))
        # Repeat extra tokens for long content so overflow tests can trigger capacity limits.
        total_chars = sum(len(str(m.get("content") or "")) for m in messages)
        if total_chars > 200:
            base.extend([13] * (total_chars // 10))
        base.append(100 if enable_thinking else 11)
        return base

    def decode(
        self,
        tokens: list[int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        parts = []
        for tok in tokens:
            if skip_special_tokens and tok in self.SPECIAL_IDS:
                continue
            parts.append(self._id_to_text.get(tok, ""))
        return "".join(parts)


class _ScriptedMultiTurnBackend(FakeBackend):
    """Backend emitting a tool call on turn 1 and a final text answer once tool_result arrives."""

    def __init__(self, *, capacity: int = 128) -> None:
        super().__init__()
        self.vocab_size = 256
        self.capacity = capacity
        self.closed = False
        self.num_layers = 2
        self._turn = 0
        self._scripts: list[list[int]] = [
            # Turn 1 (starts in <think>): thinking -> </think> -> text -> <tool_call>...</tool_call> -> EOS(104)
            [1, 2, 101, 3, 8, 9, 3, 102, 3, 4, 5, 6, 7, 103, 104],
            # Turn 2 (after tool_result): thinking -> </think> -> final answer -> EOS(104)
            [1, 2, 101, 3, 10, 104],
        ]
        self._active_script: list[int] = self._scripts[0]
        self._cursor = 0
        self._generated_any = False

    def _begin_next_turn(self) -> None:
        if self._generated_any:
            self._turn += 1
            self._active_script = self._scripts[min(self._turn, len(self._scripts) - 1)]
            self._cursor = 0
            self._generated_any = False

    def reset(self) -> None:
        super().reset()
        self._begin_next_turn()

    def rewind(self, length: int) -> None:
        super().rewind(length)
        self._begin_next_turn()

    def sample(self) -> int:
        self._generated_any = True
        tok = self._active_script[min(self._cursor, len(self._active_script) - 1)]
        self._cursor += 1
        return tok

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Protocol unit tests
# ---------------------------------------------------------------------------


def test_parse_qwen_xml_tool_calls_and_implicit_thinking():
    raw = (
        "Let me check the files.\n</think>\n"
        "Running bash now.\n"
        "<tool_call>\n"
        "<function=run_bash>\n"
        "<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n"
        "<parameter=dry_run>\nfalse\n</parameter>\n"
        "<parameter=meta>\n{\"a\": [1, 2]}\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>\nREADME.md\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    parsed = parse_assistant_output(raw, starts_in_thinking=True, id_prefix="toolu_")
    assert parsed.thinking == "Let me check the files."
    assert parsed.content == "Running bash now."
    assert len(parsed.tool_calls) == 2
    first, second = parsed.tool_calls
    assert first.id.startswith("toolu_")
    assert first.name == "run_bash"
    assert first.arguments == {"command": "ls -la", "timeout": 30, "dry_run": False, "meta": {"a": [1, 2]}}
    assert second.name == "read_file"
    assert second.arguments == {"path": "README.md"}


def test_parse_json_tool_call_and_explicit_think_tags():
    raw = '<think>Check weather</think>Sure!<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
    parsed = parse_assistant_output(raw, starts_in_thinking=False, id_prefix="call_")
    assert parsed.thinking == "Check weather"
    assert parsed.content == "Sure!"
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].id.startswith("call_")
    assert parsed.tool_calls[0].name == "get_weather"
    assert parsed.tool_calls[0].arguments == {"city": "Tokyo"}


def test_streaming_output_splitter_char_by_char_never_leaks_tags():
    raw = "thought1</think>visible text<tool_call><function=foo><parameter=x>1</parameter></function></tool_call>tail<|im_end|>"
    deltas: list[tuple[str, str]] = []
    splitter = StreamingOutputSplitter(lambda k, d: deltas.append((k, d)), starts_in_thinking=True)
    for ch in raw:
        splitter.feed(ch)
    splitter.finish()

    thinking = "".join(d for k, d in deltas if k == "thinking")
    text = "".join(d for k, d in deltas if k == "text")
    assert thinking == "thought1"
    assert text == "visible texttail"
    for forbidden in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<function=", "<|im_end|>"):
        assert forbidden not in thinking
        assert forbidden not in text


def test_anthropic_to_chat_messages_and_tool_normalization():
    system = [{"type": "text", "text": "You are Claude."}, {"type": "text", "text": "Be brief."}]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Check Tokyo weather"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Need tool."},
                {"type": "text", "text": "Calling weather."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "22C"}]},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "boom", "is_error": True},
                {"type": "text", "text": "Summarize."},
            ],
        },
    ]
    converted = anthropic_to_chat_messages(system, messages)
    assert converted[0] == {"role": "system", "content": "You are Claude.\nBe brief."}
    assert converted[1] == {"role": "user", "content": "Check Tokyo weather"}
    assert converted[2]["role"] == "assistant"
    assert converted[2]["reasoning_content"] == "Need tool."
    assert converted[2]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": {"city": "Tokyo"}}
    assert converted[3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "22C"}
    assert converted[4] == {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: boom"}
    assert converted[5] == {"role": "user", "content": "Summarize."}

    tools = normalize_tools([
        {
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ])
    assert tools == [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }]

    normalized = normalize_chat_messages([
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"k": 1}'}}],
        }
    ])
    assert normalized[0]["content"] == ""
    assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {"k": 1}


# ---------------------------------------------------------------------------
# HTTP integration tests (/v1/messages, /v1/chat/completions, /api/chat)
# ---------------------------------------------------------------------------


@pytest.fixture
def tool_server(tmp_path):
    artifact = _make_fake_executable_artifact(
        tmp_path / "qwen4_art", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "tok")
    store = ModelStore(tmp_path / "models", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.pull_model(str(artifact), profile, name="qwen4-local", checkpoint=tok_dir)

    tokenizer = _QwenStyleTokenizer()
    backend_holder: list[_ScriptedMultiTurnBackend] = []

    def load_backend(_record, _config):
        backend = _ScriptedMultiTurnBackend(capacity=64)
        backend_holder.append(backend)
        return backend

    def load_tok(_record, _backend, _config):
        return tokenizer, (104,)

    config = ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0)
    manager = ModelManager(store, config, backend_loader=load_backend, tokenizer_loader=load_tok)
    server = OllamaServer(("127.0.0.1", 0), manager, default_model="qwen4-local")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", tokenizer, backend_holder
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        thread.join(timeout=5)


def test_anthropic_messages_non_stream_and_multi_turn_tool_result(tool_server):
    base, tokenizer, _ = tool_server
    tools = [
        {
            "name": "get_weather",
            "description": "Look up weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]

    # Turn 1: send Claude Code model name -> falls back to default_model ("qwen4-local")
    status, _, raw = _http_request(
        f"{base}/v1/messages",
        body={
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "system": "You are helpful.",
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather in Beijing?"}],
        },
    )
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["model"] == "claude-sonnet-4-20250514"
    assert payload["stop_reason"] == "tool_use"
    blocks = payload["content"]
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]
    assert blocks[0]["thinking"] == "Need weather."
    assert blocks[1]["text"] == "Checking now."
    tool_block = blocks[2]
    assert tool_block["id"].startswith("toolu_")
    assert tool_block["name"] == "get_weather"
    assert tool_block["input"] == {"city": "Beijing", "days": 3}

    # Turn 2: send tool_result back
    status, _, raw2 = _http_request(
        f"{base}/v1/messages",
        body={
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Weather in Beijing?"},
                {"role": "assistant", "content": blocks},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": tool_block["id"], "content": "Sunny, 24C"}],
                },
            ],
        },
    )
    assert status == 200, raw2
    payload2 = json.loads(raw2)
    assert payload2["stop_reason"] == "end_turn"
    assert any(b["type"] == "text" and "24C" in b["text"] for b in payload2["content"])
    # Verify turn 2 passed role="tool" and tool_call_id into apply_chat_template
    last_call = tokenizer.calls[-1]
    assert any(m["role"] == "tool" and m.get("tool_call_id") == tool_block["id"] for m in last_call["messages"])


def test_anthropic_messages_streaming_sse_and_count_tokens(tool_server):
    base, tokenizer, _ = tool_server
    tools = [
        {
            "name": "get_weather",
            "description": "Look up weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]

    # count_tokens works with Claude background model names too
    status, _, count_raw = _http_request(
        f"{base}/v1/messages/count_tokens",
        body={
            "model": "claude-haiku-4-5-20251001",
            "system": "Brief",
            "tools": tools,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert status == 200, count_raw
    assert json.loads(count_raw)["input_tokens"] > 0
    assert tokenizer.calls[-1]["enable_thinking"] is False

    # Streaming /v1/messages
    status, content_type, raw_sse = _http_request(
        f"{base}/v1/messages",
        body={
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "stream": True,
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather in Beijing?"}],
        },
    )
    assert status == 200
    assert "text/event-stream" in content_type
    events = _parse_anthropic_sse(raw_sse)
    event_names = [name for name, _ in events]
    assert event_names[0] == "message_start"
    assert event_names[-2:] == ["message_delta", "message_stop"]

    thinking_text = "".join(
        data["delta"]["thinking"]
        for name, data in events
        if name == "content_block_delta" and data["delta"]["type"] == "thinking_delta"
    )
    visible_text = "".join(
        data["delta"]["text"]
        for name, data in events
        if name == "content_block_delta" and data["delta"]["type"] == "text_delta"
    )
    tool_starts = [
        data["content_block"]
        for name, data in events
        if name == "content_block_start" and data["content_block"]["type"] == "tool_use"
    ]
    tool_jsons = [
        data["delta"]["partial_json"]
        for name, data in events
        if name == "content_block_delta" and data["delta"]["type"] == "input_json_delta"
    ]
    assert thinking_text == "Need weather."
    assert visible_text.strip() == "Checking now."
    assert len(tool_starts) == 1
    assert tool_starts[0]["name"] == "get_weather"
    assert json.loads(tool_jsons[0]) == {"city": "Beijing", "days": 3}

    msg_delta = [data for name, data in events if name == "message_delta"][0]
    assert msg_delta["delta"]["stop_reason"] == "tool_use"


def test_anthropic_context_overflow_error(tool_server):
    base, _, _ = tool_server
    status, _, raw = _http_request(
        f"{base}/v1/messages",
        body={
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "x" * 1000}],
        },
    )
    assert status == 400
    payload = json.loads(raw)
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "invalid_request_error"
    msg = payload["error"]["message"]
    assert msg.startswith("prompt is too long: ")
    assert " tokens > 64 maximum" in msg


def test_openai_and_ollama_chat_tool_calls(tool_server):
    base, _, _ = tool_server
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    # OpenAI non-streaming
    status, _, raw = _http_request(
        f"{base}/v1/chat/completions",
        body={
            "model": "qwen4-local",
            "messages": [{"role": "user", "content": "Weather in Beijing?"}],
            "tools": openai_tools,
            "max_tokens": 64,
        },
    )
    assert status == 200, raw
    oai = json.loads(raw)
    choice = oai["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning_content"] == "Need weather."
    assert choice["message"]["tool_calls"][0]["id"].startswith("call_")
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Beijing", "days": 3}

    # Ollama non-streaming (reset backend turn 0 via new server call isn't needed; script 2 returns plain answer,
    # so let's also verify OpenAI streaming SSE emits tool_calls cleanly on a fresh request if we reset _turn).
    status, _, raw_ollama = _http_request(
        f"{base}/api/chat",
        body={
            "model": "qwen4-local",
            "messages": [{"role": "user", "content": "Follow up"}],
            "stream": False,
        },
    )
    assert status == 200, raw_ollama
    ol = json.loads(raw_ollama)
    assert ol["message"]["thinking"] == "Need weather."
    assert "24C" in ol["message"]["content"]


def test_openai_streaming_tool_calls(tmp_path):
    artifact = _make_fake_executable_artifact(
        tmp_path / "qwen4_art2", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "tok2")
    store = ModelStore(tmp_path / "models2", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.pull_model(str(artifact), profile, name="qwen4-stream", checkpoint=tok_dir)

    manager = ModelManager(
        store,
        ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0),
        backend_loader=lambda _r, _c: _ScriptedMultiTurnBackend(capacity=64),
        tokenizer_loader=lambda _r, _b, _c: (_QwenStyleTokenizer(), (104,)),
    )
    server = OllamaServer(("127.0.0.1", 0), manager, default_model="qwen4-stream")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        status, _, raw_sse = _http_request(
            f"{base}/v1/chat/completions",
            body={
                "model": "qwen4-stream",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
                "stream": True,
                "max_tokens": 64,
            },
        )
        assert status == 200
        chunks = [
            json.loads(line[len("data: "):])
            for line in raw_sse.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        tool_chunks = [c for c in chunks if "tool_calls" in c["choices"][0]["delta"]]
        assert len(tool_chunks) == 1
        tc = tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
        assert tc["index"] == 0
        assert tc["function"]["name"] == "get_weather"
        assert json.loads(tc["function"]["arguments"]) == {"city": "Beijing", "days": 3}
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

        # Ollama streaming /api/chat on a fresh turn 0 backend
        manager.unload("qwen4-stream")
        status, _, raw_ndjson = _http_request(
            f"{base}/api/chat",
            body={
                "model": "qwen4-stream",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
                "stream": True,
                "options": {"num_predict": 64},
            },
        )
        assert status == 200
        events = [json.loads(line) for line in raw_ndjson.splitlines() if line.strip()]
        assert any(e["message"].get("thinking") for e in events if not e["done"])
        final = events[-1]
        assert final["done"] is True
        assert final["message"]["tool_calls"] == [
            {"function": {"name": "get_weather", "arguments": {"city": "Beijing", "days": 3}}}
        ]
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        thread.join(timeout=5)
