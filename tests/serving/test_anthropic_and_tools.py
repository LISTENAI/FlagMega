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


@pytest.mark.parametrize("ctrl", ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>"))
def test_streaming_splitter_preserves_bare_pipe_and_stops_on_all_control_tokens(ctrl):
    # Ordinary code containing "<|" or near-miss tokens must never truncate the stream.
    prose = "result = f <| x + 1  # also <|unknown|> and <|im_endx|>"
    deltas: list[tuple[str, str]] = []
    splitter = StreamingOutputSplitter(lambda k, d: deltas.append((k, d)), starts_in_thinking=False)
    for ch in prose:
        splitter.feed(ch)
    splitter.finish()
    assert "".join(d for k, d in deltas if k == "text") == prose
    assert parse_assistant_output(prose, starts_in_thinking=False).content == prose

    # All four control tokens must stop streaming in text, thinking, and tool states without leaking.
    for state_raw, starts_in_thinking, expected_kind, expected_text in (
        (f"visible <| ok{ctrl}leaked", False, "text", "visible <| ok"),
        (f"still thinking <| ok{ctrl}leaked", True, "thinking", "still thinking <| ok"),
        (f"before<tool_call><function=foo><parameter=x>partial{ctrl}</tool_call>leaked", False, "text", "before"),
        (f"before<tool_call>partial{ctrl}</tool_call>leaked", False, "text", "before<tool_call>partial"),
        (f"{ctrl}leaked", True, "thinking", ""),
        (f"<think{ctrl}leaked", True, "thinking", "<think"),
    ):
        out: list[tuple[str, str]] = []
        sp = StreamingOutputSplitter(
            lambda k, d, sink=out: sink.append((k, d)),
            starts_in_thinking=starts_in_thinking,
        )
        for ch in state_raw:
            sp.feed(ch)
        sp.finish()
        emitted = "".join(d for k, d in out if k == expected_kind)
        assert emitted == expected_text
        for _, chunk in out:
            assert ctrl not in chunk
            assert "leaked" not in chunk

    # Control-truncated unclosed <tool_call> matches streaming and batch parity.
    truncated = f"before<tool_call><function=foo><parameter=x>partial{ctrl}</tool_call>leaked"
    parsed_trunc = parse_assistant_output(truncated, starts_in_thinking=False)
    assert parsed_trunc.content == "before"
    assert parsed_trunc.tool_calls == ()

    literal_before_ctrl = f"before<tool_call>partial{ctrl}</tool_call>leaked"
    parsed_lit = parse_assistant_output(literal_before_ctrl, starts_in_thinking=False)
    assert parsed_lit.content == "before<tool_call>partial"
    assert parsed_lit.tool_calls == ()


def test_qwen_xml_tool_call_preserves_indentation_whitespace_and_blank_lines():
    raw = (
        "<tool_call>\n"
        "<function=Edit>\n"
        "<parameter=old_string>\n"
        "    if ready:\n"
        "        return value\n"
        "\n"
        "</parameter>\n"
        "<parameter=quoted_col0>\n"
        '"hello"\n'
        "</parameter>\n"
        "<parameter=quoted_escape>\n"
        '"a\\nb"\n'
        "</parameter>\n"
        "<parameter=indented_quote>\n"
        '    "hello"\n'
        "</parameter>\n"
        "<parameter=indented_num>\n"
        "    42\n"
        "</parameter>\n"
        "<parameter=spaces_only>\n"
        "    \n"
        "</parameter>\n"
        "<parameter=inline_padded_num> 30 </parameter>\n"
        "<parameter=crlf_block>\r\n"
        "    line1\r\n"
        "    line2\r\n"
        "</parameter>\n"
        "<parameter=multiline_json>\n"
        "{\n"
        '  "k": [1, 2]\n'
        "}\n"
        "</parameter>\n"
        "<parameter=empty_none></parameter>\n"
        "<parameter=empty_lf>\n</parameter>\n"
        "<parameter=empty_crlf>\r\n</parameter>\n"
        "<parameter=empty_two_lf>\n\n</parameter>\n"
        "<parameter=one_lf>\n\n\n</parameter>\n"
        "<parameter=empty_two_crlf>\r\n\r\n</parameter>\n"
        "<parameter=neg_inf>\n-Infinity\n</parameter>\n"
        "<parameter=huge_float>\n1e99999\n</parameter>\n"
        "<parameter=nan_obj>\n{\"a\": NaN}\n</parameter>\n"
        "<parameter=count>\n"
        "30\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = parse_assistant_output(raw, starts_in_thinking=False)
    assert len(parsed.tool_calls) == 1
    args = parsed.tool_calls[0].arguments
    assert args["old_string"] == "    if ready:\n        return value\n"
    assert args["quoted_col0"] == '"hello"'
    assert args["quoted_escape"] == '"a\\nb"'
    assert args["indented_quote"] == '    "hello"'
    assert args["indented_num"] == "    42"
    assert args["spaces_only"] == "    "
    assert args["inline_padded_num"] == " 30 "
    assert args["crlf_block"] == "    line1\r\n    line2"
    assert args["multiline_json"] == {"k": [1, 2]}
    assert args["empty_none"] == ""
    assert args["empty_lf"] == ""
    assert args["empty_crlf"] == ""
    assert args["empty_two_lf"] == ""
    assert args["one_lf"] == "\n"
    assert args["empty_two_crlf"] == ""
    assert args["neg_inf"] == "-Infinity"
    assert args["huge_float"] == "1e99999"
    assert args["nan_obj"] == '{"a": NaN}'
    assert args["count"] == 30
    # All parsed arguments must serialize cleanly as strict RFC 8259 JSON (no NaN/Infinity).
    assert json.loads(json.dumps(args, allow_nan=False)) == args


@pytest.mark.parametrize("starts_in_thinking", (True, False))
def test_xml_tool_call_containing_think_and_function_tags_stays_intact(starts_in_thinking):
    prefix = "<think>Editing protocol.py</think>\nEditing now.\n"
    raw = (
        f"{prefix}"
        "<tool_call>\n"
        "<function=Edit>\n"
        '<parameter=old_string>\n_THINK_OPEN = "<think>"\nraw = \'<function=x></function>\'\n</parameter>\n'
        '<parameter=new_string>\n_THINK_OPEN = "<think>"\n_THINK_CLOSE = "</think>"\n</parameter>\n'
        "</function>\n"
        "</tool_call>"
    )
    parsed = parse_assistant_output(raw, starts_in_thinking=starts_in_thinking)
    assert parsed.thinking == "Editing protocol.py"
    assert parsed.content == "Editing now."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "Edit"
    assert parsed.tool_calls[0].arguments == {
        "old_string": '_THINK_OPEN = "<think>"\nraw = \'<function=x></function>\'',
        "new_string": '_THINK_OPEN = "<think>"\n_THINK_CLOSE = "</think>"',
    }

    deltas: list[tuple[str, str]] = []
    splitter = StreamingOutputSplitter(lambda k, d: deltas.append((k, d)), starts_in_thinking=starts_in_thinking)
    for ch in raw:
        splitter.feed(ch)
    splitter.finish()
    assert "".join(d for k, d in deltas if k == "thinking") == "Editing protocol.py"
    assert "".join(d for k, d in deltas if k == "text").strip() == "Editing now."


def test_streaming_and_batch_parity_for_leading_and_repeated_think_blocks():
    raw = "<think>thought1</think>ans1<think>thought2</think>ans2<|im_end|>junk"
    deltas: list[tuple[str, str]] = []
    splitter = StreamingOutputSplitter(lambda k, d: deltas.append((k, d)), starts_in_thinking=True)
    for ch in raw:
        splitter.feed(ch)
    splitter.finish()

    stream_thinking = "".join(d for k, d in deltas if k == "thinking")
    stream_text = "".join(d for k, d in deltas if k == "text")
    assert stream_thinking == "thought1thought2"
    assert stream_text == "ans1ans2"

    parsed = parse_assistant_output(raw, starts_in_thinking=True)
    assert parsed.thinking == "thought1\nthought2"
    assert parsed.content == "ans1ans2"

    # Partial "<think>" prefixes that diverge or end at EOF must not be dropped.
    for edge_raw, exp_think, exp_text in (
        ("<table/>note</think>ok", "<table/>note", "ok"),
        ("<th", "<th", ""),
        ("<think>", "", ""),
        ("<think></think>ans", "", "ans"),
        ("</think>direct", "", "direct"),
        ("I will use <tool_call> tag</think>ok", "I will use <tool_call> tag", "ok"),
        ("Still thinking about <tool_call> syntax", "Still thinking about <tool_call> syntax", ""),
    ):
        edge_deltas: list[tuple[str, str]] = []
        sp = StreamingOutputSplitter(
            lambda k, d, sink=edge_deltas: sink.append((k, d)),
            starts_in_thinking=True,
        )
        for ch in edge_raw:
            sp.feed(ch)
        sp.finish()
        sp.finish()  # Idempotent finish.
        assert "".join(d for k, d in edge_deltas if k == "thinking") == exp_think
        assert "".join(d for k, d in edge_deltas if k == "text") == exp_text
        edge_parsed = parse_assistant_output(edge_raw, starts_in_thinking=True)
        assert edge_parsed.thinking == exp_think.strip()
        assert edge_parsed.content == exp_text.strip()

    # Model forgets </think> before emitting a real tool call: suppress raw XML in thinking stream & parse tool call.
    no_close = (
        "Let me call bash\n"
        "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    )
    nc_deltas: list[tuple[str, str]] = []
    nc_sp = StreamingOutputSplitter(lambda k, d: nc_deltas.append((k, d)), starts_in_thinking=True)
    for ch in no_close:
        nc_sp.feed(ch)
    nc_sp.finish()
    assert "".join(d for k, d in nc_deltas if k == "thinking").strip() == "Let me call bash"
    assert "".join(d for k, d in nc_deltas if k == "text") == ""
    nc_parsed = parse_assistant_output(no_close, starts_in_thinking=True)
    assert nc_parsed.thinking == "Let me call bash"
    assert nc_parsed.content == ""
    assert len(nc_parsed.tool_calls) == 1
    assert nc_parsed.tool_calls[0].name == "Bash"
    assert nc_parsed.tool_calls[0].arguments == {"command": "ls"}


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


@pytest.mark.parametrize("starts_in_thinking", (True, False))
def test_closed_thinking_preserves_complete_tool_call_example_in_streaming_and_batch(starts_in_thinking):
    example = "<tool_call><function=read_file><parameter=path>a.py</parameter></function></tool_call>"
    prefix = "" if starts_in_thinking else "<think>"
    raw = f"{prefix}Before example {example} after example.</think>Final answer.<|im_end|>"

    parsed = parse_assistant_output(raw, starts_in_thinking=starts_in_thinking)
    assert parsed.thinking == f"Before example {example} after example."
    assert parsed.content == "Final answer."
    assert parsed.tool_calls == ()

    deltas: list[tuple[str, str]] = []
    splitter = StreamingOutputSplitter(
        lambda k, d: deltas.append((k, d)),
        starts_in_thinking=starts_in_thinking,
    )
    for ch in raw:
        splitter.feed(ch)
    splitter.finish()
    streamed_thinking = "".join(d for k, d in deltas if k == "thinking")
    streamed_text = "".join(d for k, d in deltas if k == "text")
    assert streamed_thinking == parsed.thinking
    assert streamed_text == parsed.content
    assert splitter.parsed() == parsed

    # Even a closed thinking example whose Edit argument embeds a literal </think> must stay intact
    # for both starts_in_thinking=True and explicit <think> (starts_in_thinking=False).
    nested_example = (
        "<tool_call><function=Edit>"
        "<parameter=old_string>\n</think>\n</parameter>"
        "<parameter=new_string>\nx\n</parameter>"
        "</function></tool_call>"
    )
    raw_nested = f"{prefix}Example: {nested_example} done.</think>Visible."
    parsed_nested = parse_assistant_output(raw_nested, starts_in_thinking=starts_in_thinking)
    assert parsed_nested.thinking == f"Example: {nested_example} done."
    assert parsed_nested.content == "Visible."
    assert parsed_nested.tool_calls == ()
    nested_deltas: list[tuple[str, str]] = []
    nested_sp = StreamingOutputSplitter(
        lambda k, d: nested_deltas.append((k, d)),
        starts_in_thinking=starts_in_thinking,
    )
    for ch in raw_nested:
        nested_sp.feed(ch)
    nested_sp.finish()
    assert "".join(d for k, d in nested_deltas if k == "thinking") == parsed_nested.thinking
    assert "".join(d for k, d in nested_deltas if k == "text") == parsed_nested.content

    # Repeated <think> block containing a literal </think> inside a <tool_call> example.
    if starts_in_thinking:
        raw_rep = f"t1</think>mid<think>Ex {nested_example} end</think>Visible"
        parsed_rep = parse_assistant_output(raw_rep, starts_in_thinking=True)
        assert parsed_rep.thinking == f"t1\nEx {nested_example} end"
        assert parsed_rep.content == "midVisible"
        assert parsed_rep.tool_calls == ()

    # Relaxed JSON tool call rejected only for 1e999 must not split thinking on an embedded </think>.
    raw_inf_think = (
        f'{prefix}Ex <tool_call>{{"name":"Edit","arguments":{{"old":"</think>","x":1e999}}}}'
        "</tool_call> end</think>Visible"
    )
    parsed_inf_think = parse_assistant_output(raw_inf_think, starts_in_thinking=starts_in_thinking)
    assert parsed_inf_think.thinking == (
        'Ex <tool_call>{"name":"Edit","arguments":{"old":"</think>","x":1e999}}</tool_call> end'
    )
    assert parsed_inf_think.content == "Visible"
    assert parsed_inf_think.tool_calls == ()


def test_omitted_close_think_recovery_preserves_literal_close_think_in_tool_arguments():
    xml_raw = (
        "Need to edit protocol.py\n"
        "<tool_call>\n"
        "<function=Edit>\n"
        "<parameter=old_string>\n_THINK_CLOSE = \"</think>\"\n</parameter>\n"
        "<parameter=new_string>\n_THINK_CLOSE = \"</thought>\"\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    json_raw = (
        "Need to edit protocol.py\n"
        '<tool_call>{"name": "Edit", "arguments": {"old_string": "</think>", "new_string": "x"}}</tool_call>'
    )
    for raw, expected_old, expected_new in (
        (xml_raw, '_THINK_CLOSE = "</think>"', '_THINK_CLOSE = "</thought>"'),
        (json_raw, "</think>", "x"),
    ):
        parsed = parse_assistant_output(raw, starts_in_thinking=True)
        assert parsed.thinking == "Need to edit protocol.py"
        assert parsed.content == ""
        assert len(parsed.tool_calls) == 1
        assert parsed.tool_calls[0].name == "Edit"
        assert parsed.tool_calls[0].arguments == {"old_string": expected_old, "new_string": expected_new}

        deltas: list[tuple[str, str]] = []
        sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=True)
        for ch in raw:
            sp.feed(ch)
        sp.finish()
        assert "".join(d for k, d in deltas if k == "thinking").strip() == parsed.thinking
        assert "".join(d for k, d in deltas if k == "text") == ""
        assert sp.parsed().tool_calls[0].arguments == parsed.tool_calls[0].arguments

    # Prose <tool_call>, unclosed/stray <tool_call>, or malformed JSON before real </think> or real <tool_call>.
    for starts, edge_raw, exp_thinking, exp_text, exp_tools in (
        (True, "Talk about <tool_call> tags.</think>Hello!", "Talk about <tool_call> tags.", "Hello!", ()),
        (True, "Draft <tool_call><function=broken</think>Answer.", "Draft <tool_call><function=broken", "Answer.", ()),
        (
            True,
            "Draft <tool_call><function=broken</think>Answer "
            "<tool_call><function=ok><parameter=x>1</parameter></function></tool_call>",
            "Draft <tool_call><function=broken",
            "Answer",
            (("ok", {"x": 1}),),
        ),
        (
            True,
            "Draft <tool_call><function=Read>\nOops</think>Answer "
            "<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>",
            "Draft <tool_call><function=Read>\nOops",
            "Answer",
            (("Bash", {"command": "ls"}),),
        ),
        (
            False,
            "Hello <tool_call><function=Read>\nActually "
            "<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>",
            "",
            "Hello <tool_call><function=Read>\nActually",
            (("Bash", {"command": "ls"}),),
        ),
        (
            True,
            "Draft <tool_call>{bad\nActually:\n"
            "<tool_call><function=ok><parameter=x>1</parameter></function></tool_call>",
            "Draft <tool_call>{bad\nActually:",
            "",
            (("ok", {"x": 1}),),
        ),
        (
            True,
            'Draft <tool_call>{bad}</think><tool_call><function=ping><parameter=n>1</parameter></function></tool_call>',
            "Draft <tool_call>{bad}",
            "",
            (("ping", {"n": 1}),),
        ),
        (
            False,
            "<think>Need bash\n<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>",
            "Need bash",
            "",
            (("Bash", {"command": "ls"}),),
        ),
        (
            False,
            "<tool_call><function=a><parameter=x>1</parameter></function>"
            "<function=b><parameter=y>2</parameter></function></tool_call>",
            "",
            "<tool_call><function=a><parameter=x>1</parameter></function>"
            "<function=b><parameter=y>2</parameter></function></tool_call>",
            (),
        ),
    ):
        parsed_edge = parse_assistant_output(edge_raw, starts_in_thinking=starts)
        assert parsed_edge.thinking == exp_thinking
        assert parsed_edge.content == exp_text
        assert tuple((c.name, c.arguments) for c in parsed_edge.tool_calls) == exp_tools

        deltas = []
        sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=starts)
        for ch in edge_raw:
            sp.feed(ch)
        sp.finish()
        assert "".join(d for k, d in deltas if k == "thinking").strip() == exp_thinking
        assert "".join(d for k, d in deltas if k == "text").strip() == exp_text
        assert tuple((c.name, c.arguments) for c in sp.parsed().tool_calls) == exp_tools


def test_xml_value_coercion_respects_declared_tool_parameter_schema():
    tools = [
        {
            "name": "search",
            "input_schema": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "offset": {"type": ["integer", "null"]},
                    "threshold": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "enabled": {"type": "boolean"},
                    "tags": {"type": "array"},
                    "query": {"type": "string"},
                    "code": {"type": "string"},
                    "flexible": {"type": ["string", "integer"]},
                    "nullable_int": {"type": "integer", "nullable": True},
                    "enum_int": {"enum": [1, 2, 3]},
                    "ref_int": {"$ref": "#/$defs/Count"},
                    "all_of_bool": {"allOf": [{"type": "boolean"}]},
                },
                "$defs": {"Count": {"type": "integer"}},
            },
        }
    ]
    raw = (
        "<tool_call>\n"
        "<function=search>\n"
        "<parameter=limit> 3 </parameter>\n"
        "<parameter=offset> null </parameter>\n"
        "<parameter=threshold> 0.75 </parameter>\n"
        "<parameter=enabled> true </parameter>\n"
        "<parameter=tags> [\"a\", \"b\"] </parameter>\n"
        "<parameter=query> 3 </parameter>\n"
        "<parameter=code>42</parameter>\n"
        "<parameter=flexible> 7 </parameter>\n"
        "<parameter=nullable_int> null </parameter>\n"
        "<parameter=enum_int> 2 </parameter>\n"
        "<parameter=ref_int> 9 </parameter>\n"
        "<parameter=all_of_bool> false </parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = parse_assistant_output(raw, starts_in_thinking=False, tools=tools)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].arguments == {
        "limit": 3,
        "offset": None,
        "threshold": 0.75,
        "enabled": True,
        "tags": ["a", "b"],
        "query": " 3 ",
        "code": "42",
        "flexible": " 7 ",
        "nullable_int": None,
        "enum_int": 2,
        "ref_int": 9,
        "all_of_bool": False,
    }
    assert type(parsed.tool_calls[0].arguments["limit"]) is int
    assert type(parsed.tool_calls[0].arguments["enabled"]) is bool

    # Non-finite overflow in a typed numeric XML parameter must still fall back safely to string.
    overflow_raw = "<tool_call><function=search><parameter=threshold> 1e999 </parameter></function></tool_call>"
    parsed_ov = parse_assistant_output(overflow_raw, starts_in_thinking=False, tools=tools)
    assert parsed_ov.tool_calls[0].arguments == {"threshold": " 1e999 "}

    # Schema composition: allOf intersection, root $ref (chained/cyclic), number∩integer, and nullable allOf.
    composed_tools = [
        {
            "name": "composed",
            "input_schema": {
                "$ref": "#/$defs/InputAlias",
                "$defs": {
                    "InputAlias": {"$ref": "#/$defs/InputObj"},
                    "Count": {"type": "integer"},
                    "Cycle": {"$ref": "#/$defs/Cycle"},
                    "InputObj": {
                        "type": "object",
                        "allOf": [
                            {
                                "properties": {
                                    "limit": {"type": "integer"},
                                    "strict_str": {
                                        "allOf": [{"type": ["string", "integer"]}, {"type": "string"}],
                                    },
                                    "narrowed_prop": {"type": ["string", "integer"]},
                                    "num_and_int": {
                                        "allOf": [{"type": "number"}, {"type": "integer"}],
                                    },
                                    "desc_and_int": {
                                        "allOf": [{"description": "max items"}, {"type": "integer"}],
                                    },
                                    "contradiction": {
                                        "allOf": [{"type": "string"}, {"type": "integer"}],
                                    },
                                    "nullable_ref": {
                                        "allOf": [{"$ref": "#/$defs/Count"}],
                                        "nullable": True,
                                    },
                                    "cycle_prop": {"$ref": "#/$defs/Cycle"},
                                }
                            },
                            {"properties": {"narrowed_prop": {"type": "string"}}},
                        ],
                    },
                },
            },
        },
        {
            "name": "cyclic_root",
            "input_schema": {
                "$ref": "#/$defs/Loop",
                "$defs": {"Loop": {"$ref": "#/$defs/Loop"}},
            },
        },
    ]
    composed_raw = (
        "<tool_call><function=composed>"
        "<parameter=limit> 3 </parameter>"
        "<parameter=strict_str>42</parameter>"
        "<parameter=narrowed_prop>99</parameter>"
        "<parameter=num_and_int> 7 </parameter>"
        "<parameter=desc_and_int> 5 </parameter>"
        "<parameter=contradiction>42</parameter>"
        "<parameter=nullable_ref> null </parameter>"
        "<parameter=cycle_prop>12</parameter>"
        "</function></tool_call>"
    )
    parsed_comp = parse_assistant_output(composed_raw, starts_in_thinking=False, tools=composed_tools)
    assert len(parsed_comp.tool_calls) == 1
    assert parsed_comp.tool_calls[0].arguments == {
        "limit": 3,
        "strict_str": "42",
        "narrowed_prop": "99",
        "num_and_int": 7,
        "desc_and_int": 5,
        "contradiction": "42",
        "nullable_ref": None,
        "cycle_prop": 12,
    }
    assert type(parsed_comp.tool_calls[0].arguments["limit"]) is int
    assert type(parsed_comp.tool_calls[0].arguments["strict_str"]) is str
    assert type(parsed_comp.tool_calls[0].arguments["narrowed_prop"]) is str

    # Non-integer float against allOf(number, integer) must not coerce to float.
    float_raw = "<tool_call><function=composed><parameter=num_and_int> 3.5 </parameter></function></tool_call>"
    parsed_flt = parse_assistant_output(float_raw, starts_in_thinking=False, tools=composed_tools)
    assert parsed_flt.tool_calls[0].arguments == {"num_and_int": " 3.5 "}

    # Integral decimals for integer-typed schemas preserve numeric int values (JSON Schema numeric semantics).
    integral_decimal_raw = (
        "<tool_call><function=search>"
        "<parameter=limit>3.0</parameter>"
        "<parameter=offset> 1e2 </parameter>"
        "<parameter=nullable_int>-0.0</parameter>"
        "<parameter=flexible>4.0</parameter>"
        "<parameter=threshold>3.0</parameter>"
        "<parameter=query>3.0</parameter>"
        "</function></tool_call>"
    )
    parsed_dec = parse_assistant_output(integral_decimal_raw, starts_in_thinking=False, tools=tools)
    assert parsed_dec.tool_calls[0].arguments == {
        "limit": 3,
        "offset": 100,
        "nullable_int": 0,
        "flexible": 4,
        "threshold": 3.0,
        "query": "3.0",
    }
    assert type(parsed_dec.tool_calls[0].arguments["limit"]) is int
    assert type(parsed_dec.tool_calls[0].arguments["offset"]) is int
    assert type(parsed_dec.tool_calls[0].arguments["nullable_int"]) is int
    assert type(parsed_dec.tool_calls[0].arguments["flexible"]) is int
    assert type(parsed_dec.tool_calls[0].arguments["threshold"]) is float

    composed_dec_raw = (
        "<tool_call><function=composed>"
        "<parameter=limit> 3.0 </parameter>"
        "<parameter=num_and_int> 7.0 </parameter>"
        "</function></tool_call>"
    )
    parsed_comp_dec = parse_assistant_output(composed_dec_raw, starts_in_thinking=False, tools=composed_tools)
    assert parsed_comp_dec.tool_calls[0].arguments == {"limit": 3, "num_and_int": 7}
    assert type(parsed_comp_dec.tool_calls[0].arguments["limit"]) is int
    assert type(parsed_comp_dec.tool_calls[0].arguments["num_and_int"]) is int

    # Exact decimal precision: no float64 underflow/rounding/precision-loss on integer schemas.
    precision_raw = (
        "<tool_call><function=search>"
        "<parameter=limit>9007199254740993.0</parameter>"
        "<parameter=offset>1e25</parameter>"
        "<parameter=nullable_int>1e-400</parameter>"
        "<parameter=ref_int>10000000000000000.5</parameter>"
        "</function></tool_call>"
    )
    parsed_prec = parse_assistant_output(precision_raw, starts_in_thinking=False, tools=tools)
    assert parsed_prec.tool_calls[0].arguments == {
        "limit": 9007199254740993,
        "offset": 10**25,
        "nullable_int": "1e-400",
        "ref_int": "10000000000000000.5",
    }
    assert type(parsed_prec.tool_calls[0].arguments["limit"]) is int
    assert type(parsed_prec.tool_calls[0].arguments["offset"]) is int

    # Cyclic root $ref must terminate cleanly without recursion errors.
    cyc_raw = "<tool_call><function=cyclic_root><parameter=x>1</parameter></function></tool_call>"
    parsed_cyc = parse_assistant_output(cyc_raw, starts_in_thinking=False, tools=composed_tools)
    assert parsed_cyc.tool_calls[0].arguments == {"x": 1}


def test_visible_text_preserves_literal_tool_call_opener_across_chunks_and_eof():
    cases = (
        (
            "Use the literal `<tool_call>` marker here. This is the answer.",
            "Use the literal `<tool_call>` marker here. This is the answer.",
            (),
        ),
        (
            "Use <tool_call>   marker after whitespace.",
            "Use <tool_call>   marker after whitespace.",
            (),
        ),
        (
            "Use <tool_call><fun ction=not_a_call> still text",
            "Use <tool_call><fun ction=not_a_call> still text",
            (),
        ),
        (
            "Trailing literal <tool_call>",
            "Trailing literal <tool_call>",
            (),
        ),
        (
            "Trailing whitespace <tool_call>   ",
            "Trailing whitespace <tool_call>",
            (),
        ),
        (
            "Trailing prefix <tool_call><func",
            "Trailing prefix <tool_call><func",
            (),
        ),
        (
            "Literal <tool_call> before real <tool_call><function=ping><parameter=n>1</parameter></function></tool_call>",
            "Literal <tool_call> before real",
            (("ping", {"n": 1}),),
        ),
        (
            "Start with `<tool_call>{` to show the JSON syntax.",
            "Start with `<tool_call>{` to show the JSON syntax.",
            (),
        ),
        (
            "Start with `<tool_call>   {` to show the JSON syntax.",
            "Start with `<tool_call>   {` to show the JSON syntax.",
            (),
        ),
        (
            'Start with `<tool_call>{"name"` to show the JSON key.',
            'Start with `<tool_call>{"name"` to show the JSON key.',
            (),
        ),
        (
            'Start with `<tool_call>{"name":` to show the JSON key.',
            'Start with `<tool_call>{"name":` to show the JSON key.',
            (),
        ),
        (
            'Start with `<tool_call>{"name": "Edit"` to show the JSON prefix.',
            'Start with `<tool_call>{"name": "Edit"` to show the JSON prefix.',
            (),
        ),
        (
            'Start with `<tool_call>{"name": "Edit"}` to show the JSON object.',
            'Start with `<tool_call>{"name": "Edit"}` to show the JSON object.',
            (),
        ),
        (
            'Use <tool_call>{"name": "Edit"} and then explain it.',
            'Use <tool_call>{"name": "Edit"} and then explain it.',
            (),
        ),
        (
            "Trailing JSON opener <tool_call>{",
            "Trailing JSON opener <tool_call>{",
            (),
        ),
        (
            'Trailing JSON key <tool_call>{"name"',
            'Trailing JSON key <tool_call>{"name"',
            (),
        ),
        (
            'Prefix before truncated <tool_call>{"name": "Edit", "arguments": {"old_string": "partial',
            "Prefix before truncated",
            (),
        ),
    )
    for raw, expected_content, expected_tools in cases:
        parsed = parse_assistant_output(raw, starts_in_thinking=False)
        assert parsed.content == expected_content
        assert tuple((c.name, c.arguments) for c in parsed.tool_calls) == expected_tools

        # Verify 1-char-at-a-time streaming AND split right after "<tool_call>   ".
        for chunk_mode in ("char", "ws_split"):
            deltas: list[tuple[str, str]] = []
            sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=False)
            if chunk_mode == "char":
                for ch in raw:
                    sp.feed(ch)
            else:
                marker = "<tool_call>   "
                idx = raw.find(marker)
                if idx != -1:
                    sp.feed(raw[: idx + len(marker)])
                    sp.feed(raw[idx + len(marker) :])
                else:
                    mid = len(raw) // 2
                    sp.feed(raw[:mid])
                    sp.feed(raw[mid:])
            sp.finish()
            assert "".join(d for k, d in deltas if k == "text").strip() == expected_content
            assert tuple((c.name, c.arguments) for c in sp.parsed().tool_calls) == expected_tools


def test_long_tool_call_scans_linearly_and_handles_split_delimiters(monkeypatch):
    import flagmega.serving.protocol as proto

    payload = "    line = 'x' * 64\n" * 4000  # ~80 KB Edit payload
    chunk_size = 16
    max_window_seen = 0
    orig_find = proto._find_first_tag

    def _recording_find(text, tags):
        nonlocal max_window_seen
        max_window_seen = max(max_window_seen, len(text))
        return orig_find(text, tags)

    monkeypatch.setattr(proto, "_find_first_tag", _recording_find)

    for starts_in_thinking, prefix in ((False, "Edit:"), (True, "Plan:\n")):
        raw = (
            f"{prefix}<tool_call>\n<function=Edit>\n"
            f"<parameter=new_string>\n{payload}\n</parameter>\n"
            "</function>\n</tool_call>Done."
        )
        max_window_seen = 0
        deltas: list[tuple[str, str]] = []
        sp = StreamingOutputSplitter(
            lambda k, d, sink=deltas: sink.append((k, d)),
            starts_in_thinking=starts_in_thinking,
        )
        for i in range(0, len(raw), chunk_size):
            sp.feed(raw[i : i + chunk_size])
        sp.finish()
        assert max_window_seen <= StreamingOutputSplitter._TOOL_SCAN_OVERLAP + chunk_size
        parsed = sp.parsed()
        assert len(parsed.tool_calls) == 1
        assert parsed.tool_calls[0].name == "Edit"
        assert parsed.tool_calls[0].arguments == {"new_string": payload}

    # Every possible split offset across </tool_call> and the longest control token <|endoftext|>.
    monkeypatch.setattr(proto, "_find_first_tag", orig_find)
    for tag in ("</tool_call>", "<|endoftext|>"):
        body = "<function=ping><parameter=msg>" + ("a" * 30) + "</parameter></function>"
        raw = f"pre<tool_call>{body}{tag}post"
        tag_start = raw.index(tag)
        for split_offset in range(1, len(tag)):
            cut = tag_start + split_offset
            deltas = []
            sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=False)
            sp.feed(raw[:cut])
            sp.feed(raw[cut:])
            sp.finish()
            expected = parse_assistant_output(raw, starts_in_thinking=False)
            assert sp.parsed().content == expected.content
            assert tuple((c.name, c.arguments) for c in sp.parsed().tool_calls) == tuple(
                (c.name, c.arguments) for c in expected.tool_calls
            )


@pytest.mark.parametrize("starts_in_thinking", (False, True))
def test_xml_tool_call_preserves_literal_close_tool_call_across_split_chunks(starts_in_thinking, monkeypatch):
    import flagmega.serving.protocol as proto

    old_val = '_TOOL_CLOSE = "</tool_call>"\nraw = "</function></tool_call>"'
    xml_body = (
        "\n<function=Edit>\n"
        f"<parameter=old_string>\n{old_val}\n</parameter>\n"
        "<parameter=new_string>\nx\n</parameter>\n"
        "</function>\n"
    )
    if starts_in_thinking:
        raw = f"Plan edit\n<tool_call>{xml_body}</tool_call>"
        expected_thinking = "Plan edit"
        expected_content = ""
    else:
        raw = f"Editing now.<tool_call>{xml_body}</tool_call>Done."
        expected_thinking = ""
        expected_content = "Editing now.Done."

    parsed = parse_assistant_output(raw, starts_in_thinking=starts_in_thinking)
    assert parsed.thinking == expected_thinking
    assert parsed.content == expected_content
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "Edit"
    assert parsed.tool_calls[0].arguments == {"old_string": old_val, "new_string": "x"}

    # Every 2-chunk split offset (including splits crossing embedded </tool_call>, </parameter>, </function>, outer </tool_call>).
    for cut in range(1, len(raw)):
        sp = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=starts_in_thinking)
        sp.feed(raw[:cut])
        sp.feed(raw[cut:])
        sp.finish()
        assert sp.parsed().thinking == expected_thinking
        assert sp.parsed().content == expected_content
        assert len(sp.parsed().tool_calls) == 1
        assert sp.parsed().tool_calls[0].name == "Edit"
        assert sp.parsed().tool_calls[0].arguments == {"old_string": old_val, "new_string": "x"}

    # 1-char-at-a-time streaming parity.
    sp_ch = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=starts_in_thinking)
    for ch in raw:
        sp_ch.feed(ch)
    sp_ch.finish()
    assert sp_ch.parsed().thinking == expected_thinking
    assert sp_ch.parsed().content == expected_content
    assert sp_ch.parsed().tool_calls[0].arguments == {"old_string": old_val, "new_string": "x"}

    # Closed thinking example containing XML Edit with literal </tool_call> and </think> stays verbatim.
    if starts_in_thinking:
        closed_raw = f"Example: <tool_call>{xml_body}</tool_call> end.</think>Visible."
        parsed_closed = parse_assistant_output(closed_raw, starts_in_thinking=True)
        assert parsed_closed.thinking == f"Example: <tool_call>{xml_body}</tool_call> end."
        assert parsed_closed.content == "Visible."
        assert parsed_closed.tool_calls == ()
        deltas: list[tuple[str, str]] = []
        sp_cl = StreamingOutputSplitter(lambda k, d: deltas.append((k, d)), starts_in_thinking=True)
        for ch in closed_raw:
            sp_cl.feed(ch)
        sp_cl.finish()
        assert "".join(d for k, d in deltas if k == "thinking") == parsed_closed.thinking
        assert "".join(d for k, d in deltas if k == "text") == "Visible."
        assert sp_cl.parsed().tool_calls == ()

    # Single-chunk O(N) scan work check for XML Edit containing 500 literal </tool_call> tags.
    if not starts_in_thinking:
        orig_find = proto._find_first_tag
        total_chars_scanned = 0

        def _recording_find(text, tags):
            nonlocal total_chars_scanned
            total_chars_scanned += len(text)
            return orig_find(text, tags)

        monkeypatch.setattr(proto, "_find_first_tag", _recording_find)
        long_old = ("line </tool_call> " + ("x" * 64) + "\n") * 500
        long_xml = (
            f"Pre<tool_call>\n<function=Edit>\n<parameter=old_string>\n{long_old}\n</parameter>\n"
            "<parameter=new_string>\nok\n</parameter>\n</function>\n</tool_call>Post"
        )
        sp_one = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=False)
        sp_one.feed(long_xml)
        sp_one.finish()
        assert total_chars_scanned <= 2 * len(long_xml)
        assert len(sp_one.parsed().tool_calls) == 1
        assert sp_one.parsed().tool_calls[0].arguments == {"old_string": long_old, "new_string": "ok"}
        assert sp_one.parsed().content == "PrePost"


@pytest.mark.parametrize("starts_in_thinking", (False, True))
def test_json_tool_call_quote_aware_closing_delimiter_and_split_chunks(starts_in_thinking, monkeypatch):
    import flagmega.serving.protocol as proto

    payloads = (
        {"old_string": "</tool_call>", "new_string": "x"},
        {"old_string": 'prefix "</tool_call>" and \\"</tool_call>\\" suffix', "new_string": "y\\\\"},
        {"old_string": "</tool_call></tool_call>", "new_string": "escaped \\\\"},
    )
    for args in payloads:
        body = json.dumps({"name": "Edit", "arguments": args}, ensure_ascii=False)
        if starts_in_thinking:
            raw = f"Plan edit\n<tool_call>{body}</tool_call>"
            expected_thinking = "Plan edit"
            expected_content = ""
        else:
            raw = f"Applying edit.<tool_call>{body}</tool_call>Done."
            expected_thinking = ""
            expected_content = "Applying edit.Done."

        parsed = parse_assistant_output(raw, starts_in_thinking=starts_in_thinking)
        assert parsed.thinking == expected_thinking
        assert parsed.content == expected_content
        assert len(parsed.tool_calls) == 1
        assert parsed.tool_calls[0].name == "Edit"
        assert parsed.tool_calls[0].arguments == args

        # Test every single 2-chunk split offset across the entire string (covers splits inside
        # embedded </tool_call>, escaped quotes \", escaped backslashes \\", and outer </tool_call>).
        for cut in range(1, len(raw)):
            deltas: list[tuple[str, str]] = []
            sp = StreamingOutputSplitter(
                lambda k, d, sink=deltas: sink.append((k, d)),
                starts_in_thinking=starts_in_thinking,
            )
            sp.feed(raw[:cut])
            sp.feed(raw[cut:])
            sp.finish()
            assert sp.parsed().thinking == expected_thinking
            assert sp.parsed().content == expected_content
            assert len(sp.parsed().tool_calls) == 1
            assert sp.parsed().tool_calls[0].name == "Edit"
            assert sp.parsed().tool_calls[0].arguments == args

        # Also test 1-char-at-a-time streaming.
        deltas = []
        sp = StreamingOutputSplitter(
            lambda k, d, sink=deltas: sink.append((k, d)),
            starts_in_thinking=starts_in_thinking,
        )
        for ch in raw:
            sp.feed(ch)
        sp.finish()
        assert sp.parsed().thinking == expected_thinking
        assert sp.parsed().content == expected_content
        assert sp.parsed().tool_calls[0].arguments == args

    # Closed thinking block containing a JSON Edit example with literal </tool_call> stays verbatim.
    if starts_in_thinking:
        example_body = json.dumps({"name": "Edit", "arguments": {"old_string": "</tool_call>", "new_string": "x"}})
        closed_raw = f"Example: <tool_call>{example_body}</tool_call> end.</think>Visible."
        parsed_closed = parse_assistant_output(closed_raw, starts_in_thinking=True)
        assert parsed_closed.thinking == f"Example: <tool_call>{example_body}</tool_call> end."
        assert parsed_closed.content == "Visible."
        assert parsed_closed.tool_calls == ()
        deltas = []
        sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=True)
        for ch in closed_raw:
            sp.feed(ch)
        sp.finish()
        assert "".join(d for k, d in deltas if k == "thinking") == parsed_closed.thinking
        assert "".join(d for k, d in deltas if k == "text") == "Visible."
        assert sp.parsed().tool_calls == ()

    # Long JSON Edit payload containing embedded </tool_call> still scans with bounded window
    # in small chunks AND strictly O(N) cumulative scan work when fed as a single chunk.
    if not starts_in_thinking:
        orig_find = proto._find_first_tag
        max_window_seen = 0
        total_chars_scanned = 0
        chunk_size = 16

        def _recording_find(text, tags):
            nonlocal max_window_seen, total_chars_scanned
            max_window_seen = max(max_window_seen, len(text))
            total_chars_scanned += len(text)
            return orig_find(text, tags)

        monkeypatch.setattr(proto, "_find_first_tag", _recording_find)
        long_old = ("line </tool_call> " + ("x" * 64) + "\n") * 500
        long_body = json.dumps({"name": "Edit", "arguments": {"old_string": long_old, "new_string": "ok"}})
        long_raw = f"Pre<tool_call>{long_body}</tool_call>Post"
        sp = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=False)
        for i in range(0, len(long_raw), chunk_size):
            sp.feed(long_raw[i : i + chunk_size])
        sp.finish()
        assert max_window_seen <= StreamingOutputSplitter._TOOL_SCAN_OVERLAP + chunk_size
        assert len(sp.parsed().tool_calls) == 1
        assert sp.parsed().tool_calls[0].arguments == {"old_string": long_old, "new_string": "ok"}
        assert sp.parsed().content == "PrePost"

        # Same payload in a single chunk must scan each portion once (no O(k*N) repeated suffix scans).
        total_chars_scanned = 0
        sp_one = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=False)
        sp_one.feed(long_raw)
        sp_one.finish()
        assert total_chars_scanned <= 2 * len(long_raw)
        assert len(sp_one.parsed().tool_calls) == 1
        assert sp_one.parsed().tool_calls[0].arguments == {"old_string": long_old, "new_string": "ok"}
        assert sp_one.parsed().content == "PrePost"

    # Split control tokens or </tool_call> in non-string JSON phases must match batch parity identically,
    # and trailing Unicode whitespace after } must behave symmetrically with leading whitespace.
    parity_cases = (
        (False, 'Pre<tool_call>{"name": "Edit", "arguments": {"x": 1}<|im_end|>'),
        (False, 'Pre<tool_call>{"name": "Edit", "arguments": {"x": tr<|im_end|>'),
        (False, 'Pre<tool_call>{"name": "Edit", "arguments": {"old": "<think>unclosed"</tool_call>Visible'),
        (True, 'Plan\n<tool_call>{"name":"prev"}</tool_call>\n<tool_call>{"name": "b", "arguments": {"x": 1}<|im_end|>'),
        (False, 'Pre<tool_call>{"name": "Edit"}\u00a0</tool_call>Post'),
    )
    if not starts_in_thinking:
        for case_think, raw in parity_cases:
            expected = parse_assistant_output(raw, starts_in_thinking=case_think)
            for cut in range(1, len(raw)):
                sp = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=case_think)
                sp.feed(raw[:cut])
                sp.feed(raw[cut:])
                sp.finish()
                assert sp.parsed().thinking == expected.thinking
                assert sp.parsed().content == expected.content
                assert tuple((c.name, c.arguments) for c in sp.parsed().tool_calls) == tuple(
                    (c.name, c.arguments) for c in expected.tool_calls
                )
            sp = StreamingOutputSplitter(lambda _k, _d: None, starts_in_thinking=case_think)
            for ch in raw:
                sp.feed(ch)
            sp.finish()
            assert sp.parsed().thinking == expected.thinking
            assert sp.parsed().content == expected.content
            assert tuple((c.name, c.arguments) for c in sp.parsed().tool_calls) == tuple(
                (c.name, c.arguments) for c in expected.tool_calls
            )


def test_json_tool_calls_use_strict_finite_decoder_and_consistent_fallback():
    # Inline JSON with 1e999 or NaN is rejected by strict JSON decoding and kept as literal text.
    for bad_inline in (
        '<tool_call>{"name": "calc", "arguments": {"x": 1e999}}</tool_call>',
        '<tool_call>{"name": "calc", "arguments": {"x": NaN}}</tool_call>',
        '<tool_call>{"name": "calc", "arguments": {"x": Infinity}}</tool_call>',
    ):
        parsed = parse_assistant_output(bad_inline, starts_in_thinking=False)
        assert parsed.tool_calls == ()
        assert parsed.content == bad_inline

        deltas: list[tuple[str, str]] = []
        sp = StreamingOutputSplitter(lambda k, d, sink=deltas: sink.append((k, d)), starts_in_thinking=False)
        for ch in bad_inline:
            sp.feed(ch)
        sp.finish()
        assert "".join(d for k, d in deltas if k == "text") == bad_inline
        assert sp.parsed().tool_calls == ()

    # String-encoded JSON arguments with 1e999, NaN, or non-object JSON fall back to {"raw": ...}.
    for raw_arg in ('{"x": 1e999}', '{"x": NaN}', "[1, 2]"):
        raw = "<tool_call>" + json.dumps({"name": "calc", "arguments": raw_arg}) + "</tool_call>"
        parsed = parse_assistant_output(raw, starts_in_thinking=False)
        assert len(parsed.tool_calls) == 1
        assert parsed.tool_calls[0].arguments == {"raw": raw_arg}
        # Strict RFC 8259 round-trip must succeed without NaN/Infinity.
        serialized = json.dumps(parsed.tool_calls[0].to_ollama(), allow_nan=False)
        assert json.loads(serialized, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))

    # normalize_chat_messages also rejects non-finite numbers and normalizes non-dict arguments consistently.
    msgs = normalize_chat_messages([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": '{"x": 1e999}'}},
                {"id": "call_2", "type": "function", "function": {"name": "calc", "arguments": [1, 2]}},
                {"id": "call_3", "type": "function", "function": {"name": "calc", "arguments": "[1, 2]"}},
            ],
        }
    ])
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"raw": '{"x": 1e999}'}
    assert msgs[0]["tool_calls"][1]["function"]["arguments"] == {"raw": [1, 2]}
    assert msgs[0]["tool_calls"][2]["function"]["arguments"] == {"raw": "[1, 2]"}


def test_http_parity_for_thinking_examples_recovery_schema_and_strict_ndjson(tmp_path):
    class _CustomScriptTokenizer(_QwenStyleTokenizer):
        def __init__(self, extra_tokens: dict[int, str]) -> None:
            super().__init__()
            self._id_to_text.update(extra_tokens)

    class _SequenceBackend(_ScriptedMultiTurnBackend):
        def __init__(self, scripts: list[list[int]]) -> None:
            super().__init__(capacity=64)
            self._scripts = scripts
            self._active_script = scripts[0]

    extra = {
        201: "Example: ",
        202: " done.",
        203: "Final answer.",
        204: "<function=Edit>\n<parameter=old_string>\n</think>\n</parameter>\n<parameter=new_string>\nx\n</parameter>\n</function>",
        205: '{"name": "calc", "arguments": {"x": 1e999}}',
        206: '{"name": "calc", "arguments": "{\\"x\\": 1e999}"}',
        207: "<function=search><parameter=limit> 3 </parameter><parameter=query> 3 </parameter></function>",
        208: "Use the literal `",
        209: "` marker here. This is the answer.",
        210: "<function=search><parameter=limit> 3 </parameter><parameter=label>42</parameter></function>",
        211: "Start with `",
        212: "{` to show the JSON syntax.",
        213: "<function=search><parameter=limit>3.0</parameter><parameter=label>42</parameter></function>",
        214: '{"name": "Edit", "arguments": {"old_string": "</tool_',
        215: 'call>", "new_string": "x"}}',
        216: "<function=Edit>\n<parameter=old_string>\n</tool_",
        217: "call>\n</parameter>\n<parameter=new_string>\nx\n</parameter>\n</function>",
    }
    scripts = [
        # Turn 1 & 2: closed thinking containing a complete <tool_call> example (non-stream + stream)
        [201, 102, 4, 5, 7, 103, 202, 101, 203, 104],
        [201, 102, 4, 5, 7, 103, 202, 101, 203, 104],
        # Turn 3 & 4: omitted </think> before Edit containing literal </think> (non-stream + stream)
        [1, 102, 204, 103, 104],
        [1, 102, 204, 103, 104],
        # Turn 5: /api/chat streaming with inline JSON 1e999
        [101, 102, 205, 103, 104],
        # Turn 6: /api/chat streaming with string-encoded JSON 1e999
        [101, 102, 206, 103, 104],
        # Turn 7: /api/chat streaming with schema-typed XML <parameter=limit> 3 </parameter>
        [101, 102, 207, 103, 104],
        # Turn 8 & 9: literal <tool_call> in visible text (non-stream + stream /v1/messages)
        [101, 208, 102, 209, 104],
        [101, 208, 102, 209, 104],
        # Turn 10 & 11: root $ref + allOf intersection schema coercion (non-stream + stream /v1/messages)
        [101, 102, 210, 103, 104],
        [101, 102, 210, 103, 104],
        # Turn 12 & 13: literal JSON opener `<tool_call>{` in visible text (non-stream + stream /v1/messages)
        [101, 211, 102, 212, 104],
        [101, 211, 102, 212, 104],
        # Turn 14 & 15: integral decimal <parameter=limit>3.0</parameter> (non-stream + stream /v1/messages)
        [101, 102, 213, 103, 104],
        [101, 102, 213, 103, 104],
        # Turn 16 & 17: JSON Edit with split literal </tool_call> inside string (non-stream + stream /v1/messages)
        [101, 102, 214, 215, 103, 104],
        [101, 102, 214, 215, 103, 104],
        # Turn 18 & 19: XML Edit with split literal </tool_call> inside <parameter=old_string> (non-stream + stream)
        [101, 102, 216, 217, 103, 104],
        [101, 102, 216, 217, 103, 104],
    ]
    artifact = _make_fake_executable_artifact(
        tmp_path / "qwen4_art3", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4",
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "tok3")
    store = ModelStore(tmp_path / "models3", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.pull_model(str(artifact), profile, name="qwen4-parity", checkpoint=tok_dir)

    backend = _SequenceBackend(scripts)
    manager = ModelManager(
        store,
        ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0),
        backend_loader=lambda _r, _c: backend,
        tokenizer_loader=lambda _r, _b, _c: (_CustomScriptTokenizer(extra), (104,)),
    )
    server = OllamaServer(("127.0.0.1", 0), manager, default_model="qwen4-parity")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _strict_loads(line: str) -> Any:
        def _bad(tok: str) -> Any:
            raise ValueError(f"Non-standard JSON constant: {tok}")
        return json.loads(line, parse_constant=_bad)

    try:
        base = f"http://127.0.0.1:{port}"
        # 1. /v1/messages non-streaming vs streaming parity for complete tool-call example inside closed thinking
        status, _, raw_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert status == 200, raw_batch
        batch_msg = _strict_loads(raw_batch)
        batch_thinking = next(b["thinking"] for b in batch_msg["content"] if b["type"] == "thinking")
        batch_text = next(b["text"] for b in batch_msg["content"] if b["type"] == "text")
        assert "<tool_call>" in batch_thinking and "</tool_call>" in batch_thinking
        assert batch_text == "Final answer."

        status, _, raw_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_sse
        sse_events = _parse_anthropic_sse(raw_sse)
        sse_thinking = "".join(
            ev["delta"]["thinking"]
            for name, ev in sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "thinking_delta"
        )
        sse_text = "".join(
            ev["delta"]["text"]
            for name, ev in sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "text_delta"
        )
        assert sse_thinking == batch_thinking
        assert sse_text == batch_text

        # 2. /v1/messages non-streaming vs streaming parity for omitted </think> + Edit literal </think>
        status, _, raw_rec_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "Edit"}], "max_tokens": 64},
        )
        assert status == 200, raw_rec_batch
        rec_batch = _strict_loads(raw_rec_batch)
        rec_tools = [b for b in rec_batch["content"] if b["type"] == "tool_use"]
        assert len(rec_tools) == 1
        assert rec_tools[0]["name"] == "Edit"
        assert rec_tools[0]["input"] == {"old_string": "</think>", "new_string": "x"}
        assert not [b for b in rec_batch["content"] if b["type"] == "text"]

        status, _, raw_rec_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "Edit"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_rec_sse
        rec_sse_events = _parse_anthropic_sse(raw_rec_sse)
        rec_sse_text = "".join(
            ev["delta"]["text"]
            for name, ev in rec_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "text_delta"
        )
        rec_sse_tool_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in rec_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        assert rec_sse_text == ""
        assert _strict_loads(rec_sse_tool_json) == {"old_string": "</think>", "new_string": "x"}

        # 3. /api/chat streaming NDJSON with inline JSON 1e999 -> strict JSON parses cleanly, no bare Infinity
        status, _, raw_nd1 = _http_request(
            f"{base}/api/chat",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "calc"}],
                "stream": True,
                "options": {"num_predict": 64},
            },
        )
        assert status == 200, raw_nd1
        nd1_events = [_strict_loads(line) for line in raw_nd1.splitlines() if line.strip()]
        assert "tool_calls" not in nd1_events[-1]["message"]

        # 4. /api/chat streaming NDJSON with string-encoded JSON 1e999 -> {"raw": ...}, strict JSON valid
        status, _, raw_nd2 = _http_request(
            f"{base}/api/chat",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "calc2"}],
                "stream": True,
                "options": {"num_predict": 64},
            },
        )
        assert status == 200, raw_nd2
        nd2_events = [_strict_loads(line) for line in raw_nd2.splitlines() if line.strip()]
        assert nd2_events[-1]["message"]["tool_calls"] == [
            {"function": {"name": "calc", "arguments": {"raw": '{"x": 1e999}'}}}
        ]

        # 5. /api/chat streaming NDJSON with declared schema coerces limit=3 (int) while preserving query=" 3 "
        status, _, raw_nd3 = _http_request(
            f"{base}/api/chat",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "search"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "limit": {"type": "integer"},
                                    "query": {"type": "string"},
                                },
                            },
                        },
                    }
                ],
                "stream": True,
                "options": {"num_predict": 64},
            },
        )
        assert status == 200, raw_nd3
        nd3_events = [_strict_loads(line) for line in raw_nd3.splitlines() if line.strip()]
        assert nd3_events[-1]["message"]["tool_calls"] == [
            {"function": {"name": "search", "arguments": {"limit": 3, "query": " 3 "}}}
        ]

        # 6. /v1/messages non-streaming vs streaming parity for literal <tool_call> in visible text
        expected_literal = "Use the literal `<tool_call>` marker here. This is the answer."
        status, _, raw_lit_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "lit"}], "max_tokens": 64},
        )
        assert status == 200, raw_lit_batch
        lit_batch = _strict_loads(raw_lit_batch)
        assert lit_batch["stop_reason"] == "end_turn"
        assert next(b["text"] for b in lit_batch["content"] if b["type"] == "text") == expected_literal

        status, _, raw_lit_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "lit"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_lit_sse
        lit_sse_events = _parse_anthropic_sse(raw_lit_sse)
        lit_sse_text = "".join(
            ev["delta"]["text"]
            for name, ev in lit_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "text_delta"
        )
        assert lit_sse_text == expected_literal

        # 7. /v1/messages non-streaming vs streaming parity for root $ref + allOf intersection
        composed_schema_tools = [
            {
                "name": "search",
                "input_schema": {
                    "$ref": "#/$defs/SearchInput",
                    "$defs": {
                        "SearchInput": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer"},
                                "label": {
                                    "allOf": [{"type": ["string", "integer"]}, {"type": "string"}],
                                },
                            },
                        }
                    },
                },
            }
        ]
        status, _, raw_sch_batch = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "sch"}],
                "tools": composed_schema_tools,
                "max_tokens": 64,
            },
        )
        assert status == 200, raw_sch_batch
        sch_batch = _strict_loads(raw_sch_batch)
        sch_tool = next(b for b in sch_batch["content"] if b["type"] == "tool_use")
        assert sch_tool["input"] == {"limit": 3, "label": "42"}
        assert type(sch_tool["input"]["limit"]) is int
        assert type(sch_tool["input"]["label"]) is str

        status, _, raw_sch_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "sch"}],
                "tools": composed_schema_tools,
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_sch_sse
        sch_sse_events = _parse_anthropic_sse(raw_sch_sse)
        sch_sse_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in sch_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        sch_sse_args = _strict_loads(sch_sse_json)
        assert sch_sse_args == {"limit": 3, "label": "42"}
        assert type(sch_sse_args["limit"]) is int
        assert type(sch_sse_args["label"]) is str

        # 8. /v1/messages non-streaming vs streaming parity for literal JSON opener `<tool_call>{`
        expected_json_lit = "Start with `<tool_call>{` to show the JSON syntax."
        status, _, raw_jlit_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "jlit"}], "max_tokens": 64},
        )
        assert status == 200, raw_jlit_batch
        jlit_batch = _strict_loads(raw_jlit_batch)
        assert jlit_batch["stop_reason"] == "end_turn"
        assert next(b["text"] for b in jlit_batch["content"] if b["type"] == "text") == expected_json_lit

        status, _, raw_jlit_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "jlit"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_jlit_sse
        jlit_sse_events = _parse_anthropic_sse(raw_jlit_sse)
        jlit_sse_text = "".join(
            ev["delta"]["text"]
            for name, ev in jlit_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "text_delta"
        )
        assert jlit_sse_text == expected_json_lit

        # 9. /v1/messages non-streaming vs streaming parity for integral decimal integer XML arg (3.0 -> 3)
        status, _, raw_dec_batch = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "dec"}],
                "tools": composed_schema_tools,
                "max_tokens": 64,
            },
        )
        assert status == 200, raw_dec_batch
        dec_batch = _strict_loads(raw_dec_batch)
        dec_tool = next(b for b in dec_batch["content"] if b["type"] == "tool_use")
        assert dec_tool["input"] == {"limit": 3, "label": "42"}
        assert type(dec_tool["input"]["limit"]) is int

        status, _, raw_dec_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "dec"}],
                "tools": composed_schema_tools,
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_dec_sse
        dec_sse_events = _parse_anthropic_sse(raw_dec_sse)
        dec_sse_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in dec_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        dec_sse_args = _strict_loads(dec_sse_json)
        assert dec_sse_args == {"limit": 3, "label": "42"}
        assert type(dec_sse_args["limit"]) is int

        # 10. /v1/messages non-streaming vs streaming parity for JSON Edit containing split </tool_call>
        status, _, raw_q_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "qedit"}], "max_tokens": 64},
        )
        assert status == 200, raw_q_batch
        q_batch = _strict_loads(raw_q_batch)
        assert q_batch["stop_reason"] == "tool_use"
        q_tool = next(b for b in q_batch["content"] if b["type"] == "tool_use")
        assert q_tool["name"] == "Edit"
        assert q_tool["input"] == {"old_string": "</tool_call>", "new_string": "x"}

        status, _, raw_q_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "qedit"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_q_sse
        q_sse_events = _parse_anthropic_sse(raw_q_sse)
        q_sse_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in q_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        assert _strict_loads(q_sse_json) == {"old_string": "</tool_call>", "new_string": "x"}

        # 11. /v1/messages non-streaming vs streaming parity for XML Edit containing split </tool_call>
        status, _, raw_xq_batch = _http_request(
            f"{base}/v1/messages",
            body={"model": "qwen4-parity", "messages": [{"role": "user", "content": "xqedit"}], "max_tokens": 64},
        )
        assert status == 200, raw_xq_batch
        xq_batch = _strict_loads(raw_xq_batch)
        assert xq_batch["stop_reason"] == "tool_use"
        xq_tool = next(b for b in xq_batch["content"] if b["type"] == "tool_use")
        assert xq_tool["name"] == "Edit"
        assert xq_tool["input"] == {"old_string": "</tool_call>", "new_string": "x"}

        status, _, raw_xq_sse = _http_request(
            f"{base}/v1/messages",
            body={
                "model": "qwen4-parity",
                "messages": [{"role": "user", "content": "xqedit"}],
                "max_tokens": 64,
                "stream": True,
            },
        )
        assert status == 200, raw_xq_sse
        xq_sse_events = _parse_anthropic_sse(raw_xq_sse)
        xq_sse_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in xq_sse_events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        assert _strict_loads(xq_sse_json) == {"old_string": "</tool_call>", "new_string": "x"}

        # 12. Incoming HTTP bodies with non-finite JSON (1e999 / NaN / Infinity) must return HTTP 400 (never 500).
        for route, raw_payload in (
            ("/v1/messages", '{"model": "qwen4-parity", "max_tokens": 1e999, "messages": [{"role": "user", "content": "x"}]}'),
            ("/api/chat", '{"model": "qwen4-parity", "keep_alive": NaN, "messages": [{"role": "user", "content": "x"}]}'),
        ):
            req = urllib.request.Request(
                f"{base}{route}",
                data=raw_payload.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=10)
            assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        thread.join(timeout=5)


def test_ggml_bridge_streaming_v1_messages_uses_shared_splitter(tmp_path):
    from http import HTTPStatus
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from flagmega.serving.ggml import LlamaServerSession

    scripted_sse_events = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": "Need to patch protocol.py."}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "Updating file now.\n<tool_"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "call>\n<function=Edit>\n<parameter=old_string>\n</tool_"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "call>\n</parameter>\n<parameter=new_string>\nx\n</parameter>\n</function>\n</tool_call>"}, "finish_reason": None}]},
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 24},
            "timings": {"prompt_n": 12, "prompt_ms": 10.0, "predicted_n": 24, "predicted_ms": 40.0},
        },
    ]

    class _FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = "".join(f"data: {json.dumps(ev)}\n\n" for ev in scripted_sse_events) + "data: [DONE]\n\n"
            raw = payload.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    fake_llama = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlamaHandler)
    fake_url = f"http://127.0.0.1:{fake_llama.server_port}"
    llama_thread = threading.Thread(target=fake_llama.serve_forever, daemon=True)
    llama_thread.start()

    artifact = _make_fake_executable_artifact(
        tmp_path / "qwen4_ggml_art", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4",
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "tok_ggml")
    store = ModelStore(tmp_path / "models_ggml", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.pull_model(str(artifact), profile, name="qwen4-ggml-bridge", checkpoint=tok_dir)

    manager = ModelManager(
        store,
        ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0),
        backend_loader=lambda _r, _c: LlamaServerSession(
            backend="ggml-test", target="cpu", capacity=4096, base_url=fake_url,
        ),
    )
    server = OllamaServer(("127.0.0.1", 0), manager, default_model="qwen4-ggml-bridge")
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req_body = {
            "model": "qwen4-ggml-bridge",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Update protocol.py"}],
        }
        # 1. Non-streaming /v1/messages
        status, _, raw_batch = _http_request(f"{base}/v1/messages", body=req_body)
        assert status == 200, raw_batch
        batch = json.loads(raw_batch)
        assert batch["stop_reason"] == "tool_use"
        assert next(b["thinking"] for b in batch["content"] if b["type"] == "thinking") == "Need to patch protocol.py."
        assert next(b["text"] for b in batch["content"] if b["type"] == "text") == "Updating file now."
        batch_tool = next(b for b in batch["content"] if b["type"] == "tool_use")
        assert batch_tool["name"] == "Edit"
        assert batch_tool["input"] == {"old_string": "</tool_call>", "new_string": "x"}

        # 2. Streaming /v1/messages must NOT leak raw <tool_call>...</tool_call> into text deltas
        status, _, raw_sse = _http_request(f"{base}/v1/messages", body={**req_body, "stream": True})
        assert status == 200, raw_sse
        events = _parse_anthropic_sse(raw_sse)
        sse_thinking = "".join(
            ev["delta"]["thinking"]
            for name, ev in events
            if name == "content_block_delta" and ev["delta"]["type"] == "thinking_delta"
        )
        sse_text = "".join(
            ev["delta"]["text"]
            for name, ev in events
            if name == "content_block_delta" and ev["delta"]["type"] == "text_delta"
        )
        sse_tool_starts = [
            ev["content_block"]
            for name, ev in events
            if name == "content_block_start" and ev["content_block"]["type"] == "tool_use"
        ]
        sse_tool_json = "".join(
            ev["delta"]["partial_json"]
            for name, ev in events
            if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"
        )
        assert sse_thinking == "Need to patch protocol.py."
        assert sse_text.strip() == "Updating file now."
        assert "<tool_call>" not in sse_text
        assert "</tool_call>" not in sse_text
        assert "<function=" not in sse_text
        assert len(sse_tool_starts) == 1
        assert sse_tool_starts[0]["name"] == "Edit"
        assert json.loads(sse_tool_json) == {"old_string": "</tool_call>", "new_string": "x"}
        msg_delta = next(ev for name, ev in events if name == "message_delta")
        assert msg_delta["delta"]["stop_reason"] == "tool_use"
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        srv_thread.join(timeout=5)
        fake_llama.shutdown()
        fake_llama.server_close()
        llama_thread.join(timeout=5)
