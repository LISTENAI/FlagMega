# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ollama-compatible HTTP API server and `flagmega serve` CLI entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from flagmega._version import __version__
from flagmega.errors import FlagMegaError
from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.hub import parse_model_ref
from flagmega.serving.manager import (
    CompletionOutput,
    ContextLengthExceededError,
    ModelManager,
    ModelNotFoundError,
    ServeConfig,
    ServingRequestError,
    parse_keep_alive,
    utc_now_iso,
)
from flagmega.serving.protocol import (
    ParsedAssistantOutput,
    anthropic_error_payload,
    anthropic_message_response,
    anthropic_stop_reason,
    anthropic_to_chat_messages,
    anthropic_usage,
    strict_json_loads,
)
from flagmega.serving.store import ModelStore

CLI_SCHEMA = "flagmega.cli/v1"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11434


def _default_host_port() -> tuple[str, int]:
    raw = os.environ.get("FLAGMEGA_SERVE_HOST") or os.environ.get("OLLAMA_HOST")
    env_port = os.environ.get("FLAGMEGA_SERVE_PORT")
    host = DEFAULT_HOST
    port = DEFAULT_PORT
    if raw:
        candidate = raw if "://" in raw else f"http://{raw}"
        parsed = urllib.parse.urlsplit(candidate)
        if parsed.hostname:
            host = parsed.hostname
        if parsed.port:
            port = parsed.port
    if env_port:
        with suppress(ValueError):
            port = int(env_port)
    return host, port


class OllamaServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared ModelManager instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: ModelManager,
        *,
        default_model: str | None = None,
    ) -> None:
        self.manager = manager
        self.default_model = default_model
        super().__init__(server_address, _OllamaRequestHandler)


class _OllamaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def manager(self) -> ModelManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("FLAGMEGA_SERVE_QUIET") == "1":
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _start_stream(self, content_type: str = "application/x-ndjson") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_ndjson(self, payload: Mapping[str, Any]) -> None:
        line = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _write_sse(self, data: str | Mapping[str, Any]) -> None:
        serialized = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, allow_nan=False)
        self.wfile.write(f"data: {serialized}\n\n".encode())
        self.wfile.flush()

    def _write_sse_event(self, event: str, data: Mapping[str, Any]) -> None:
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        self.wfile.write(f"event: {event}\ndata: {serialized}\n\n".encode())
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as error:
            raise ServingRequestError("Invalid Content-Length header.") from error
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        try:
            parsed = strict_json_loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ServingRequestError(f"Invalid JSON request body: {error}") from error
        if not isinstance(parsed, dict):
            raise ServingRequestError("Request body must be a JSON object.")
        return parsed

    def _handle_error(self, error: Exception, *, stream_started: bool = False) -> None:
        if isinstance(error, ModelNotFoundError):
            status = HTTPStatus.NOT_FOUND
        elif isinstance(error, (ServingRequestError, ValueError)):
            status = HTTPStatus.BAD_REQUEST
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        route = self._route_path()
        is_anthropic = route.startswith("/v1/messages")
        is_openai = route.startswith("/v1/") and not is_anthropic
        if is_anthropic:
            payload = _format_anthropic_error(error, status)
        elif is_openai:
            payload = _format_error_payload(error, status, route=route)
        else:
            payload = {"error": str(error)}
        if stream_started:
            with suppress(OSError):
                if is_anthropic:
                    self._write_sse_event("error", payload)
                elif is_openai:
                    self._write_sse(payload)
                else:
                    self._write_ndjson(payload)
            return
        self._send_json(status, payload)

    def _route_path(self) -> str:
        return urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"

    def do_HEAD(self) -> None:  # noqa: N802
        if self._route_path() in {"/", "/api/version", "/api/tags", "/api/ps", "/api/hardware"}:
            self.send_response(HTTPStatus.OK)
            self.send_header("Connection", "close")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self._route_path()
        try:
            if path == "/":
                self._send_text(HTTPStatus.OK, "FlagMega is running")
            elif path == "/api/version":
                self._send_json(HTTPStatus.OK, {"version": __version__})
            elif path == "/api/hardware":
                self._send_json(HTTPStatus.OK, self.manager.config.hardware.to_dict())
            elif path == "/api/tags":
                self._send_json(HTTPStatus.OK, {"models": self.manager.list_tags()})
            elif path == "/api/ps":
                self._send_json(HTTPStatus.OK, {"models": self.manager.list_running()})
            elif path == "/v1/models":
                self._handle_openai_models()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
        except Exception as error:
            self._handle_error(error)

    def do_DELETE(self) -> None:  # noqa: N802
        path = self._route_path()
        try:
            if path == "/api/delete":
                payload = self._read_json_body()
                model = str(payload.get("model") or payload.get("name") or "").strip()
                if not model:
                    raise ServingRequestError("model is required")
                self.manager.delete(model)
                self._send_json(HTTPStatus.OK, {"status": "deleted", "model": model})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
        except Exception as error:
            self._handle_error(error)

    def do_POST(self) -> None:  # noqa: N802
        path = self._route_path()
        handlers = {
            "/api/show": self._handle_show,
            "/api/pull": self._handle_pull,
            "/api/generate": self._handle_generate,
            "/api/chat": self._handle_chat,
            "/v1/chat/completions": self._handle_openai_chat,
            "/v1/completions": self._handle_openai_completions,
            "/v1/messages": self._handle_anthropic_messages,
            "/v1/messages/count_tokens": self._handle_anthropic_count_tokens,
        }
        handler = handlers.get(path)
        if handler is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
            return
        try:
            handler(self._read_json_body())
        except Exception as error:
            self._handle_error(error)

    def _handle_show(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or payload.get("name") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        self._send_json(HTTPStatus.OK, self.manager.show_model(model))

    def _handle_pull(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or payload.get("name") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        stream = bool(payload.get("stream", True))
        kwargs = {
            "name": payload.get("alias"),
            "hardware": payload.get("hardware"),
            "hub": payload.get("hub"),
            "revision": payload.get("revision"),
            "token": payload.get("token"),
            "checkpoint": payload.get("checkpoint"),
        }
        if not stream:
            record = self.manager.pull(model, **kwargs)
            self._send_json(HTTPStatus.OK, {
                "status": "success",
                "model": record.name,
                "target": record.target,
                "hardware": record.hardware,
                "variant": record.variant,
                "digest": record.digest,
            })
            return

        self._start_stream()

        def emit_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
            event: dict[str, Any] = {"status": status}
            if digest:
                event["digest"] = digest
            if total is not None:
                event["total"] = total
            if completed is not None:
                event["completed"] = completed
            self._write_ndjson(event)

        try:
            self.manager.pull(model, progress=emit_progress, **kwargs)
        except Exception as error:
            self._handle_error(error, stream_started=True)

    def _handle_generate(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str):
            raise ServingRequestError("prompt must be a string")
        stream = bool(payload.get("stream", True))
        system = payload.get("system")
        raw = bool(payload.get("raw", False))
        options = payload.get("options")
        keep_alive = payload.get("keep_alive")
        auto_pull = payload.get("auto_pull")

        if not stream:
            result = self.manager.generate(
                model, prompt, system=system, raw=raw, options=options,
                keep_alive=keep_alive, allow_auto_pull=auto_pull,
            )
            if isinstance(result, dict):
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.OK, _ollama_generate_final(result, include_text=True))
            return

        stream_started = False

        def on_chunk(text: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream()
                stream_started = True
            self._write_ndjson({"model": model, "created_at": utc_now_iso(), "response": text, "done": False})

        try:
            result = self.manager.generate(
                model, prompt, system=system, raw=raw, options=options,
                keep_alive=keep_alive, on_chunk=on_chunk, allow_auto_pull=auto_pull,
            )
            if not stream_started:
                self._start_stream()
                stream_started = True
            if isinstance(result, dict):
                self._write_ndjson(result)
            else:
                self._write_ndjson(_ollama_generate_final(result, include_text=False))
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)

    def _handle_chat(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        messages = payload.get("messages", [])
        if not isinstance(messages, list):
            raise ServingRequestError("messages must be a list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        template_kwargs = {"enable_thinking": payload["think"]} if isinstance(payload.get("think"), bool) else None
        stream = bool(payload.get("stream", True))
        options = payload.get("options")
        keep_alive = payload.get("keep_alive")
        auto_pull = payload.get("auto_pull")

        if not stream:
            result = self.manager.chat(
                model,
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                keep_alive=keep_alive,
                allow_auto_pull=auto_pull,
            )
            if isinstance(result, dict):
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.OK, _ollama_chat_final(result, include_text=True))
            return

        stream_started = False

        def on_delta(kind: str, delta: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream()
                stream_started = True
            msg: dict[str, Any] = (
                {"role": "assistant", "content": "", "thinking": delta}
                if kind == "thinking"
                else {"role": "assistant", "content": delta}
            )
            self._write_ndjson({
                "model": model,
                "created_at": utc_now_iso(),
                "message": msg,
                "done": False,
            })

        try:
            result = self.manager.chat(
                model,
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                keep_alive=keep_alive,
                on_delta=on_delta,
                allow_auto_pull=auto_pull,
            )
            if not stream_started:
                self._start_stream()
                stream_started = True
            if isinstance(result, dict):
                self._write_ndjson(result)
            else:
                self._write_ndjson(_ollama_chat_final(result, include_text=False))
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)

    def _handle_openai_models(self) -> None:
        now = int(time.time())
        data = [
            {"id": item["name"], "object": "model", "created": now, "owned_by": "flagmega"}
            for item in self.manager.list_tags()
        ]
        self._send_json(HTTPStatus.OK, {"object": "list", "data": data})

    def _handle_openai_chat(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ServingRequestError("messages must be a non-empty list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        stream = bool(payload.get("stream", False))
        options = _openai_to_ollama_options(payload)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            result = self.manager.chat(
                model, messages, tools=tools, options=options, tool_id_prefix="call_",
            )
            assert isinstance(result, CompletionOutput)
            self._send_json(HTTPStatus.OK, _openai_chat_response(req_id, created, result))
            return

        stream_started = False

        def on_delta(kind: str, delta: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            delta_obj = (
                {"role": "assistant", "reasoning_content": delta}
                if kind == "thinking"
                else {"role": "assistant", "content": delta}
            )
            self._write_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
            })

        try:
            result = self.manager.chat(
                model, messages, tools=tools, options=options, on_delta=on_delta, tool_id_prefix="call_",
            )
            assert isinstance(result, CompletionOutput)
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            if result.tool_calls:
                self._write_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": result.model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {"index": idx, **call.to_openai()}
                                for idx, call in enumerate(result.tool_calls)
                            ],
                        },
                        "finish_reason": None,
                    }],
                })
            finish = _openai_finish_reason(result)
            self._write_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": result.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            })
            self._write_sse("[DONE]")
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)

    def _anthropic_fallback_model(self) -> str:
        default_model = getattr(self.server, "default_model", None)
        return str(default_model) if default_model else "__any__"

    def _handle_anthropic_count_tokens(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ServingRequestError("messages must be a list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        chat_messages = anthropic_to_chat_messages(payload.get("system"), messages)
        template_kwargs = _anthropic_template_kwargs(payload)
        count = self.manager.count_chat_tokens(
            model,
            chat_messages,
            tools=tools,
            template_kwargs=template_kwargs,
            fallback_model=self._anthropic_fallback_model(),
        )
        self._send_json(HTTPStatus.OK, {"input_tokens": count})

    def _handle_anthropic_messages(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ServingRequestError("messages must be a non-empty list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        chat_messages = anthropic_to_chat_messages(payload.get("system"), messages)
        options = _anthropic_to_ollama_options(payload)
        template_kwargs = _anthropic_template_kwargs(payload)
        stream = bool(payload.get("stream", False))
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        fallback_model = self._anthropic_fallback_model()

        if not stream:
            result = self.manager.chat(
                model,
                chat_messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                fallback_model=fallback_model,
                tool_id_prefix="toolu_",
            )
            assert isinstance(result, CompletionOutput)
            parsed = ParsedAssistantOutput(
                content=result.text,
                thinking=result.thinking,
                tool_calls=result.tool_calls,
            )
            metrics = result.result.metrics
            self._send_json(
                HTTPStatus.OK,
                anthropic_message_response(
                    msg_id,
                    model or result.model,
                    parsed,
                    done_reason=result.done_reason,
                    input_tokens=metrics.prompt_tokens,
                    output_tokens=metrics.output_tokens,
                    cached_tokens=metrics.cached_tokens,
                ),
            )
            return

        writer = _AnthropicStreamWriter(self, msg_id=msg_id, model=model)
        try:
            result = self.manager.chat(
                model,
                chat_messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                on_delta=writer.emit_delta,
                fallback_model=fallback_model,
                tool_id_prefix="toolu_",
            )
            assert isinstance(result, CompletionOutput)
            writer.finish(result)
        except Exception as error:
            self._handle_error(error, stream_started=writer.started)

    def _handle_openai_completions(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ServingRequestError("prompt must be a non-empty string")
        stream = bool(payload.get("stream", False))
        options = _openai_to_ollama_options(payload)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            result = self.manager.generate(model, prompt, raw=True, options=options)
            assert isinstance(result, CompletionOutput)
            finish = "stop" if result.done_reason in {"eos", "stop"} else result.done_reason
            metrics = result.result.metrics
            self._send_json(HTTPStatus.OK, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": result.model,
                "choices": [{"text": result.text, "index": 0, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": metrics.prompt_tokens,
                    "completion_tokens": metrics.output_tokens,
                    "total_tokens": metrics.prompt_tokens + metrics.output_tokens,
                },
            })
            return

        stream_started = False

        def on_chunk(text: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            self._write_sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"text": text, "index": 0, "finish_reason": None}],
            })

        try:
            result = self.manager.generate(model, prompt, raw=True, options=options, on_chunk=on_chunk)
            assert isinstance(result, CompletionOutput)
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            finish = "stop" if result.done_reason in {"eos", "stop"} else result.done_reason
            self._write_sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": result.model,
                "choices": [{"text": "", "index": 0, "finish_reason": finish}],
            })
            self._write_sse("[DONE]")
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)


class _AnthropicStreamWriter:
    """Emit Anthropic Messages API SSE events incrementally for thinking, text, and tool_use blocks."""

    def __init__(self, handler: _OllamaRequestHandler, *, msg_id: str, model: str) -> None:
        self._handler = handler
        self._msg_id = msg_id
        self._model = model
        self.started = False
        self._block_index = -1
        self._active_kind: str | None = None
        self._emitted_blocks = 0

    def _ensure_started(self, *, model: str | None = None, input_tokens: int = 0, cached_tokens: int = 0) -> None:
        if self.started:
            return
        self._handler._start_stream("text/event-stream")
        self.started = True
        self._handler._write_sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": self._msg_id,
                "type": "message",
                "role": "assistant",
                "model": self._model or model or "",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": anthropic_usage(input_tokens, 0, cached_tokens),
            },
        })

    def _close_active_block(self) -> None:
        if self._active_kind is None:
            return
        self._handler._write_sse_event("content_block_stop", {
            "type": "content_block_stop",
            "index": self._block_index,
        })
        self._active_kind = None

    def emit_delta(self, kind: str, delta: str) -> None:
        if not delta:
            return
        self._ensure_started()
        if self._active_kind != kind:
            self._close_active_block()
            self._block_index += 1
            self._active_kind = kind
            self._emitted_blocks += 1
            block = (
                {"type": "thinking", "thinking": ""}
                if kind == "thinking"
                else {"type": "text", "text": ""}
            )
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": block,
            })
        delta_payload = (
            {"type": "thinking_delta", "thinking": delta}
            if kind == "thinking"
            else {"type": "text_delta", "text": delta}
        )
        self._handler._write_sse_event("content_block_delta", {
            "type": "content_block_delta",
            "index": self._block_index,
            "delta": delta_payload,
        })

    def finish(self, output: CompletionOutput) -> None:
        metrics = output.result.metrics
        self._ensure_started(
            model=output.model, input_tokens=metrics.prompt_tokens, cached_tokens=metrics.cached_tokens,
        )
        self._close_active_block()
        for call in output.tool_calls:
            self._block_index += 1
            self._emitted_blocks += 1
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": {},
                },
            })
            self._handler._write_sse_event("content_block_delta", {
                "type": "content_block_delta",
                "index": self._block_index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(call.arguments, ensure_ascii=False, allow_nan=False),
                },
            })
            self._handler._write_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": self._block_index,
            })
        if self._emitted_blocks == 0:
            self._block_index += 1
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": {"type": "text", "text": ""},
            })
            self._handler._write_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": self._block_index,
            })
        self._handler._write_sse_event("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": anthropic_stop_reason(output.done_reason, bool(output.tool_calls)),
                "stop_sequence": None,
            },
            "usage": anthropic_usage(metrics.prompt_tokens, metrics.output_tokens, metrics.cached_tokens),
        })
        self._handler._write_sse_event("message_stop", {"type": "message_stop"})


def _format_anthropic_error(error: Exception, status: HTTPStatus) -> dict[str, Any]:
    if isinstance(error, ContextLengthExceededError):
        return anthropic_error_payload(
            "invalid_request_error",
            f"prompt is too long: {error.prompt_tokens} tokens > {error.max_tokens} maximum",
        )
    message = str(error)
    lowered = message.lower()
    if "context capacity" in lowered or "context length" in lowered:
        return anthropic_error_payload("invalid_request_error", f"prompt is too long: {message}")
    if isinstance(error, ModelNotFoundError):
        err_type = "not_found_error"
    elif status == HTTPStatus.BAD_REQUEST:
        err_type = "invalid_request_error"
    else:
        err_type = "api_error"
    return anthropic_error_payload(err_type, message)


def _format_error_payload(error: Exception, status: HTTPStatus, *, route: str) -> dict[str, Any]:
    """Format an OpenAI-compatible structured error payload for /v1/* endpoints."""
    message = str(error)
    lowered = message.lower()
    if isinstance(error, ModelNotFoundError):
        err_type, code, param = "invalid_request_error", "model_not_found", "model"
    elif "context capacity" in lowered or "context length" in lowered:
        err_type = "invalid_request_error"
        code = "context_length_exceeded"
        param = "prompt" if route.endswith("/completions") and "/chat/" not in route else "messages"
    elif status == HTTPStatus.BAD_REQUEST:
        err_type, code, param = "invalid_request_error", "invalid_request", None
    else:
        err_type, code, param = "server_error", "internal_error", None
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    }


def _ollama_generate_final(output: CompletionOutput, *, include_text: bool) -> dict[str, Any]:
    return {
        "model": output.model,
        "created_at": utc_now_iso(),
        "response": output.text if include_text else "",
        "context": list(output.context),
        **output.ollama_metrics(),
    }


def _ollama_chat_final(output: CompletionOutput, *, include_text: bool) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": output.text if include_text else ""}
    if include_text and output.thinking:
        message["thinking"] = output.thinking
    if output.tool_calls:
        message["tool_calls"] = [call.to_ollama() for call in output.tool_calls]
    return {
        "model": output.model,
        "created_at": utc_now_iso(),
        "message": message,
        **output.ollama_metrics(),
    }


def _openai_to_ollama_options(payload: Mapping[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("seed", "seed"),
        ("max_tokens", "num_predict"),
        ("max_completion_tokens", "num_predict"),
        ("stop", "stop"),
    ):
        if payload.get(src) is not None:
            options[dst] = payload[src]
    return options


def _anthropic_to_ollama_options(payload: Mapping[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {"num_predict": int(payload.get("max_tokens") or 4096)}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
    ):
        if payload.get(src) is not None:
            options[dst] = payload[src]
    return options


def _anthropic_template_kwargs(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    thinking = payload.get("thinking")
    if isinstance(thinking, Mapping):
        ttype = str(thinking.get("type") or "").casefold()
        if ttype == "disabled":
            return {"enable_thinking": False}
        if ttype == "enabled":
            return {"enable_thinking": True}
    return None


def _openai_finish_reason(output: CompletionOutput) -> str:
    if output.tool_calls:
        return "tool_calls"
    return "stop" if output.done_reason in {"eos", "stop"} else output.done_reason


def _openai_chat_response(req_id: str, created: int, output: CompletionOutput) -> dict[str, Any]:
    finish = _openai_finish_reason(output)
    metrics = output.result.metrics
    message: dict[str, Any] = {
        "role": "assistant",
        "content": output.text if (output.text or not output.tool_calls) else None,
    }
    if output.thinking:
        message["reasoning_content"] = output.thinking
    if output.tool_calls:
        message["tool_calls"] = [call.to_openai() for call in output.tool_calls]
    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": output.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": metrics.prompt_tokens,
            "completion_tokens": metrics.output_tokens,
            "total_tokens": metrics.prompt_tokens + metrics.output_tokens,
        },
    }


def add_serve_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register `flagmega serve` on the main FlagMega CLI parser."""
    default_host, default_port = _default_host_port()
    serve = subparsers.add_parser(
        "serve",
        help="Serve FlagMega artifacts with an Ollama-compatible API and automatic hardware-matched Hub downloads",
    )
    serve.add_argument(
        "model",
        nargs="?",
        help="Optional local artifact path, installed model name, or Hub repo/URL "
        "(for example owner/repo, https://huggingface.co/owner/repo, or https://modelscope.cn/models/owner/repo)",
    )
    serve.add_argument("--name", help="Optional alias to expose the initial model under in the serving API")
    serve.add_argument("--checkpoint", type=Path, help="Optional tokenizer/config directory override")
    serve.add_argument("--host", default=default_host, help=f"Bind address (default: {default_host})")
    serve.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port})")
    serve.add_argument(
        "--hardware", default="auto",
        help="Exact hardware card model (auto, nvidia-rtx5060ti, nvidia-rtx5090, nvidia-h800-sxm, "
        "amd-r9700, amd-w7900, ascend-910b-24aic, iluvatar-mr100, ...)",
    )
    serve.add_argument("--device", default="auto", help="Execution device (auto, cuda:0, npu:0, cpu)")
    serve.add_argument(
        "--hub", default="auto", choices=("auto", "huggingface", "modelscope", "local"),
        help="Model hub source when resolving owner/repo references (default: auto)",
    )
    serve.add_argument("--revision", help="Remote Hub branch, tag, or commit revision")
    serve.add_argument("--token", help="Hub authentication token (defaults to HF_TOKEN / MODELSCOPE_API_TOKEN)")
    serve.add_argument(
        "--models-dir", type=Path, help="Local model store directory (default: ~/.cache/flagmega/models)",
    )
    serve.add_argument("-c", "--ctx-size", type=int, help="Optional context length limit")
    serve.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    serve.add_argument(
        "--speculative-decoding", action=argparse.BooleanOptionalAction, default=True,
        help="Use the speculative provider declared by the artifact for eligible requests (default: enabled)",
    )
    serve.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing for already-verified local artifacts at load time",
    )
    serve.add_argument("--warmups", type=int, default=3, help="Warmup steps on model load (default: 3)")
    serve.add_argument("--keep-alive", default="5m", help="Default model keep-alive duration (default: 5m)")
    serve.add_argument("--max-loaded-models", type=int, default=1, help="Maximum models kept resident in memory")
    serve.add_argument(
        "--preload", action=argparse.BooleanOptionalAction, default=True,
        help="Preload the positional model into memory at startup (default: true)",
    )
    serve.add_argument(
        "--auto-pull", action="store_true",
        help="Automatically pull remote Hub references on demand during /api/generate and /api/chat",
    )
    actions = serve.add_mutually_exclusive_group()
    actions.add_argument("--pull-only", action="store_true", help="Pull, verify, and register model, then exit")
    actions.add_argument("--list-models", action="store_true", help="List locally installed models and exit")
    actions.add_argument("--remove-model", metavar="NAME", help="Remove a locally installed model and exit")
    actions.add_argument(
        "--show-hardware", action="store_true", help="Print detected/resolved hardware profile and exit",
    )
    serve.add_argument("--json", action="store_true", dest="json_output")
    return serve


def _emit_cli_payload(payload: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _cli_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
    if total and completed is not None:
        pct = min(100.0, completed * 100.0 / total)
        print(f"[flagmega serve] {status}: {completed}/{total} bytes ({pct:.1f}%)", file=sys.stderr, flush=True)
    else:
        print(f"[flagmega serve] {status}", file=sys.stderr, flush=True)


def run_serve_command(
    args: argparse.Namespace,
    *,
    store: ModelStore | None = None,
    manager_factory: Any = None,
) -> int:
    """Execute `flagmega serve` actions or start the Ollama-compatible HTTP server."""
    try:
        profile = resolve_hardware(hardware=args.hardware, device=args.device)
        keep_alive = parse_keep_alive(args.keep_alive, default=300.0)
        if args.show_hardware:
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "hardware": profile.to_dict()},
                as_json=args.json_output,
            )
            return 0

        model_store = store or ModelStore(args.models_dir, strict_full_verify=not bool(args.fast_load))
        if args.list_models:
            models = [item.to_ollama_tag() for item in model_store.list_models()]
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "models": models,
                 "models_dir": str(model_store.root)},
                as_json=args.json_output,
            )
            return 0

        if args.remove_model:
            deleted = model_store.delete_model(args.remove_model)
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "deleted": deleted.name},
                as_json=args.json_output,
            )
            return 0

        config = ServeConfig(
            hardware=profile,
            device=None if args.device in (None, "", "auto") else args.device,
            ctx_size=args.ctx_size,
            cuda_graph=bool(args.cuda_graph),
            fast_load=bool(args.fast_load),
            warmups=int(args.warmups),
            default_keep_alive=keep_alive,
            max_loaded_models=max(1, int(args.max_loaded_models)),
            auto_pull=bool(args.auto_pull),
            default_hub=args.hub,
            hub_token=args.token,
            checkpoint_override=args.checkpoint,
            speculative_decoding=args.speculative_decoding,
        )
        manager = manager_factory(model_store, config) if manager_factory else ModelManager(model_store, config)
        progress_fn = None if args.json_output else _cli_progress

        if args.pull_only:
            if not args.model:
                raise ServingRequestError("--pull-only requires a model reference.")
            record = manager.pull(
                args.model,
                name=args.name,
                hub=args.hub,
                revision=args.revision,
                token=args.token,
                checkpoint=args.checkpoint,
                progress=progress_fn,
            )
            _emit_cli_payload(
                {
                    "schema": CLI_SCHEMA,
                    "ok": True,
                    "command": "serve",
                    "hardware": profile.to_dict(),
                    "model": record.to_registry_entry(),
                },
                as_json=args.json_output,
            )
            return 0

        default_model: str | None = None
        if args.model:
            existing = model_store.get_model(args.name or args.model) or model_store.get_model(args.model)
            ref = parse_model_ref(args.model, hub=args.hub, revision=args.revision)
            if ref.kind != "local" and existing is not None and existing.artifact_dir.is_dir():
                record = existing
            else:
                record = manager.pull(
                    args.model,
                    name=args.name,
                    hub=args.hub,
                    revision=args.revision,
                    token=args.token,
                    checkpoint=args.checkpoint,
                    progress=progress_fn,
                )
            default_model = record.name

        server = OllamaServer((args.host, int(args.port)), manager, default_model=default_model)
        try:
            if args.preload and default_model is not None:
                print(f"[flagmega serve] loading {default_model} on {profile.device}...", file=sys.stderr, flush=True)
                manager.ensure_loaded(default_model)
            host, port = server.server_address[:2]
            print(
                f"FlagMega Ollama-compatible server listening on http://{host}:{port} "
                f"(hardware={profile.hardware}, target={profile.target}, device={profile.device})",
                file=sys.stderr,
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            manager.close()
        return 0
    except Exception as error:
        if isinstance(error, FlagMegaError):
            error_data = error.to_data()
        else:
            error_data = {"code": "serve_error", "message": str(error), "stage": None, "node_id": None}
        if getattr(args, "json_output", False):
            print(json.dumps({"schema": CLI_SCHEMA, "ok": False, "command": "serve", "error": error_data},
                             sort_keys=True))
        else:
            print(f"flagmega serve: {error_data['message']}", file=sys.stderr)
        return 50 if isinstance(error, FlagMegaError) else 1


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "OllamaServer",
    "add_serve_subparser",
    "run_serve_command",
]
