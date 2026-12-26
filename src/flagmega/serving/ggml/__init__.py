# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Text generation over a local llama-server subprocess."""

from __future__ import annotations

import contextlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.engine import GenerationResult
from flagmega.serving.metrics import GenerationMetrics


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _metrics_from_llama_timings(
    timings: Mapping[str, Any] | None,
    *,
    prompt_tokens: int,
    output_tokens: int,
    wall_ms: float,
    ttft_ms: float,
) -> GenerationMetrics:
    data = timings if isinstance(timings, Mapping) else {}
    prefill_n = int(data.get("prompt_n") or prompt_tokens)
    cached_n = int(data.get("cache_n") or 0)
    prefill_ms = float(data.get("prompt_ms") or 0.0)
    predicted_n = int(data.get("predicted_n") or output_tokens)
    predicted_ms = float(data.get("predicted_ms") or 0.0)
    per_tok = (predicted_ms / predicted_n) if predicted_n > 0 and predicted_ms > 0 else 0.0
    decode_steps = (per_tok,) * max(0, predicted_n) if per_tok > 0 else ()
    return GenerationMetrics(
        prompt_tokens=prefill_n + cached_n,
        cached_tokens=cached_n,
        prefill_tokens=prefill_n,
        output_tokens=predicted_n,
        prefill_ms=prefill_ms,
        ttft_ms=ttft_ms if ttft_ms > 0 else prefill_ms,
        decode_step_ms=decode_steps,
        total_ms=max(wall_ms, prefill_ms + predicted_ms),
        tokenization_ms=0.0,
    )


@dataclass
class _ManagedEngineView:
    capacity: int


class LlamaServerSession:
    is_text_bridge = True

    def __init__(
        self, *, backend: str, target: str | None, capacity: int, vocab_size: int | None = None,
        num_layers: int | None = None, allocated_bytes: int = 0, base_url: str = "",
    ) -> None:
        self.backend = backend
        self.target = target
        self.capacity = capacity
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.engine_view = _ManagedEngineView(capacity=capacity)
        self._allocated_bytes = allocated_bytes
        self._base_url = base_url
        self._proc: subprocess.Popen[bytes] | None = None
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _wait_ready(self, timeout_s: float, *, require_ready_status: bool = False) -> None:
        deadline = time.monotonic() + timeout_s
        health_url = f"{self._base_url}/health"
        while (remaining := deadline - time.monotonic()) > 0:
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                detail = proc.stderr.read().decode("utf-8", errors="replace")[-1200:] if proc.stderr else ""
                raise ArtifactError(f"{self.backend} llama-server exited with code {proc.returncode}: {detail}")
            try:
                with self._http.open(health_url, timeout=min(2.0, remaining)) as resp:
                    if resp.status == 200:
                        if not require_ready_status:
                            return
                        body = json.load(resp)
                        if isinstance(body, dict) and body.get("status") == "ok":
                            return
            except (OSError, ValueError):
                pass
            time.sleep(min(0.25, remaining))
        raise ArtifactError(f"{self.backend} llama-server did not become healthy within {timeout_s:.0f}s.")

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "target": self.target,
            "allocated_bytes": self._allocated_bytes,
            "base_url": self._base_url,
        }

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            if proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()

    def _stream_sse_post(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        on_event: Callable[[dict[str, Any]], None],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            with self._http.open(req, timeout=600.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        on_event(event)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if "exceed_context_size" in detail or "context size" in detail.casefold():
                raise ValueError(f"Prompt exceeds context capacity ({self.capacity}): {detail}") from error
            raise ArtifactError(f"{self.backend} llama-server HTTP {error.code}: {detail}") from error

    def generate_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        raw: bool = False,
        options: Mapping[str, Any] | None = None,
        on_chunk: Callable[[str], None] = lambda text: None,
    ) -> tuple[str, str, GenerationResult]:
        opts = options or {}
        full_prompt = f"{system}\n\n{prompt}" if (system and not raw) else prompt
        n_predict = int(opts.get("num_predict", 128))
        req_payload: dict[str, Any] = {
            "prompt": full_prompt,
            "stream": True,
            "n_predict": -1 if n_predict <= 0 else n_predict,
            "temperature": float(opts.get("temperature", 0.0)),
            "top_k": int(opts.get("top_k", 0)) or 40,
            "top_p": float(opts.get("top_p", 1.0)),
            "seed": int(opts.get("seed", 0)),
        }
        stops = opts.get("stop")
        if isinstance(stops, str) and stops:
            req_payload["stop"] = [stops]
        elif isinstance(stops, Sequence):
            req_payload["stop"] = [str(s) for s in stops if s]

        started = time.perf_counter()
        first_chunk_ms = 0.0
        parts: list[str] = []
        done_reason = "stop"
        timings: Mapping[str, Any] | None = None
        prompt_tokens = 0
        output_tokens = 0

        def on_event(event: dict[str, Any]) -> None:
            nonlocal first_chunk_ms, done_reason, timings, prompt_tokens, output_tokens
            chunk = str(event.get("content") or "")
            if chunk:
                if first_chunk_ms == 0.0:
                    first_chunk_ms = (time.perf_counter() - started) * 1000.0
                parts.append(chunk)
                on_chunk(chunk)
            if event.get("stop"):
                if event.get("stopped_limit"):
                    done_reason = "length"
                elif event.get("stopped_eos") or event.get("stopped_word"):
                    done_reason = "stop"
                if isinstance(event.get("timings"), Mapping):
                    timings = event["timings"]
                prompt_tokens = int(event.get("tokens_evaluated") or prompt_tokens)
                output_tokens = int(event.get("tokens_predicted") or output_tokens)

        self._stream_sse_post("/completion", req_payload, on_event=on_event)
        wall_ms = (time.perf_counter() - started) * 1000.0
        metrics = _metrics_from_llama_timings(
            timings,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens or len(parts),
            wall_ms=wall_ms,
            ttft_ms=first_chunk_ms,
        )
        return "".join(parts), done_reason, GenerationResult((), (), done_reason, metrics)

    def count_chat_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> int:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if tools:
            parts.append(json.dumps(list(tools)))
        text = "\n".join(parts)
        req = urllib.request.Request(
            f"{self._base_url}/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._http.open(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tokens = data.get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (urllib.error.URLError, ValueError, OSError):
            pass
        return max(1, len(text) // 4)

    def chat_text(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        options: Mapping[str, Any] | None = None,
        on_chunk: Callable[[str], None] = lambda text: None,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> tuple[str, str, str, GenerationResult]:
        opts = options or {}
        n_predict = int(opts.get("num_predict", 128))
        req_payload: dict[str, Any] = {
            "messages": [dict(msg) for msg in messages],
            "stream": True,
            "temperature": float(opts.get("temperature", 0.0)),
            "top_p": float(opts.get("top_p", 1.0)),
            "seed": int(opts.get("seed", 0)),
        }
        if tools:
            req_payload["tools"] = [dict(t) for t in tools]
        if n_predict > 0:
            req_payload["max_tokens"] = n_predict
        stops = opts.get("stop")
        if isinstance(stops, str) and stops:
            req_payload["stop"] = [stops]
        elif isinstance(stops, Sequence):
            req_payload["stop"] = [str(s) for s in stops if s]

        started = time.perf_counter()
        first_chunk_ms = 0.0
        parts: list[str] = []
        thinking_parts: list[str] = []
        done_reason = "stop"
        timings: Mapping[str, Any] | None = None
        prompt_tokens = 0
        output_tokens = 0

        def on_event(event: dict[str, Any]) -> None:
            nonlocal first_chunk_ms, done_reason, timings, prompt_tokens, output_tokens
            if isinstance(event.get("timings"), Mapping):
                timings = event["timings"]
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                output_tokens = int(usage.get("completion_tokens") or output_tokens)
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                return
            choice = choices[0]
            if not isinstance(choice, Mapping):
                return
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                reasoning = str(delta.get("reasoning_content") or "")
                if reasoning:
                    if first_chunk_ms == 0.0:
                        first_chunk_ms = (time.perf_counter() - started) * 1000.0
                    thinking_parts.append(reasoning)
                    if on_delta is not None:
                        on_delta("thinking", reasoning)
                chunk = str(delta.get("content") or "")
                if chunk:
                    if first_chunk_ms == 0.0:
                        first_chunk_ms = (time.perf_counter() - started) * 1000.0
                    parts.append(chunk)
                    if on_delta is not None:
                        on_delta("text", chunk)
                    else:
                        on_chunk(chunk)
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                done_reason = finish

        self._stream_sse_post("/v1/chat/completions", req_payload, on_event=on_event)
        wall_ms = (time.perf_counter() - started) * 1000.0
        metrics = _metrics_from_llama_timings(
            timings,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens or (len(parts) + len(thinking_parts)),
            wall_ms=wall_ms,
            ttft_ms=first_chunk_ms,
        )
        return "".join(parts), "".join(thinking_parts), done_reason, GenerationResult((), (), done_reason, metrics)
