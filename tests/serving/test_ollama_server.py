# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from flagmega.cli import main as cli_main
from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.hub import HUB_INDEX_SCHEMA, HuggingFaceHubClient
from flagmega.serving.manager import ModelManager, ServeConfig
from flagmega.serving.server import OllamaServer
from flagmega.serving.store import ModelStore
from tests.serving.conftest import FakeBackend
from tests.serving.test_hub_and_store import (
    _collect_repo_bytes,
    _make_fake_executable_artifact,
    _make_tokenizer_dir,
    _start_mock_hub_server,
)


class _WordTokenizer:
    chat_template = "fake"

    def __init__(self):
        self._vocab = {
            0: "zero",
            1: "hello ",
            2: "world ",
            3: "STOP",
            4: "after ",
            5: "flagmega ",
            6: "serving ",
        }

    def encode(self, text, add_special_tokens=True):
        return [1, 2]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [1, 2, len(messages)]

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self._vocab.get(token % 7, f"t{token} ") for token in tokens)


class _ScriptedBackend(FakeBackend):
    def __init__(self, output_tokens=(1, 2, 5, 6, 3, 4)):
        super().__init__()
        self._output_tokens = list(output_tokens)
        self._cursor = 0
        self.closed = False
        self.sampling = None
        self.num_layers = 2

    def set_sampling(self, sampling):
        self.sampling = sampling

    def sample(self):
        token = self._output_tokens[self._cursor % len(self._output_tokens)]
        self._cursor += 1
        return token

    def close(self):
        self.closed = True


def _http_request(url: str, *, method: str = "GET", body: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read().decode("utf-8")


@pytest.fixture
def ollama_env(tmp_path):
    main_root = tmp_path / "hub_main"
    _make_tokenizer_dir(main_root / "tokenizer")
    (main_root / "flagmega-hub.json").write_text(json.dumps({
        "schema": HUB_INDEX_SCHEMA,
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "rtx5060ti-nvfp4",
                "target": "nvidia-sm120",
                "hardware": ["nvidia-rtx5060ti"],
                "quantization": "nvfp4",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
            {
                "id": "h800-bf16",
                "target": "nvidia-sm90",
                "hardware": ["nvidia-h800-sxm"],
                "quantization": "bf16",
                "revision": "nvidia-h800-sxm-bf16",
            },
        ],
    }))
    b_5060ti = _make_fake_executable_artifact(
        tmp_path / "b_5060ti", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    b_h800 = _make_fake_executable_artifact(
        tmp_path / "b_h800", target="nvidia-sm90", hardware="nvidia-h800-sxm", quantization="bf16"
    )

    hub_server, hub_url, _ = _start_mock_hub_server({
        ("flagos/demo", "main"): _collect_repo_bytes(main_root),
        ("flagos/demo", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(b_5060ti),
        ("flagos/demo", "nvidia-h800-sxm-bf16"): _collect_repo_bytes(b_h800),
    })
    store = ModelStore(tmp_path / "models", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    config = ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0)
    backends: list[_ScriptedBackend] = []

    def load_backend(record, cfg):
        b = _ScriptedBackend()
        backends.append(b)
        return b

    def load_tok(record, backend, cfg):
        return _WordTokenizer(), ()

    manager = ModelManager(
        store,
        config,
        backend_loader=load_backend,
        tokenizer_loader=load_tok,
        hub_client=HuggingFaceHubClient(endpoint=hub_url),
    )
    server = OllamaServer(("127.0.0.1", 0), manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}", hub_url, store, manager, backends
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        hub_server.shutdown()
        hub_server.server_close()


def test_ollama_lifecycle_pull_generate_chat_ps_show_delete(ollama_env):
    base, _, _, _, backends = ollama_env

    # Root, version, hardware, empty tags
    status, _, text = _http_request(f"{base}/")
    assert status == 200 and "FlagMega is running" in text

    status, _, body = _http_request(f"{base}/api/version")
    assert status == 200 and "version" in json.loads(body)

    status, _, body = _http_request(f"{base}/api/hardware")
    assert status == 200
    hw = json.loads(body)
    assert hw["target"] == "nvidia-sm120" and hw["hardware"] == "nvidia-rtx5060ti"

    status, _, body = _http_request(f"{base}/api/tags")
    assert status == 200 and json.loads(body) == {"models": []}

    # Missing model returns 404
    status, _, body = _http_request(f"{base}/api/generate", method="POST", body={"model": "flagos/demo", "prompt": "hi"})
    assert status == 404 and "not found" in json.loads(body)["error"]

    # Pull model via streaming NDJSON /api/pull
    status, ctype, body = _http_request(f"{base}/api/pull", method="POST", body={"model": "flagos/demo", "stream": True})
    assert status == 200 and "ndjson" in ctype
    events = [json.loads(line) for line in body.splitlines() if line.strip()]
    assert events[-1]["status"] == "success"

    # Tags now lists pulled model with hardware metadata
    status, _, body = _http_request(f"{base}/api/tags")
    tags = json.loads(body)["models"]
    assert len(tags) == 1
    assert tags[0]["name"] == "flagos/demo"
    assert tags[0]["details"]["target"] == "nvidia-sm120"
    assert tags[0]["details"]["hardware"] == "nvidia-rtx5060ti"

    # /api/show returns model_info
    status, _, body = _http_request(f"{base}/api/show", method="POST", body={"model": "flagos/demo"})
    assert status == 200
    show = json.loads(body)
    assert show["model_info"]["flagmega.target"] == "nvidia-sm120"
    assert show["model_info"]["flagmega.variant"] == "rtx5060ti-nvfp4"

    # Empty prompt preloads model into /api/ps
    status, _, body = _http_request(
        f"{base}/api/generate", method="POST", body={"model": "flagos/demo", "prompt": "", "stream": False}
    )
    assert status == 200 and json.loads(body)["done_reason"] == "load"
    status, _, body = _http_request(f"{base}/api/ps")
    running = json.loads(body)["models"]
    assert len(running) == 1 and running[0]["name"] == "flagos/demo"

    # Non-streaming /api/generate with stop sequence trims before STOP and sets done_reason=stop
    status, _, body = _http_request(
        f"{base}/api/generate",
        method="POST",
        body={
            "model": "flagos/demo",
            "prompt": "hello",
            "stream": False,
            "options": {"num_predict": 6, "stop": ["STOP"], "temperature": 0.5, "seed": 42},
        },
    )
    assert status == 200
    gen = json.loads(body)
    assert gen["done"] is True
    assert gen["done_reason"] == "stop"
    assert "STOP" not in gen["response"]
    assert "hello" in gen["response"] and "flagmega" in gen["response"]
    assert gen["prompt_eval_count"] == 2
    assert gen["eval_count"] >= 4
    assert backends[0].sampling.temperature == 0.5 and backends[0].sampling.seed == 42

    # Streaming /api/chat returns NDJSON chunks ending with done=true
    status, ctype, body = _http_request(
        f"{base}/api/chat",
        method="POST",
        body={
            "model": "flagos/demo",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "options": {"num_predict": 3},
        },
    )
    assert status == 200 and "ndjson" in ctype
    chunks = [json.loads(line) for line in body.splitlines() if line.strip()]
    assert chunks[-1]["done"] is True
    assert any(not chunk["done"] and chunk["message"]["content"] for chunk in chunks)

    # OpenAI-compatible /v1/models and /v1/chat/completions (non-streaming and SSE streaming)
    status, _, body = _http_request(f"{base}/v1/models")
    assert status == 200 and json.loads(body)["data"][0]["id"] == "flagos/demo"

    status, _, body = _http_request(
        f"{base}/v1/chat/completions",
        method="POST",
        body={"model": "flagos/demo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
    )
    assert status == 200
    oai = json.loads(body)
    assert oai["object"] == "chat.completion" and oai["choices"][0]["message"]["content"]

    status, ctype, body = _http_request(
        f"{base}/v1/chat/completions",
        method="POST",
        body={"model": "flagos/demo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True},
    )
    assert status == 200 and "text/event-stream" in ctype and "data: [DONE]" in body

    # Unload via keep_alive=0
    status, _, body = _http_request(
        f"{base}/api/generate",
        method="POST",
        body={"model": "flagos/demo", "prompt": "", "keep_alive": 0, "stream": False},
    )
    assert status == 200 and json.loads(body)["done_reason"] == "unload"
    assert backends[0].closed is True
    status, _, body = _http_request(f"{base}/api/ps")
    assert json.loads(body)["models"] == []

    # Delete model via DELETE /api/delete
    status, _, body = _http_request(f"{base}/api/delete", method="DELETE", body={"model": "flagos/demo"})
    assert status == 200
    status, _, body = _http_request(f"{base}/api/tags")
    assert json.loads(body)["models"] == []


def test_flagmega_serve_cli_actions(tmp_path, capsys):
    assert cli_main(["serve", "--show-hardware", "--hardware", "nvidia-rtx5060ti", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["hardware"]["target"] == "nvidia-sm120"
    assert payload["hardware"]["hardware"] == "nvidia-rtx5060ti"

    models_dir = tmp_path / "cli_models"
    assert cli_main(["serve", "--list-models", "--models-dir", str(models_dir), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["ok"] is True and listed["models"] == []


class _WhitespaceTokenizer:
    """Deterministic tokenizer mapping whitespace-separated words to stable token IDs."""

    chat_template = "fake"

    def __init__(self) -> None:
        self._id_to_word: dict[int, str] = {0: "<pad>"}
        self._word_to_id: dict[str, int] = {"<pad>": 0}

    def _intern(self, word: str) -> int:
        tok = self._word_to_id.get(word)
        if tok is None:
            tok = len(self._word_to_id)
            self._word_to_id[word] = tok
            self._id_to_word[tok] = word
        return tok

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._intern(w) for w in text.split()] or [1]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True) -> list[int]:
        tokens: list[int] = []
        for msg in messages:
            tokens.extend(self.encode(str(msg.get("content", ""))))
        return tokens or [1]

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False) -> str:
        return " ".join(self._id_to_word.get(int(t), f"t{t}") for t in tokens)


class _EchoFirstTokenBackend(FakeBackend):
    """Echo the first prompt token so tests detect silent truncation or cross-user leakage."""

    def __init__(self, *, capacity: int = 64, vocab_size: int = 4096) -> None:
        super().__init__()
        self.capacity = capacity
        self.vocab_size = vocab_size
        self.num_layers = 2
        self.closed = False
        self.seen_prompts: list[tuple[int, ...]] = []
        self._active_tokens: list[int] = []
        self._emitted = 0

    def close(self):
        self.closed = True

    def set_sampling(self, sampling):
        self.sampling = sampling

    def reset(self):
        super().reset()
        self._active_tokens.clear()
        self._emitted = 0

    def rewind(self, length):
        super().rewind(length)
        del self._active_tokens[length:]
        self._emitted = 0

    def prefill(self, tokens):
        for tok in tokens:
            self.append(int(tok))
        self.seen_prompts.append(tuple(self._active_tokens))
        self._emitted = 0

    def append(self, token):
        super().append(token)
        self._active_tokens.append(int(token))

    def sample(self):
        self._emitted += 1
        return self._active_tokens[0] if self._active_tokens else 1


def _start_echo_server(tmp_path: Path, *, ctx_size: int = 32):
    art_dir = _make_fake_executable_artifact(
        tmp_path / "echo_art", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4",
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "echo_tok")
    store = ModelStore(tmp_path / "echo_models", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.register_local(art_dir, name="echo-model", checkpoint=tok_dir, profile=profile)
    tokenizer = _WhitespaceTokenizer()
    backends: list[_EchoFirstTokenBackend] = []

    def load_backend(record, cfg):
        b = _EchoFirstTokenBackend(capacity=max(64, ctx_size))
        backends.append(b)
        return b

    def load_tok(record, backend, cfg):
        return tokenizer, ()

    config = ServeConfig(hardware=profile, device="cpu", ctx_size=ctx_size, cuda_graph=False, warmups=0)
    manager = ModelManager(store, config, backend_loader=load_backend, tokenizer_loader=load_tok)
    server = OllamaServer(("127.0.0.1", 0), manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return f"http://{host}:{port}", server, manager, backends


def test_context_overflow_never_compresses_and_recovers(tmp_path):
    base_url, server, manager, backends = _start_echo_server(tmp_path, ctx_size=32)
    try:
        # 1. Prompt near boundary (28 tokens) with num_predict=20:
        #    must preserve full prompt (no silent compression/truncation) and cap output at 32 - 28 = 4 tokens.
        near_prompt = "NEEDLE0 " + " ".join(f"w{i}" for i in range(27))
        status, _, body = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={
                "model": "echo-model",
                "messages": [{"role": "user", "content": near_prompt}],
                "stream": False,
                "options": {"num_predict": 20},
            },
        )
        assert status == 200
        payload = json.loads(body)
        assert payload["prompt_eval_count"] == 28
        assert payload["eval_count"] == 4
        assert payload["done_reason"] == "length"
        assert "NEEDLE0" in payload["message"]["content"]
        assert len(backends[0].seen_prompts[-1]) == 28

        # 2. Prompt >= capacity (32 tokens and 40 tokens): must reject with HTTP 400 across all endpoints.
        for over_len in (32, 40):
            over_prompt = " ".join(f"tok{i}" for i in range(over_len))
            for path, req_body in (
                (
                    "/api/chat",
                    {"model": "echo-model", "messages": [{"role": "user", "content": over_prompt}], "stream": False},
                ),
                (
                    "/api/chat",
                    {"model": "echo-model", "messages": [{"role": "user", "content": over_prompt}], "stream": True},
                ),
                (
                    "/api/generate",
                    {"model": "echo-model", "prompt": over_prompt, "stream": False},
                ),
                (
                    "/v1/chat/completions",
                    {"model": "echo-model", "messages": [{"role": "user", "content": over_prompt}], "max_tokens": 8},
                ),
                (
                    "/v1/chat/completions",
                    {
                        "model": "echo-model",
                        "messages": [{"role": "user", "content": over_prompt}],
                        "max_tokens": 8,
                        "stream": True,
                    },
                ),
                (
                    "/v1/completions",
                    {"model": "echo-model", "prompt": over_prompt, "max_tokens": 8},
                ),
            ):
                st, _, err_body = _http_request(f"{base_url}{path}", method="POST", body=req_body)
                assert st == 400, f"Expected 400 for {path} len={over_len}, got {st}: {err_body}"
                parsed_err = json.loads(err_body)
                if path.startswith("/v1/"):
                    assert parsed_err["error"]["type"] == "invalid_request_error"
                    assert parsed_err["error"]["code"] == "context_length_exceeded"
                    assert parsed_err["error"]["param"] == ("prompt" if path == "/v1/completions" else "messages")
                    assert "exceeds context capacity" in parsed_err["error"]["message"]
                else:
                    assert "exceeds context capacity" in parsed_err["error"]

        # 3. Clean recovery after overflow errors.
        st_ok, _, ok_body = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={
                "model": "echo-model",
                "messages": [{"role": "user", "content": "RECOVER_OK hello"}],
                "stream": False,
                "options": {"num_predict": 3},
            },
        )
        assert st_ok == 200
        assert "RECOVER_OK" in json.loads(ok_body)["message"]["content"]
    finally:
        server.shutdown()
        server.server_close()
        manager.close()


def test_multi_user_concurrent_and_interleaved_isolation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    base_url, server, manager, _ = _start_echo_server(tmp_path, ctx_size=64)
    try:
        def call_user(idx: int):
            tag = f"USER_{idx}_SECRET"
            if idx % 3 == 0:
                st, _, body = _http_request(
                    f"{base_url}/api/chat",
                    method="POST",
                    body={
                        "model": "echo-model",
                        "messages": [{"role": "user", "content": f"{tag} question {idx}"}],
                        "stream": False,
                        "options": {"num_predict": 4},
                    },
                )
                return idx, tag, st, json.loads(body)["message"]["content"] if st == 200 else body
            if idx % 3 == 1:
                st, _, body = _http_request(
                    f"{base_url}/api/chat",
                    method="POST",
                    body={
                        "model": "echo-model",
                        "messages": [{"role": "user", "content": f"{tag} stream {idx}"}],
                        "stream": True,
                        "options": {"num_predict": 4},
                    },
                )
                text = "".join(
                    json.loads(line).get("message", {}).get("content", "")
                    for line in body.splitlines()
                    if line.strip()
                )
                return idx, tag, st, text
            st, _, body = _http_request(
                f"{base_url}/v1/chat/completions",
                method="POST",
                body={
                    "model": "echo-model",
                    "messages": [{"role": "user", "content": f"{tag} openai {idx}"}],
                    "max_tokens": 4,
                },
            )
            return idx, tag, st, json.loads(body)["choices"][0]["message"]["content"] if st == 200 else body

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(call_user, range(8)))

        all_tags = {f"USER_{i}_SECRET" for i in range(8)}
        for idx, tag, st, text in results:
            assert st == 200, f"user {idx} failed: {st} {text}"
            assert tag in text, f"user {idx} missing own tag {tag}: {text!r}"
            other_tags = [other for other in all_tags if other != tag and other in text]
            assert not other_tags, f"user {idx} leaked other user tags {other_tags}: {text!r}"

        # Interleaved multi-turn sessions (User A vs User B).
        hist_a = [{"role": "user", "content": "ALICE_TAG turn1"}]
        st, _, b1 = _http_request(
            f"{base_url}/api/chat", method="POST",
            body={"model": "echo-model", "messages": hist_a, "stream": False, "options": {"num_predict": 2}},
        )
        assert st == 200
        hist_a.append({"role": "assistant", "content": json.loads(b1)["message"]["content"]})

        hist_b = [{"role": "user", "content": "BOB_TAG turn1"}]
        st, _, b2 = _http_request(
            f"{base_url}/api/chat", method="POST",
            body={"model": "echo-model", "messages": hist_b, "stream": False, "options": {"num_predict": 2}},
        )
        assert st == 200
        hist_b.append({"role": "assistant", "content": json.loads(b2)["message"]["content"]})

        hist_a.append({"role": "user", "content": "turn2"})
        st, _, b3 = _http_request(
            f"{base_url}/api/chat", method="POST",
            body={"model": "echo-model", "messages": hist_a, "stream": False, "options": {"num_predict": 2}},
        )
        assert st == 200
        reply_a = json.loads(b3)["message"]["content"]
        assert "ALICE_TAG" in reply_a and "BOB_TAG" not in reply_a

        hist_b.append({"role": "user", "content": "turn2"})
        st, _, b4 = _http_request(
            f"{base_url}/api/chat", method="POST",
            body={"model": "echo-model", "messages": hist_b, "stream": False, "options": {"num_predict": 2}},
        )
        assert st == 200
        reply_b = json.loads(b4)["message"]["content"]
        assert "BOB_TAG" in reply_b and "ALICE_TAG" not in reply_b
    finally:
        server.shutdown()
        server.server_close()
        manager.close()


def test_keep_alive_expiry_auto_unloads_and_reloads(tmp_path):
    import time

    art_dir = _make_fake_executable_artifact(
        tmp_path / "exp_art", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4",
    )
    tok_dir = _make_tokenizer_dir(tmp_path / "exp_tok")
    store = ModelStore(tmp_path / "exp_models", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    store.register_local(art_dir, name="exp-model", checkpoint=tok_dir, profile=profile)
    tokenizer = _WhitespaceTokenizer()
    backends: list[_EchoFirstTokenBackend] = []

    def load_backend(record, cfg):
        b = _EchoFirstTokenBackend(capacity=64)
        backends.append(b)
        return b

    def load_tok(record, backend, cfg):
        return tokenizer, ()

    config = ServeConfig(
        hardware=profile, device="cpu", ctx_size=32, cuda_graph=False, warmups=0, default_keep_alive=0.15,
    )
    manager = ModelManager(store, config, backend_loader=load_backend, tokenizer_loader=load_tok)
    server = OllamaServer(("127.0.0.1", 0), manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        st, _, body = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={"model": "exp-model", "messages": [{"role": "user", "content": "FIRST_USER hi"}], "stream": False},
        )
        assert st == 200 and "FIRST_USER" in json.loads(body)["message"]["content"]
        assert len(backends) == 1 and not backends[0].closed

        # Wait past keep_alive=0.15s and trigger reaper -> must close backend & clear /api/ps.
        time.sleep(0.25)
        assert manager.reap_expired() == 1
        assert backends[0].closed is True
        st_ps, _, ps_body = _http_request(f"{base_url}/api/ps")
        assert st_ps == 200 and json.loads(ps_body)["models"] == []

        # Subsequent user request auto-reloads a fresh backend cleanly.
        st2, _, body2 = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={"model": "exp-model", "messages": [{"role": "user", "content": "SECOND_USER hi"}], "stream": False},
        )
        assert st2 == 200 and "SECOND_USER" in json.loads(body2)["message"]["content"]
        assert len(backends) == 2 and not backends[1].closed
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
