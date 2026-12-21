# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest

from flagmega.serving.chat import ChatSession, TextStream
from flagmega.serving.engine import TextGenerationEngine


class Tokenizer:

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return [1, 2, len(messages)]

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


def test_chat_uses_template_and_commits_only_completed_turns(backend):
    tokenizer = Tokenizer()
    session = ChatSession(TextGenerationEngine(backend), tokenizer, system_prompt="system",
                          template_kwargs={"custom": False})
    result, text = session.chat("hello", max_new_tokens=2)
    assert tokenizer.kwargs == {"tokenize": True, "add_generation_prompt": True, "custom": False}
    assert session.messages[-1] == {"role": "assistant", "content": text}
    assert session.messages[0]["role"] == "system"
    before = list(session.messages)
    with pytest.raises(ValueError):
        session.chat("overflow", max_new_tokens=64)
    assert session.messages == before
    session.reset()
    assert session.messages == [{"role": "system", "content": "system"}]
    assert backend.length == 0


def test_stream_holds_partial_bytes_and_flushes_tail():

    class ByteTokenizer:

        def decode(self, tokens, **kwargs):
            return {1: "\ufffd", 2: "é", 3: "é ", 4: "é hi"}[len(tokens)]

    output = []
    stream = TextStream(ByteTokenizer(), output.append)
    stream.put(1)
    stream.put(2)
    assert output == []
    stream.put(3)
    stream.put(4)
    stream.finish()
    assert "".join(output) == "é hi"


def test_chat_unwraps_mapping_batch_encoding_from_template(backend):

    class MappingTokenizer(Tokenizer):

        def apply_chat_template(self, messages, **kwargs):
            super().apply_chat_template(messages, **kwargs)
            return {"input_ids": [[1, 2, len(messages)]], "attention_mask": [[1, 1, 1]]}

    tokenizer = MappingTokenizer()
    session = ChatSession(TextGenerationEngine(backend), tokenizer)
    result, text = session.chat("hi", max_new_tokens=2)
    assert result.prompt_tokens == (1, 2, 1)
    assert text


def test_load_tokenizer_uses_tokenizer_compat_fallback(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from flagmega.serving.chat import load_tokenizer

    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 16, "num_hidden_layers": 2, "eos_token_id": 7}))
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text("{}")

    loaded = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            loaded.append((path, kwargs))
            return SimpleNamespace(eos_token_id=7)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=FakeAutoTokenizer))
    backend = SimpleNamespace(vocab_size=16, num_layers=2)
    _, eos = load_tokenizer(tmp_path, backend)
    assert loaded == [(compat, {"local_files_only": True, "trust_remote_code": False})]
    assert eos == (7,)


def test_stream_compacts_committed_prefix_for_constant_time_decode():
    seen_lengths = []

    class CountingTokenizer:
        def decode(self, tokens, **kwargs):
            seen_lengths.append(len(tokens))
            return "".join(f"{t}字" for t in tokens)

    output = []
    stream = TextStream(CountingTokenizer(), output.append)
    for t in range(64):
        stream.put(t)
    stream.finish()
    assert "".join(output) == "".join(f"{t}字" for t in range(64))
    assert max(seen_lengths) <= TextStream._COMPACT_WINDOW
