# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer-owned chat formatting and incremental text display."""

import json
import time
from collections.abc import Mapping
from pathlib import Path


def load_tokenizer(checkpoint, backend, *, require_config=True):
    from transformers import AutoTokenizer
    checkpoint = Path(checkpoint)
    config_path = checkpoint / "config.json"
    genai_path = checkpoint / "genai_config.json"
    config = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        config = config.get("text_config", config)
        if config.get("vocab_size") != backend.vocab_size:
            raise ValueError("Tokenizer checkpoint and artifact vocabulary sizes differ")
        if config.get("num_hidden_layers") != backend.num_layers:
            raise ValueError("Text serving requires the complete checkpoint, not a layer-only artifact")
    elif genai_path.is_file():
        genai = json.loads(genai_path.read_text())
        model_cfg = genai.get("model") if isinstance(genai.get("model"), Mapping) else {}
        decoder_cfg = model_cfg.get("decoder") if isinstance(model_cfg.get("decoder"), Mapping) else {}
        config = {
            "vocab_size": model_cfg.get("vocab_size"),
            "num_hidden_layers": decoder_cfg.get("num_hidden_layers"),
            "eos_token_id": model_cfg.get("eos_token_id"),
        }
        if config.get("vocab_size") != backend.vocab_size:
            raise ValueError("Tokenizer checkpoint and artifact vocabulary sizes differ")
        if config.get("num_hidden_layers") != backend.num_layers:
            raise ValueError("Text serving requires the complete checkpoint, not a layer-only artifact")
    elif require_config:
        config = json.loads(config_path.read_text())
    tokenizer_root = checkpoint
    if not (checkpoint / "tokenizer.json").is_file() and (checkpoint / "tokenizer-compat" / "tokenizer.json").is_file():
        tokenizer_root = checkpoint / "tokenizer-compat"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True, trust_remote_code=False)
    generation = checkpoint / "generation_config.json"
    generation = json.loads(generation.read_text()) if generation.exists() else {}
    eos = generation.get("eos_token_id", config.get("eos_token_id", tokenizer.eos_token_id))
    eos = () if eos is None else ((eos,) if isinstance(eos, int) else tuple(eos))
    return tokenizer, eos


class TextStream:
    """Commit complete words/lines; never emit incomplete UTF-8 byte tokens."""

    _COMPACT_WINDOW = 16

    def __init__(self, tokenizer, write, *, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.write = write
        self.skip_special_tokens = bool(skip_special_tokens)
        self.tokens = []
        self.emitted = 0
        self.text = ""
        self._committed_tokens = 0
        self._committed_text = ""

    def put(self, token):
        self.tokens.append(token)
        tail = self.tokenizer.decode(
            self.tokens[self._committed_tokens:],
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
        self.text = self._committed_text + tail
        boundary = max(self.text.rfind(" "), self.text.rfind("\n")) + 1
        if not self.skip_special_tokens:
            boundary = max(boundary, self.text.rfind(">") + 1)
        # CJK text does not generally delimit words with spaces.
        if self.text and ("\u4e00" <= self.text[-1] <= "\u9fff"):
            boundary = len(self.text)
        if boundary > self.emitted:
            self.write(self.text[self.emitted:boundary])
            self.emitted = boundary
            if (boundary == len(self.text) and "\ufffd" not in tail
                    and len(self.tokens) - self._committed_tokens >= self._COMPACT_WINDOW):
                self._committed_tokens = len(self.tokens)
                self._committed_text = self.text

    def finish(self):
        if self.emitted < len(self.text):
            self.write(self.text[self.emitted:])
            self.emitted = len(self.text)


class ChatSession:
    def __init__(self, engine, tokenizer, *, system_prompt=None, template_kwargs=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.template_kwargs = dict(template_kwargs or {})
        if {"tokenize", "add_generation_prompt", "conversation"} & self.template_kwargs.keys():
            raise ValueError("Template kwargs cannot override tokenization or conversation ownership")
        self._initial = [] if system_prompt is None else [{"role": "system", "content": system_prompt}]
        self.messages = list(self._initial)

    def reset(self):
        self.engine.reset()
        self.messages = list(self._initial)

    def chat(self, text, *, max_new_tokens=128, write=lambda text: None):
        started = time.perf_counter()
        messages = [*self.messages, {"role": "user", "content": text}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    **self.template_kwargs)
        if isinstance(prompt, Mapping) and "input_ids" in prompt:
            prompt = prompt["input_ids"]
        if prompt and isinstance(prompt[0], (list, tuple)):
            prompt = prompt[0]
        tokenization_ms = (time.perf_counter() - started) * 1000
        stream = TextStream(self.tokenizer, write)
        result = self.engine.generate(prompt, max_new_tokens=max_new_tokens, on_token=stream.put,
                                      started_at=started, tokenization_ms=tokenization_ms)
        stream.finish()
        # Commit only a completed turn. The next template is compared by exact
        # token prefix, including any changed assistant suffix or special tokens.
        self.messages = [*messages, {"role": "assistant", "content": stream.text}]
        return result, stream.text
