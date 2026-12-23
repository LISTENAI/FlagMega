# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synchronous generation with exact token-prefix cache reuse."""

import time
from dataclasses import dataclass

from .metrics import GenerationMetrics


@dataclass(frozen=True)
class GenerationResult:
    prompt_tokens: tuple[int, ...]
    token_ids: tuple[int, ...]
    finish_reason: str
    metrics: GenerationMetrics

    def to_dict(self):
        return {"prompt_tokens": list(self.prompt_tokens), "token_ids": list(self.token_ids),
                "finish_reason": self.finish_reason, **self.metrics.to_dict()}


class TextGenerationEngine:
    """One mutable sequence; callbacks run synchronously and are timed.

    ``backend.append`` consumes a token, updates state, and produces next-token
    logits. The final emitted token is not yet in KV. Prefix reuse consequently
    tracks consumed IDs, never detokenized text or an assumed chat suffix.
    """

    def __init__(self, backend, *, eos_token_ids=(), context_size=None):
        self.backend = backend
        self.eos_token_ids = frozenset(eos_token_ids)
        self.capacity = backend.capacity if context_size is None else context_size
        if (
            isinstance(self.capacity, bool)
            or not isinstance(self.capacity, int)
            or not 0 < self.capacity <= backend.capacity
        ):
            raise ValueError("Context size must fit the artifact cache capacity")
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < backend.vocab_size
               for t in self.eos_token_ids):
            raise ValueError("EOS token is outside the artifact vocabulary")
        self._consumed = []
        self._generating = False

    @property
    def cached_tokens(self):
        return tuple(self._consumed)

    def reset(self):
        if self._generating:
            raise RuntimeError("Cannot reset a running generation")
        self.backend.reset()
        self._consumed.clear()

    def _sample_checked(self):
        token = self.backend.sample()
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.backend.vocab_size:
            raise RuntimeError("Sampler returned a token outside the vocabulary")
        return token

    def _consume_token(self, token):
        self.backend.append(token)
        self._consumed.append(token)

    def _common_prefix_length(self, prompt):
        if not getattr(self.backend, "supports_prefix_reuse", True):
            return 0
        common = 0
        overlap = min(len(self._consumed), len(prompt))
        for actual, requested in zip(self._consumed[:overlap], prompt[:overlap], strict=True):
            if actual != requested:
                break
            common += 1
        # Even an entirely cached prompt needs its final token evaluated:
        # the logits buffer may currently describe a later cached position.
        return min(common, len(prompt) - 1)

    def _prefill_suffix(self, suffix):
        batched = getattr(self.backend, "prefill", None)
        if callable(batched) and (
            not self._consumed or getattr(self.backend, "supports_incremental_prefill", False)
        ):
            batched(suffix)
            self._consumed.extend(suffix)
            return
        for token in suffix:
            self.backend.append(token)
            self._consumed.append(token)

    def generate(self, prompt_tokens, *, max_new_tokens=128, ignore_eos=False,
                 on_token=None, stop_predicate=None, started_at=None, tokenization_ms=0.0):
        if self._generating:
            raise RuntimeError("Concurrent or reentrant generation is not supported")
        started = time.perf_counter() if started_at is None else started_at
        prompt = tuple(prompt_tokens)
        if not prompt or any(isinstance(t, bool) or not isinstance(t, int)
                             or not 0 <= t < self.backend.vocab_size for t in prompt):
            raise ValueError("Prompt must contain valid integer token IDs")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if len(prompt) + max_new_tokens > self.capacity:
            raise ValueError("Prompt plus requested output exceeds context capacity; reset or reduce the request")
        if self.backend.length != len(self._consumed):
            raise RuntimeError("Backend state and cached token history disagree")
        self._generating = True
        try:
            common = self._common_prefix_length(prompt)
            self.backend.rewind(common)
            del self._consumed[common:]
            self.backend.synchronize()
            prefill_started = time.perf_counter()
            self._prefill_suffix(prompt[common:])
            self.backend.synchronize()
            prefill_ms = (time.perf_counter() - prefill_started) * 1000
            generated, intervals = [], []
            reason = "length"
            previous = started
            for index in range(max_new_tokens):
                token = self._sample_checked()
                generated.append(token)
                stop = not ignore_eos and token in self.eos_token_ids
                advance = not stop and index + 1 < max_new_tokens
                if index and advance:
                    self._consume_token(token)
                if on_token is not None:
                    on_token(token)
                custom_stop = not stop and stop_predicate is not None and bool(stop_predicate())
                now = time.perf_counter()
                if index == 0:
                    ttft_ms = (now - started) * 1000
                    if advance and not custom_stop:
                        self._consume_token(token)
                else:
                    intervals.append((now - previous) * 1000)
                previous = now
                if stop or custom_stop:
                    reason = "eos" if stop else "stop"
                    break
            metrics = GenerationMetrics(len(prompt), common, len(prompt) - common, len(generated),
                                        prefill_ms, ttft_ms, tuple(intervals),
                                        (time.perf_counter() - started) * 1000, tokenization_ms)
            return GenerationResult(prompt, tuple(generated), reason, metrics)
        except BaseException:
            # An interrupted launch may already have advanced GPU state. Do not
            # reuse a prefix whose host/device commit point is no longer known.
            self.backend.synchronize()
            self.backend.reset()
            self._consumed.clear()
            raise
        finally:
            self._generating = False

    def close(self):
        self.backend.close()
