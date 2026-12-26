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


@dataclass(frozen=True)
class _PromptCheckpoint:
    tokens: tuple[int, ...]
    state: object
    speculative: bool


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
        interval = getattr(backend, "prefix_checkpoint_interval", 0)
        self._prefill_block_sizes = tuple(
            sorted({interval, *getattr(backend, "prefill_checkpoint_block_sizes", ())} - {0}, reverse=True)
        )
        self._checkpoints: dict[int, _PromptCheckpoint] = {}
        self.speculative_requests = 0

    @property
    def cached_tokens(self):
        return tuple(self._consumed)

    def reset(self):
        if self._generating:
            raise RuntimeError("Cannot reset a running generation")
        self._reset_prefix()

    def _reset_prefix(self):
        try:
            self.backend.reset()
        finally:
            self._consumed.clear()
            self._checkpoints.clear()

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

    def _prefill_spans(self, length):
        start = 0
        for size in self._prefill_block_sizes:
            end = start + (length - start) // size * size
            if end > start:
                yield size, start, end
                start = end

    def _prepare_prefix(self, prompt, *, speculative):
        if not self._prefill_block_sizes:
            common = 0 if speculative else self._common_prefix_length(prompt)
            if speculative:
                if self._consumed:
                    self._reset_prefix()
            else:
                self.backend.rewind(common)
                del self._consumed[common:]
            return common

        for size, start, end in reversed(tuple(self._prefill_spans(len(prompt)))):
            saved = self._checkpoints.get(size)
            if saved is None or saved.speculative != speculative:
                continue
            length = len(saved.tokens)
            # A checkpoint inside a block of another size used a different
            # prefill partition. Restore it only at a boundary in this span.
            if not (start < length <= end and length < len(prompt) and (length - start) % size == 0):
                continue
            if saved.tokens != prompt[:length]:
                continue
            self.backend.restore_prefix(saved.state, saved.tokens, speculative=speculative)
            self._consumed[:] = saved.tokens
            self._checkpoints = {block: state for block, state in self._checkpoints.items() if block >= size}
            return length
        if self._consumed or self._checkpoints:
            self._reset_prefix()
        return 0

    def _remember_prompt(self, prompt, size, *, speculative):
        state = self.backend.snapshot_prefix(speculative=speculative)
        self._checkpoints = {block: saved for block, saved in self._checkpoints.items() if block > size}
        self._checkpoints[size] = _PromptCheckpoint(prompt, state, speculative)

    def _prefill_complete_blocks(self, prompt, common, advance, *, speculative):
        # Leave a final nonempty block to produce the first token. A cold prefill and
        # a resumed one must dispatch the same block shapes at the same positions.
        tail, checkpoint_size = common, None
        for size, start, end in self._prefill_spans(len(prompt)):
            if end == len(prompt):
                end -= size
                checkpoint_size = size
            start = max(start, tail)
            if end > start:
                for offset in range(start, end, size):
                    advance(prompt[offset:offset + size])
                self._remember_prompt(prompt[:end], size, speculative=speculative)
                tail = end
        return tail, checkpoint_size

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
        session = getattr(self.backend, "speculative_session", None)
        if (session is not None and self.backend.sampling.temperature == 0 and max_new_tokens > 1
                and session.supports_length(len(prompt), max_new_tokens)):
            return self._generate_speculative(
                session, prompt, max_new_tokens, ignore_eos, on_token, stop_predicate, started, tokenization_ms,
            )
        self._generating = True
        try:
            common = self._prepare_prefix(prompt, speculative=False)
            self.backend.synchronize()
            prefill_started = time.perf_counter()
            tail, checkpoint_size = self._prefill_complete_blocks(
                prompt, common, self._prefill_suffix, speculative=False,
            )
            self._prefill_suffix(prompt[tail:])
            self.backend.synchronize()
            prefill_ms = (time.perf_counter() - prefill_started) * 1000
            if checkpoint_size:
                self._remember_prompt(prompt, checkpoint_size, speculative=False)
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
            self._reset_prefix()
            raise
        finally:
            self._generating = False

    def _generate_speculative(
        self, session, prompt, max_new_tokens, ignore_eos, on_token, stop_predicate, started, tokenization_ms,
    ):
        self._generating = True
        timestamps = []
        reason = "length"

        def emit(token):
            nonlocal reason
            if on_token is not None:
                on_token(token)
            timestamps.append(time.perf_counter())
            if not ignore_eos and token in self.eos_token_ids:
                reason = "eos"
            elif stop_predicate is not None and stop_predicate():
                reason = "stop"
            return reason != "length"

        try:
            common = self._prepare_prefix(prompt, speculative=True)
            prefill_started = time.perf_counter()
            tail, checkpoint_size = self._prefill_complete_blocks(
                prompt, common, lambda block: session.prefill(block, self.backend.state), speculative=True,
            )
            block_prefill_ms = (time.perf_counter() - prefill_started) * 1000 if tail > common else 0.0
            options = (
                {"after_prefill": lambda: self._remember_prompt(prompt, checkpoint_size, speculative=True)}
                if checkpoint_size else {}
            )
            generated = session.generate(
                prompt[tail:], self.backend.state, gen_len=max_new_tokens, on_token=emit, **options,
            )
            stats = {key: generated[key] for key in ("drafted_tokens", "accepted_tokens", "rounds")}
            metrics = GenerationMetrics(
                len(prompt), common, len(prompt) - common, len(timestamps), block_prefill_ms + generated["ttft_ms"],
                (timestamps[0] - started) * 1000,
                tuple((later - earlier) * 1000 for earlier, later in zip(timestamps[:-1], timestamps[1:], strict=True)),
                (time.perf_counter() - started) * 1000, tokenization_ms,
                speculative={"method": session.method, **stats},
            )
            output = tuple(generated["token_ids"])
            if self._prefill_block_sizes:
                committed = (*prompt, *output[:-1])
                self.backend.retain_speculative_prefix(committed)
                self._consumed[:] = committed
            else:
                self._reset_prefix()
            result = GenerationResult(prompt, output, reason, metrics)
        except BaseException:
            self._reset_prefix()
            raise
        finally:
            self._generating = False
        self.speculative_requests += 1
        return result

    def close(self):
        self.backend.close()
