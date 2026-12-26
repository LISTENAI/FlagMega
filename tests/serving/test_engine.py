# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from flagmega.serving import TextGenerationEngine


def test_real_prefix_is_consumed_and_final_output_is_not_yet_cached(backend):
    engine = TextGenerationEngine(backend)
    result = engine.generate([1, 2, 3], max_new_tokens=3)
    assert result.token_ids == (6, 12, 24)
    assert engine.cached_tokens == (1, 2, 3, 6, 12)
    assert backend.tokens == list(engine.cached_tokens)
    assert result.metrics.prefill_tokens == 3
    assert len(result.metrics.decode_step_ms) == 2
    assert result.to_dict()["prompt_tokens"] == [1, 2, 3]
    assert result.to_dict()["prompt_token_count"] == 3


def test_compiled_batched_prefill_uses_one_backend_entry_and_retains_history(backend):
    from unittest.mock import Mock
    calls = []
    original_append = backend.append

    def prefill(tokens):
        calls.append(tuple(tokens))
        for token in tokens:
            original_append(token)

    backend.prefill = prefill
    backend.append = Mock(wraps=original_append)
    engine = TextGenerationEngine(backend)
    result = engine.generate([1, 2, 3], max_new_tokens=3)
    assert calls == [(1, 2, 3)]
    assert backend.append.call_count == 2
    assert result.token_ids == (6, 12, 24)
    assert engine.cached_tokens == (1, 2, 3, 6, 12)
    assert backend.tokens == list(engine.cached_tokens)


@pytest.mark.parametrize("prompt", [[1, 2, 3, 6, 12, 24, 7], [1, 2, 9], [1, 2, 3]])
def test_reused_rewritten_and_shortened_prefix_match_fresh_generation(backend, prompt):
    engine = TextGenerationEngine(backend)
    engine.generate([1, 2, 3], max_new_tokens=3)
    continued = engine.generate(prompt, max_new_tokens=3)
    fresh = TextGenerationEngine(type(backend)()).generate(prompt, max_new_tokens=3)
    assert continued.token_ids == fresh.token_ids
    assert continued.metrics.cached_tokens > 0
    assert continued.metrics.prefill_tokens >= 1


def test_eos_first_token_has_no_decode_interval_and_ignore_eos_is_explicit(backend):
    engine = TextGenerationEngine(backend, eos_token_ids=[3])
    result = engine.generate([1, 2], max_new_tokens=4)
    assert result.finish_reason == "eos"
    assert result.token_ids == (3, )
    assert result.metrics.to_dict()["decode_tokens_per_second"] is None
    assert "decode: 0 tokens" in result.metrics.format()
    engine.reset()
    assert len(engine.generate([1, 2], max_new_tokens=4, ignore_eos=True).token_ids) == 4


@pytest.mark.parametrize("prompt,count", [([], 2), ([True], 2), ([32], 2), ([1], 0), ([1], True), ([1] * 63, 2)])
def test_invalid_request_does_not_mutate_existing_state(backend, prompt, count):
    engine = TextGenerationEngine(backend)
    engine.generate([2], max_new_tokens=2)
    original = engine.cached_tokens
    with pytest.raises(ValueError):
        engine.generate(prompt, max_new_tokens=count)
    assert engine.cached_tokens == original


def test_interrupted_or_reentrant_callback_invalidates_uncertain_state(backend):
    engine = TextGenerationEngine(backend)

    def interrupt(token):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        engine.generate([1, 2], max_new_tokens=2, on_token=interrupt)
    assert engine.cached_tokens == ()
    assert backend.length == 0

    def recurse(token):
        engine.generate([1], max_new_tokens=1)

    with pytest.raises(RuntimeError, match="reentrant"):
        engine.generate([1, 2], max_new_tokens=2, on_token=recurse)
    assert backend.length == 0


def test_external_backend_mutation_is_detected(backend):
    engine = TextGenerationEngine(backend)
    backend.append(1)
    with pytest.raises(RuntimeError, match="disagree"):
        engine.generate([1], max_new_tokens=1)


def test_streaming_callback_overlaps_with_next_token_append(backend):
    events = []
    original_append = backend.append

    def tracked_append(token):
        events.append(("append", token))
        original_append(token)

    backend.append = tracked_append
    engine = TextGenerationEngine(backend)
    result = engine.generate(
        [1, 2, 3],
        max_new_tokens=3,
        on_token=lambda tok: events.append(("on_token", tok)),
    )
    assert result.token_ids == (6, 12, 24)
    # After prompt tokens 1, 2, 3: the first token (6) is emitted before append so
    # TTFT excludes the next-step launch; subsequent decode tokens (12) are appended
    # BEFORE on_token runs so GPU decode overlaps with detokenization/IO; the final
    # token (24) is never appended.
    decode_events = events[3:]
    assert decode_events == [
        ("on_token", 6),
        ("append", 6),
        ("append", 12),
        ("on_token", 12),
        ("on_token", 24),
    ]


def test_artifact_provider_is_selected_for_greedy_and_resets_before_switching_back(backend):
    calls = []

    class SpeculativeSession:
        method = "dflash2"

        def supports_length(self, prompt_length, output_length):
            return prompt_length + output_length <= 8

        def generate(self, prompt, state, *, gen_len, on_token):
            assert state is backend and not state.tokens
            calls.append(prompt)
            tokens = []
            for token in (6, 12, 24)[:gen_len]:
                tokens.append(token)
                if on_token(token):
                    break
            return {
                "token_ids": tokens, "ttft_ms": 1.0, "drafted_tokens": 3, "accepted_tokens": 1, "rounds": 1,
            }

    backend.state = backend
    backend.speculative_session = SpeculativeSession()
    backend.sampling = SimpleNamespace(temperature=0.5)
    engine = TextGenerationEngine(backend, eos_token_ids=(12,))

    plain = engine.generate([1, 2, 3], max_new_tokens=3)
    assert plain.metrics.speculative is None and engine.cached_tokens
    backend.sampling.temperature = 0
    streamed = []
    result = engine.generate([1, 2, 3], max_new_tokens=3, on_token=streamed.append)
    assert calls == [(1, 2, 3)]
    assert result.token_ids == plain.token_ids == tuple(streamed) == (6, 12)
    assert result.finish_reason == "eos"
    assert result.metrics.speculative["method"] == "dflash2"
    assert result.metrics.cached_tokens == 0 and engine.cached_tokens == () and backend.length == 0
    assert engine.generate([1, 2, 3], max_new_tokens=6).metrics.speculative is None
    assert engine.speculative_requests == 1


@pytest.mark.parametrize("speculative", [False, True])
def test_recurrent_cache_restores_prompt_checkpoints_on_canonical_block_boundaries(backend, speculative):
    backend.supports_prefix_reuse = False
    backend.supports_incremental_prefill = True
    backend.prefix_checkpoint_interval = 3
    backend.prefill_checkpoint_block_sizes = (12,)
    backend.state = backend
    backend.sampling = SimpleNamespace(temperature=0)
    restore_lengths = []
    blocks = []

    def prefill(tokens):
        blocks.append(tuple(tokens))
        for token in tokens:
            backend.append(token)

    backend.prefill = prefill

    def snapshot_prefix(*, speculative):
        return tuple(backend.tokens)

    def restore_prefix(snapshot, tokens, *, speculative):
        assert tuple(tokens) == snapshot
        restore_lengths.append(len(snapshot))
        backend.tokens[:] = snapshot

    backend.snapshot_prefix = snapshot_prefix
    backend.restore_prefix = restore_prefix

    def retain_speculative_prefix(tokens):
        assert tuple(backend.tokens) == tuple(tokens)

    backend.retain_speculative_prefix = retain_speculative_prefix

    class Session:
        method = "dflash2"

        def supports_length(self, prompt_length, output_length):
            return prompt_length + output_length <= backend.capacity

        def prefill(self, prompt, state):
            state.prefill(prompt)

        def generate(self, prompt, state, *, gen_len, on_token, after_prefill=None):
            self.prefill(prompt, state)
            if after_prefill is not None:
                after_prefill()
            output = []
            for index in range(gen_len):
                token = state.sample()
                output.append(token)
                if on_token(token) or index == gen_len - 1:
                    break
                state.append(token)
            return {"token_ids": output, "ttft_ms": 1.0, "drafted_tokens": 0, "accepted_tokens": 0, "rounds": 0}

    if speculative:
        backend.speculative_session = Session()
    engine = TextGenerationEngine(backend)
    initial = engine.generate([1, 2, 3], max_new_tokens=3)
    assert engine.cached_tokens == (1, 2, 3, *initial.token_ids[:-1])
    assert blocks == [(1, 2, 3)]

    extended = (1, 2, 3, *initial.token_ids, 7)
    result = engine.generate(extended, max_new_tokens=3)
    reference = TextGenerationEngine(type(backend)()).generate(extended, max_new_tokens=3)
    assert result.token_ids == reference.token_ids
    assert (result.metrics.cached_tokens, result.metrics.prefill_tokens) == (3, 4)
    assert restore_lengths == [3]
    assert blocks[-2:] == [initial.token_ids, (7,)]

    edited = (*extended, 9)
    reference = TextGenerationEngine(type(backend)()).generate(edited, max_new_tokens=3)
    result = engine.generate(edited, max_new_tokens=3)
    assert result.token_ids == reference.token_ids
    assert (result.metrics.cached_tokens, result.metrics.prefill_tokens) == (6, 2)
    assert restore_lengths == [3, 6]
    assert blocks[-1] == (7, 9)

    unrelated = engine.generate([2, 1], max_new_tokens=3)
    assert unrelated.metrics.cached_tokens == 0
    assert restore_lengths == [3, 6]

    long_prompt = tuple(range(1, 18))
    engine.generate(long_prompt[:11], max_new_tokens=3)
    blocks.clear()
    result = engine.generate(long_prompt, max_new_tokens=3)
    assert result.metrics.cached_tokens == 0
    assert blocks == [long_prompt[:12], long_prompt[12:15], long_prompt[15:]]
    assert result.token_ids == TextGenerationEngine(type(backend)()).generate(long_prompt, max_new_tokens=3).token_ids

    extended = (*long_prompt, 18)
    blocks.clear()
    result = engine.generate(extended, max_new_tokens=3)
    assert result.metrics.cached_tokens == 15
    assert blocks == [extended[15:]]
    assert result.token_ids == TextGenerationEngine(type(backend)()).generate(extended, max_new_tokens=3).token_ids

    edited = (*long_prompt[:13], 31, *long_prompt[14:], 19, 20)
    blocks.clear()
    result = engine.generate(edited, max_new_tokens=3)
    assert result.metrics.cached_tokens == 12
    assert blocks == [edited[12:15], edited[15:18], edited[18:]]
    assert result.token_ids == TextGenerationEngine(type(backend)()).generate(edited, max_new_tokens=3).token_ids

    grown = (*edited, 21, 22, 23, 24, 25, 26)
    blocks.clear()
    result = engine.generate(grown, max_new_tokens=3)
    assert result.metrics.cached_tokens == 12
    assert blocks == [grown[12:24], grown[24:]]
    assert result.token_ids == TextGenerationEngine(type(backend)()).generate(grown, max_new_tokens=3).token_ids

    engine.reset()
    backend.prefill_checkpoint_block_sizes = (12, 6)
    engine = TextGenerationEngine(backend)
    blocks.clear()
    engine.generate(long_prompt[:8], max_new_tokens=3)
    assert blocks == [long_prompt[:6], long_prompt[6:8]]
    blocks.clear()
    result = engine.generate(long_prompt[:10], max_new_tokens=3)
    assert result.metrics.cached_tokens == 6
    assert blocks == [long_prompt[6:9], long_prompt[9:10]]
    blocks.clear()
    result = engine.generate(long_prompt[:12], max_new_tokens=3)
    assert result.metrics.cached_tokens == 0
    assert blocks == [long_prompt[:12]]
