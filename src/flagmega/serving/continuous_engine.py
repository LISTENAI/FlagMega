# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synchronous multi-request generation over a shared Ragged artifact."""

from itertools import count
from time import perf_counter

from .block_manager import PagedKVBlockManager, RecurrentStateSlotManager
from .engine import GenerationResult
from .metrics import GenerationMetrics
from .ragged import RaggedExecutor
from .sampling import SamplingConfig, sample_logits
from .scheduler import ContinuousBatchScheduler, SequenceRequest


class ContinuousBatchEngine:
    """Drive a loaded runtime from one host loop and deliver tokens synchronously."""

    def __init__(self, runtime, *, max_batched_tokens=None, max_num_seqs=None, chunk_size=None, cuda_graph=True):
        self.runtime = runtime
        self._executor = RaggedExecutor(runtime, cuda_graph=cuda_graph)
        config = self._executor.state_config
        tokens = self._limit(max_batched_tokens, self._executor.max_batched_tokens, "max_batched_tokens")
        if chunk_size is not None:
            tokens = self._limit(chunk_size, tokens, "chunk_size")
        sequences = self._limit(max_num_seqs, self._executor.max_num_seqs, "max_num_seqs")
        self.buckets_used = self._executor.buckets_used
        self._pages = PagedKVBlockManager(config.num_blocks, config.block_size)
        slots = self._executor.max_state_slots
        self.scheduler = ContinuousBatchScheduler(
            self._pages, max_batched_tokens=tokens, max_num_seqs=sequences,
            max_blocks_per_seq=config.max_blocks_per_seq, max_logits_rows=self._executor.max_logits_rows,
            state_slots=None if slots is None else RecurrentStateSlotManager(slots),
        )
        self.capacity = config.max_sequence_length
        self.vocab_size = self._executor.vocab_size
        self._request_ids = count()
        self._requests = {}
        self._generators = {}
        self._completed = {}
        self._stepping = False

    @staticmethod
    def _limit(value, maximum, name):
        if value is None:
            return maximum
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        return value

    @property
    def prefix_cache_hits(self):
        return self._pages.prefix_cache_hits

    @property
    def num_free_blocks(self):
        return self._pages.num_free_blocks

    @property
    def num_cached_blocks(self):
        return self._pages.num_cached_blocks

    @property
    def total_blocks(self):
        return self._pages.total_blocks

    def submit(self, prompt_tokens, *, max_new_tokens=128, sampling=None, eos_token_ids=(), ignore_eos=False,
               on_token=None) -> str:
        request = self._new_request(prompt_tokens, max_new_tokens=max_new_tokens, sampling=sampling,
                                    eos_token_ids=eos_token_ids, ignore_eos=ignore_eos, on_token=on_token)
        self._enqueue(request)
        return request.request_id

    def _new_request(self, prompt_tokens, *, max_new_tokens=128, sampling=None, eos_token_ids=(), ignore_eos=False,
                     on_token=None):
        prompt, eos = tuple(prompt_tokens), frozenset(eos_token_ids)
        if not prompt or any(type(token) is not int or not 0 <= token < self.vocab_size for token in (*prompt, *eos)):
            raise ValueError("Prompt and EOS must contain valid integer token IDs")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if len(prompt) + max_new_tokens - 1 > self.capacity:
            raise ValueError("Prompt plus requested output exceeds the KV capacity")
        sampling = SamplingConfig() if sampling is None else sampling
        if not isinstance(sampling, SamplingConfig):
            raise ValueError("sampling must be a SamplingConfig")
        return SequenceRequest(
            str(next(self._request_ids)), prompt, max_new_tokens, eos, ignore_eos, sampling, on_token,
        )

    def _enqueue(self, request):
        self.scheduler.submit(request)
        self._requests[request.request_id] = request

    def _sample(self, plan, logits, greedy):
        import torch

        if greedy is None:
            greedy = logits.argmax(dim=-1)
        selected = []
        for row, request_id in enumerate(plan.logit_requests):
            if request_id is None:
                continue
            sampling = self._requests[request_id].sampling
            token = greedy[row]
            if sampling.temperature:
                if request_id not in self._generators:
                    self._generators[request_id] = torch.Generator(device=logits.device).manual_seed(sampling.seed)
                token = sample_logits(logits[row], sampling, generator=self._generators[request_id])
            selected.append((request_id, token))
        if not selected:
            self._executor.synchronize()
            return {}
        return dict(zip((request for request, _ in selected),
                        torch.stack([token for _, token in selected]).tolist(), strict=True))

    def step(self) -> dict[str, int]:
        if self._stepping:
            raise RuntimeError("Cannot drive the scheduler from a token callback")
        self._stepping = True
        try:
            return self._step()
        finally:
            self._stepping = False

    def _step(self):
        started = perf_counter()
        try:
            plan = self.scheduler.schedule_step()
            if plan is None:
                return {}
            logits, greedy = self._executor.run_batch(plan)
            tokens = self._sample(plan, logits, greedy)
            step_ms = (perf_counter() - started) * 1000
            for request_id in plan.request_ids:
                request = self._requests[request_id]
                if request.num_computed_tokens < len(request.prompt_tokens):
                    request.prefill_ms += step_ms
            self.scheduler.complete_step(plan, tokens)
        except BaseException:
            self._executor.synchronize()
            self._discard_active_requests()
            raise
        self._deliver(tokens)
        return tokens

    def _deliver(self, tokens):
        errors = []
        for request_id, token in tokens.items():
            request = self._requests[request_id]
            try:
                if request.on_token is not None:
                    request.on_token(token)
            except BaseException as error:
                errors.append(error)
            now = perf_counter()
            if request.first_token_at is None:
                request.first_token_at = now
            else:
                request.intervals.append((now - request.last_token_at) * 1000)
            request.last_token_at = now
            if request.finish_reason is not None:
                self._record_result(request, now)
        if errors:
            raise errors[0]

    def _record_result(self, request, now):
        request_id = request.request_id
        prompt = request.prompt_tokens
        tokens = tuple(request.generated_tokens)
        metrics = GenerationMetrics(
            len(prompt), request.cached_tokens, len(prompt) - request.cached_tokens, len(tokens), request.prefill_ms,
            (request.first_token_at - request.submitted_at) * 1000, tuple(request.intervals),
            (now - request.submitted_at) * 1000,
        )
        self._completed[request_id] = GenerationResult(prompt, tokens, request.finish_reason, metrics)
        del self._requests[request_id]
        self._generators.pop(request_id, None)

    def run_until_complete(self) -> dict[str, GenerationResult]:
        while self._requests:
            self.step()
        completed, self._completed = self._completed, {}
        return completed

    def generate_batch(self, prompts, **kwargs) -> list[GenerationResult]:
        if self._stepping:
            raise RuntimeError("Cannot drive the scheduler from a token callback")
        kwargs = {**kwargs}
        if "eos_token_ids" in kwargs:
            kwargs["eos_token_ids"] = frozenset(kwargs["eos_token_ids"])
        requests = [self._new_request(prompt, **kwargs) for prompt in prompts]
        for request in requests:
            self._enqueue(request)
        request_ids = [request.request_id for request in requests]
        while any(request_id not in self._completed for request_id in request_ids):
            self.step()
        return [self._completed.pop(request_id) for request_id in request_ids]

    def generate(self, prompt_tokens, **kwargs) -> GenerationResult:
        return self.generate_batch((prompt_tokens,), **kwargs)[0]

    def reset(self):
        if self._stepping:
            raise RuntimeError("Cannot reset from a token callback")
        self._executor.synchronize()
        self._discard_active_requests()
        self._completed.clear()

    def _discard_active_requests(self):
        self.scheduler.reset()
        self._requests.clear()
        self._generators.clear()
