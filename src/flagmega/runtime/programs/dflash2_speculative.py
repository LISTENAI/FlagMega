# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-visible greedy generation with adaptive speculative verification."""

import os
from contextlib import nullcontext
from time import perf_counter_ns

import torch

from flagmega.errors import RuntimeContractError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.ir.schemas.states.speculative_verify import LEGACY_VERIFY_TOKENS
from flagmega.runtime.programs.dflash2_drafter import (
    HIDDEN,
    TAP_LAYERS,
    WINDOW,
    DFlash2DrafterRuntime,
)
from flagmega.runtime.programs.draft_policy import DraftPolicy, adaptive_window_enabled

_WARMUP_LAUNCHES_PER_WIDTH = 3


def longest_greedy_prefix(draft, verified):
    """Count consecutive proposals that agree with the target predictions."""
    for index, token in enumerate(draft):
        if token != verified[index]:
            return index
    return len(draft)


def _emit_verified_tokens(tokens, on_token):
    if on_token is not None:
        for end, token in enumerate(tokens, start=1):
            if on_token(token):
                return tokens[:end], True
    return tokens, False


class DFlash2SpeculativeSession:
    """Couple one target state to one drafter ring and reusable output buffers."""

    method = "dflash2"

    @classmethod
    def load(cls, target_runtime, checkpoint, *, draft_vocab_path=None, target_head_path=None, max_context=4096):
        """Load the drafter using the target model's BF16 head and staged embeddings."""
        if not target_runtime.has_dflash2_verify:
            raise RuntimeContractError("The target artifact has no speculative verification bucket.")
        metadata = target_runtime.ir_module.metadata
        if tuple(metadata["dflash_tap_layers"]) != tuple(layer + 1 for layer in TAP_LAYERS):
            raise RuntimeContractError("The target tap layers differ from the drafter checkpoint.")
        if target_head_path is None:
            storage = SafetensorsStorage(metadata["checkpoint_path"])
            head = storage.load_tensor(metadata["dflash_head_key"])
        else:
            from safetensors import safe_open

            with safe_open(str(target_head_path), framework="pt", device="cpu") as storage:
                head = storage.get_tensor(metadata["dflash_head_key"])
        native = getattr(target_runtime, "native_draft_submission", None)
        drafter = DFlash2DrafterRuntime.load(
            checkpoint, None, head, draft_vocab_path=draft_vocab_path, device=target_runtime.device,
            host_embedding=target_runtime.gather_token_embeddings,
            native_submission=native() if native is not None else None,
        )
        session = cls(target_runtime, drafter, max_context=max_context)
        for _, taps in session._verify_outputs.values():
            drafter.bind_verify_taps(taps)
        return session

    def __init__(self, target_runtime, drafter_runtime, *, max_context=4096):
        if not target_runtime.has_dflash2_verify:
            raise RuntimeContractError("The target artifact has no speculative verification bucket.")
        if type(max_context) is not int or max_context < 1:
            raise ValueError("max_context must be a positive integer.")
        self.target = target_runtime
        self.drafter = drafter_runtime
        self.max_context = max_context
        self.logits, self.first_token = target_runtime.create_outputs()
        device = self.first_token.device
        max_width = LEGACY_VERIFY_TOKENS
        self.adaptive_window = adaptive_window_enabled(target_runtime)
        self.policy = DraftPolicy(max_width=max_width) if self.adaptive_window else None
        self.verified = torch.empty(max_width, dtype=torch.int32, device=device)
        self.taps = torch.empty((max_width, HIDDEN * len(TAP_LAYERS)), dtype=torch.bfloat16, device=device)
        # The prefill graph key includes the tap output address.
        self._prompt_taps = self.taps.new_empty((min(self.max_context, WINDOW), self.taps.shape[1]))
        self._verify_outputs = {max_width: (self.verified, self.taps)}
        if self.adaptive_window:
            self._verify_outputs.update({
                width: (self.verified[:width], self.taps[:width]) for width in range(1, max_width)
            })
        self._verified_host = {}
        self._verified_ready = None
        if device.type == "cuda":
            host = torch.empty(max_width, dtype=torch.int32, device="cpu", pin_memory=True)
            values = host.numpy()
            self._verified_host = {width: (host[:width], values[:width]) for width in self._verify_outputs}
            self._verified_ready = torch.cuda.Event()
        self.target_commit_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def reset(self, state, *, preserve_graphs=True):
        self.target.reset_state(state, preserve_graphs=preserve_graphs)
        self.drafter.reset()
        if self.policy is not None:
            self.policy.on_new_request()

    def supports_length(self, prompt_length, output_length):
        final_length = prompt_length + output_length - 1
        lookahead = LEGACY_VERIFY_TOKENS - 1 if output_length > 1 and not self.adaptive_window else 0
        return final_length <= self.max_context and final_length + lookahead <= self.target.context_capacity

    def warmup(self, state):
        """Prepare verification widths without carrying the warmup state into a request."""
        width = LEGACY_VERIFY_TOKENS
        steps = _WARMUP_LAUNCHES_PER_WIDTH * sum(range(1, width + 1))
        if not self.supports_length(2, steps + 1):
            return
        try:
            self.generate((0, 0), state, gen_len=steps + 1, warmup_windows=True)
        finally:
            self.reset(state)

    def _prefill(self, prompt_tokens, state, *, require_logits=False):
        prompt = torch.as_tensor(prompt_tokens, device="cpu")
        if prompt.ndim != 1 or not prompt.numel() or state.length + prompt.numel() > self.max_context:
            raise ValueError("Expected a nonempty one-dimensional prompt within max_context.")
        count = min(prompt.numel(), WINDOW)
        if state.length and prompt.numel() > WINDOW:
            # Only the new window's tail is available, so it starts after the old draft cache.
            self.drafter.reset()
        taps = self._prompt_taps[:count]
        self.target.prefill_into(
            self.logits, self.first_token, prompt, state, dflash_taps_out=taps, require_logits=require_logits,
        )
        first = self.target.read_next_token(self.first_token, state)
        visible_at = perf_counter_ns()
        self.drafter.note_prompt(prompt)
        self.drafter.commit_taps(taps, state.length - len(taps))
        self._stage_anchor(first)
        if self.policy is not None:
            fraction = getattr(self.target, "off_card_expert_fraction", 0.0)
            self.policy.on_context_change(
                state.length, fraction, cpu_cold_enabled=getattr(self.target, "cpu_cold_enabled", False),
            )
        return first, visible_at

    def _stage_anchor(self, anchor):
        if not getattr(self.drafter, "has_native_draft", False) and hasattr(self.drafter, "stage_anchor"):
            if hasattr(self.target, "gather_token_embedding_into"):
                self.drafter.stage_anchor(anchor, gather_row_into=self.target.gather_token_embedding_into)
            elif hasattr(self.target, "gather_token_embeddings"):
                self.drafter.stage_anchor(anchor, self.target.gather_token_embeddings)

    def _draft_with_pending_commit(self, draft, anchor, position, pending, state, observation):
        options = {"defer_anchor": True} if getattr(self.drafter, "defer_anchor_admission", False) else {}
        if pending is None:
            return draft(anchor, position, **options)

        def commit():
            nonlocal pending
            tokens, pending = pending, None
            self.target.commit_verify(len(tokens), tokens, state, stream=self.target_commit_stream)

        try:
            def queued():
                commit()
                if observation is not None:
                    self.policy.observe(*observation)

            return draft(anchor, position, on_queued=queued, **options)
        finally:
            # Leave the verified prefix committed if a draft fails before launch.
            if pending is not None:
                commit()

    @torch.inference_mode()
    def prefill(self, prompt_tokens, state) -> int:
        first, _ = self._prefill(prompt_tokens, state)
        return first

    @torch.inference_mode()
    def generate(self, prompt_tokens, state, *, gen_len=128, check_logits=None, after_prefill=None,
                 warmup_windows=False, on_token=None) -> dict:
        """Generate verified tokens. An on_token callback may return true to stop."""
        submission = getattr(self.target, "_host_submission", None)
        with nullcontext() if submission is None else submission():
            if self.policy is not None:
                self.policy.on_new_request()
            return self._generate(
                prompt_tokens, state, gen_len, check_logits, after_prefill, warmup_windows, on_token,
            )

    def _generate(self, prompt_tokens, state, gen_len, check_logits, after_prefill, warmup_windows, on_token):
        if type(gen_len) is not int or gen_len < 1:
            raise ValueError("gen_len must be a positive integer.")
        final_length = state.length + len(prompt_tokens) + gen_len - 1
        if final_length > self.max_context:
            raise ValueError("Prompt and requested output exceed max_context.")
        lookahead = LEGACY_VERIFY_TOKENS - 1 if gen_len > 1 and not self.adaptive_window else 0
        if final_length + lookahead > self.target.context_capacity:
            raise ValueError("Target cache capacity must also cover speculative lookahead.")
        start = perf_counter_ns()
        anchor, first = self._prefill(prompt_tokens, state, require_logits=check_logits is not None)
        if check_logits is not None:
            check_logits(self.logits)
        tokens, stopped = _emit_verified_tokens([anchor], on_token)
        if after_prefill is not None:
            after_prefill()
        decode_start = perf_counter_ns() if after_prefill is not None else first
        policy = self.policy
        rounds = accepted_tokens = drafted_tokens = 0
        windows = [0] * LEGACY_VERIFY_TOKENS
        last = decode_start
        position = state.length
        note_anchor = getattr(self.drafter, "note_token", None)
        defer_commit = (self.target_commit_stream is not None
                        and getattr(self.target, "_lazy_gdn_commit", True)
                        and os.environ.get("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1") == "1")
        pending = None
        observation = None
        while not stopped and len(tokens) < gen_len:
            remaining = gen_len - len(tokens)
            width = LEGACY_VERIFY_TOKENS
            warming = False
            if policy is None:
                draft = self._draft_with_pending_commit(self.drafter.draft, anchor, position, pending, state, None)
            else:
                draft, confidences = self._draft_with_pending_commit(
                    self.drafter.draft_with_confidence, anchor, position, pending, state, observation,
                )
                limit = min(width, remaining)
                if warmup_windows and rounds < _WARMUP_LAUNCHES_PER_WIDTH * width:
                    warmup_width = 1 + rounds // _WARMUP_LAUNCHES_PER_WIDTH
                    width = min(limit, warmup_width)
                    warming = width == warmup_width
                else:
                    width = policy.choose(confidences, limit)
                draft = draft[:width - 1]
            output, taps = self._verify_outputs[width]
            host = self._verified_host.get(width)
            verified, _ = self.target.verify_into(
                self.logits, output, taps, [anchor, *draft], state,
                on_taps=lambda event, taps, pos=position: self.drafter.commit_after(event, taps, pos),
                **({"host_result": (host[0], self._verified_ready)} if host is not None else {}),
            )
            if host is not None:
                self._verified_ready.synchronize()
                verified = host[1]
            else:
                verified = verified.tolist()
            visible_at = perf_counter_ns()
            accepted = longest_greedy_prefix(draft, verified)
            new_tokens = [*draft[:accepted], int(verified[accepted])][:remaining]
            new_tokens, stopped = _emit_verified_tokens(new_tokens, on_token)
            continuing = not stopped and len(new_tokens) < remaining
            pending = new_tokens if defer_commit and continuing else None
            if pending is None:
                self.target.commit_verify(len(new_tokens), new_tokens, state, stream=self.target_commit_stream)
            tokens.extend(new_tokens)
            position += len(new_tokens)
            anchor = new_tokens[-1]
            if continuing:
                self._stage_anchor(anchor)
            if note_anchor is None:
                self.drafter.note_prompt(new_tokens)
            elif not continuing:
                # Accepted proposals already occupy vocabulary rows. The next draft
                # admits its own anchor, so only the final anchor needs a separate call.
                note_anchor(anchor)
            if policy is not None:
                observation = None
                elapsed_ms = (visible_at - last) / 1_000_000
                if warming:
                    # Prepare and capture the graph before measuring its replay.
                    if (rounds + 1) % _WARMUP_LAUNCHES_PER_WIDTH == 0:
                        policy.seed_cost(width, elapsed_ms)
                else:
                    sample = confidences[:width - 1], accepted, elapsed_ms
                    if pending is None:
                        policy.observe(*sample)
                    else:
                        observation = sample
            last = visible_at
            accepted_tokens += min(accepted, len(new_tokens)) if stopped else accepted
            drafted_tokens += len(draft)
            windows[width - 1] += 1
            rounds += 1
        return {
            "token_ids": tokens,
            "ttft_ms": (first - start) / 1_000_000,
            "decode_ms": (max(last, decode_start) - decode_start) / 1_000_000,
            "accepted_tokens": accepted_tokens,
            "drafted_tokens": drafted_tokens,
            "rounds": rounds,
            "avg_T": 1.0 + drafted_tokens / rounds if rounds else 0.0,
            "verify_window_counts": windows,
            "tokens_per_round": (len(tokens) - 1) / rounds if rounds else 0.0,
            "acceptance_rate": accepted_tokens / drafted_tokens if drafted_tokens else 0.0,
        }
