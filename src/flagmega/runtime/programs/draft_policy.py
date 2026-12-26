# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose a speculative window using observed acceptance and round costs."""

import os
from bisect import bisect_right
from math import isfinite

CONFIDENCE_EDGES = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)


def adaptive_window_enabled(target):
    return (getattr(target, "supports_adaptive_verify", False)
            and os.environ.get("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1") != "0")


class DraftPolicy:
    """Estimate conditional acceptance from reached draft positions."""

    _SCALE_ALPHA = 0.20
    _BASE_ALPHA = 0.15
    _PRIOR_WEIGHT = 1.5
    _STALE_ROUNDS = 64
    _SPIKE_RATIO = 1.35
    _ZERO_MISS_SLOPE = 0.05

    def __init__(self, *, max_width):
        if type(max_width) is not int or max_width < 1:
            raise ValueError("Expected a positive verify width.")
        self._max_width = max_width
        self._cpu_cold_enabled = False
        self._off_card_fraction = 0.0
        self._context = None
        self.scale = None
        self._relative = [1.0] * max_width
        self._samples = [0] * max_width
        self._last_seen = [-self._STALE_ROUNDS] * max_width
        self._trials = [0.0] * (len(CONFIDENCE_EDGES) + 1)
        self._successes = self._trials.copy()
        self._rounds = 0

    def on_new_request(self):
        """Reset acceptance calibration while retaining the measured width costs."""
        self._trials[:] = [0.0] * len(self._trials)
        self._successes[:] = self._trials

    def on_context_change(self, length, off_card_fraction, *, cpu_cold_enabled=False):
        if length < 0 or not 0 <= off_card_fraction <= 1:
            raise ValueError("Expected a nonnegative context and an off-card fraction in [0, 1].")
        if (self._context is None or cpu_cold_enabled != self._cpu_cold_enabled
                or (abs(length - self._context) >= 128
                    and max(length, self._context) >= 2 * min(length, self._context))
                or abs(off_card_fraction - self._off_card_fraction) >= 0.125):
            self.scale = None
            self._context = length
            self._relative[:] = [1.0] * self._max_width
            self._samples[:] = [0] * self._max_width
            self._last_seen[:] = [self._rounds - self._STALE_ROUNDS] * self._max_width
        self._cpu_cold_enabled = cpu_cold_enabled
        self._off_card_fraction = off_card_fraction

    def _slope(self):
        if self._cpu_cold_enabled:
            return self._ZERO_MISS_SLOPE
        weight = min(1.0, self._off_card_fraction * 2.5)
        return self._ZERO_MISS_SLOPE + weight * (0.105 - self._ZERO_MISS_SLOPE)

    def _shape(self, index):
        return 1.0 + self._slope() * index

    def seed_cost(self, width, elapsed_ms):
        """Record a steady-state warmup launch at this width."""
        if not isfinite(elapsed_ms) or elapsed_ms <= 0:
            return
        index = width - 1
        shape = self._shape(index)
        if self.scale is not None and elapsed_ms > self._SPIKE_RATIO * self.scale * self.base[index]:
            return
        if index == 0 or self.scale is None:
            self.scale = elapsed_ms / shape
        self._relative[index] = min(2.0, max(0.5, elapsed_ms / (self.scale * shape)))
        self._samples[index] = 1
        self._last_seen[index] = self._rounds

    def _fresh(self, index):
        return self._rounds - self._last_seen[index] < self._STALE_ROUNDS

    @property
    def base(self):
        slope = self._slope()
        anchors = {}
        previous_index = 0
        previous_cost = 0.5
        for index, samples in enumerate(self._samples):
            if self._fresh(index):
                weight = samples / (samples + self._PRIOR_WEIGHT)
                cost = (1.0 + slope * index) * (1.0 + weight * (self._relative[index] - 1.0))
                min_slope = slope / 2 if anchors else slope
                previous_cost = max(cost, previous_cost + min_slope * (index - previous_index))
                previous_index = index
                anchors[index] = previous_cost
        if not anchors:
            return [1.0 + slope * index for index in range(self._max_width)]
        observed = list(anchors)
        values = []
        for index in range(self._max_width):
            right = bisect_right(observed, index)
            if right == 0 or right == len(observed):
                nearest = observed[0 if right == 0 else -1]
                cost = anchors[nearest] + (index - nearest) * slope
            else:
                left_index, right_index = observed[right - 1:right + 1]
                fraction = (index - left_index) / (right_index - left_index)
                cost = anchors[left_index] + fraction * (anchors[right_index] - anchors[left_index])
            values.append(cost)
        return values

    @property
    def cost_ms(self):
        scale = 1.0 if self.scale is None else self.scale
        return [scale * cost for cost in self.base]

    def probability(self, confidence):
        bucket = bisect_right(CONFIDENCE_EDGES, confidence)
        return (10.0 * confidence + self._successes[bucket]) / (10.0 + self._trials[bucket])

    def choose(self, confidences, limit):
        joint = expected = 1.0
        base = self.base
        best_width, best_rate = 1, 1.0 / base[0]
        prefix_probabilities = []
        for width in range(2, limit + 1):
            joint *= self.probability(confidences[width - 2])
            prefix_probabilities.append(joint)
            expected += joint
            rate = expected / base[width - 1]
            if rate > best_rate:
                best_width, best_rate = width, rate
        if (best_width < limit and not self._fresh(best_width)
                and prefix_probabilities[best_width - 1] >= 0.50):
            return best_width + 1
        return best_width

    def observe(self, confidences, accepted, elapsed_ms):
        cost_index = len(confidences)
        if isfinite(elapsed_ms) and elapsed_ms > 0:
            base = self.base[cost_index]
            scale_sample = elapsed_ms / base
            if self.scale is None:
                self.scale = scale_sample
                scale_ratio = 1.0
            else:
                scale_ratio = min(2.0, max(0.5, scale_sample / self.scale))
            if elapsed_ms <= self._SPIKE_RATIO * self.scale * base:
                relative_sample = min(2.0, max(0.5, elapsed_ms / (self.scale * self._shape(cost_index))))
                if not self._fresh(cost_index):
                    self._samples[cost_index] = 0
                    self._relative[cost_index] = base / self._shape(cost_index)
                self._relative[cost_index] += self._BASE_ALPHA * (relative_sample - self._relative[cost_index])
                self._samples[cost_index] += 1
                self._last_seen[cost_index] = self._rounds + 1
            self.scale *= 1.0 + self._SCALE_ALPHA * (scale_ratio - 1.0)
        self._rounds += 1
        # Positions after the first rejection were conditioned on a rejected prefix.
        for index, confidence in enumerate(confidences[:accepted + 1]):
            bucket = bisect_right(CONFIDENCE_EDGES, confidence)
            self._trials[bucket] = 0.98 * self._trials[bucket] + 1.0
            self._successes[bucket] = 0.98 * self._successes[bucket] + (index < accepted)
