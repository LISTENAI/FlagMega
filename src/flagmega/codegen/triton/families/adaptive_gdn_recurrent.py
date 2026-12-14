"""Topology-driven recurrence task geometry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GDNRecurrencePlan:
    value_slices: int
    ctas: int
    num_warps: int = 4
    phased_value_slices: int | None = None

    @property
    def phased_ctas(self):
        if self.phased_value_slices is None:
            return None
        return self.ctas // self.value_slices * self.phased_value_slices


def adaptive_gdn_recurrent_family(topology, num_value_heads: int, value_head_dim: int) -> GDNRecurrencePlan:
    if num_value_heads <= 0 or value_head_dim <= 0:
        raise ValueError("Head dimensions must be positive")
    limit = max(1, min(topology.sm_count // num_value_heads, value_head_dim // 32))
    slices = 1 << (limit.bit_length() - 1)
    phased = value_head_dim // 8 if slices > 1 and value_head_dim % 8 == 0 else None
    return GDNRecurrencePlan(slices, num_value_heads * slices, phased_value_slices=phased)
