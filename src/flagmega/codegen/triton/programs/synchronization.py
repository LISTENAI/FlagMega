# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Barrier projection for ordinary Triton launches."""

from flagmega.errors import CodegenError


def single_cta_barriers(events):
    """Render chip-local hazards as CTA barriers when the launch has one CTA."""
    result = []
    for original in events:
        event = dict(original)
        if event["kind"] == "loop":
            event["events"] = single_cta_barriers(event["events"])
        elif event["kind"] == "barrier" and event["scope"] == "grid":
            event["scope"] = "block"
            event.pop("axis_group_key", None)
        elif event.get("barrier_before") and event.get("barrier_scope", "grid") == "grid":
            event["barrier_scope"] = "block"
            event.pop("barrier_axis_group_key", None)
        result.append(event)
    return result


def corex_single_owner(placement, platform):
    hierarchy = placement.get("hierarchy", ())
    return (
        platform == "iluvatar"
        and bool(hierarchy)
        and all(extent == 1 for extent in hierarchy)
        and placement.get("hierarchy_levels") == "b" * len(hierarchy)
    )


def verify_corex_local_barriers(calls):
    # These templates lower their internal publications through the entry
    # barrier macro (or an equivalent local branch).
    local_variants = {
        ("add_norm_stats", "rms"),
        ("dsa_indexer", "decode"),
        ("gdn_recurrent", "persistent"),
        ("greedy_sample", "distributed_argmax"),
        ("qsa_indexer", "decode"),
        ("qkv_rope_with_cache", "decode"),
        ("update_paged_attention_kv_cache", "decode"),
        ("update_paged_attention_kv_cache", "decode_local"),
    }
    for call in calls:
        variant = call["family"], call["variant"]
        if variant not in local_variants:
            raise CodegenError(f"CoreX single-CTA barriers are unverified for {variant!r}.")
