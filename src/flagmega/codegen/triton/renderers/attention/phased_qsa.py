# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Phase expansions for SM120 pooled QSA indexing and sparse union flash attention."""

from __future__ import annotations

from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def expand_sm120_paged_flash(program, launch):
    calls = program["render_calls"]
    if not any(call.get("has_union_sparse") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 sparse union flash attention requires one isolated task launch.")
    (call,) = calls
    parent = program["symbol"]
    union_recipe = call["union_recipe"]
    union_grid = list(TaskLaunchRecipe.from_data(union_recipe).grid_upper_bound)
    union_geo = {"symbol": f"{parent}_union", "grid": union_grid, "num_warps": 8}
    yield (
        {**program, **union_geo, "phased_parent": parent, "render_calls": [{**call, "flash_phase": "union"}]},
        {**launch, **union_geo, "launch_recipe": union_recipe},
    )
    core_geo = {"num_warps": 4}
    yield (
        {**program, **core_geo, "phased_parent": parent, "render_calls": [{**call, "flash_phase": "core"}]},
        {**launch, **core_geo},
    )


def expand_pooled_qsa_phases(program, launch):
    calls = program["render_calls"]
    if any(call.get("pooled_prefill") for call in calls):
        if (len(calls) != 1 or program["pipeline_schedule"] is not None
                or launch["requires_grid_wide_sync"] or "launch_recipe" not in launch):
            raise CodegenError("SM120 pooled prefill QSA requires one isolated task launch.")
        (call,) = calls
        parent = program["symbol"]
        commit_geo = {"symbol": f"{parent}_commit", "num_warps": 4}
        yield (
            {**program, **commit_geo, "phased_parent": parent, "render_calls": [{**call, "qsa_phase": "commit"}]},
            {**launch, **commit_geo},
        )
        strip = int(call["pooled_strip"])
        strips = int(call["pooled_strips"])
        score_grid = [((strip + 31) // 32) * ((int(call["num_pages"]) + 15) // 16), 1, 1]
        base_static_launch = {k: v for k, v in launch.items() if k != "launch_recipe"}
        for s in range(strips):
            q_start = s * strip
            score_geo = {"symbol": f"{parent}_score_{s}", "grid": score_grid, "num_warps": 4}
            yield (
                {**program, **score_geo, "phased_parent": parent,
                 "render_calls": [{**call, "qsa_phase": "pooled_score", "strip_start": q_start}]},
                {**base_static_launch, **score_geo},
            )
            radix_sym = parent if s == strips - 1 else f"{parent}_radix_{s}"
            radix_geo = {"symbol": radix_sym, "grid": [strip, 1, 1], "num_warps": 4}
            yield (
                {**program, **radix_geo, "phased_parent": parent,
                 "render_calls": [{**call, "qsa_phase": "pooled_radix", "strip_start": q_start}]},
                {**base_static_launch, **radix_geo},
            )
        return
    if any(call.get("pooled_decode") for call in calls):
        if (len(calls) != 1 or program["pipeline_schedule"] is not None
                or launch["requires_grid_wide_sync"] or launch["grid"] != [1, 1, 1]):
            raise CodegenError("Pooled decode QSA requires one isolated ordinary owner.")
        (call,) = calls
        parent = program["symbol"]
        commit_geo = {"symbol": f"{parent}_commit", "grid": [1, 1, 1], "num_warps": 4}
        yield (
            {**program, **commit_geo, "phased_parent": parent, "render_calls": [{**call, "qsa_phase": "commit"}]},
            {**launch, **commit_geo},
        )
        if call["can_rank"]:
            score_geo = {"symbol": f"{parent}_score", "grid": [call["score_tasks"], 1, 1], "num_warps": 4}
            yield (
                {**program, **score_geo, "phased_parent": parent,
                 "render_calls": [{**call, "qsa_phase": "pooled_decode_score"}]},
                {**launch, **score_geo},
            )
        merge_geo = {"symbol": parent, "grid": [1, 1, 1], "num_warps": 4}
        yield (
            {**program, **merge_geo, "phased_parent": parent,
             "render_calls": [{**call, "qsa_phase": "pooled_decode_radix"}]},
            {**launch, **merge_geo},
        )
        return
    yield program, launch
