# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Phase expansions for SM120 pooled QSA indexing and sparse union flash attention."""

from __future__ import annotations

from flagmega.abi.programs.prefill_projection import (
    pooled_prefill_split_score,
    pooled_verify_rank_geometry,
    pooled_verify_rank_launches,
)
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
    if recipe := call.get("verify_kv_recipe"):
        grid = list(TaskLaunchRecipe.from_data(recipe).grid_upper_bound)
        for phase in ("kv_maximum", "kv_partials"):
            phase_geo = {"symbol": f"{parent}_{phase}", "num_warps": 8, "grid": grid}
            yield (
                {**program, **phase_geo, "phased_parent": parent,
                 "render_calls": [{**call, "flash_phase": phase}]},
                {**launch, **phase_geo, "launch_recipe": recipe},
            )
    if not call.get("verify_query_prefix"):
        union_recipe = call["union_recipe"]
        union_grid = list(TaskLaunchRecipe.from_data(union_recipe).grid_upper_bound)
        union_geo = {"symbol": f"{parent}_union", "grid": union_grid, "num_warps": 8}
        yield (
            {**program, **union_geo, "phased_parent": parent, "render_calls": [{**call, "flash_phase": "union"}]},
            {**launch, **union_geo, "launch_recipe": union_recipe},
        )
    if dense_recipe := call.get("dense_recipe"):
        dense_geo = {"symbol": f"{parent}_dense", "num_warps": 8,
                     "grid": list(TaskLaunchRecipe.from_data(dense_recipe).grid_upper_bound)}
        yield (
            {**program, **dense_geo, "phased_parent": parent, "render_calls": [{**call, "flash_phase": "dense"}]},
            {**launch, **dense_geo, "launch_recipe": dense_recipe},
        )
    if recipe := call.get("prefill_query_recipe"):
        phases = []
        if call.get("prefill_quad_cap"):
            phases.extend((("union_quad", call["union_recipe"], 4),
                           ("core_quad", call["prefill_quad_core_recipe"], 4)))
        phases.extend((phase, call[key], warps) for phase, key, warps in (
            ("union_pair", "prefill_pair_union_recipe", 8),
            ("core_pair", "prefill_pair_core_recipe", 4),
        ) if key in call)
        for phase, phase_recipe, warps in phases:
            phase_geo = {"symbol": f"{parent}_{phase}", "num_warps": warps,
                         "grid": list(TaskLaunchRecipe.from_data(phase_recipe).grid_upper_bound)}
            yield (
                {**program, **phase_geo, "phased_parent": parent,
                 "render_calls": [{**call, "flash_phase": phase}]},
                {**launch, **phase_geo, "launch_recipe": phase_recipe, "compile_options": {"num_stages": 1}},
            )
        query_geo = {"symbol": f"{parent}_prefill_query", "num_warps": 4,
                     "grid": list(TaskLaunchRecipe.from_data(recipe).grid_upper_bound)}
        query_stages = 1 if call.get("prefill_quad_cap") == 1024 else 2
        yield (
            {**program, **query_geo, "phased_parent": parent,
             "render_calls": [{**call, "flash_phase": "prefill_query", "verify_query_prefix": True}]},
            {**launch, **query_geo, "launch_recipe": recipe, "compile_options": {"num_stages": query_stages}},
        )
    wide = call["dense_query_tile"] or call["parameters"].get("verify_query_rows")
    core_geo = {"num_warps": 8 if wide and not call.get("prefill_pair_start") else 4}
    sparse_stages = call["parameters"].get("sparse_num_stages")
    if call.get("prefill_pair_start"):
        sparse_stages = 1
    core_options = {"compile_options": {"num_stages": sparse_stages}} if sparse_stages is not None else {}
    yield (
        {**program, **core_geo, "phased_parent": parent, "render_calls": [{**call, "flash_phase": "core"}]},
        {**launch, **core_geo, **core_options},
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
        commit_launch = {}
        if pool_recipe := call.get("verify_pool_recipe"):
            commit_geo["grid"] = list(TaskLaunchRecipe.from_data(pool_recipe).grid_upper_bound)
            commit_launch["launch_recipe"] = pool_recipe
        yield (
            {**program, **commit_geo, "phased_parent": parent, "render_calls": [{**call, "qsa_phase": "commit"}]},
            {**launch, **commit_geo, **commit_launch},
        )
        strip = int(call["pooled_strip"])
        strips = int(call["pooled_strips"])
        parallel_verify = call.get("verify_parallel_rows")
        split_grid = (pooled_prefill_split_score(int(call["max_tokens"]), strip, int(call["num_pages"]))
                      if "trace_tokens" not in call else None)
        prefill_score = split_grid is not None
        query_tile, page_tile = (4, 4) if parallel_verify else (32, 64 if prefill_score else 16)
        score_grid = list(split_grid) if prefill_score else [
            -(-strip // query_tile) * -(-int(call["num_pages"]) // page_tile), 1, 1,
        ]
        base_static_launch = {k: v for k, v in launch.items() if k != "launch_recipe"}
        rank = {}
        if call.get("verify_parallel_rows") and strips == 1:
            rank = pooled_verify_rank_geometry(call["groups"], call["ratio"], call["budget"], strip)
        rank_launches = pooled_verify_rank_launches(strip, rank)
        for s in range(strips):
            q_start = s * strip
            score_geo = {"symbol": f"{parent}_score_{s}", "grid": score_grid, "num_warps": 8 if prefill_score else 4}
            yield (
                {**program, **score_geo, "phased_parent": parent,
                 "render_calls": [{**call, "query_tile": query_tile, "page_tile": page_tile,
                                   "qsa_phase": "pooled_score", "strip_start": q_start,
                                   "pooled_split_heads": prefill_score}]},
                {**base_static_launch, **score_geo},
            )
            for phase, grid in rank_launches:
                geometry = {"symbol": f"{parent}_{phase}", "grid": list(grid), "num_warps": 4}
                yield (
                    {**program, **geometry, "phased_parent": parent,
                     "render_calls": [{**call, **rank, "qsa_phase": phase, "strip_start": q_start}]},
                    {**base_static_launch, **geometry},
                )
            radix_sym = parent if s == strips - 1 else f"{parent}_radix_{s}"
            radix_geo = {"symbol": radix_sym, "grid": [strip, 1, 1], "num_warps": 4}
            yield (
                {**program, **radix_geo, "phased_parent": parent,
                 "render_calls": [{**call, **rank, "qsa_phase": "pooled_radix", "strip_start": q_start,
                                   "pooled_chunk_max": prefill_score}]},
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
