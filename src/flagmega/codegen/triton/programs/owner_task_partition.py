# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local task write partition verification for kernel programs."""

from flagmega.abi.platforms.nvidia.sm120.projection import int8_gemv_task_geometry, nvfp4_gemv_task_geometry
from flagmega.errors import CodegenError


def verify_whole_head_partition(request, selected, tasks, grid):
    head_ctas = [call for call in selected if call.get("whole_head_cta")]
    if head_ctas:
        expected_tasks = head_ctas[0]["task_partition"]["tasks_per_owner"]
        mesh = request.get("execution_mesh", {})
        placement = request.get("data_placement", {})
        if (
            len(selected) != 1
            or tasks != expected_tasks
            or grid != [expected_tasks, 1, 1]
            or request["num_warps"] != head_ctas[0]["parameters"]["num_warps"]
            or request.get("program_kind") != "ordinary"
            or request.get("requires_grid_wide_sync") is not False
            or mesh.get("kind") != "fixed"
            or mesh.get("mapping") != "row_major"
            or tuple(mesh.get("shape", ())) != (1,)
            or tuple(placement.get("hierarchy", ())) != (1,)
            or placement.get("hierarchy_levels") != "b"
            or "launch_recipe" in request
        ):
            raise CodegenError(
                "Whole-head execution requires an independent ordinary launch with the selected one-owner task "
                "geometry."
            )


def _verify_greedy_and_warp_gemv(request, logical, selected, tasks, greedy_sample_chunk):
    if any(call["family"] == "greedy_sample" for call in selected):
        call = selected[0]
        if (
            len(selected) != 1
            or call["variant"] != "distributed_argmax"
            or call.get("single_owner") is not True
            or logical != [1, 1, 1]
            or request.get("program_kind") != "ordinary"
            or request["num_warps"] != 4
            or request.get("requires_grid_wide_sync") is not False
            or not 1 < tasks <= call.get("partial_workspace_slots", 0)
        ):
            raise CodegenError("Greedy argmax tasks require one ordinary owner and disjoint partial workspace slots.")
        capacity = call["local_capacity"]
        chunk = greedy_sample_chunk(capacity, call["tile"], tasks)
        if -(-capacity // chunk) != tasks:
            raise CodegenError("Greedy argmax tasks must partition the complete owner-local vocabulary.")
        selected = [
            {
                **call,
                "task_partition": {
                    "tasks_per_owner": tasks,
                    "disjoint_writes": True,
                    "owner_extent": tasks * chunk,
                    "task_extent": chunk,
                },
            }
        ]
    if len(selected) == 1 and selected[0]["variant"] == "warp_gemv":
        call = selected[0]
        width, tile = call["local_n_capacity"], call["tile_n"]
        if (
            logical != [1, 1, 1]
            or width != tasks * tile
            or request.get("program_kind") != "ordinary"
            or request["num_warps"] != 4
        ):
            raise CodegenError("Warp GEMV tasks require one ordinary CTA per complete output tile.")
        selected = [
            {
                **call,
                "task_partition": {
                    "tasks_per_owner": tasks,
                    "disjoint_writes": True,
                    "owner_extent": width,
                    "task_extent": tile,
                },
            }
        ]
    return selected


def verify_owner_local_task_writes(
    request, logical, selected, tasks, vectorized, *, greedy_sample_chunk, native_gemv_task_geometry
):
    routers = [call for call in selected if call["family"] == "fp32_router_logits" and call["variant"] == "row_k256_v1"]
    if routers and (
        len(selected) != 1
        or logical != [1, 1, 1]
        or request.get("program_kind") != "ordinary"
        or request["num_warps"] != routers[0]["parameters"]["num_warps"]
        or request.get("requires_grid_wide_sync") is not False
    ):
        raise CodegenError("FP32 router logits require an independent four-warp launch for one owner.")
    if (len(selected) == 1 and selected[0]["family"] == "q6_k_q8_1_prepare") and (
        logical != [1, 1, 1]
        or request["num_warps"] != 4
        or request.get("program_kind", "ordinary") != "ordinary"
        or (request.get("requires_grid_wide_sync") is not False)
    ):
        raise CodegenError("Q6_K activation preparation requires independent four-warp tasks for one owner.")
    selected = _verify_greedy_and_warp_gemv(request, logical, selected, tasks, greedy_sample_chunk)
    if len(selected) == 1 and selected[0]["family"] == "block_fp8" and selected[0]["variant"] == "q4_wmma":
        # One CTA per tile of the [M, N] result: the tiles partition it disjointly.
        call = selected[0]
        tiles = -(-call["wmma_m"] // call["wmma_tile_m"]) * -(-call["wmma_n"] // call["wmma_tile_n"])
        if (
            logical != [1, 1, 1]
            or tasks != tiles
            or request.get("program_kind", "ordinary") != "ordinary"
            or request.get("execution_mesh", {}).get("kind", "fixed") != "fixed"
        ):
            raise CodegenError("Q4_0X8 WMMA tasks require one ordinary CTA per result tile.")
        selected = [
            {
                **call,
                "task_partition": {
                    "tasks_per_owner": tasks,
                    "disjoint_writes": True,
                    "owner_extent": tiles,
                    "task_extent": 1,
                },
            }
        ]
    elif len(selected) == 1 and selected[0]["variant"] == "q4_wmma" and selected[0]["family"] in (
        "routed_bank_gate_up",
        "routed_bank_down",
    ):
        # One CTA per (expert, column tile): result rows are routes, columns are disjoint per CTA.
        call = selected[0]
        if logical != [1, 1, 1] or tasks != call["wmma_tasks"] or request.get("program_kind", "ordinary") != "ordinary":
            raise CodegenError("Routed WMMA tasks require one ordinary CTA per expert column tile.")
        selected = [
            {
                **call,
                "task_partition": {
                    "tasks_per_owner": tasks,
                    "disjoint_writes": True,
                    "owner_extent": tasks,
                    "task_extent": 1,
                },
            }
        ]
    elif len(selected) == 1 and selected[0]["family"] == "gdn_recurrent" and selected[0]["variant"] == "sequence":
        # One CTA per value head: heads own disjoint state rows and result columns.
        call = selected[0]
        if (
            logical != [1, 1, 1]
            or tasks != call["value_heads"]
            or request.get("program_kind", "ordinary") != "ordinary"
        ):
            raise CodegenError("Sequence GDN tasks require one ordinary CTA per value head.")
        selected = [
            {
                **call,
                "task_partition": {
                    "tasks_per_owner": tasks,
                    "disjoint_writes": True,
                    "owner_extent": tasks,
                    "task_extent": 1,
                },
            }
        ]
    if (
        len(selected) == 1
        and selected[0]["family"] in ("block_fp8", "gated_block_fp8", "interleaved_projection")
        and selected[0]["variant"] != "q4_wmma"
    ):
        call = selected[0]
        width = call["local_n_capacity"]
        int8 = call.get("int8_chunk_k")
        geometry = int8_gemv_task_geometry(
            call["local_m"], width, call["k"], logical[0], shape_tuning=call.get("int8_shape_tuning", False),
            legacy_hc=request["num_warps"] == 1,
            reuse_rows=call["parameters"].get("int8_reuse_rows", False),
            block_k=call.get("block_k", 128),
        ) if int8 else None
        nvfp4 = call.get("nvfp4_weight_only", False)
        if nvfp4:
            geometry = nvfp4_gemv_task_geometry(call["local_m"], width, call["k"])
        elif not int8:
            geometry = native_gemv_task_geometry(
                call["weight_encoding"],
                call["local_m"],
                width,
                call["tile_n"],
                q8_k=call["k"] if vectorized else None,
                q5_tile=call.get("dp4a_tile_n"),
                q5_warps=call.get("dp4a_warps"),
                iq4_tile=call.get("dp4a_tile_n") if call.get("iq4_xs_dp4a") else None,
                iq4_warps=call.get("dp4a_warps") if call.get("iq4_xs_dp4a") else None,
                iq4_gated=call["family"] == "gated_block_fp8",
                iq4_scheduled=bool(call.get("iq4_schedule")),
                prepared_warps=request["num_warps"] if call.get("q6_k_dp4a_prequantized") else None,
                amd_tile=call.get("dp4a_tile_n") if (call.get("amd_q4_k_dp4a") or call.get("amd_q6_k_dp4a")) else None,
            )
        mesh = request.get("execution_mesh", {})
        if (
            call["variant"] != "simt"
            or not (int8 or nvfp4) and logical != [1, 1, 1]
            or geometry != (tasks, request["num_warps"])
            or request.get("program_kind", "ordinary") != "ordinary"
            or mesh.get("kind", "fixed") != "fixed"
            or mesh.get("mapping") not in (None, "row_major")
        ):
            raise CodegenError("Native GEMV tasks must partition each supported owner into complete N tiles.")
        call = {
            **call,
            "task_partition": {
                "tasks_per_owner": tasks,
                "disjoint_writes": True,
                "owner_extent": width,
                "task_extent": width // tasks,
            },
        }
        selected = [call]
    if not selected or any(
        c.get("task_partition", {}).get("tasks_per_owner") != tasks
        or c["task_partition"].get("disjoint_writes") is not True
        or c["task_partition"].get("owner_extent") != tasks * c["task_partition"].get("task_extent", 0)
        or c.get("internal_grid_barriers", 0)
        for c in selected
    ):
        raise CodegenError("Every task-to-owner callee must prove complete disjoint output writes.")
    if any(
        int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
        for call in selected
        for side in ("inputs", "outputs")
        for binding in call[side]
        for buffer in binding.get("buffers", ())
    ):
        raise CodegenError("Task-to-owner callees cannot address writable CTA-private pool slices.")
