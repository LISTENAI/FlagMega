# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch compact runtime tensors over one readonly image and scratch arena."""

import os
from contextlib import ExitStack, contextmanager, nullcontext
from threading import RLock

from flagmega.errors import IRSchemaError, RuntimeContractError
from flagmega.ir import Dimension, VectorType
from flagmega.ir.bufferization.memory_pool import AffinePoolSize
from flagmega.ir.schemas.shape_bucket import SPECULATIVE_VERIFY_ROLE, bucket_index_for
from flagmega.ir.schemas.states.speculative_verify import (
    DFLASH_TAP_WINDOW,
    LEGACY_VERIFY_TOKENS,
    MAX_SMALL_T,
    is_transactional_verify,
    verify_uses_external_head,
)
from flagmega.ir.types import data_type_from_data
from flagmega.runtime.core.device_backend import device_namespace, stream_handle, torch_stream
from flagmega.runtime.core.lifecycle import RuntimeModule, RuntimeState
from flagmega.runtime.entries.shape_unification import (
    evaluate_external_shape,
    external_strides,
    resolve_runtime_dims,
)
from flagmega.runtime.entries.tensor_abi import _resolve_runtime_device, _torch
from flagmega.runtime.memory.host_staging import packed_prefill_staging_nbytes
from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool
from flagmega.runtime.programs.draft_policy import adaptive_window_enabled
from flagmega.runtime.programs.verify_transaction import VerifyTransaction

VERIFY_PREFILL_MAX_TOKENS = 64


def _allocate_aligned_bytes(torch, nbytes: int, device: str, alignment: int):
    if alignment <= 1 or nbytes <= 0 or torch.device(device).type != "cpu":
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    raw = torch.empty(nbytes + alignment, dtype=torch.uint8, device=device)
    pad = (-raw.data_ptr()) % alignment
    return raw.narrow(0, pad, nbytes)


class MultiBucketCallGraphRuntime(RuntimeModule):
    """Own and serialize execution of bucket runtimes on a common device arena."""

    def __init__(self, artifact, manifest, ir_module, abi, buckets):
        super().__init__()
        self.artifact = artifact
        self.manifest = manifest
        self.ir_module = ir_module
        self._specs = tuple(spec for spec, _ in buckets)
        self._runtimes = {spec.id: runtime for spec, runtime in buckets}
        self._bucket_by_index = {spec.index: spec.id for spec in self._specs}
        self._descriptors = {item["id"]: item for item in manifest["buckets"]}
        self._small_t_bucket_id = next(
            (desc["id"] for desc in self._descriptors.values() if desc["ranges"].get("tokens", [0])[0] == 1),
            None,
        )
        self._arguments = abi["arguments"]
        self._dim_bounds = abi["dim_bounds"]
        self._input_indices = tuple(i for i, arg in enumerate(self._arguments) if arg["role"] == "parameter")
        self._shapes = {
            i: ({**argument, "name": str(i), "capacity_shape": [axis.maximum for axis in shape]},
                shape, data_type_from_data(argument["dtype"]))
            for i, argument in enumerate(self._arguments)
            if not argument["scalar"]
            for shape in [tuple(Dimension.from_data(axis) for axis in argument["shape"])]
        }
        self._readonly = None
        self._workspace = None
        self._prefill_workspace = None
        self._borrowed_prefill_workspace = False
        self._prefill_workspace_nbytes = 0
        self._prefill_borrow_plans: dict[str, dict[str, int]] = {}
        self._lock = RLock()
        self._last_stream = None
        self._cuda_stream = self._graph_pool = None
        self.last_bucket_id = None

    @property
    def bucket_ids(self) -> tuple[str, ...]:
        return tuple(self._runtimes)

    @property
    def shared_rdata_nbytes(self) -> int:
        return self.manifest["shared_readonly"]["segment_nbytes"]

    @property
    def shared_workspace_nbytes(self) -> int:
        return self.manifest["max_workspace_nbytes"]

    @property
    def prepare_count(self) -> int:
        return sum(runtime.prepare_count for runtime in self._runtimes.values())

    @property
    def resource_report(self):
        return {bucket: runtime.resource_report for bucket, runtime in self._runtimes.items()}

    def bucket_runtime(self, bucket_id):
        """Inspect a child. Submit work through this runtime to order shared scratch."""
        return self._runtimes[bucket_id]

    def load(self, device="cuda:0"):
        with self._lock:
            if self.runtime_state is not RuntimeState.CREATED:
                raise RuntimeContractError("Multi-bucket loading requires a fresh runtime.")
            torch = _torch()
            anchor = self.bucket_runtime(self.manifest["anchor_bucket_id"])
            anchor.hal.validate_device(torch, device, self.manifest["target"])
            device = _resolve_runtime_device(torch, device)
            self._mark_loaded(device)
            try:
                if self.shared_rdata_nbytes:
                    tensor = anchor._load_rdata(torch, device, self.shared_rdata_nbytes)
                    self._readonly = SharedReadonlyPool._from_artifact_tensor(self.artifact, tensor)
                borrow_prefill_ws = self._should_borrow_prefill_workspace(torch, device)
                ws_nbytes = (
                    max(int(desc["workspace_nbytes"]) for desc in self._descriptors.values()
                        if desc["execution_mode"] == "cuda_graph")
                    if borrow_prefill_ws
                    else self.shared_workspace_nbytes
                )
                ws_align = max(
                    (
                        int(layout["alignment"])
                        for desc in self._descriptors.values()
                        for layout in desc["workspace_pools"].values()
                    ),
                    default=1,
                )
                self._workspace = _allocate_aligned_bytes(torch, ws_nbytes, device, ws_align)
                if torch.device(device).type == "cuda":
                    self._cuda_stream = torch.cuda.Stream(device=device)
                    self._cuda_stream.wait_stream(torch.cuda.current_stream(device))
                    if adaptive_window_enabled(self):
                        with torch.cuda.device(device):
                            self._graph_pool = torch.cuda.graph_pool_handle()
                shared_bank = {} if "expert_bank" in self.manifest else None
                order = sorted(self._runtimes, key=lambda bucket: (
                    self._descriptors[bucket]["execution_mode"] != "cuda_graph", bucket != self._small_t_bucket_id,
                ))
                prefill_plans = {}
                if borrow_prefill_ws:
                    prefill_plans = self._build_prefill_borrow_plans()
                    self._runtimes[self._small_t_bucket_id]._extra_borrow_bytes = (
                        max(plan["staging_offset"] for plan in prefill_plans.values())
                        + max(plan["total_bytes"] - plan["staging_offset"] for plan in prefill_plans.values())
                    )
                    drafter_reserve_mib = 450 if self.has_dflash2_verify else 0
                    small_runtime = self._runtimes[self._small_t_bucket_id]
                    # The unified path loads one set of small-token CUDA modules.
                    backbone_reserve_mib = 220 if getattr(self, "_unified_small_t", False) else 276
                    # Serialized width captures reuse the same allocator pool.
                    graph_reserve_mib = 4 * (LEGACY_VERIFY_TOKENS - 1) if self._graph_pool is not None else 0
                    small_runtime._bank_headroom_bytes = (
                        backbone_reserve_mib + drafter_reserve_mib + graph_reserve_mib
                    ) * 1024 * 1024
                for bucket_id in order:
                    runtime = self._runtimes[bucket_id]
                    slab = self._workspace
                    if borrow_prefill_ws and bucket_id in prefill_plans:
                        plan = prefill_plans[bucket_id]
                        tail_borrow = getattr(self._runtimes[self._small_t_bucket_id], "_tail_borrow", None)
                        if tail_borrow is not None and tail_borrow.max_borrow_bytes >= plan["total_bytes"]:
                            full_placeholder = tail_borrow.placeholder_workspace(plan["total_bytes"])
                            slab = full_placeholder.narrow(0, 0, plan["ws_nbytes"])
                            if plan["cold_nbytes"] > 0:
                                runtime._borrowed_cold_staging = (
                                    full_placeholder.narrow(0, plan["cold_offset"], plan["cold_nbytes"]),
                                    plan["cold_banks"],
                                    plan["cold_slots"],
                                )
                            self._borrowed_prefill_workspace = True
                            self._prefill_borrow_plans[bucket_id] = plan
                            self._prefill_workspace_nbytes = max(self._prefill_workspace_nbytes, plan["total_bytes"])
                        else:
                            ws_need = plan["ws_nbytes"]
                            if self._prefill_workspace is None or self._prefill_workspace.numel() < ws_need:
                                self._prefill_workspace = _allocate_aligned_bytes(torch, ws_need, device, ws_align)
                            slab = self._prefill_workspace.narrow(0, 0, ws_need)
                    views = self._workspace_pool_views(bucket_id, slab)
                    graph_stream = (self._cuda_stream if self._descriptors[bucket_id]["execution_mode"] == "cuda_graph"
                                    else None)
                    runtime._load_bucket_pools(
                        device, shared_rdata=self._readonly, workspace_pools=views, graph_stream=graph_stream,
                        shared_expert_bank=shared_bank,
                        graph_pool=self._graph_pool if graph_stream is not None else None,
                    )
            except BaseException:
                self.close()
                raise
            return self

    def _should_borrow_prefill_workspace(self, torch, device) -> bool:
        if (not isinstance(self, HostStagedMultiBucketRuntime)
                or "expert_bank" not in self.manifest
                or torch.device(device).type != "cuda"):
            return False
        decode_ws = int(self._descriptors[self._small_t_bucket_id]["workspace_nbytes"])
        prefill_ids = self._prefill_bucket_ids
        max_prefill_ws = max(int(self._descriptors[bucket]["workspace_nbytes"]) for bucket in prefill_ids)
        if max_prefill_ws <= decode_ws:
            return False
        from flagmega.ir.tir import WorkspaceLifetime

        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        for bucket in prefill_ids:
            prefill_rt = self._runtimes[bucket]
            if any(value.role == zeroed_role for value in getattr(prefill_rt.buffer_plan, "buffers", ())):
                return False
            if prefill_rt._expert_bank is None or prefill_rt._expert_bank.nvfp4 is None:
                return False
        return True

    def _prefill_staging_slot_nbytes(self, tokens: int) -> int:
        from math import prod

        descriptor = self.manifest.get("host_staging") or {}
        dtype_sizes = {"float32": 4, "bfloat16": 2, "float16": 2, "int32": 4, "int64": 8, "uint8": 1}
        extent = -(-(tokens * 4) // 256) * 256
        for table in descriptor.get("tables", ()):
            width = prod(table["host_shape"][1:]) if len(table["host_shape"]) > 1 else 1
            itemsize = dtype_sizes[table["host_dtype"]]
            extent = -(-(extent + tokens * width * itemsize) // 256) * 256
        embedding = descriptor.get("token_embedding")
        if embedding is not None:
            width = prod(embedding["host_shape"][1:]) if len(embedding["host_shape"]) > 1 else int(embedding["width"])
            extent = -(-(extent + tokens * width * 2) // 256) * 256
        return extent

    def _prefill_staging_nbytes(self, tokens):
        descriptor = self.manifest.get("host_staging") or {}
        packed_bytes = (packed_prefill_staging_nbytes(descriptor, tokens)
                        if self.manifest.get("target") == "nvidia-sm120" else 0)
        return 2 * self._prefill_staging_slot_nbytes(tokens) + packed_bytes

    def _bucket_metadata(self, bucket):
        if bucket is None:
            return {}
        desc = getattr(self, "_descriptors", {}).get(bucket, {})
        meta = desc.get("metadata")
        if meta:
            return meta
        serve_ir = desc.get("serve_ir")
        if isinstance(serve_ir, dict) and serve_ir.get("metadata"):
            return serve_ir["metadata"]
        runtime = getattr(self, "_runtimes", {}).get(bucket)
        ir_module = getattr(runtime, "ir_module", None)
        return getattr(ir_module, "metadata", {}) or {}

    def _prefill_auxiliary_specs(self, tokens, *, bucket=None, external_taps=False):
        decode_module = getattr(getattr(self, "_decode", None), "ir_module", None)
        metadata = getattr(decode_module, "metadata", None) or self._bucket_metadata(self._small_t_bucket_id)
        if "dflash_tap_layers" not in metadata:
            return ()
        torch = _torch()
        taps_only = self._bucket_metadata(bucket).get("prefill_taps_only") is True
        tap_rows = self._prefill_tap_rows(tokens, bucket)
        taps = () if external_taps else (((tap_rows, 10240), torch.bfloat16),)
        return taps if taps_only else (*taps, ((tokens, 2048), torch.float32))

    def _prefill_tap_rows(self, tokens, bucket):
        metadata = self._bucket_metadata(bucket)
        return min(tokens, metadata.get("prefill_tap_window", tokens))

    def _prefill_auxiliary_nbytes(self, tokens, *, bucket=None, external_taps=False):
        return sum(rows * width * dtype.itemsize for (rows, width), dtype in
                   self._prefill_auxiliary_specs(tokens, bucket=bucket, external_taps=external_taps))

    def _build_prefill_borrow_plans(self) -> dict[str, dict[str, int]]:
        plans = {}
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = bank is not None and bank.cold_bytes > 0 and slot_bytes > 0
        for bucket_id in self._prefill_bucket_ids:
            desc = self._descriptors[bucket_id]
            cap = int(desc["ranges"]["tokens"][1])
            ws_nbytes = int(desc["workspace_nbytes"])
            ws_aligned = -(-ws_nbytes // 256) * 256
            if has_cold:
                full_slots = int(os.environ.get("FLAGMEGA_PREFILL_COLD_STAGE_SLOTS", "32"))
                if not 32 <= full_slots <= 64:
                    raise RuntimeContractError("Prefill cold staging slots must be between 32 and 64.")
                cold_banks, cold_slots = (4, full_slots) if cap >= 2048 else (2, 8)
                cold_nbytes = cold_banks * cold_slots * slot_bytes
            else:
                cold_banks = cold_slots = cold_nbytes = 0
            cold_offset = ws_aligned
            staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
            staging_nbytes = self._prefill_staging_nbytes(cap)
            plans[bucket_id] = {
                "ws_nbytes": ws_nbytes,
                "cold_offset": cold_offset,
                "cold_nbytes": cold_nbytes,
                "cold_banks": cold_banks,
                "cold_slots": cold_slots,
                "staging_offset": staging_offset,
                "staging_nbytes": staging_nbytes,
                "total_bytes": staging_offset + staging_nbytes + self._prefill_auxiliary_nbytes(cap, bucket=bucket_id),
            }
        return plans

    def _workspace_nbytes_for(self, bucket_id: str, tokens: int | None = None) -> int:
        desc = self._descriptors[bucket_id]
        if tokens is None:
            return int(desc["workspace_nbytes"])
        end = 0
        for layout in desc["workspace_pools"].values():
            affine = layout.get("affine")
            if affine is not None and affine.get("symbol") == "tokens":
                need = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                need = int(layout["nbytes"])
            end = max(end, int(layout["offset"]) + need)
        return end

    def _dynamic_prefill_borrow_plan(self, bucket_id: str, tokens: int, *, external_taps=False) -> dict[str, int]:
        max_plan = self._prefill_borrow_plans[bucket_id]
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = max_plan["cold_nbytes"] > 0 and slot_bytes > 0
        ws_nbytes = self._workspace_nbytes_for(bucket_id, tokens)
        ws_aligned = -(-ws_nbytes // 256) * 256
        if has_cold:
            if tokens <= 512:
                want_banks, want_slots = 2, 8
            elif tokens <= 1024:
                want_banks, want_slots = 2, 16
            elif tokens <= 2048:
                want_banks, want_slots = 4, 16
            else:
                want_banks, want_slots = 4, max_plan["cold_slots"]
            cold_banks = min(want_banks, max_plan["cold_banks"])
            cold_slots = min(want_slots, max_plan["cold_slots"])
            cold_nbytes = cold_banks * cold_slots * slot_bytes
        else:
            cold_banks = cold_slots = cold_nbytes = 0
        cold_offset = ws_aligned
        staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
        staging_nbytes = self._prefill_staging_nbytes(tokens)
        auxiliary_nbytes = self._prefill_auxiliary_nbytes(tokens, bucket=bucket_id, external_taps=external_taps)
        return {
            "ws_nbytes": ws_nbytes,
            "cold_offset": cold_offset,
            "cold_nbytes": cold_nbytes,
            "cold_banks": cold_banks,
            "cold_slots": cold_slots,
            "staging_offset": staging_offset,
            "staging_nbytes": staging_nbytes,
            "auxiliary_nbytes": auxiliary_nbytes,
            "total_bytes": staging_offset + staging_nbytes + auxiliary_nbytes,
        }

    def _workspace_pool_views(self, bucket_id: str, slab, *, tokens: int | None = None):
        views = {}
        for name, layout in self._descriptors[bucket_id]["workspace_pools"].items():
            affine = layout.get("affine")
            if tokens is not None and affine is not None and affine.get("symbol") == "tokens":
                nbytes = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                nbytes = int(layout["nbytes"])
            view = slab.narrow(0, layout["offset"], nbytes)
            if view.data_ptr() % layout["alignment"]:
                raise RuntimeContractError(f"Workspace pool {name!r} has an unaligned device base.")
            views[name] = view
        return views

    def select_bucket(self, runtime_dims) -> str:
        try:
            fixes = self._specs[0].fix_var_map
            if any(runtime_dims.get(symbol) != value for symbol, value in fixes.items()):
                raise IRSchemaError(f"Dimensions {dict(runtime_dims)} do not satisfy fixed dimensions {dict(fixes)}.")
            return self._bucket_by_index[bucket_index_for(self._specs, values=runtime_dims)]
        except IRSchemaError as error:
            raise RuntimeContractError(str(error)) from error

    def _infer_dims(self, arguments, indices):
        if len(arguments) != len(indices):
            raise RuntimeContractError(f"Multi-bucket entry expects {len(indices)} arguments, got {len(arguments)}.")
        tensors = {str(index): value for index, value in zip(indices, arguments, strict=True)}
        return resolve_runtime_dims(self._shapes.values(), tensors, self._dim_bounds)

    def bucket_for_inputs(self, *inputs) -> str:
        return self.select_bucket(self._infer_dims(inputs, self._input_indices))

    def _allocate_output(self, index, dims):
        torch = _torch()
        edge, shape, dtype = self._shapes[index]
        size = evaluate_external_shape(edge, shape, dims)
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        return torch.empty_strided((*size, *lanes), external_strides(edge["strides"], lanes),
                                   dtype=getattr(torch, (dtype.elem_type if lanes else dtype).value),
                                   device=self.device)

    def _arguments_with_outputs(self, inputs, dims):
        parameters = iter(inputs)
        outputs = []
        arguments = []
        for index, argument in enumerate(self._arguments):
            if argument["role"] == "parameter":
                arguments.append(next(parameters))
            else:
                output = self._allocate_output(index, dims)
                outputs.append(output)
                arguments.append(output)
        return tuple(arguments), tuple(outputs)

    def run(self, *inputs, stream=None):
        self._require_loaded()
        dims = self._infer_dims(inputs, self._input_indices)
        return self._submit(self.select_bucket(dims), inputs, dims=dims, stream=stream)

    def run_into(self, *arguments, stream=None, cuda_graph=True):
        dims = self._infer_dims(arguments, range(len(self._arguments)))
        self._submit(self.select_bucket(dims), arguments, stream=stream, cuda_graph=cuda_graph)

    def _submit(self, bucket_id, arguments, *, dims=None, stream=None, cuda_graph=True):
        with self._lock:
            self._require_loaded()
            torch = _torch()
            namespace = device_namespace(torch, self.device)
            caller = None if namespace is None else torch_stream(namespace, self.device, stream)
            if caller is not None and str(caller.device) != self.device:
                raise RuntimeContractError("Multi-bucket launch stream belongs to another device.")
            launch_stream = self._cuda_stream or caller
            previous = self._last_stream
            if previous is not None and stream_handle(previous) != stream_handle(launch_stream):
                launch_stream.wait_stream(previous)
            runtime = self.bucket_runtime(bucket_id)
            outputs = None
            with nullcontext() if caller is None else namespace.stream(caller):
                if dims is not None:
                    arguments, outputs = self._arguments_with_outputs(arguments, dims)
            cross_stream = caller is not None and stream_handle(caller) != stream_handle(launch_stream)
            if cross_stream:
                launch_stream.wait_stream(caller)
                for value in arguments:
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        value.record_stream(launch_stream)
            try:
                with nullcontext() if launch_stream is None else namespace.stream(launch_stream):
                    self._last_stream = launch_stream
                    if not runtime.prepared:
                        runtime._prepare_external(tuple(arguments))
                    if cuda_graph and self._descriptors[bucket_id]["execution_mode"] == "cuda_graph":
                        runtime.run_into(*arguments)
                    else:
                        runtime._launch_external_eager(arguments)
            finally:
                if cross_stream:
                    caller.wait_stream(launch_stream)
            self.last_bucket_id = bucket_id
            self._mark_prepared()
            return outputs

    def close(self, *, synchronize=True):
        for runtime in self._runtimes.values():
            abort = getattr(runtime, "_abort_small_t_cpu", None)
            if abort is not None:
                abort()
        with self._lock:
            super().close(synchronize=synchronize)

    def _release_resources(self):
        for runtime in self._runtimes.values():
            runtime.close()
        self._readonly = self._workspace = self._prefill_workspace = None
        self._borrowed_prefill_workspace = False
        self._prefill_workspace_nbytes = 0
        self._prefill_borrow_plans = {}
        self._last_stream = self._cuda_stream = self._graph_pool = None


class HostStagedMultiBucketRuntime(MultiBucketCallGraphRuntime):
    """Stage a causal prompt and hand the same state to the decode graph."""

    result_kind = "host_staged_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, abi, buckets):
        super().__init__(artifact, manifest, ir_module, abi, buckets)
        small = self._descriptors.get(self._small_t_bucket_id, {})
        low, high = small.get("ranges", {}).get("tokens", (0, 0))
        verify_ids = tuple(spec.id for spec in self._specs if getattr(spec, "role", None) == SPECULATIVE_VERIFY_ROLE)
        self._verify_bucket_id = verify_ids[0] if len(verify_ids) == 1 else None
        self._unified_small_t = self._verify_bucket_id is not None and self._small_t_bucket_id == self._verify_bucket_id
        valid_small_modes = {"cuda_graph"} if self._unified_small_t else {"cuda_graph", "eager_static"}
        if (set(small.get("ranges", {})) != {"tokens"} or low != 1
                or small.get("execution_mode") not in valid_small_modes
                or (not self._unified_small_t and high != 1)):
            raise RuntimeContractError(
                "Host staging requires a small-token graph and a contiguous prefill interval."
            )
        self._small_t_max = high
        self._verify_max = LEGACY_VERIFY_TOKENS
        if verify_ids:
            desc = self._descriptors.get(self._verify_bucket_id, {})
            bounds = desc.get("ranges", {}).get("tokens")
            expected = (LEGACY_VERIFY_TOKENS, LEGACY_VERIFY_TOKENS)
            if (self._verify_bucket_id is None or desc.get("execution_mode") != "cuda_graph"
                    or set(desc.get("ranges", {})) != {"tokens"}
                    or (not self._unified_small_t and tuple(bounds) != expected)
                    or (self._unified_small_t and (
                        not LEGACY_VERIFY_TOKENS <= high <= MAX_SMALL_T
                        or desc.get("runtime_dim_symbols") != ["tokens"]
                    ))
                    or not is_transactional_verify(self.bucket_runtime(self._verify_bucket_id).ir_module.metadata)):
                raise RuntimeContractError(
                    "Speculation requires a transactional CUDA Graph bucket covering eight tokens."
                )
            self._verify_max = bounds[1]
        self._verify_head = None
        self._verify_logits = None
        self.ev_taps_ready = None
        self._helper_cubin_bundle = None
        self._helper_cubin_bundle_loaded = False
        prefill_ids = sorted(
            (bucket for bucket in self.bucket_ids if bucket != self._small_t_bucket_id and bucket not in verify_ids),
            key=lambda bucket: self._descriptors[bucket]["ranges"]["tokens"][0],
        )
        expected_start = high + 1
        for bucket in prefill_ids:
            desc = self._descriptors[bucket]
            lo, hi = desc["ranges"]["tokens"]
            if (desc["runtime_dim_symbols"] != ["tokens"]
                    or desc["execution_mode"] != "eager_dynamic"
                    or lo != expected_start or hi < lo):
                raise RuntimeContractError(
                    "Host staging requires a small-token graph and a contiguous prefill interval."
                )
            expected_start = hi + 1
        self._prefill_bucket_ids = tuple(prefill_ids)
        if not prefill_ids:
            raise RuntimeContractError("Host staging requires at least one prefill bucket.")
        adapter_id = manifest["anchor_bucket_id"] if self._unified_small_t else self._small_t_bucket_id
        self._decode = self.bucket_runtime(adapter_id)
        self._lazy_gdn_commit = self._unified_small_t and (
            self.bucket_runtime(self._verify_bucket_id).ir_module.metadata.get("sm120_lazy_gdn_commit") is True
        )
        if self._unified_small_t and hasattr(self._decode, "_paged_config"):
            small_runtime = self.bucket_runtime(self._small_t_bucket_id)
            small_runtime._paged_config = self._decode._paged_config
            small_runtime._index_config = self._decode._index_config
        self.max_prefill_tokens = self._descriptors[self._prefill_bucket_ids[-1]]["ranges"]["tokens"][1]

    def create_state(self):
        return self._decode.create_state()

    def create_outputs(self):
        return self._decode.create_outputs()

    def run_cli_steps(self, step_inputs):
        return self._decode.run_cli_steps(step_inputs, owner=self)

    @property
    def has_dflash2_verify(self):
        return self._verify_bucket_id is not None

    @property
    def supports_adaptive_verify(self):
        return self._unified_small_t

    @property
    def cpu_cold_enabled(self):
        runtime = self.bucket_runtime(self._small_t_bucket_id)
        return getattr(runtime, "_small_t_cpu", None) is not None

    @property
    def off_card_expert_fraction(self):
        runtime = self.bucket_runtime(self._small_t_bucket_id)
        bank = getattr(runtime, "_expert_bank", None)
        resident = getattr(runtime, "_resident_expert_count", None)
        if bank is None or bank.nvfp4 is None or resident is None:
            return 0.0
        borrow = getattr(runtime, "_tail_borrow", None)
        borrowed = 0 if borrow is None else borrow.active_borrowed_slots
        total = bank.nvfp4.num_layers * bank.nvfp4.num_experts
        return 1.0 - (resident - borrowed) / total

    def bind_verify_head(self, head, compute_logits=None):
        """Bind the SM120 head launcher to this artifact's shared readonly image."""
        self._verify_head = head
        self._verify_logits = compute_logits

    def _get_helper_cubin_bundle(self):
        if not self._helper_cubin_bundle_loaded:
            from flagmega.runtime.backends.triton.precompiled_cubins import PrecompiledCubinBundle

            self._helper_cubin_bundle = PrecompiledCubinBundle.load_if_present(self.artifact)
            self._helper_cubin_bundle_loaded = True
        return self._helper_cubin_bundle

    def _release_resources(self):
        self._verify_head = None
        self._verify_logits = None
        self.ev_taps_ready = None
        if self._helper_cubin_bundle is not None:
            self._helper_cubin_bundle.close()
            self._helper_cubin_bundle = None
        self._helper_cubin_bundle_loaded = False
        super()._release_resources()

    def verify_head_weights(self):
        """View the DP4A head codes and scales in the shared readonly allocation."""
        torch = _torch()
        metadata = self._decode.ir_module.metadata
        head_key = metadata.get("dflash_head_key")
        if not head_key or metadata.get("int8_head_weight_layout") != "int8_dp4a_3_3_2":
            raise RuntimeContractError("Verification requires a DP4A 3+3+2 packed head.")
        vocab, hidden = self._decode._config["vocab_size"], metadata["hidden_size"]
        buffers = self._decode.buffer_plan.buffers
        tensors = []
        for field, dtype, width in (("codes", "uint8", hidden), ("scales", "float16", hidden // 32)):
            key = f"{head_key}.{field}"
            shape = (vocab, width)
            matches = [buf for buf in buffers if buf.weight_key == key and buf.storage == "rdata"
                       and buf.alias is None and buf.shape == shape and buf.strides == (width, 1)
                       and buf.dtype.value == dtype]
            if len(matches) != 1:
                raise RuntimeContractError(f"Expected one readonly head tensor {key!r} with shape {shape} and {dtype}.")
            buffer, = matches
            tensors.append(self._readonly.tensor.narrow(0, buffer.offset, buffer.mem_span.nbytes)
                           .view(getattr(torch, dtype)).view(shape))
        return tuple(tensors)

    @property
    def context_capacity(self):
        return self._decode._capacity

    def gather_token_embeddings(self, tokens, *, out=None):
        """Read selected host-backed token embeddings as BF16 rows."""
        torch = _torch()
        table, descriptor = self._decode._staged_rows[-1]
        tokens = torch.as_tensor(tokens, dtype=torch.int64, device="cpu").reshape(-1)
        rows = (torch.empty((tokens.numel(), descriptor["host_shape"][1]), dtype=torch.bfloat16)
                if out is None else out)
        table.gather_batch_into(tokens, (), rows)
        return rows

    def gather_token_embedding_into(self, token, destination):
        """Copy one host token embedding into a writable byte view."""
        if type(token) is not int or not 0 <= token < self._decode._config["vocab_size"]:
            raise RuntimeContractError("Expected one valid host token ID.")
        table, _ = self._decode._staged_rows[-1]
        table.gather_anchor_into(token, destination)

    def native_draft_submission(self):
        table, _ = self._decode._staged_rows[-1]
        return self._decode._native_expert_source(), table.native_draft_row_table

    @property
    def prefix_checkpoint_interval(self):
        """Bound replay while using the same prefill partition on cold and cached requests."""
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        return required if required is not None else min(512, self.max_prefill_tokens)

    @property
    def prefill_checkpoint_block_sizes(self):
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        if required is not None:
            return (required,)
        short_prefill = self._descriptors[self._prefill_bucket_ids[0]]["ranges"]["tokens"][1]
        return (
            self.max_prefill_tokens, self.max_prefill_tokens // 2,
            min(2048, short_prefill), self.prefix_checkpoint_interval,
        )

    def snapshot_prefix(self, state):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            return self._decode.snapshot_prefix(state)

    def restore_prefix(self, state, prefix):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            self._decode.restore_prefix(state, prefix)

    def reset_state(self, state, *, preserve_graphs=False):
        with self._host_submission():
            transaction = getattr(state, "verify_buffers", None)
            if transaction is not None:
                transaction.wait_for_commit(self._cuda_stream)
                self._flush_verify_gdn(state)
            tail_borrow = getattr(self._decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.finish_workspace_restore(restore_clock=True)
            self._decode.reset_state(state, preserve_graphs=preserve_graphs)
            if transaction is not None:
                transaction.pending = None
            if self._unified_small_t and not preserve_graphs:
                self.bucket_runtime(self._small_t_bucket_id)._clear_step_graphs()
                state.verify_transactions.clear()
                state.verify_buffers = None

    def read_next_token(self, token, state):
        return self._decode.read_next_token(token, state)

    @contextmanager
    def _host_submission(self):
        from flagmega.runtime.backends.triton.precompiled_cubins import bind_cubin_bundle

        with self._lock:
            self._require_loaded()
            with bind_cubin_bundle(self._get_helper_cubin_bundle()):
                if self._cuda_stream is None:
                    yield
                    return
                torch = _torch()
                caller = torch.cuda.current_stream(self.device)
                if caller.cuda_stream == self._cuda_stream.cuda_stream:
                    yield
                    return
                if not caller.query():
                    self._cuda_stream.wait_stream(caller)
                try:
                    with torch.cuda.stream(self._cuda_stream):
                        yield
                finally:
                    caller.wait_stream(self._cuda_stream)

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            if not self._unified_small_t:
                self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
            self._mark_prepared()
        return self

    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True,
                 token_value=None, require_logits=True):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            if self._unified_small_t:
                token = self._decode._validate_step(input_ids, state, logits, next_token, token_value=token_value)
                host_ids = _torch().tensor([token], dtype=_torch().int64, device="cpu")
                self._prefill_via_verify(logits, next_token, host_ids, state,
                                         require_logits=require_logits, capture_graph=capture_graph)
                return
            tail_borrow = getattr(self._decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.poll_workspace_restore(
                    stream=getattr(self._decode, "_bank_stream", None) or self._cuda_stream,
                )
            if not self._decode.prepared:
                self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
            self._decode.run_into(
                logits, next_token, input_ids, state, capture_graph=capture_graph, token_value=token_value,
            )
            self.last_bucket_id = self._small_t_bucket_id
            self._mark_prepared()

    def _prefill_chunks(self, tokens):
        chunks = list(tokens.split(self.max_prefill_tokens))
        # A backend sharing repacked weights may only implement full prefill
        # chunks. Replay a partial tail through its compatible decode bucket.
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        if required is not None:
            if required != self.max_prefill_tokens:
                raise RuntimeContractError("Native prefill chunk size differs from the artifact limit.")
            if chunks[-1].numel() != required:
                chunks[-1:] = chunks[-1].split(1)
        return chunks

    def _prefill_chunk_size(self, count, tail_borrow, *, direct_taps):
        cap = min(count, self.max_prefill_tokens)
        if tail_borrow is None or cap <= self._small_t_max:
            return cap
        available = tail_borrow.available_workspace_bytes
        while cap > self._small_t_max:
            bucket = self.select_bucket({"tokens": cap})
            if bucket not in self._prefill_borrow_plans:
                return cap
            plan = self._dynamic_prefill_borrow_plan(bucket, cap, external_taps=direct_taps and cap == count)
            if plan["total_bytes"] <= available:
                return cap
            cap //= 2
        raise RuntimeContractError(f"Available prefill workspace ({available} B) cannot fit a prefill chunk.")

    def _direct_prefill_taps(self, count, taps, *, chunk=None):
        if (taps is None or not self._small_t_max < count <= self.max_prefill_tokens
                or chunk is not None and chunk != count):
            return None
        bucket = self.select_bucket({"tokens": count})
        return taps if taps.shape[0] == self._prefill_tap_rows(count, bucket) else None

    def _borrow_prefill_slabs(self, tail_borrow, chunks, peak_chunk, direct_taps, resources):
        if tail_borrow is None or peak_chunk < 2:
            return None, None
        bucket_sizes = {}
        for chunk in chunks:
            size = chunk.numel()
            if size > self._small_t_max:
                bucket = self.select_bucket({"tokens": size})
                if bucket in self._prefill_borrow_plans:
                    bucket_sizes[bucket] = max(bucket_sizes.get(bucket, 0), size)
        plans = {
            bucket: self._dynamic_prefill_borrow_plan(bucket, size, external_taps=direct_taps is not None)
            for bucket, size in bucket_sizes.items()
        }
        staging_offset = max((plan["staging_offset"] for plan in plans.values()), default=0)
        peak_bucket = self.select_bucket({"tokens": peak_chunk})
        peak_plan = plans.get(peak_bucket)
        if peak_plan is None:
            staging_nbytes = self._prefill_staging_nbytes(peak_chunk)
            aux_nbytes = self._prefill_auxiliary_nbytes(
                peak_chunk, bucket=peak_bucket, external_taps=direct_taps is not None,
            )
        else:
            staging_nbytes = peak_plan["staging_nbytes"]
            aux_nbytes = peak_plan["auxiliary_nbytes"]
        borrowed = tail_borrow.borrow_workspace(staging_offset + staging_nbytes + aux_nbytes)
        resources.callback(self._release_prefill_workspace, tail_borrow)
        for bucket_id, plan in plans.items():
            runtime = self.bucket_runtime(bucket_id)
            runtime._pool_values.update(self._workspace_pool_views(
                bucket_id, borrowed.narrow(0, 0, plan["ws_nbytes"]), tokens=bucket_sizes[bucket_id],
            ))
            if plan["cold_nbytes"]:
                runtime._active_cold_staging = (
                    borrowed.narrow(0, plan["cold_offset"], plan["cold_nbytes"]),
                    plan["cold_banks"], plan["cold_slots"],
                )
        return (
            borrowed.narrow(0, staging_offset, staging_nbytes),
            borrowed.narrow(0, staging_offset + staging_nbytes, aux_nbytes),
        )

    def prefill_into(self, logits, next_token, prompt_tokens, state, *, dflash_taps_out=None, require_logits=True):
        """Prefill state and predict the next token, optionally omitting logits when taps are requested."""
        torch = _torch()
        with self._host_submission(), ExitStack() as resources:
            tokens = torch.as_tensor(prompt_tokens, device="cpu")
            if (tokens.ndim != 1 or not tokens.numel()
                    or tokens.dtype not in (torch.int32, torch.int64)
                    or tokens.min().item() < 0 or tokens.max().item() >= self._decode._config["vocab_size"]):
                raise RuntimeContractError("Host prefill requires a nonempty vector of valid token IDs.")
            if state.length + tokens.numel() > self._decode._capacity:
                raise RuntimeContractError("Host prefill exceeds artifact cache capacity.")
            self._require_committed(state)
            self._flush_verify_gdn(state)
            tail_rows = min(tokens.numel(), DFLASH_TAP_WINDOW)
            if dflash_taps_out is not None:
                self._validate_taps(dflash_taps_out, tail_rows)
            limit = int(os.environ.get("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", VERIFY_PREFILL_MAX_TOKENS))
            count = tokens.numel()
            unified = self._unified_small_t
            if self.has_dflash2_verify and self._verify_head is not None and (
                    unified and count <= max(self._small_t_max, limit)
                    or not unified and dflash_taps_out is not None and not require_logits
                    and 2 <= count <= limit and state.length + ((count + 7) // 8) * 8 <= self._decode._capacity):
                self._prefill_via_verify(logits, next_token, tokens, state, dflash_taps_out=dflash_taps_out,
                                         require_logits=require_logits)
                return
            self._decode.ensure_kv_capacity(state, state.length + count)
            tail_borrow = getattr(self._decode, "_tail_borrow", None) if self._borrowed_prefill_workspace else None
            direct_taps = self._direct_prefill_taps(count, dflash_taps_out)
            if getattr(self._decode, "required_prefill_chunk_size", None) is not None:
                chunks = self._prefill_chunks(tokens.to(dtype=torch.int64))
                peak_chunk = max(chunk.numel() for chunk in chunks)
            else:
                peak_chunk = self._prefill_chunk_size(count, tail_borrow, direct_taps=direct_taps is not None)
                chunks = list(tokens.to(dtype=torch.int64).split(peak_chunk))
            direct_taps = self._direct_prefill_taps(count, direct_taps, chunk=peak_chunk)
            staging_slab, auxiliary_slab = self._borrow_prefill_slabs(
                tail_borrow, chunks, peak_chunk, direct_taps, resources,
            )
            context_size = len(state.context)
            contexts = []
            cur_ctx = list(state.context)
            for chunk in chunks:
                contexts.append(list(cur_ctx))
                cur_ctx = (cur_ctx + chunk.tolist())[-context_size:] if context_size else []
            if peak_chunk >= 2:
                self._decode._ensure_prefill_staging(state, peak_chunk, slots=2, device_slab=staging_slab)
            from concurrent.futures import ThreadPoolExecutor

            use_prefetch = len(chunks) > 1
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=1)) if use_prefetch else None
            future = None
            remaining = tokens.numel()
            for idx, (chunk, chunk_ctx) in enumerate(zip(chunks, contexts, strict=True)):
                slot = idx & 1
                if future is not None:
                    views, extent, slot = future.result()
                    future = None
                else:
                    views, extent, slot = self._decode._prefill_rows_host(
                        chunk, chunk_ctx, state, peak_chunk, slot=slot,
                    )
                ids, rows = self._decode._prefill_rows_commit(views, extent, state, slot=slot)
                if use_prefetch and idx + 1 < len(chunks) and chunks[idx + 1].numel() > 1:
                    future = pool.submit(
                        self._decode._prefill_rows_host,
                        chunks[idx + 1], contexts[idx + 1], state, peak_chunk, (idx + 1) & 1,
                    )
                size = chunk.numel()
                tail_end = tail_rows - remaining + size
                remaining -= size
                auxiliaries = self._prefill_chunk(
                    logits, next_token, chunk, ids, rows, state, context_size,
                    auxiliary_slab=auxiliary_slab, direct_taps=direct_taps, require_logits=require_logits,
                    warmup_prompt_tokens=tokens.numel() if remaining == 0 else 0,
                )
                if dflash_taps_out is not None and direct_taps is None and tail_end > 0:
                    count = min(size, tail_end)
                    dflash_taps_out[tail_end - count:tail_end].copy_(auxiliaries[0][-count:])

    def _release_prefill_workspace(self, tail_borrow):
        runtime = self._runtimes.get(self.last_bucket_id)
        stager = getattr(runtime, "_cold_stager", None)
        tail_borrow.release_workspace_async(
            wait_stream=self._cuda_stream, route_counts=getattr(stager, "final_route_counts", None),
        )

    def _restore_verify_workspace(self):
        tail_borrow = getattr(self._decode, "_tail_borrow", None)
        if tail_borrow is None or not tail_borrow.workspace_restore_pending:
            return
        fixed_cpu_residency = (
            self._unified_small_t
            and os.environ.get("FLAGMEGA_SMALL_T_CPU_COLD") == "1"
            and os.environ.get("FLAGMEGA_SMALL_T_CPU_PROMOTE_PER_LAYER") == "0"
        )
        if fixed_cpu_residency:
            # Publishing returned slots during decode would switch their experts
            # between CPU and GPU according to copy completion and verify width.
            tail_borrow.finish_workspace_restore(stream=self._cuda_stream, restore_clock=True)
        else:
            tail_borrow.poll_workspace_restore(stream=self._cuda_stream)

    def _prefill_via_verify(self, logits, next_token, tokens, state, *, dflash_taps_out=None,
                            require_logits=False, capture_graph=True):
        torch = _torch()
        total = tokens.numel()
        unified = self._unified_small_t
        if self._verify_head is None or (unified and require_logits and self._verify_logits is None):
            raise RuntimeContractError("Transactional prefill requires a bound verification head.")
        width = self._verify_max
        capacity = total if unified else -(-total // width) * width
        self._decode.ensure_kv_capacity(state, state.length + capacity)
        self._restore_verify_workspace()
        runtime = self.bucket_runtime(self._verify_bucket_id)
        context_size = len(state.context)
        tap_start = total - dflash_taps_out.shape[0] if dflash_taps_out is not None else total
        tokens = tokens.to(dtype=torch.int64)
        last_taps = None
        for offset in range(0, total, width):
            end = min(offset + width, total)
            n_keep = end - offset
            chunk = tokens[offset:end]
            chunk_ids = chunk if unified or n_keep == width else torch.cat(
                (chunk, tokens[-1:].expand(width - n_keep)),
            )
            active = chunk_ids.numel()
            transaction = self._verify_transaction(runtime, logits, state, active)
            taps, head_input = transaction.outputs
            ids, rows = self._decode._prefill_rows(
                chunk_ids, state.context, transaction, active, host_slot=transaction.next_staging_slot(),
            )
            if capture_graph:
                self._submit_verify(runtime, state, transaction, ids, rows, taps)
            else:
                self._submit_verify(runtime, state, transaction, ids, rows, taps, capture_graph=False)
            last_taps = taps[:n_keep]
            start = max(offset, tap_start)
            if start < end:
                dflash_taps_out[start - tap_start:end - tap_start].copy_(taps[start - offset:n_keep])
            if end == total:
                if unified:
                    hidden = head_input[n_keep - 1:n_keep]
                    best = transaction.single_token
                    transaction.replay("greedy", (hidden, best),
                                       lambda hidden=hidden, best=best: self._verify_head(hidden, None, best))
                    next_token.copy_(best)
                    if require_logits:
                        self._verify_logits(hidden, logits)
                else:
                    transaction.seeds[:-1, 0].copy_(ids[1:])
                    transaction.seeds[-1:, 0].copy_(ids[-1:])
                    self._verify_head(head_input, transaction.seeds, transaction.next_tokens_8)
                    next_token.copy_(transaction.next_tokens_8[n_keep - 1])
            self._commit_verify_prefix(state, n_keep)
            state.context[:] = (state.context + chunk.tolist())[-context_size:] if context_size else []
            state.length += n_keep
            state.staged_token = state.staged_token_value = None
        return (last_taps,)

    def _prefill_chunk(self, logits, next_token, chunk, ids, rows, state, context_size, *,
                       auxiliary_slab=None, direct_taps=None, require_logits=True, warmup_prompt_tokens=0):
        size = chunk.numel()
        if self._unified_small_t and size <= self._small_t_max:
            return self._prefill_via_verify(logits, next_token, chunk, state, require_logits=require_logits)
        if size == 1:
            self.run_into(logits, next_token, ids, state)
            return getattr(state, "dflash_outputs", ())
        bucket_id = self.select_bucket({"tokens": size})
        runtime = self.bucket_runtime(bucket_id)
        auxiliary = self._prefill_auxiliaries(size, bucket=bucket_id, storage=auxiliary_slab, direct_taps=direct_taps)
        arguments = self._decode._prefill_arguments(
            runtime, ids, rows, logits, next_token, state, dflash_outputs=auxiliary,
        ) if auxiliary else self._decode._prefill_arguments(runtime, ids, rows, logits, next_token, state)
        runtime._prefill_clock_tokens = warmup_prompt_tokens
        try:
            self._submit(bucket_id, arguments, cuda_graph=False)
        finally:
            runtime._prefill_clock_tokens = 0
        if size % 2:
            state.history, state.next_history = state.next_history, state.history
            state.history_swapped = not state.history_swapped
        else:
            for history, updated in zip(state.history, state.next_history, strict=True):
                history.copy_(updated, non_blocking=True)
        state.context[:] = (state.context + chunk.tolist())[-context_size:] if context_size else []
        state.length += size
        state.staged_token = state.staged_token_value = None
        return auxiliary

    def _prefill_auxiliaries(self, size, *, bucket=None, storage=None, direct_taps=None):
        torch = _torch()
        outputs = [] if direct_taps is None else [direct_taps]
        offset = 0
        for shape, dtype in self._prefill_auxiliary_specs(
            size, bucket=bucket, external_taps=direct_taps is not None,
        ):
            if storage is None:
                outputs.append(torch.empty(shape, dtype=dtype, device=self.device))
            else:
                nbytes = shape[0] * shape[1] * dtype.itemsize
                outputs.append(storage.narrow(0, offset, nbytes).view(dtype).view(shape))
                offset += nbytes
        return tuple(outputs)

    def _validate_taps(self, taps, count):
        torch = _torch()
        if (not self.has_dflash2_verify or taps.shape != (count, 10240)
                or taps.dtype != torch.bfloat16 or str(taps.device) != self.device or not taps.is_contiguous()):
            raise RuntimeContractError(f"Expected contiguous BF16 tap output [{count}, 10240] on {self.device}.")

    def _require_committed(self, state):
        transaction = getattr(state, "verify_buffers", None)
        if transaction is None:
            return
        if transaction.pending is not None:
            raise RuntimeContractError("Commit or reset the current verification before advancing the sequence.")
        transaction.wait_for_commit(self._cuda_stream)

    @staticmethod
    def _flush_verify_gdn(state):
        transaction = getattr(state, "verify_buffers", None)
        if transaction is not None and transaction.pending_gdn_keep:
            from flagmega.runtime.backends.triton.verify_state_runtime import flush_pending_gdn

            flush_pending_gdn(state.gdn.recurrent, state.verify_trace, transaction.pending_gdn_keep)
            transaction.pending_gdn_keep = 0

    def _verify_transaction(self, runtime, logits, state, active_tokens=LEGACY_VERIFY_TOKENS):
        transactions = getattr(state, "verify_transactions", None)
        if transactions is None:
            transactions = state.verify_transactions = {}
        if active_tokens not in transactions:
            packed_bytes = sum(
                active_tokens * table.packed_token_bytes for table, descriptor in self._decode._staged_rows
                if self._decode._prefill_packed_q8(descriptor, active_tokens)
            )
            transactions[active_tokens] = VerifyTransaction(
                self._prefill_auxiliaries(active_tokens), logits, packed_bytes,
                external_head=verify_uses_external_head(runtime.ir_module.metadata), tokens=active_tokens,
                graph_pool=getattr(self, "_graph_pool", None),
            )
        transaction = transactions[active_tokens]
        if active_tokens == LEGACY_VERIFY_TOKENS and state.verify_buffers is None:
            state.verify_buffers = transaction
        return transaction

    def _verify_input_ids(self, draft_ids):
        torch = _torch()
        if type(draft_ids) is list and all(type(token) is int for token in draft_ids):
            input_tokens = tuple(draft_ids)
        else:
            ids = torch.as_tensor(draft_ids, device="cpu")
            if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
                raise RuntimeContractError("Verification requires a vector of integer input IDs.")
            input_tokens = tuple(ids.tolist())
        widths = range(1, LEGACY_VERIFY_TOKENS + 1) if self._unified_small_t else (LEGACY_VERIFY_TOKENS,)
        if len(input_tokens) not in widths:
            raise RuntimeContractError("Verification input width is outside the supported window.")
        if min(input_tokens) < 0 or max(input_tokens) >= self._decode._config["vocab_size"]:
            raise RuntimeContractError("Verification requires valid vocabulary IDs.")
        return input_tokens

    def verify_into(self, logits, next_tokens_8, dflash_taps_8, draft_ids_8, state, *,
                    preseed_ids=None, on_taps=None, host_result=None):
        """Verify a window of input IDs, including its anchor, into caller-owned outputs."""
        torch = _torch()
        with self._host_submission():
            self._require_committed(state)
            input_tokens = self._verify_input_ids(draft_ids_8)
            width = len(input_tokens)
            self._validate_taps(dflash_taps_8, width)
            if (self._verify_head is None or next_tokens_8.shape != (width,) or next_tokens_8.dtype != torch.int32
                    or str(next_tokens_8.device) != self.device or not next_tokens_8.is_contiguous()):
                raise RuntimeContractError("Verification requires a bound SM120 head and an INT32 token output.")
            if host_result is not None:
                host_tokens, _ = host_result
                if (host_tokens.shape != (width,) or host_tokens.dtype != torch.int32
                        or host_tokens.device.type != "cpu" or not host_tokens.is_pinned()
                        or not host_tokens.is_contiguous()):
                    raise RuntimeContractError("Verification host output requires contiguous pinned INT32 tokens.")
            if preseed_ids is not None:
                if not isinstance(preseed_ids, torch.Tensor):
                    preseed_ids = torch.as_tensor(preseed_ids, device="cpu")
                if preseed_ids.ndim == 1:
                    preseed_ids = preseed_ids[:, None]
                if preseed_ids.ndim != 2 or preseed_ids.shape[0] != width or preseed_ids.shape[1] > 256:
                    raise RuntimeContractError(f"Expected {width} rows of up to 256 verification seeds.")
            self._decode.ensure_kv_capacity(state, state.length + width)
            self._restore_verify_workspace()
            runtime = self.bucket_runtime(self._verify_bucket_id)
            transaction = self._verify_transaction(runtime, logits, state, width)
            transaction.input_ids_array[:] = input_tokens
            slot = transaction.next_staging_slot()
            submitted = preseed_ids is None and host_result is not None and self._submit_cached_verify(
                runtime, state, transaction, dflash_taps_8, next_tokens_8, host_result, slot,
            )
            if not submitted:
                staged, rows = self._decode._prefill_rows(
                    transaction.input_ids, state.context, transaction, width, host_slot=slot,
                )
                self._submit_verify(runtime, state, transaction, staged, rows, dflash_taps_8)
                transaction.taps_ready.record()
            if state.verify_buffers is not None:
                state.verify_buffers.pending_gdn_keep = 0
            self.ev_taps_ready = transaction.taps_ready
            state.verify_buffers = transaction
            transaction.pending = state.length, input_tokens
            if transaction.logits is not None:
                logits.copy_(transaction.logits)
            if not submitted:
                self._run_verify_head(transaction, staged, transaction.outputs[1], next_tokens_8, preseed_ids,
                                      host_output=None if host_result is None else host_tokens)
                if host_result is not None:
                    host_result[1].record()
            if on_taps is not None:
                on_taps(transaction.taps_ready, dflash_taps_8)
            return next_tokens_8, dflash_taps_8

    def _verify_graph_references(self, state, transaction, staging):
        return (
            staging, transaction.logits, transaction.last_token, transaction.outputs[1],
            *self._decode._reference_tensors(state), *state.history, state.verify_trace,
        )

    def _submit_cached_verify(self, runtime, state, transaction, taps, output, host_result, slot):
        cached = transaction.prebound_graph
        staging = transaction.packed_verify_rows
        gather = getattr(self._decode, "_native_verify_gather", None)
        stream = self._cuda_stream
        if (cached is None or staging is None or transaction.logits is not None or gather is None
                or stream is None or self._last_stream is not stream or getattr(runtime, "_small_t_cpu", None)):
            return False
        references = self._verify_graph_references(state, transaction, staging)
        if (taps.data_ptr() != cached[1] or len(references) != len(cached[0])
                or any(a is not b for a, b in zip(references, cached[0], strict=True))):
            return False
        host, ready = staging.hosts[slot]
        host_tokens, visible = host_result
        active = stream.cuda_stream
        head = transaction.cached_graph("head", (transaction.outputs[1], staging.ids, transaction.seeds,
                                                  output, host_tokens), active, mode=True)
        unpack = transaction.cached_graph("packed_q8", staging.decode_bindings, active)
        if (head is None or unpack is None or not ready.cuda_event or not ready.query()
                or not visible.cuda_event or not transaction.taps_ready.cuda_event):
            return False
        with runtime._prebound_native_verify_graph(cached[2]) as graph:
            if graph is None or not gather.copy_and_launch(
                transaction.input_ids, state.context, host, staging, ready.cuda_event, active, unpack,
                sequence=(graph.handle, transaction.taps_ready.cuda_event, head.handle, visible.cuda_event),
            ):
                return False
            runtime.graph_replay_count += 1
        self.last_bucket_id = self._verify_bucket_id
        return True

    def _submit_verify(self, runtime, state, transaction, ids, rows, taps, *, capture_graph=True):
        _, head_input = transaction.outputs
        cached = transaction.prebound_graph
        staging = transaction.packed_verify_rows
        if staging is None and getattr(runtime, "_prebound_bank_graph", None) is not None:
            staging = transaction.unpacked_verify_rows
        if staging is not None:
            references = self._verify_graph_references(state, transaction, staging)
            taps_address = taps.data_ptr()
            if (capture_graph and cached is not None and taps_address == cached[1]
                    and self._last_stream is self._cuda_stream
                    and len(references) == len(cached[0])
                    and all(a is b for a, b in zip(references, cached[0], strict=True))
                    and runtime._replay_prebound_bank_graph(cached[2])):
                self.last_bucket_id = self._verify_bucket_id
                return
        arguments = self._decode._prefill_arguments(
            runtime, ids, rows, transaction.logits, transaction.last_token, state,
            dflash_outputs=(taps, head_input),
        )
        if capture_graph:
            self._submit(self._verify_bucket_id, arguments)
        else:
            self._submit(self._verify_bucket_id, arguments, cuda_graph=False)
        if staging is not None:
            binding = runtime._prebound_bank_graph(arguments, self._cuda_stream)
            transaction.prebound_graph = None if binding is None else (references, taps_address, binding)

    def _run_verify_head(self, transaction, ids, hidden, output, preseed_ids, *, host_output=None):
        default_seeds = preseed_ids is None
        seeds = transaction.seeds if default_seeds else transaction.seed_buffer(preseed_ids.shape[1])
        if not default_seeds:
            seeds.copy_(preseed_ids)

        bindings = (hidden, ids, seeds, output)
        if host_output is not None:
            bindings += (host_output,)
        if seeds.device.type == "cuda":
            stream = _torch()._C._cuda_getCurrentRawStream(seeds.get_device())
            graph = transaction.cached_graph("head", bindings, stream, mode=default_seeds)
            if graph is not None:
                graph.launch(stream)
                return

        def launch():
            if default_seeds:
                seeds[:-1, 0].copy_(ids[1:])
                seeds[-1:, 0].copy_(ids[-1:])
            self._verify_head(hidden, seeds, output)
            if host_output is not None:
                host_output.copy_(output, non_blocking=True)

        transaction.replay("head", bindings, launch, mode=default_seeds, stable_bindings=True)

    @staticmethod
    def _commit_verify_prefix(state, n_keep, *, lazy_gdn=False):
        from flagmega.runtime.backends.triton.verify_state_runtime import verify_commit_fused_960cta

        verify_commit_fused_960cta(
            state.gdn.recurrent, state.gdn.convolution, state.history[0],
            state.paged.seq_lens, state.index.kv_caches, state.index.seq_lens,
            state.index.block_table, None, state.verify_trace, n_keep=n_keep, pooled_ready=True,
            **({"lazy_gdn": True} if lazy_gdn else {}),
        )

    def commit_verify(self, n_keep, accepted_tokens, state, *, stream=None):
        """Advance the live state through the verified input prefix."""
        accepted = tuple(accepted_tokens)
        torch = _torch()
        with self._lock:
            transaction = state.verify_buffers
            if transaction is None or transaction.pending is None:
                raise RuntimeContractError("There is no pending verification to commit.")
            position, inputs = transaction.pending
            if (type(n_keep) is not int or not 1 <= n_keep <= len(inputs) or state.length != position
                    or len(accepted) != n_keep or accepted[:-1] != inputs[1:n_keep]):
                raise RuntimeContractError("Commit does not match the pending verification prefix.")
            active = transaction.commit_stream if stream is None else stream
            if str(active.device) != self.device:
                raise RuntimeContractError("Verification commit stream belongs to another device.")
            lazy_gdn = getattr(self, "_lazy_gdn_commit", False)
            active.wait_event(transaction.taps_ready)
            with torch.cuda.stream(active):
                self._commit_verify_prefix(state, n_keep, **({"lazy_gdn": True} if lazy_gdn else {}))
                transaction.committed.record()
            transaction.pending_gdn_keep = n_keep if lazy_gdn else 0
            width = len(state.context)
            state.context[:] = (state.context + list(inputs[:n_keep]))[-width:] if width else []
            state.length += n_keep
            state.staged_token = state.staged_token_value = None
            transaction.commit_in_flight = True
            transaction.pending = None
            tail_borrow = getattr(getattr(self, "_decode", None), "_tail_borrow", None)
            if tail_borrow is not None and tail_borrow.workspace_restore_pending:
                tail_borrow.poll_workspace_restore(stream=self._cuda_stream)
