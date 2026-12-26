# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence artifact serving with legacy, Ragged and host-staged entry bindings.

A second Artifact compiled for a fixed token chunk can be attached: it then
consumes the whole chunks of an uncached prompt through ``backend.prefill`` and
the one-token scan covers only the tail. CPU worker-team artifacts load through
the legacy binding with an explicit ``worker_count``.
"""

import ctypes
import hashlib
import inspect
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from .ragged import RaggedExecutor, is_ragged_runtime
from .sampling import SamplingConfig, sample_logits

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid CPU range: {part!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    return cpus


def _bind_numa_memory(node: int) -> bool:
    if node < 0:
        return False
    try:
        libnuma = ctypes.CDLL("libnuma.so.1")
        available = libnuma.numa_available
        available.argtypes = []
        available.restype = ctypes.c_int
        if available() < 0:
            return False

        max_node_fn = getattr(libnuma, "numa_max_node", None)
        max_node = None
        if max_node_fn is not None:
            max_node_fn.argtypes = []
            max_node_fn.restype = ctypes.c_int
            max_node = int(max_node_fn())
            if node > max_node:
                return False

        set_preferred = libnuma.numa_set_preferred
        set_preferred.argtypes = [ctypes.c_int]
        set_preferred.restype = None
        set_preferred(node)
        if max_node == 0:
            return True

        alloc_mask = libnuma.numa_allocate_nodemask
        alloc_mask.argtypes = []
        alloc_mask.restype = ctypes.c_void_p
        free_mask = libnuma.numa_bitmask_free
        free_mask.argtypes = [ctypes.c_void_p]
        free_mask.restype = None
        setall = libnuma.numa_bitmask_setall
        setall.argtypes = [ctypes.c_void_p]
        setall.restype = ctypes.c_void_p
        clearbit = libnuma.numa_bitmask_clearbit
        clearbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        clearbit.restype = ctypes.c_void_p
        setbit = libnuma.numa_bitmask_setbit
        setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        setbit.restype = ctypes.c_void_p
        migrate = libnuma.numa_migrate_pages
        migrate.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        migrate.restype = ctypes.c_int
    except (OSError, AttributeError):
        return False

    from_mask = alloc_mask()
    to_mask = None
    try:
        to_mask = alloc_mask()
        if from_mask and to_mask:
            setall(from_mask)
            clearbit(from_mask, node)
            setbit(to_mask, node)
            migrate(0, from_mask, to_mask)
    except OSError:
        return False
    finally:
        if from_mask:
            free_mask(from_mask)
        if to_mask:
            free_mask(to_mask)
    return True


def _bind_pcie_local_cpu_affinity(device: "torch.device", *, sysfs_root: Path = Path("/sys")) -> bool:
    if not (hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")):
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        online = _parse_cpulist((sysfs_root / "devices/system/cpu/online").read_text())
        current = os.sched_getaffinity(0)
        if not online or current != online:
            return False

        props = torch.cuda.get_device_properties(device)
        domain = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if domain is None or bus is None or dev is None:
            return False
        pci_dir = sysfs_root / f"bus/pci/devices/{domain:04x}:{bus:02x}:{dev:02x}.0"
        local = _parse_cpulist((pci_dir / "local_cpulist").read_text())
        target = current & local
        if not target or target == current:
            return False
        os.sched_setaffinity(0, target)
    except (OSError, ValueError, RuntimeError, AttributeError):
        return False

    try:
        node = int((pci_dir / "numa_node").read_text().strip())
    except (OSError, ValueError):
        node = -1
    if node >= 0:
        _bind_numa_memory(node)
    return True


_DEFAULT_SAMPLING = SamplingConfig()


class ArtifactBackend:
    def __init__(self, model, *, sampling=_DEFAULT_SAMPLING, cuda_graph=True, warmups=3,
                 prefill_model=None):
        import torch
        self.model = model
        self.device = torch.device(model.device)
        self._validate_sampling(sampling)
        self.sampling = sampling
        self.graph = None
        self.length = 0
        self.closed = False
        self._has_logits = False
        self.load_ms = 0.0
        self._ragged = None
        self._host_staged = False
        self.speculative_session = None
        self._use_cuda_graph = bool(cuda_graph)
        self.input_ids = None
        self._alt_token = None
        self._token_value_on_device = None
        self._history = []
        _bind_pcie_local_cpu_affinity(self.device)
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("CUDA graph execution requires a CUDA device; select eager explicitly")
        if warmups < 0:
            raise ValueError("warmups must be nonnegative")
        if is_ragged_runtime(model):
            self._initialize_ragged(cuda_graph, warmups)
        elif getattr(model, "result_kind", None) == "host_staged_logits_token_state":
            self._initialize_host_staged(cuda_graph, warmups)
        else:
            self._initialize_legacy(cuda_graph, warmups)
        self.prefill_model = None
        if prefill_model is not None:
            self._attach_prefill(prefill_model)

    def _initialize_legacy(self, cuda_graph, warmups):
        import torch

        model = self.model
        if model.result_kind not in {"tensor_state", "logits_token_state"}:
            raise ValueError("Text serving requires a token-input, logits-output paged-attention artifact")
        from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
        if not isinstance(getattr(model, "state_config", None), PagedAttentionStateConfig):
            raise ValueError("Text serving currently requires the paged-attention state ABI")
        self.capacity = model.state_config.max_sequence_length
        self.num_layers = model.state_config.num_layers
        self.state = model.create_state()
        self.input_ids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        outputs = model.create_outputs()
        self.logits, self.token = outputs if model.result_kind == "logits_token_state" else (outputs, None)
        vocab = model.ir_module.metadata.get("vocab_size")
        if not isinstance(vocab, int) or tuple(self.logits.shape) != (1, vocab):
            raise ValueError("Artifact must return full vocabulary logits, not layer hidden states")
        self.vocab_size = vocab
        self._builtin_token = self.token is not None
        self._initialize_sampling()
        started = time.perf_counter()
        self._prepare()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        # The first step pays the cold costs a prepare-time figure used to hide
        # (first touch of the rdata pages, lazy binding), so it is its own number.
        started = time.perf_counter()
        self._launch()
        self.synchronize()
        self.first_step_ms = (time.perf_counter() - started) * 1000
        if self.state.sequence_length != 1:
            raise ValueError("Artifact must advance the paged-attention state once per input token")
        self.reset()
        if cuda_graph:
            # The capture needs a stream-local scratch binding.
            self._prepare()
            self.graph = torch.cuda.CUDAGraph()
            with self._device_context(), torch.cuda.graph(self.graph):
                self._launch()
        started = time.perf_counter()
        for _ in range(warmups):
            self.state.seq_lens.zero_()
            self._replay()
        self.reset()
        self.synchronize()
        self.warmup_ms = (time.perf_counter() - started) * 1000

    def _attach_prefill(self, prefill_model):
        import torch
        if getattr(prefill_model, "result_kind", None) != "logits_state":
            raise ValueError("Batched prefill requires a logits-output paged-attention prefill artifact")
        if getattr(prefill_model, "state_config", None) != self.model.state_config:
            raise ValueError("Prefill and decode artifacts must share one paged-attention cache ABI")
        if tuple(prefill_model.create_outputs().shape) != tuple(self.logits.shape):
            raise ValueError("Prefill and decode artifacts must return the same vocabulary logits")
        self.prefill_model = prefill_model
        self.prefill_chunk = prefill_model.num_tokens
        self.prefill_logits = prefill_model.create_outputs()
        self.prefill_ids = torch.zeros((self.prefill_chunk,), dtype=torch.int32, device=self.device)
        prefill_model.prepare(self.prefill_ids, self.state, logits=self.prefill_logits)
        prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
        self.synchronize()
        if self.state.sequence_length != self.prefill_chunk:
            raise ValueError("Prefill artifact must advance the paged-attention state by its chunk size")
        self.reset()

    def _prefill_chunks(self, prompt_tokens):
        """Append an uncached prompt: whole chunks, then one-token steps for the tail."""
        import torch
        self._require_open()
        prompt = tuple(prompt_tokens)
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < self.vocab_size
               for t in prompt):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length != 0:
            raise ValueError("Batched prefill requires an empty cache; reset the conversation")
        step = self.prefill_chunk
        if len(prompt) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        chunks = len(prompt) // step
        for start in range(0, chunks * step, step):
            self.prefill_ids.copy_(torch.tensor(prompt[start:start + step], dtype=torch.int32,
                                                device=self.device))
            self.prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
            self.length += step
        if chunks:
            self.logits.copy_(self.prefill_logits)
            self._greedy_token()
            self._has_logits = True
        for token in prompt[chunks * step:]:
            self.append(token)

    def _initialize_sampling(self):
        import torch

        self.generator = torch.Generator(device=self.device).manual_seed(self.sampling.seed)
        if self.token is None:
            self.token = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cpu_token = torch.empty((1,), dtype=torch.int32, device="cpu",
                                      pin_memory=self.device.type == "cuda")

    def set_sampling(self, sampling: SamplingConfig):
        """Update per-request sampling settings without reloading the artifact."""
        self._require_open()
        self._validate_sampling(sampling)
        self.sampling = sampling
        if self.generator is not None:
            self.generator.manual_seed(sampling.seed)

    def _validate_sampling(self, sampling):
        if not isinstance(sampling, SamplingConfig):
            raise ValueError("sampling must be a SamplingConfig")
        descriptor = getattr(self.model, "manifest", {}).get("speculative_decoding")
        if sampling.temperature != 0 and descriptor is not None and descriptor.get("method") == "dflash2":
            raise ValueError("This DFlash2 serving bundle requires temperature=0.")

    def _initialize_ragged(self, cuda_graph, warmups):
        started = time.perf_counter()
        self._ragged = RaggedExecutor(self.model, cuda_graph=cuda_graph)
        self.state = self._ragged.paged
        self.capacity = self.state.config.max_sequence_length
        metadata = self.model.ir_module.metadata
        state_layers = self.state.config.num_layers + sum(state.convolution.shape[0]
                                                         for state in self._ragged.recurrent.values())
        self.num_layers = metadata.get("num_layers", metadata.get("num_hidden_layers", state_layers))
        self.vocab_size = self._ragged.vocab_size
        self._history = []
        self.logits = self.token = None
        self._initialize_sampling()
        # Preserve the fallback sampling buffer when the artifact returns logits only.
        self._sampled_token = self.token
        for _ in range(warmups):
            self._ragged.run_single((0,), 0)
        self.reset()
        self.synchronize()
        self._ragged.buckets_used.clear()
        self.prepare_ms = (time.perf_counter() - started) * 1000

    def _initialize_host_staged(self, cuda_graph, warmups):
        import torch

        model = self.model
        self._host_staged = True
        self._use_cuda_graph = bool(cuda_graph)
        self._supports_token_value = "token_value" in inspect.signature(model.run_into).parameters
        self._host_decode = (
            getattr(model, "_decode", None)
            or (
                model.bucket_runtime(getattr(model, "_small_t_bucket_id", "decode"))
                if "buckets" in model.manifest
                else model
            )
        )
        self.state = model.create_state()
        self.capacity = self._host_decode._capacity
        metadata = model.ir_module.metadata
        state_layers = self.state.paged.config.num_layers + int(self.state.gdn.convolution.shape[0])
        self.num_layers = metadata.get("num_layers", metadata.get("num_hidden_layers", state_layers))
        self.input_ids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.logits, self.token = model.create_outputs()
        self._alt_token = (
            None
            if getattr(self._host_decode, "prefers_stable_token_buffers", False)
            else torch.zeros_like(self.token)
        )
        self._token_value_on_device = None
        vocab = metadata.get("vocab_size")
        if not isinstance(vocab, int) or tuple(self.logits.shape) != (1, vocab):
            raise ValueError("Artifact must return full vocabulary logits, not layer hidden states")
        self.vocab_size = vocab
        self._builtin_token = True
        self._initialize_sampling()
        started = time.perf_counter()
        model.prepare(self.input_ids, self.state, logits=self.logits, next_token=self.token)
        # Warm up kernels once eagerly, then capture both parity phases for the ping-pong token path.
        warmup_steps = max(4, warmups) if cuda_graph else warmups
        if cuda_graph and warmup_steps > 0:
            self.input_ids.zero_()
            model.run_into(self.logits, self.token, self.input_ids, self.state, capture_graph=False)
            model.reset_state(self.state, preserve_graphs=True)
            self.token.zero_()
            self._alt_token.zero_()
            for pair in ((self.token, self._alt_token), (self._alt_token, self.token)):
                out_t, dst_t = pair
                for _ in range(4):
                    model.run_into(self.logits, dst_t, out_t, self.state, capture_graph=True)
                    out_t, dst_t = dst_t, out_t
                model.reset_state(self.state, preserve_graphs=True)
        else:
            for _ in range(warmup_steps):
                self.input_ids.zero_()
                model.run_into(self.logits, self.token, self.input_ids, self.state, capture_graph=False)
            model.reset_state(self.state, preserve_graphs=False)
        prefill_into = getattr(model, "prefill_into", None)
        if (
            warmups > 0
            and self.capacity >= 2
            and callable(prefill_into)
            and not getattr(model, "prefill_chunk_sizes", ())
        ):
            warmup_lengths = [2]
            shape_bucket = getattr(model, "manifest", {}).get("shape_bucket", {})
            for bucket in shape_bucket.get("buckets", ()):
                bounds = bucket.get("ranges", {}).get("tokens")
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    lo = int(bounds[0])
                    if 2 < lo <= min(self.capacity, 512) and lo not in warmup_lengths:
                        warmup_lengths.append(lo)
            prev_disable = os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT")
            os.environ["FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT"] = "1"
            try:
                for length in warmup_lengths:
                    prefill_into(self.logits, self.token, (0,) * length, self.state)
                    model.reset_state(self.state, preserve_graphs=True)
            finally:
                if prev_disable is None:
                    os.environ.pop("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", None)
                else:
                    os.environ["FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT"] = prev_disable
            tail_borrow = getattr(self._host_decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.finish_workspace_restore()
        self.synchronize()
        self.prepare_ms = (time.perf_counter() - started) * 1000

    @property
    def supports_incremental_prefill(self):
        return self._ragged is not None or (
            self._host_staged and callable(getattr(self.model, "prefill_into", None))
        )

    @property
    def supports_prefix_reuse(self):
        if self._host_staged:
            return False
        return self._ragged is None or not self._ragged.recurrent

    @property
    def prefix_checkpoint_interval(self):
        return getattr(self.model, "prefix_checkpoint_interval", 0) if self._host_staged else 0

    @property
    def prefill_checkpoint_block_sizes(self):
        return getattr(self.model, "prefill_checkpoint_block_sizes", ()) if self._host_staged else ()

    @property
    def buckets_used(self):
        return {} if self._ragged is None else self._ragged.buckets_used

    @classmethod
    def load(cls, artifact, *, device="cuda:0", frozen_native=None, trust_verified=False,
             worker_count=None, prefill_artifact=None, speculative_decoding=False, **kwargs):
        from flagmega.runtime import load

        if torch is not None:
            try:
                affinity_device = torch.device(device)
            except (TypeError, ValueError, RuntimeError):
                pass
            else:
                _bind_pcie_local_cpu_affinity(affinity_device)
        started = time.perf_counter()
        load_kwargs = {"device": device}
        if frozen_native is not None:
            load_kwargs["frozen_native"] = frozen_native
        if trust_verified:
            load_kwargs["trust_verified"] = True
        if worker_count is not None and _worker_team_artifact(artifact):
            load_kwargs["worker_count"] = worker_count
        model = load(artifact, **load_kwargs)
        elapsed = (time.perf_counter() - started) * 1000
        prefill_model = None
        if prefill_artifact is not None:
            prefill_options = ({"worker_count": worker_count}
                               if worker_count is not None and _worker_team_artifact(prefill_artifact) else {})
            try:
                prefill_model = load(prefill_artifact, device=device, **prefill_options)
            except BaseException:
                model.close()
                raise
        try:
            if prefill_model is not None:
                result = cls(model, prefill_model=prefill_model, **kwargs)
            else:
                result = cls(model, **kwargs)
            if speculative_decoding and result._use_cuda_graph:
                result._load_speculative_session(warmup=kwargs.get("warmups", 3) > 0)
        except BaseException:
            if prefill_model is not None:
                prefill_model.close()
            model.close()
            raise
        result.load_ms = elapsed
        return result

    def _load_speculative_session(self, *, warmup):
        descriptor = getattr(self.model, "manifest", {}).get("speculative_decoding")
        if descriptor is None:
            return
        from flagmega.artifacts.manifest import resolve_artifact_path
        from flagmega.errors import ArtifactError
        from flagmega.runtime.programs.dflash2_speculative import DFlash2SpeculativeSession

        if not self._host_staged or descriptor.get("method") != DFlash2SpeculativeSession.method:
            raise ArtifactError("Unsupported speculative decoding provider for this serving backend.")
        root = Path(self.model.artifact).resolve()
        self.speculative_session = DFlash2SpeculativeSession.load(
            self.model,
            resolve_artifact_path(root, descriptor["weights"]).parent,
            draft_vocab_path=resolve_artifact_path(root, descriptor["vocab"]),
            target_head_path=resolve_artifact_path(root, descriptor["target_head"]),
            max_context=self.capacity,
        )
        if warmup:
            self.speculative_session.warmup(self.state)

    def _greedy_token(self):
        if self.sampling.temperature == 0:
            self.token.copy_(self.logits.argmax(dim=-1))

    def _prepare(self):
        with self._device_context():
            self._prepare_on_device()

    def _device_context(self):
        import torch
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def _prepare_on_device(self):
        if self._builtin_token:
            self.model.prepare(self.input_ids, self.state, logits=self.logits, next_token=self.token)
        else:
            self.model.prepare(self.input_ids, self.state, output=self.logits)

    def _launch(self):
        with self._device_context():
            self._launch_on_device()

    def _launch_on_device(self):
        if self._builtin_token:
            self.model.run_into(self.logits, self.token, self.input_ids, self.state)
        else:
            self.model.run_into(self.logits, self.input_ids, self.state)
        if not self._builtin_token:
            self._greedy_token()

    def _replay(self):
        with self._device_context():
            if self.graph is None:
                self._launch()
            else:
                self.graph.replay()

    def append(self, token):
        self._require_open()
        if self._ragged is not None:
            self.prefill((token,))
            return
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        if self._host_staged:
            use_ping_pong = (
                self._alt_token is not None
                and self._token_value_on_device is not None
                and self._token_value_on_device == token
            )
            self._token_value_on_device = None
            if use_ping_pong:
                input_buf, output_buf = self.token, self._alt_token
                # Non-bank multi-bucket submission must see the original caller
                # so it can join its work back to the stream that samples the token.
                model_stream = (
                    getattr(self._host_decode, "_bank_stream", None)
                    if self.sampling.temperature == 0 and self._use_cuda_graph else None
                )
                with (torch.cuda.stream(model_stream) if model_stream is not None else nullcontext()):
                    if self._supports_token_value:
                        self.model.run_into(self.logits, output_buf, input_buf, self.state,
                                            capture_graph=self._use_cuda_graph, token_value=token)
                    else:
                        self.model.run_into(self.logits, output_buf, input_buf, self.state,
                                            capture_graph=self._use_cuda_graph)
                self.token, self._alt_token = output_buf, input_buf
            else:
                self.input_ids.fill_(token)
                if self._supports_token_value:
                    self.model.run_into(self.logits, self.token, self.input_ids, self.state,
                                        capture_graph=self._use_cuda_graph, token_value=token)
                else:
                    self.model.run_into(self.logits, self.token, self.input_ids, self.state,
                                        capture_graph=self._use_cuda_graph)
            self._history.append(token)
            self.length = self.state.length
            self._has_logits = True
            return
        self.input_ids.fill_(token)
        self._replay()
        self.length += 1
        self._has_logits = True

    def prefill(self, prompt_tokens):
        """Consume a suffix using the artifact's available token intervals."""
        if self.prefill_model is not None:
            self._prefill_chunks(prompt_tokens)
            return
        self._require_open()
        if self._host_staged:
            tokens = tuple(prompt_tokens)
            if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
                raise ValueError("Token ID is outside the artifact vocabulary")
            if self.length + len(tokens) > self.capacity:
                raise ValueError("Context capacity exhausted; reset the conversation")
            if not tokens:
                return
            prefill_into = getattr(self.model, "prefill_into", None)
            if callable(prefill_into) and len(tokens) >= 2:
                import inspect

                self._token_value_on_device = None
                if "capture_graph" in inspect.signature(prefill_into).parameters:
                    prefill_into(
                        self.logits, self.token, tokens, self.state,
                        capture_graph=self._use_cuda_graph,
                    )
                else:
                    prefill_into(self.logits, self.token, tokens, self.state)
                self._history.extend(tokens)
                self.length = self.state.length
                self._has_logits = True
                return
            for token in tokens:
                self.append(token)
            return
        if self._ragged is None:
            for token in prompt_tokens:
                self.append(token)
            return
        tokens = tuple(prompt_tokens)
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length + len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        if not tokens:
            return
        budget = self._ragged.max_batched_tokens
        for start in range(0, len(tokens), budget):
            chunk = tokens[start:start + budget]
            self.logits, greedy = self._ragged.run_single(chunk, self.length)
            self._history.extend(chunk)
            self.length += len(chunk)
        if greedy is None and self.sampling.temperature == 0:
            self._sampled_token.copy_(self.logits.argmax(dim=-1))
        self.token = self._sampled_token if greedy is None else greedy
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self._host_staged and self.sampling.temperature == 0:
            value = int(self.model.read_next_token(self.token, self.state))
            self._token_value_on_device = value
            return value
        if self.sampling.temperature != 0:
            self.token.copy_(sample_logits(self.logits, self.sampling, generator=self.generator))
        self._cpu_token.copy_(self.token, non_blocking=self.device.type == "cuda")
        self.synchronize()
        return int(self._cpu_token.item())

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Cannot rewind beyond the cached prefix")
        if self._host_staged:
            if length == self.length:
                self._has_logits = False
                return
            history = tuple(self._history[:length])
            self.reset()
            if history:
                self.prefill(history)
            self._has_logits = False
            return
        if self._ragged is None:
            self.state.seq_lens.fill_(length)
        elif self._ragged.recurrent and 0 < length < self.length:
            history = tuple(self._history[:length])
            self.reset()
            self.prefill(history)
        else:
            del self._history[length:]
        self.length = length
        self._has_logits = False

    def snapshot_prefix(self, *, speculative):
        target = self.model.snapshot_prefix(self.state)
        draft = self.speculative_session.drafter.snapshot_prefix() if speculative else None
        return target, draft

    def restore_prefix(self, snapshot, tokens, *, speculative):
        target, draft = snapshot
        if target.length != len(tokens) or speculative != (draft is not None):
            raise ValueError("Prefix checkpoint disagrees with the cached tokens or generation mode.")
        self.model.restore_prefix(self.state, target)
        if draft is not None:
            self.speculative_session.drafter.restore_prefix(draft)
        self.retain_speculative_prefix(tokens)

    def retain_speculative_prefix(self, tokens):
        if self.state.length != len(tokens):
            raise ValueError("Committed backend state does not match the retained prefix.")
        self._history[:] = tokens
        self.length = self.state.length
        self._token_value_on_device = None
        self._has_logits = False

    def reset(self):
        self._require_open()
        if self._host_staged:
            if self.speculative_session is None:
                self.model.reset_state(self.state, preserve_graphs=self._use_cuda_graph)
            else:
                self.speculative_session.reset(self.state, preserve_graphs=self._use_cuda_graph)
            self._history.clear()
            self._token_value_on_device = None
            self.length = 0
            self._has_logits = False
            return
        if self._ragged is not None:
            self._ragged.synchronize()
        self.state.kv_caches.zero_()
        if self._ragged is None:
            self.state.seq_lens.zero_()
            self.state.slot_mapping.zero_()
        else:
            self._history.clear()
        self.length = 0
        self._has_logits = False

    def synchronize(self):
        if self.device.type == "cuda":
            import torch
            torch.cuda.current_stream(self.device).synchronize()

    def info(self):
        import torch
        self._require_open()
        artifact = Path(self.model.artifact)
        serving_source = hashlib.sha256()
        for source in sorted(Path(__file__).parent.glob("*.py")):
            serving_source.update(source.name.encode())
            serving_source.update(source.read_bytes())
        manifest = self.model.manifest
        graph_active = self.graph is not None
        if self._host_staged:
            decode = self._host_decode
            small_t_id = getattr(self.model, "_small_t_bucket_id", None)
            small_t = self.model.bucket_runtime(small_t_id) if small_t_id and "buckets" in manifest else None
            graph_active = bool(self._use_cuda_graph and (
                getattr(decode, "captured_graph_count", 0)
                or getattr(decode, "_cuda_graphs", None)
                or getattr(small_t, "captured_graph_count", 0)
            ))
            manifest = decode.manifest
        elif self._ragged is not None and "buckets" in manifest:
            graph_active = any(self.model.bucket_runtime(bucket).captured_graph_count
                               for bucket in self.model.bucket_ids)
            manifest = self._ragged.binding.manifest
        if self.prefill_model is not None:
            prefill_kind = "compiled_chunk_scan"
        else:
            prefill_kind = "chunked_prefill" if self.supports_incremental_prefill else "compiled_token_scan"
        library = getattr(self.model, "_library_handle", None)
        return {
            "backend": "flagmega",
            "prefill": prefill_kind,
            "prefill_chunk_tokens": getattr(self, "prefill_chunk", None),
            "vllm": False,
            "execution_policy": getattr(library, "execution_policy", None),
            "artifact_worker_count": getattr(library, "worker_count", None),
            "runtime_worker_count": getattr(library, "selected_worker_count", None),
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "cuda_graph": graph_active,
            "capacity": self.capacity,
            "num_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "load_ms": self.load_ms,
            "prepare_ms": self.prepare_ms,
            "first_step_ms": getattr(self, "first_step_ms", None),
            "warmup_ms": getattr(self, "warmup_ms", None),
            "allocated_bytes": torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda"
            else None,
            # The generated source's filename depends on the codegen
            # backend (`generated_kernels.py` for Triton, `.cpp` for the
            # C++/FTT backend), so take it from the manifest's own codegen
            # descriptor rather than assuming one.
            "artifact_source_sha256": (
                hashlib.sha256((artifact / str(manifest["codegen"]["source"])).read_bytes()).hexdigest()
                if manifest.get("codegen", {}).get("source")
                and (artifact / str(manifest["codegen"]["source"])).is_file()
                else str(
                    manifest.get("codegen", {}).get("source_sha256")
                    or manifest.get("codegen", {}).get("library_sha256")
                    or manifest.get("artifact_semantic_hash")
                    or ""
                )
            ),
            "artifact_semantic_hash": manifest["semantic_hash"],
            "serving_source_sha256": serving_source.hexdigest(),
            "numerical_contract": self.model.ir_module.metadata.get("numerical_contract"),
            "resource": self.model.resource_report,
            "torch": torch.__version__,
        }

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            self.synchronize()
            self.speculative_session = None
            self.graph = None
            if self.prefill_model is not None:
                self.prefill_model.close()
            self.prefill_model = None
            self.model.close()
            self.state = self.input_ids = self.logits = self.token = self._cpu_token = None
            self._ragged = self._sampled_token = None
            self.generator = None
            self.closed = True


def _worker_team_artifact(artifact):
    manifest = json.loads((Path(artifact) / "artifact.json").read_text("utf-8"))
    return manifest.get("codegen", {}).get("cpu_execution", {}).get("execution_policy") == "cpu-worker/v1"
