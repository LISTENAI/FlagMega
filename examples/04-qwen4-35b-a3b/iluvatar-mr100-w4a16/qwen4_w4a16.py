# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 native W4A16 reference backend for FlagMega's TextGenerationEngine."""
from pathlib import Path

import torch

from flagmega.evaluator import TorchEvaluator, create_gdn_state, create_paged_attention_state
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.importer.models.qwen4_moe.ple_staging import PleHostTable
from flagmega.ir import verify_module
from flagmega.passes.core.shape_bucket import refine_shape_bucket


class NativeWeights:
    def __init__(self, checkpoint, device):
        self.source = checkpoint
        self.device = device
        self.bank = {}

    def resolve(self, node):
        key = node.attrs["key"]
        if key not in self.bank:
            info = self.source.tensor_info(key)
            if info.quant_type is None:
                value = self.source.load_tensor(key, device=self.device)
            else:
                span = self.source.tensor_byte_range(key)
                if span is None or span.quant_type != "Q4_0":
                    raise ValueError(f"Unsupported bank {key}")
                with span.path.open("rb") as stream:
                    stream.seek(span.offset)
                    buf = bytearray(span.nbytes)
                    if stream.readinto(buf) != span.nbytes:
                        raise OSError(f"Truncated tensor {key}")
                value = torch.frombuffer(buf, dtype=torch.uint8).view(info.physical_shape).to(self.device)
            self.bank[key] = value
        return self.bank[key]


class Qwen4W4Backend:
    """Execute imported FlagMega IR, retaining one set of packed weights and mutable states."""
    supports_prefix_reuse = False

    def __init__(self, checkpoint, *, device, capacity=8192, chunk=256):
        if not 2 <= chunk <= capacity:
            raise ValueError("Require 2 <= chunk <= capacity")
        self.device = torch.device(device)
        self.capacity, self.chunk = capacity, chunk
        self.importer = model = Qwen4MoeImporter(
            Path(checkpoint), buckets=(("decode", 1, 1), ("prefill", 2, chunk)),
            num_blocks=(capacity + 255) // 256,
        )
        if not model.w4a16:
            raise ValueError("Expected a Qwen4 W4A16 GGUF checkpoint")
        self.config = c = model.config
        self.vocab_size = c.vocab_size
        self.num_layers = c.num_hidden_layers
        if self.device.type == "cpu" and (self.num_layers != 2 or c.hidden_size != 256 or self.vocab_size != 256):
            raise ValueError("CPU execution is limited to the two-layer test fixture")
        module = model.import_module()
        self.graphs = [(s["ranges"]["tokens"], verify_module(refine_shape_bucket(module, bucket=s["id"])))
                       for s in module.metadata["shape_bucket"]["buckets"]]
        self.weights = NativeWeights(model.checkpoint, self.device)
        self.evaluator = TorchEvaluator(self.weights)
        self.tables = {i: PleHostTable(model.checkpoint, c, model.model_prefix, i) for i in model.ple_layers}
        self.reset()

    def reset(self):
        self.length = 0
        self.chunk_lengths = []
        self.history = [self.config.eos_token_id] * (self.config.ngram_size - 1)
        self.states = [
            create_gdn_state(self.importer.gdn_config, device=self.device),
            create_paged_attention_state(self.importer.paged_config, device=self.device),
            create_paged_attention_state(self.importer.index_config, device=self.device),
        ]
        self.conv = [torch.zeros(self.config.ple_history, self.config.hc_width,
                                 dtype=torch.bfloat16, device=self.device) for _ in self.tables]
        self.logits = None

    def rewind(self, length):
        if length != 0:
            raise ValueError("GDN requires replay to rewind a sequence")
        if self.length:
            self.reset()

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _step(self, tokens):
        graph = next(g for (low, high), g in self.graphs if low <= len(tokens) <= high)
        inputs = dict(input_ids=torch.tensor(tokens, dtype=torch.int32, device=self.device),
                      gated_delta_net_state=self.states[0], paged_attention_state=self.states[1],
                      qsa_index_state=self.states[2])
        history = self.history.copy()
        rows = {i: [] for i in self.tables}
        for token in tokens:
            for i, table in self.tables.items():
                rows[i].append(table.gather(token, history).clone())
            history = [*history[1:], token]
        for i, conv in zip(self.tables, self.conv, strict=True):
            inputs[f"ple_rows_{i}"] = torch.cat(rows[i]).to(self.device)
            inputs[f"ple_history_{i}"] = conv
        outputs = self.evaluator.run(graph, inputs)
        self.logits = outputs[0]
        self.states = outputs[2:5]
        self.conv = outputs[5:]
        self.history = history
        self.length += len(tokens)

    @torch.inference_mode()
    def _consume(self, tokens):
        if not tokens or self.length + len(tokens) > self.capacity:
            raise ValueError("Input length outside context")
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens):
            raise ValueError("Invalid token ID")
        for start in range(0, len(tokens), self.chunk):
            self._step(tokens[start:start + self.chunk])

    def prefill(self, tokens):
        self._consume(tokens)
        self.chunk_lengths = [min(len(tokens) - offset, self.chunk)
                              for offset in range(0, len(tokens), self.chunk)]

    def append(self, token):
        self._consume((token,))

    def sample(self):
        if self.logits is None or not torch.isfinite(self.logits).all():
            raise RuntimeError("Missing or non-finite logits")
        return int(self.logits[0].argmax())

    def close(self):
        for table in self.tables.values():
            table.close()
        self.weights.bank.clear()
