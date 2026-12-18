# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ModelOpt Qwen4 quantization declarations and raw expert tensor ranges."""

import json
import struct
from collections.abc import Mapping
from pathlib import Path

from flagmega.errors import ImporterError

EXPERT_FORMAT = {"quant_algo": "NVFP4", "group_size": 16}


def ranked_resident_experts(path, num_layers, num_experts, count, *, preserve_rank=False):
    """Select the global top slots from a binary v1 expert frequency profile."""
    header = struct.Struct("<5I")
    record = struct.Struct("<HH")
    try:
        raw = Path(path).read_bytes()
        version, layers, experts, slots, entries = header.unpack_from(raw)
        records_end = header.size + entries * record.size
        if ((version, layers, experts, slots) != (1, num_layers, num_experts, num_layers * num_experts)
                or entries > slots or len(raw) < records_end):
            raise ValueError("header or size does not match the expected expert profile")
        ranked = list(record.iter_unpack(memoryview(raw)[header.size:records_end]))
        seen = set(ranked)
        if len(seen) != entries or any(layer >= layers or expert >= experts for layer, expert in ranked):
            raise ValueError("expert profile contains duplicate or out-of-range slots")
        # Shipped profiles may append a dense inverse rank table.
        if len(raw) != records_end:
            rank_entry = struct.Struct("<I")
            if (entries != slots or len(raw) != records_end + slots * rank_entry.size
                    or any(rank_entry.unpack_from(raw, records_end + (layer * experts + expert) * rank_entry.size)[0]
                           != rank for rank, (layer, expert) in enumerate(ranked))):
                raise ValueError("expert profile has an invalid inverse rank table")
    except (OSError, ValueError, struct.error) as error:
        raise ImporterError(f"Invalid Qwen4 expert profile at {path}: {error}.") from error
    if entries < count:
        ranked.extend((layer, expert) for layer in range(layers) for expert in range(experts)
                      if (layer, expert) not in seen)
    resident = [[] for _ in range(layers)]
    for layer, expert in ranked[:count]:
        resident[layer].append(expert)
    return tuple(tuple(row if preserve_rank else sorted(row)) for row in resident)


def quantized_layers(checkpoint):
    root = getattr(checkpoint, "root", None)
    if root is None:
        return {}
    path = root / "hf_quant_config.json"
    if not path.is_file():
        return {}
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        quantization = config["quantization"]
        if (config["producer"]["name"].lower() != "modelopt"
                or quantization["quant_algo"] != "MIXED_PRECISION"):
            raise ValueError("expected ModelOpt MIXED_PRECISION")
        layers = quantization["quantized_layers"]
        if not isinstance(layers, Mapping) or not layers:
            raise ValueError("expected a quantized layer map")
        return layers
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ImporterError(f"Invalid Qwen4 ModelOpt configuration at {path}: {error}.") from error


def validate_quantization(checkpoint, config, prefix):
    layers = quantized_layers(checkpoint)
    if not layers:
        return False
    experts = {f"{prefix}layers.{i}.mlp.experts" for i in range(config.num_hidden_layers)}
    tables = {f"{prefix}layers.{i - 1}.ple.ple_embedding.ngram_embedding" for i in config.ple_layer_ids}
    if (not experts <= layers.keys() or layers.keys() - experts - tables
            or any(layers[name] != EXPERT_FORMAT for name in experts)
            or any(layers[name] != {"quant_algo": "FP8"} for name in tables & layers.keys())):
        raise ImporterError("Qwen4 ModelOpt requires group-16 NVFP4 experts in every layer and optional FP8 PLE.")
    return True

from flagmega.io.modelopt_ranges import expert_ranges as expert_ranges
