#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit the executable's projection and host-table formats against a Basalt pack."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct


HEADER = struct.Struct("<8sIIQ40s")
SECTION = struct.Struct("<64sQQ32s16s")
HC_HEADER = struct.Struct("<8sII")
HC_ENTRY = struct.Struct("<128sIIIIQQ")


def read_basalt(path):
    with path.open("rb") as source:
        magic, version, count, _, _ = HEADER.unpack(source.read(HEADER.size))
        if (magic, version) != (b"BASALTMF", 2):
            raise ValueError("Expected a Basalt v2 pack.")
        sections = {}
        for _ in range(count):
            name, offset, size, _, _ = SECTION.unpack(source.read(SECTION.size))
            sections[name.rstrip(b"\0").decode()] = (offset, size)

        def read_section(name):
            offset, size = sections[name]
            source.seek(offset)
            return source.read(size)

        tensors = json.loads(read_section("meta"))["tensors"]
        expert_rows = [line.split() for line in read_section("experts.layout").decode().splitlines()
                       if line and not line.startswith("#")]
        offset, _ = sections["hc8"]
        source.seek(offset)
        magic, version, count = HC_HEADER.unpack(source.read(HC_HEADER.size))
        if (magic, version) != (b"BASALTH8", 1):
            raise ValueError("Expected a Basalt hc8 section.")
        hc8 = {}
        for _ in range(count):
            name, n, k, scales, _, _, size = HC_ENTRY.unpack(source.read(HC_ENTRY.size))
            name = name.rstrip(b"\0").decode()
            if name.startswith(("blk.", "output_hc_")):
                if scales != ((k // 32 + 7) // 8) * 8 or size != n * (k + 2 * scales):
                    raise ValueError(f"Invalid Basalt hc8 layout for {name}.")
                hc8[name] = {"type": "hc8", "shape": [k, n], "bytes": n * (k + 2 * (k // 32))}
    return tensors, hc8, expert_rows


def audit(artifact, basalt):
    manifest = json.loads((artifact / "artifact.json").read_text())
    metadata = manifest["metadata"]
    index = json.loads((artifact / manifest["rdata"]["index"]).read_text())
    tensors, hc8, experts = read_basalt(basalt)
    expected = {**tensors, **hc8}
    records = []
    discrepancies = []
    rdata = {}
    for entry in index["entries"]:
        key = re.sub(r"\.reshard\d+$", "", entry["key"])
        rdata[key] = entry

    def weight(key):
        return rdata.get(key, rdata.get("w_" + key.replace(".", "_"), {}))

    def record(name, fmt, actual, key):
        reference = expected.get(name, {})
        wanted = (reference.get("type"), reference.get("shape"), reference.get("bytes"))
        if (fmt, actual[0], actual[1]) != wanted:
            discrepancies.append({"tensor": name, "artifact": key, "expected": wanted, "actual": (fmt, *actual)})
        records.append({"tensor": name, "artifact": key, "format": fmt, "shape": actual[0], "bytes": actual[1]})

    def q6(key, names):
        value = weight(key + ".q6_k")
        dims = [expected[name]["shape"] for name in names]
        k = dims[0][0]
        total_n = sum(n for _, n in dims)
        total_size = sum(expected[name]["bytes"] for name in names)
        valid = (value.get("dtype") == "uint8" and value.get("shape") == [total_n, k // 256 * 210]
                 and value.get("nbytes") == total_size)
        for name, dim in zip(names, dims, strict=True):
            record(name, "Q6_K" if valid else "missing or malformed Q6_K",
                   (dim, expected[name]["bytes"]) if valid else (value.get("shape"), value.get("nbytes")), key)

    def int8(key, names, fmt):
        codes = weight(key + ".codes")
        scales = weight(key + ".scales")
        dims = [expected[name]["shape"] for name in names]
        k = dims[0][0]
        n = sum(rows for _, rows in dims)
        valid = (codes.get("dtype") == "uint8" and codes.get("shape") == [n, k]
                 and codes.get("nbytes") == n * k and scales.get("dtype") == "float16"
                 and scales.get("shape") == [n, k // 32] and scales.get("nbytes") == n * k // 16)
        for name, dim in zip(names, dims, strict=True):
            record(name, fmt if valid else f"missing or malformed {fmt}",
                   (dim, expected[name]["bytes"]) if valid else (codes.get("shape"), scales.get("shape")), key)

    def bf16(key, names):
        value = weight(key)
        dims = [expected[name]["shape"] for name in names]
        k = dims[0][0]
        n = sum(rows for _, rows in dims)
        valid = (value.get("dtype") == "bfloat16" and value.get("shape") == [n, k]
                 and value.get("nbytes") == n * k * 2)
        for name, dim in zip(names, dims, strict=True):
            record(name, "BF16" if valid else "missing or malformed BF16",
                   (dim, expected[name]["bytes"]) if valid else (value.get("shape"), value.get("nbytes")), key)

    for layer, kind in enumerate(metadata["layer_types"]):
        base = f'{metadata["model_prefix"]}layers.{layer}.'
        blk = f"blk.{layer}."
        if kind == "linear_attention":
            q6(base + "linear_attn.in_proj_qkvz.weight", [blk + name for name in ("attn_qkv.weight", "attn_gate.weight")])
            q6(base + "linear_attn.out_proj.weight", [blk + "ssm_out.weight"])
            combined = base + "linear_attn.in_proj_ba.weight"
            if weight(combined):
                bf16(combined, [blk + "ssm_beta.weight", blk + "ssm_alpha.weight"])
            else:
                bf16(base + "linear_attn.in_proj_a.weight", [blk + "ssm_alpha.weight"])
                bf16(base + "linear_attn.in_proj_b.weight", [blk + "ssm_beta.weight"])
        else:
            q6(base + "self_attn.qkv_proj.weight", [blk + f"attn_{part}.weight" for part in "qkv"])
            q6(base + "self_attn.o_proj.weight", [blk + "attn_output.weight"])
            bf16(base + "self_attn.indexer.index_qk_proj.weight", [blk + f"indexer.{part}_proj.weight" for part in "qk"])
        q6(base + "mlp.shared_expert.gate_up_proj.weight", [blk + f"ffn_{part}_shexp.weight" for part in ("gate", "up")])
        q6(base + "mlp.shared_expert.down_proj.weight", [blk + "ffn_down_shexp.weight"])
        bf16(base + "mlp.gate.weight", [blk + "ffn_gate_inp.weight"])
        bf16(base + "mlp.shared_expert_gate.weight", [blk + "ffn_gate_inp_shexp.weight"])
        for stem, site in (("attn", "attn"), ("mlp", "ffn")):
            projection = base + stem + "_hyper_connection.input_mix_weight_"
            int8(projection + "down_inject.weight", [blk + f"hc_{site}_{part}.weight" for part in ("down", "inject")], "hc8")
            int8(projection + "up.weight", [blk + f"hc_{site}_up.weight"], "hc8")
        if layer + 1 in metadata["ple_layer_ids"]:
            for part in ("key", "value"):
                bf16(base + f"ple.{part}_proj.weight", [blk + f"ple_{part}.weight"])

    for part in ("down", "up"):
        int8(f"{metadata['model_prefix']}hyper_connection_mixer.input_mix_weight_{part}.weight",
             [f"output_hc_{part}.weight"], "hc8")
    int8("lm_head.weight", ["output.weight"], "Q8_0")
    for name, table, spans, rows in (
        ("token_embd.weight", manifest["host_staging"]["token_embedding"],
         [manifest["host_staging"]["token_embedding"]], manifest["host_staging"]["vocab_size"]),
        ("per_layer_token_embd.weight", manifest["host_staging"]["tables"][0],
         manifest["host_staging"]["tables"][0]["shards"], manifest["host_staging"]["tables"][0]["shards"][-1]["row_end"]),
    ):
        row_bytes = table["row_bytes"]
        valid = table.get("encoding") == "q8_0" and table.get("block_size") == 32 and not row_bytes % 34
        paths = [manifest["host_staging"]["sources"][span["source"]]["path"] for span in spans]
        size = sum((artifact / path).stat().st_size for path in paths)
        record(name, "Q8_0" if valid else "missing or malformed Q8_0", ([row_bytes // 34 * 32, rows], size), paths)
    counts = Counter(row["format"] for row in records)
    for fmt in ("Q6_K", "hc8", "Q8_0"):
        missing = {name for name, entry in expected.items() if entry["type"] == fmt}
        missing.difference_update(row["tensor"] for row in records if row["format"] == fmt)
        if missing:
            discrepancies.append({"missing": sorted(missing), "format": fmt})

    layout = metadata["expert_bank"].get("nvfp4")
    if not layout or len(experts) != layout["num_layers"] or any(
        int(row[0]) != layer or row[1:3] != ["40", "40"] for layer, row in enumerate(experts)
    ):
        discrepancies.append({"experts": "NVFP4 expert bank and Basalt layout differ"})
    native_q6 = [record["symbol"] for record in manifest["codegen"]["program_sources"] if
                 re.search(r"^\s+_flagmega_q6_k_dp4a_q8_tile\(", (artifact / record["source"]).read_text(), re.M)]
    if sum(kernel["entry_symbol"] in native_q6 for kernel in manifest["codegen"]["kernels"]) != 160:
        discrepancies.append({"q6_k_dp4a": "Expected 160 launches of six prequantized Q6_K projection shapes."})
    for symbol in ("flagmega_main_program_2_int8_gemv_0", "flagmega_main_program_4_int8_gemv_0"):
        source = next((row["source"] for row in manifest["codegen"]["program_sources"] if row["symbol"] == symbol), "")
        if not source or "_flagmega_weight_only_int8_dot(" not in (artifact / source).read_text():
            discrepancies.append({"hc8_symbol": symbol, "reason": "Expected fused hc8 GEMV entry."})
    return {"artifact": str(artifact.resolve()), "basalt": str(basalt), "target": manifest["target"],
            "counts": counts, "format_mismatches": len(discrepancies), "discrepancies": discrepancies,
            "q6_k_program_symbols": native_q6, "nvfp4_experts": len(experts) * layout["num_experts"] if layout else 0,
            "tensors": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("basalt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.artifact, args.basalt)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: result[name] for name in ("counts", "format_mismatches", "discrepancies")}, indent=2))
    return int(bool(result["format_mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
