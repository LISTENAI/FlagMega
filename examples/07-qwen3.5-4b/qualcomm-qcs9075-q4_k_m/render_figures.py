# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the Qualcomm QCS9075 Qwen3.5-4B decode latency comparison SVG from pinned raw JSON."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from flagmega.optimize.render.workspace import template_binding

EXAMPLE = Path(__file__).resolve().parent
REPO = EXAMPLE.parents[2]
FIGURES = EXAMPLE / "figures"
BENCHMARK_DIR = EXAMPLE / "benchmark"
DATA_PATH = BENCHMARK_DIR / "qwen3.5-qcs9075-replay.json"

FLAGMEGA_LABEL = "FlagMega 3c73cb7 (Hexagon v73)"
LLAMA_LABEL = "llama.cpp e8906e6 (HTP0-2)"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render(source_path: Path, output_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "flagmega.optimize.render.workspace", str(source_path), "--output", str(output_path)],
        check=True,
        cwd=REPO,
    )


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    provenance = [{"path": "../../benchmark/qwen3.5-qcs9075-replay.json", "sha256": sha256(DATA_PATH)}]
    for raw_name in ("lp-w4a16.json", "w4a16.json", "lp-w8a16.json", "w8a16.json"):
        raw_path = BENCHMARK_DIR / raw_name
        provenance.append({"path": f"../../benchmark/{raw_name}", "sha256": sha256(raw_path)})
    sources_dir = FIGURES / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("w4a16", "W4A16 (Q4_K_M; 62/64 match, first diff step 11)"),
        ("w8a16", "W8A16 (Q8_0; 63/64 match, first diff step 11)"),
    ]
    rows = []
    for key, scenario in scenarios:
        entry = data["results"][key]
        for label, side_key in ((FLAGMEGA_LABEL, "flagmega"), (LLAMA_LABEL, "llama_cpp")):
            side = entry[side_key]
            runs = [float(v) for v in side["decode_run_median_ms"]]
            rows.append({
                "scenario": scenario,
                "label": label,
                "value": round(float(side["decode_median_ms"]), 2),
                "low": round(min(runs), 2),
                "high": round(max(runs), 2),
                "status": "measured",
                "measurement_ids": [f"{side_key}-{key}-r1", f"{side_key}-{key}-r2", f"{side_key}-{key}-r3"],
            })

    source = {
        "schema_version": 1,
        "synthetic": False,
        "title": "Qwen3.5-4B decode latency on QCS9075 (Hexagon v73, lower is better)",
        "kind": "bar",
        "group_by": "scenario",
        "metric": "Median decode latency (lower is better)",
        "unit": "ms/token",
        "cohort": (
            "Qwen3.5-4B on Qualcomm QCS9075 (Hexagon v73, 64 steps, inputs_identical=True via benchmark.py "
            "replay on 2026-12-24 using FlagMega 3c73cb7 compiled artifacts and transport vs llama.cpp e8906e6 "
            "HTP0-2); W4A16 matches 62/64 outputs and W8A16 matches 63/64 outputs (both first diff at step 11)."
        ),
        "x_axis": "weight format (recorded 64-token input replay)",
        "uncertainty_method": "3 timed repeats after 1 warmup; bar = overall median ms/token, ticks = [min, max] run medians.",
        "provenance": provenance,
        "scenarios": [label for _, label in scenarios],
        "frameworks": [FLAGMEGA_LABEL, LLAMA_LABEL],
        "rows": rows,
        "template_binding": template_binding("backends"),
    }
    src_path = sources_dir / "qwen3.5-qcs9075-decode.json"
    src_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8", newline="\n")
    _render(src_path, FIGURES / "qwen3.5-qcs9075-decode.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
