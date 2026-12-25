# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the historical llama-bench round summaries shipped with this example."""

import hashlib
import json
from io import StringIO
from pathlib import Path

import matplotlib
from matplotlib import pyplot as plt

FIGURES = Path(__file__).resolve().parents[1] / "figures"


def main():
    raw = (FIGURES / "benchmark-summary.json").read_bytes()
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    matplotlib.rcParams.update({"svg.hashsalt": digest, "svg.fonttype": "none"})
    fig, axes = plt.subplots(ncols=2, figsize=(10, 3.5), layout="constrained")
    fig.suptitle("Historical Qwen4-35B-A3B Q4_0 on Radxa Orion O6N")
    for ax, (workload, results) in zip(axes, data["results"].items(), strict=True):
        ax.scatter(results["resident_pool"], [2] * 3, color="#176b86")
        ax.scatter(results["chunked_ab"], [1] * 3, color="#176b86")
        ax.errorbar(
            results["llama_cpp_reported"], 0, xerr=results.get("llama_cpp_reported_dispersion"),
            fmt="D", color="#6b472a", capsize=4,
        )
        ax.set_yticks([0, 1, 2], ["llama.cpp reported", "FlagMega chunked A/B", "FlagMega resident pool"])
        ax.set_title(workload)
        ax.set_xlabel("Tokens/s")
        ax.set_xlim(left=0)
        ax.set_ylim(-0.45, 2.45)
        ax.grid(axis="x", alpha=0.25)
    output = StringIO()
    fig.savefig(output, format="svg", metadata={
        "Date": None,
        "Source": data["source"],
        "Description": f"{data['source_type']} Summary SHA-256 {digest}",
    })
    svg = "\n".join(line.rstrip() for line in output.getvalue().splitlines()) + "\n"
    (FIGURES / "comparison.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
