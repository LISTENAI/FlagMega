#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the documentation site and check that its portal and Atlas pages were emitted."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def missing_pages(output: Path) -> list[str]:
    sys.path.insert(0, str(ROOT / "src"))
    from flagmega.query import build_codebase_graph, load_example_catalog

    pages = [
        "models/index.html", "vendors/index.html", "vendors/matrix/index.html",
        *(f"models/{entry['id']}/index.html" for entry in load_example_catalog(ROOT)),
        "index.html", "design/index.html", "atlas/index.html", "atlas/radar/index.html",
        *(f"atlas/subsystems/{key}/index.html" for key in build_codebase_graph(ROOT).subsystems),
    ]
    return [page for page in pages if not (output / page).is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Treat MkDocs warnings as errors.")
    parser.add_argument("--output", type=Path, default=ROOT / "site", help="Site output directory (default: site).")
    args = parser.parse_args()
    output = args.output.resolve()

    env = os.environ.copy()
    paths = [str(ROOT / "src")]
    if existing := env.get("PYTHONPATH"):
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["NO_MKDOCS_2_WARNING"] = "1"
    command = [sys.executable, "-m", "mkdocs", "build", "-f", str(ROOT / "mkdocs.yml"), "-d", str(output)]
    if args.strict:
        command.append("--strict")
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if result.returncode:
        return result.returncode

    if missing := missing_pages(output):
        print(f"Missing site pages in {output}: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
