# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep the IR boundaries traversed by a job's artifact build."""

from __future__ import annotations

import errno
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from flagmega.artifacts.manifest import hash_file
from flagmega.diagnostics.paths import encode_file_component
from flagmega.errors import StageError
from flagmega.ir import IRModule, companion_suffix, emit_module
from flagmega.stages import get_stage, stage_names

SCHEMA = "flagmega.optimize.stage-ir/v1"
DEFAULT_STATES = frozenset({"distribution_candidates", "distributed", "bufferized_tir"})


class StageEvidence:
    def __init__(self, directory: Path, states: frozenset[str] | None, *, require_all: bool) -> None:
        self.directory = directory
        self.states = states
        self.require_all = require_all
        self.entries: dict[str, dict[str, str]] = {}
        self.pending: IRModule | None = None

    def record(self, module: IRModule) -> None:
        # Defer each write for one pass so the last boundary can reuse the
        # checkpoint the artifact writer emits for the same module.
        if self.pending is not None:
            self._write(self.pending)
        self.pending = module if self.states is None or module.stage in self.states else None

    def check_requested(self) -> None:
        if self.require_all and self.states is not None:
            seen = set(self.entries)
            if self.pending is not None:
                seen.add(self.pending.stage)
            missing = self.states - seen
            if missing:
                raise StageError(f"Compile did not reach requested stage boundaries: {', '.join(sorted(missing))}.")

    def _write(self, module: IRModule, *, final: Path | None = None) -> None:
        checkpoint = Path(encode_file_component(module.stage)) / "final.py"
        companion = checkpoint.with_suffix(companion_suffix(module))
        if final is None:
            emit_module(module, self.directory / checkpoint)
        else:
            (self.directory / checkpoint.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final, self.directory / checkpoint)
            shutil.copyfile(final.with_suffix(companion.suffix), self.directory / companion)
        self.entries[module.stage] = {
            "stage": module.stage,
            "dialect": module.dialect,
            "semantic_hash": module.semantic_hash,
            "checkpoint": checkpoint.as_posix(),
            "companion": companion.as_posix(),
        }

    def publish(self, artifact: Path, *, final_ir: Path | None = None) -> Path | None:
        if self.pending is not None:
            self._write(self.pending, final=final_ir or artifact / "ir" / "final.py")
        if not self.entries:
            return None
        digest = hash_file(artifact / "artifact.json")
        payload = {"schema": SCHEMA, "artifact_sha256": digest, "stages": list(self.entries.values())}
        (self.directory / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        staging = self.directory.parent
        destination = staging.parent / "ir"
        if not destination.exists() and not destination.is_symlink():
            try:
                return self.directory.rename(destination) / "manifest.json"
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
        # A job can build several artifacts, or rebuild one with more evidence.
        # Keep every completed capture available, including with concurrent builds.
        suffix = staging.name.removeprefix(".stage-ir-")
        return self.directory.rename(destination.with_name(f"ir-{digest[:12]}-{suffix}")) / "manifest.json"


@contextmanager
def capture(selection: str | None, *, executable: bool) -> Iterator[StageEvidence | None]:
    job_directory = os.environ.get("FLAGMEGA_JOB_DIR")
    if selection == "none" or (selection is None and (not executable or not job_directory)):
        yield None
        return
    if not job_directory:
        raise StageError("--dump-stages requires a dispatched job (FLAGMEGA_JOB_DIR).")
    job = Path(job_directory).resolve()
    if not job.is_dir() or job.parent.name != "jobs" or job.parent.parent.name != "optimize":
        raise StageError("FLAGMEGA_JOB_DIR must be an existing directory under optimize/jobs.")

    states = DEFAULT_STATES
    require_all = selection not in (None, "all")
    if selection == "all":
        states = None
    elif require_all:
        outputs = {name: get_stage(name).output_stage for name in stage_names()}
        boundaries = {"imported", *outputs.values()}
        states = frozenset(outputs.get(item.strip(), item.strip()) for item in selection.split(","))
        if unknown := states - boundaries:
            raise StageError(f"Unknown stage dump boundaries: {', '.join(repr(item) for item in sorted(unknown))}.")

    with tempfile.TemporaryDirectory(prefix=".stage-ir-", dir=job) as directory:
        yield StageEvidence(Path(directory) / "ir", states, require_all=require_all)


def find_manifest(jobs_directory: Path, artifact_sha256: str) -> Path | None:
    """Find the most complete capture of this artifact among the run's jobs."""
    matches = []
    paths = (*jobs_directory.glob("*/ir/manifest.json"),
             *jobs_directory.glob(f"*/ir-{artifact_sha256[:12]}-*/manifest.json"))
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(document, dict) and document.get("schema") == SCHEMA
                and document.get("artifact_sha256") == artifact_sha256
                and isinstance(document.get("stages"), list)):
            matches.append((len(document["stages"]), path))
    best = max(matches, default=None)
    return best[1] if best is not None else None
