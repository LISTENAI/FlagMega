# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from flagmega import cli


def test_compile_uses_opt_job_rdata_cache_unless_overridden(monkeypatch, tmp_path):
    shared = tmp_path / "shared" / "rdata-cache"
    monkeypatch.setenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", str(shared))
    parser = cli._parser()
    command = ("compile", "--model", "model", "--output", "build/artifact")
    checkpoint = object()

    assert cli._rdata_cache_dir(parser.parse_args(command), checkpoint) == shared
    assert cli._rdata_cache_dir(
        parser.parse_args((*command, "--rdata-cache-dir", "manual")), checkpoint,
    ) == Path("manual")
    assert cli._rdata_cache_dir(parser.parse_args((*command, "--no-rdata-cache")), checkpoint) is None
    assert cli._rdata_cache_dir(parser.parse_args(command), None) is None

    monkeypatch.setenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", "")
    assert cli._rdata_cache_dir(parser.parse_args(command), checkpoint) == Path("build/.flagmega-rdata-cache")
