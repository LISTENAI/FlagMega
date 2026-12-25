# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from flagmega import cli
from flagmega.errors import IRSchemaError


def test_import_cli_passes_bucket_and_dynamic_token_bound(monkeypatch):

    def imported(path, **kwargs):
        assert path == "checkpoint"
        assert kwargs["buckets"] == [("2-65", 2, 65)] and kwargs["max_batched_tokens"] == 128
        raise RuntimeError("import reached")

    monkeypatch.setattr(cli, "import_model", imported)
    args = cli._parser().parse_args([
        "import", "--model", "checkpoint", "--full-model", "--buckets", "2-65", "--max-batched-tokens", "128", "--output",
        "out.py"
    ])
    with pytest.raises(RuntimeError, match="import reached"):
        cli._run(args)


@pytest.mark.parametrize("options", (
    ("--max-num-seqs", "2"),
    ("--max-batched-tokens", "1"),
    ("--fixed-tokens", "1"),
    ("--context-tokens", "4096"),
    ("--qsa-query-block", "3"),
))
def test_compile_input_cannot_override_saved_execution_contract(monkeypatch, options):
    module = SimpleNamespace(metadata={"shape_bucket": {"schema": "flagmega.shape-bucket/v2", "enable": False}})
    monkeypatch.setattr(cli, "load_module", lambda _: module)
    args = cli._parser().parse_args(["compile", "--input", "prefill.py", "--output", "artifact", *options])
    with pytest.raises(IRSchemaError, match="when importing the checkpoint"):
        cli._run(args)
