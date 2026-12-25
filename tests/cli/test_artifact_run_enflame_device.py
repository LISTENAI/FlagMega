# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh-process regression for ``flagmega artifact run --device gcu:0``.

The CLI deserializes its ``--input`` tensors before the runtime loader reaches
the HAL's ``prepare_process_environment``.  A fresh process therefore has to
initialize the GCU device (import torch_gcu) inside the CLI's device setup, or
``torch.load(..., map_location="gcu:0")`` fails before the artifact is opened.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]

_STUB_TORCH_GCU = """
import json
import os
from types import SimpleNamespace

import torch
import torch.serialization as serialization

with open(os.environ["FLAGMEGA_GCU_STUB_MARKER"], "w", encoding="utf-8") as handle:
    json.dump({"int64_env": os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64")}, handle)

_original_restore_location = serialization.default_restore_location


def _restore_gcu_as_cpu(storage, location):
    if isinstance(location, str) and location.startswith("gcu"):
        return _original_restore_location(storage, "cpu")
    return _original_restore_location(storage, location)


serialization.default_restore_location = _restore_gcu_as_cpu
torch.gcu = SimpleNamespace(device_count=lambda: 0)
"""

_HARNESS = """
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from flagmega import cli

record_path = Path(sys.argv[1])
record = {}


def fake_load_runtime(path, device=None):
    record["artifact"] = path
    record["device"] = device

    def run_cli_steps(inputs):
        record["inputs"] = [
            {"device": str(value.device), "values": value.tolist()} for value in inputs
        ]
        return inputs[0]

    def close(**kwargs):
        record["close"] = kwargs

    return SimpleNamespace(
        run_cli_steps=run_cli_steps,
        ir_module=SimpleNamespace(semantic_hash="test"),
        prepare_count=1,
        resource_report={},
        close=close,
    )


cli.load_runtime = fake_load_runtime
try:
    status = cli.main(sys.argv[2:])
finally:
    record_path.write_text(json.dumps(record), encoding="utf-8")
raise SystemExit(status)
"""


def test_fresh_process_artifact_run_initializes_gcu_before_loading_inputs(tmp_path):
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "torch_gcu.py").write_text(textwrap.dedent(_STUB_TORCH_GCU), encoding="utf-8")
    harness = tmp_path / "harness.py"
    harness.write_text(textwrap.dedent(_HARNESS), encoding="utf-8")

    source = tmp_path / "input.pt"
    torch.save(torch.tensor([7, 8], dtype=torch.int64), source)
    output = tmp_path / "output.pt"
    record_path = tmp_path / "record.json"
    marker = tmp_path / "stub-marker.json"

    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"RANK", "LOCAL_RANK", "TORCH_GCU_ENABLE_INT64_AND_UINT64"}
    }
    pythonpath = [str(stub_dir), os.environ.get("PYTHONPATH", "")]
    environment["PYTHONPATH"] = os.pathsep.join(path for path in pythonpath if path)
    # Keep a real torch_gcu installation from auto-loading at `import torch`;
    # only the CLI's own device setup may import the stub.
    environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    environment["FLAGMEGA_GCU_STUB_MARKER"] = str(marker)

    completed = subprocess.run(
        [
            sys.executable,
            str(harness),
            str(record_path),
            "artifact",
            "run",
            "stub-artifact",
            "--input",
            str(source),
            "--output",
            str(output),
            "--device",
            "gcu:0",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=environment,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["command"] == "artifact.run"
    assert result["device"] == "gcu:0"

    assert json.loads(marker.read_text(encoding="utf-8")) == {"int64_env": "1"}
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["device"] == "gcu:0"
    assert record["inputs"] == [{"device": "cpu", "values": [7, 8]}]
    assert record["close"] == {"synchronize": False}
    assert torch.load(output, weights_only=True).tolist() == [7, 8]
