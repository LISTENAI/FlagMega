# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from flagmega.analyze.ttgir import collect_ttgir_evidence, triton_target
from flagmega.errors import ArtifactError


def test_ascend_reports_no_ttgir_support_before_reading_dumps(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text(json.dumps({"target": "ascend-910", "status": "executable"}))

    assert triton_target("ascend-910") == "npu"
    with pytest.raises(ArtifactError, match="TTGIR evidence is unavailable"):
        collect_ttgir_evidence(artifact, tmp_path / "missing-dumps")
