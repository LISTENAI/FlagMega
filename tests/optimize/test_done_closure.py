# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for DONE-phase closure: final profile, clean figure publishing, and curated artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import flagmega.cli as cli
from flagmega.optimize import artifacts as artifacts_mod
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import figures as figures_mod
from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import StateError, TaskError

from .conftest import FAKE_DIGEST, record_profile_job


def _make_exec_artifact(directory: Path, *, tag: str = "v1") -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "flagmega.artifact/v2",
        "flagmega_artifact_version": 2,
        "target": "nvidia-sm120",
        "tag": tag,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (directory / "artifact.json").write_bytes(manifest_bytes)
    (directory / "generated_kernels.py").write_text(
        f"# generated kernels ({tag})\nFLAGMEGA_KERNEL_PROGRAMS = []\n",
        encoding="utf-8",
    )
    (directory / "ir").mkdir(parents=True, exist_ok=True)
    (directory / "ir" / "final.script").write_text(
        f"// FlagMega bufferized_tir stage=bufferized_tir semantic_hash={'a' * 64}\n",
        encoding="utf-8",
    )
    (directory / "assets").mkdir(parents=True, exist_ok=True)
    (directory / "assets" / "rdata.bin").write_bytes(b"\x00" * 64)
    return directory, hashlib.sha256(manifest_bytes).hexdigest()


def test_done_phase_accepts_final_best_profile_and_gates_closure(harness, capsys) -> None:
    """When the closing S2 loop produces a new winning artifact, DONE requires its profile,
    published lightweight artifacts, and a fresh report with clean single-snapshot figures."""

    h = harness(goal={"target": 44.0}, stop={"target_metric": 44.0})
    art2, sha2 = _make_exec_artifact(h.work / ".local_builds" / "g002", tag="g002")

    h.baseline()
    h.sota_e2e()
    h.begin()

    # S1 loop produces FAKE_DIGEST (h.work / "artifact").
    h.loop(value=38.0)
    h.close("s1_pass")
    art1, sha1 = h.work / "artifact", FAKE_DIGEST

    # S2 loop profiles art1 (sha1) at entry, then ships art2 (sha2) and hits target -> DONE.
    h.start()
    h.profile(hotspots=["k_mlp"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    h.plan([h.plan_kernel("k_mlp", no_sota=True)])
    h.advance("KERNEL_LOOPS")
    h.kernel_result("k_mlp", 0.5)
    h.kernel_trace("k_mlp")
    h.advance("INTEGRATE")
    h.apply({
        "type": "record_artifact",
        "generalization": {"ok": True, "summary": "ok"},
        "architecture": {"ok": True, "summary": "ok"},
        "path": str(art2),
        "artifact_sha256": sha2,
        "verify_exit_code": 0,
        "verified": True,
    })
    h.analysis(artifact_sha256=sha2)
    h.advance("VERIFY_MEASURE")
    h.candidate(45.0, artifact_sha256=sha2)
    h.advance("DECIDE")
    h.close("s2_done")

    assert h.state["phase"] == "DONE"
    assert h.state["measurements"]["best"]["artifact_sha256"] == sha2
    assert h.state["profile"]["artifact_sha256"] == sha1

    # Simulate pre-existing stale artifacts/ and stale figures/ from an earlier run.
    (h.work / "artifacts").mkdir(parents=True, exist_ok=True)
    (h.work / "artifacts" / ".gitkeep").write_text("", encoding="utf-8")
    (h.work / "figures" / "snapshots").mkdir(parents=True, exist_ok=True)
    (h.work / "figures" / "snapshots" / "state-deadbeef0000.json").write_text("{}", encoding="utf-8")
    (h.work / "figures" / "stale-old-kernel.svg").write_text("<svg/>", encoding="utf-8")

    # 1. Brief and done gate immediately point out that final_profile is stale.
    assert "opt profile capture" in brief_mod.build(h.work)["next"]
    done_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert done_gate["pass"] is False
    assert next(c for c in done_gate["checks"] if c["id"] == "final_profile")["ok"] is False

    # Profiling the wrong (non-best) artifact in DONE is refused.
    bad_job, bad_prof = record_profile_job(h.work, artifact=art1, digest=sha1)
    with pytest.raises(StateError, match="current best artifact"):
        state_mod.apply_event(
            h.work,
            {"type": "record_profile", "profile": json.loads(bad_prof.read_text()), "path": str(bad_prof), "job": bad_job},
        )

    # 2. Recording the final best artifact's profile in DONE succeeds via CLI.
    good_job, good_prof = record_profile_job(h.work, artifact=art2, digest=sha2)
    assert cli.main(["opt", "profile", "--work-dir", str(h.work), "--file", str(good_prof), "--job", good_job]) == 0
    capsys.readouterr()

    # 3. Brief now prompts to publish lightweight artifacts into artifacts/.
    assert "opt artifact publish" in brief_mod.build(h.work)["next"]
    assert cli.main(["opt", "artifact", "publish", "--work-dir", str(h.work), "--json"]) == 0
    pub_art = json.loads(capsys.readouterr().out)
    assert pub_art["artifact_sha256"] == sha2
    assert not (h.work / "artifacts" / ".gitkeep").exists()
    assert not list((h.work / "artifacts").rglob("*.bin"))
    assert (h.work / "artifacts" / "generated" / "generated_kernels.py").is_file()
    assert (h.work / "artifacts" / "ir" / "bufferized_tir" / "final.script").is_file()
    assert artifacts_mod.verify_published(h.work / "artifacts", expected_best_sha256=sha2) == []

    # 4. Brief now prompts for the report. A report embedding a nonexistent figure is refused.
    assert "opt report" in brief_mod.build(h.work)["next"]
    readme = h.work / "README.md"
    readme.write_text("# Report\n\n![broken](./figures/does-not-exist.svg)\n", encoding="utf-8")
    assert cli.main(["opt", "report", "--work-dir", str(h.work), "--file", str(readme)]) == 40
    assert "does-not-exist" in capsys.readouterr().err

    # 5. A valid report embedding all 4 top-level charts succeeds, cleans stale snapshots/SVGs,
    # and passes `opt gate --stage done` with zero waivers.
    readme.write_text(
        "# Report\n\n"
        "![history](./figures/history.svg)\n"
        "![comparison](./figures/comparison.svg)\n"
        "![operators](./figures/operator-latency.svg)\n"
        "![trace](./figures/graph-trace.svg)\n",
        encoding="utf-8",
    )
    assert cli.main(["opt", "report", "--work-dir", str(h.work), "--file", str(readme), "--json"]) == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["verdict"] == "target_met"

    # Stale snapshot and stale SVG are gone; exactly 1 snapshot remains.
    snapshots = list((h.work / "figures" / "snapshots").glob("state-*.json"))
    assert len(snapshots) == 1
    assert snapshots[0].name != "state-deadbeef0000.json"
    assert not (h.work / "figures" / "stale-old-kernel.svg").exists()
    for fig_name in ("history", "comparison", "operator-latency", "graph-trace"):
        assert (h.work / "figures" / f"{fig_name}.svg").is_file()
        figures_mod.validate_source(h.work / "figures" / "sources" / f"{fig_name}.json")

    assert brief_mod.build(h.work)["next"] == "done; no further action"
    final_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert final_gate["pass"] is True, final_gate["summary"]
    assert final_gate["waived"] is False
    check_ids = {c["id"]: c["ok"] for c in final_gate["checks"]}
    assert check_ids == {
        "s2_gate": True,
        "final_profile": True,
        "report": True,
        "published_artifacts": True,
    }

    # 6. Editing README.md after `opt report` causes `gate --stage done` and `brief` to catch the drift.
    readme.write_text(readme.read_text(encoding="utf-8") + "\nextra unrecorded line\n", encoding="utf-8")
    drifted_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert drifted_gate["pass"] is False
    assert "changed since" in next(c for c in drifted_gate["checks"] if c["id"] == "report")["detail"]
    assert "opt report" in brief_mod.build(h.work)["next"]
    assert FAKE_DIGEST


def test_done_phase_accepts_best_profile_when_top_is_within_noise_band(harness, capsys) -> None:
    h = harness(
        goal={"target": 100.0},
        stop={"target_metric": 100.0},
        budgets={"noise_pct": 2.0, "max_big_loops": 3},
    )
    art1, sha1 = h.work / "artifact", FAKE_DIGEST
    art2, sha2 = _make_exec_artifact(h.work / ".local_builds" / "g002", tag="g002")
    art3, sha3 = _make_exec_artifact(h.work / ".local_builds" / "g003", tag="g003")

    h.baseline()
    h.sota_e2e()
    h.begin()
    h.loop(value=38.0)
    h.close("s1_pass")

    def run_s2_loop(source, build, kernel, value, outcome):
        profile_art, profile_sha = source
        artifact, digest = build
        h.start()
        h.profile(hotspots=[kernel], artifact_path=str(profile_art), artifact_sha256=profile_sha)
        h.advance("GRAPH_PLAN")
        h.analysis(artifact_sha256=profile_sha)
        h.plan([h.plan_kernel(kernel, no_sota=True)])
        h.advance("KERNEL_LOOPS")
        h.kernel_result(kernel, 0.5)
        h.integrate()
        h.apply({
            "type": "record_artifact",
            "generalization": {"ok": True, "summary": "ok"},
            "architecture": {"ok": True, "summary": "ok"},
            "path": str(artifact),
            "artifact_sha256": digest,
            "verify_exit_code": 0,
            "verified": True,
        })
        h.analysis(artifact_sha256=digest)
        h.advance("VERIFY_MEASURE")
        h.candidate(value, artifact_sha256=digest)
        h.advance("DECIDE")
        h.close(outcome)

    run_s2_loop((art1, sha1), (art2, sha2), "k_mlp", 45.0, "continue")
    stale_profile = h.state["profile"]
    run_s2_loop((art2, sha2), (art3, sha3), "k_proj", 45.4, "s2_budget")

    assert h.state["phase"] == "DONE"
    assert h.state["measurements"]["best"]["artifact_sha256"] == sha2
    assert h.state["measurements"]["top"]["artifact_sha256"] == sha3

    # Restore the earlier loop-start profile to simulate stale final evidence.
    h.state["profile"] = stale_profile
    state_mod._save_state(h.work, h.state)
    done_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    final_profile = next(c for c in done_gate["checks"] if c["id"] == "final_profile")
    assert final_profile["ok"] is False
    assert f"final best artifact {sha2[:12]}" in final_profile["detail"]

    best_job, best_prof = record_profile_job(h.work, artifact=art2, digest=sha2)
    status = cli.main(["opt", "profile", "--work-dir", str(h.work), "--file", str(best_prof), "--job", best_job])
    assert status == 0, capsys.readouterr().err
    done_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert next(c for c in done_gate["checks"] if c["id"] == "final_profile")["ok"] is True


def test_artifact_publish_supports_multi_entry_subdirs_and_refuses_clutter(tmp_path, capsys) -> None:
    """``flagmega opt artifact publish --subdir`` coexists cleanly with root entries and rejects .bin leaks."""

    work = tmp_path / "work"
    work.mkdir()
    # Minimal initialized task so `--work-dir` resolves.
    assert cli.main(["opt", "init", "--work-dir", str(work)]) == 0
    capsys.readouterr()

    decode_art, decode_sha = _make_exec_artifact(tmp_path / "builds" / "decode_t1", tag="decode_t1")
    mtp_art, mtp_sha = _make_exec_artifact(tmp_path / "builds" / "verify_t6", tag="verify_t6")

    assert cli.main([
        "opt", "artifact", "publish", "--work-dir", str(work),
        "--artifact", str(decode_art), "--json",
    ]) == 0
    capsys.readouterr()

    assert cli.main([
        "opt", "artifact", "publish", "--work-dir", str(work),
        "--artifact", str(mtp_art), "--subdir", "mtp/verify_t6", "--json",
    ]) == 0
    capsys.readouterr()

    published = json.loads((work / "artifacts" / "published.json").read_text(encoding="utf-8"))
    assert set(published["entries"]) == {".", "mtp/verify_t6"}
    assert published["entries"]["."]["artifact_sha256"] == decode_sha
    assert published["entries"]["mtp/verify_t6"]["artifact_sha256"] == mtp_sha
    assert artifacts_mod.verify_published(work / "artifacts", expected_best_sha256=mtp_sha) == []

    # Dropping a stray .bin file into artifacts/ is flagged by verify_published.
    (work / "artifacts" / "leaked.bin").write_bytes(b"123")
    problems = artifacts_mod.verify_published(work / "artifacts", expected_best_sha256=mtp_sha)
    assert any("leaked.bin" in p for p in problems)


def test_artifact_publish_links_superseded_digest_without_replacing_current_digest(tmp_path, capsys):
    prior, historical_digest = _make_exec_artifact(tmp_path / "measured", tag="measured")
    artifact, actual_digest = _make_exec_artifact(tmp_path / "rebuilt", tag="rebuilt")
    kernels = (prior / "generated_kernels.py").read_bytes()
    (artifact / "generated_kernels.py").write_bytes(kernels)
    bundle = tmp_path / "published"
    artifacts_mod.publish(tmp_path, artifact=prior, output=bundle)
    args = [
        "opt", "artifact", "publish", "--work-dir", str(tmp_path),
        "--artifact", str(artifact), "--output", str(bundle), "--json",
        "--supersedes-artifact-sha256",
    ]
    assert cli.main([*args, historical_digest]) == 0
    capsys.readouterr()
    manifest = bundle / "published.json"
    original = manifest.read_bytes()
    published = json.loads(original)
    entry = published["entries"]["."]
    assert entry["artifact_sha256"] == actual_digest
    assert entry["supersedes_artifact_sha256"] == historical_digest
    problems = artifacts_mod.verify_published(bundle, expected_best_sha256=historical_digest)
    assert any("missing final best artifact" in problem for problem in problems)
    assert artifacts_mod.verify_published(bundle, expected_best_sha256=actual_digest) == []
    assert entry["supersedes_kernels_sha256"] == hashlib.sha256(kernels).hexdigest()
    for digest in (actual_digest, historical_digest):
        assert artifacts_mod.verify_published(
            bundle, expected_best_sha256=digest, allow_superseded=True,
        ) == []

    # A republish can carry forward the same verified historical digest.
    assert cli.main([*args, historical_digest]) == 0
    capsys.readouterr()
    assert manifest.read_bytes() == original

    invalid_digest = historical_digest.upper()
    assert cli.main([*args, invalid_digest]) != 0
    assert "64 lowercase hexadecimal" in capsys.readouterr().out
    assert manifest.read_bytes() == original

    entry["supersedes_artifact_sha256"] = invalid_digest
    manifest.write_text(json.dumps(published), encoding="utf-8")
    problems = artifacts_mod.verify_published(
        bundle, expected_best_sha256=invalid_digest, allow_superseded=True,
    )
    assert any("invalid supersedes_artifact_sha256" in problem for problem in problems)
    assert any("missing final best artifact" in problem for problem in problems)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("changed_kernels", "kernel source"),
        ("wrong_digest", "prior publication digest"),
        ("tampered_export", "kernel source"),
        ("unverified_history", "kernel source"),
    ],
)
def test_artifact_publish_rejects_unverified_supersession(tmp_path, failure, message):
    prior, measured_digest = _make_exec_artifact(tmp_path / "measured", tag="measured")
    artifact, _ = _make_exec_artifact(tmp_path / "rebuilt", tag="rebuilt")
    bundle = tmp_path / "published"
    artifacts_mod.publish(tmp_path, artifact=prior, output=bundle)

    manifest = bundle / "published.json"
    kernels_path = bundle / "generated" / "generated_kernels.py"
    kernels = (prior / "generated_kernels.py").read_bytes()
    if failure == "wrong_digest":
        measured_digest = "ab" * 32
    elif failure == "tampered_export":
        kernels_path.write_bytes(b"# changed on disk\n")
    elif failure == "unverified_history":
        published = json.loads(manifest.read_bytes())
        entry = published["entries"]["."]
        measured_digest = "ab" * 32
        entry["supersedes_artifact_sha256"] = measured_digest
        manifest.write_text(json.dumps(published), encoding="utf-8")
    if failure != "changed_kernels":
        (artifact / "generated_kernels.py").write_bytes(kernels)

    original = manifest.read_bytes()
    original_kernels = kernels_path.read_bytes()
    with pytest.raises(TaskError, match=message):
        artifacts_mod.publish(
            tmp_path, artifact=artifact, output=bundle, supersedes_artifact_sha256=measured_digest,
        )
    assert manifest.read_bytes() == original
    assert kernels_path.read_bytes() == original_kernels


@pytest.mark.parametrize("provenance_hash", [None, "ab" * 32])
def test_verify_published_rejects_supersession_without_matching_kernel_hash(tmp_path, provenance_hash):
    artifact, _ = _make_exec_artifact(tmp_path / "rebuilt")
    bundle = tmp_path / "published"
    artifacts_mod.publish(tmp_path, artifact=artifact, output=bundle)
    manifest = bundle / "published.json"
    published = json.loads(manifest.read_bytes())
    entry = published["entries"]["."]
    historical_digest = "cd" * 32
    entry["supersedes_artifact_sha256"] = historical_digest
    if provenance_hash is not None:
        entry["supersedes_kernels_sha256"] = provenance_hash
    manifest.write_text(json.dumps(published), encoding="utf-8")

    problems = artifacts_mod.verify_published(
        bundle, expected_best_sha256=historical_digest, allow_superseded=True,
    )
    assert any("supersedes_kernels_sha256" in problem for problem in problems)
    assert any("missing final best artifact" in problem for problem in problems)


def test_publish_and_verify_multi_bucket_v3_artifact(tmp_path):
    artifact = tmp_path / "v3-art"
    (artifact / "programs").mkdir(parents=True)
    (artifact / "buckets" / "decode" / "ir").mkdir(parents=True)
    (artifact / "buckets" / "prefill" / "ir").mkdir(parents=True)
    (artifact / "programs" / "prefill_main.py").write_text("# prefill kernels\n", encoding="utf-8")
    (artifact / "buckets" / "decode" / "ir" / "final.script").write_text("// decode tir\n", encoding="utf-8")
    (artifact / "buckets" / "prefill" / "ir" / "final.script").write_text("// prefill tir\n", encoding="utf-8")
    manifest = {
        "schema": "flagmega.artifact/v3",
        "status": "executable",
        "target": "nvidia-sm120",
        "anchor_bucket_id": "prefill",
        "buckets": [
            {
                "id": "decode",
                "final_text": "buckets/decode/ir/final.script",
                "codegen": {"source": "programs/decode_main.py"},
            },
            {
                "id": "prefill",
                "final_text": "buckets/prefill/ir/final.script",
                "codegen": {"source": "programs/prefill_main.py"},
            },
        ],
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (artifact / "artifact.json").write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()

    bundle = tmp_path / "published"
    result = artifacts_mod.publish(tmp_path, artifact=artifact, output=bundle)

    assert result["artifact_sha256"] == digest
    assert "generated/generated_kernels.py" in result["files"]
    assert "ir/bufferized_tir/final.script" in result["files"]
    assert "ir/buckets/decode/bufferized_tir/final.script" in result["files"]
    assert "ir/buckets/prefill/bufferized_tir/final.script" in result["files"]
    assert artifacts_mod.verify_published(bundle, expected_best_sha256=digest) == []


def test_publish_multi_bucket_v3_cpp_artifact(tmp_path, monkeypatch):
    artifact = tmp_path / "v3-cpp-art"
    (artifact / "programs").mkdir(parents=True)
    (artifact / "buckets" / "decode" / "ir").mkdir(parents=True)
    (artifact / "buckets" / "prefill" / "ir").mkdir(parents=True)
    cpp_bytes = b"// verified prefill C++ source\n"
    (artifact / "programs" / "prefill_main.cpp").write_bytes(cpp_bytes)
    (artifact / "buckets" / "decode" / "ir" / "final.script").write_text("// decode tir\n", encoding="utf-8")
    (artifact / "buckets" / "prefill" / "ir" / "final.script").write_text("// prefill tir\n", encoding="utf-8")
    cpp_sha = hashlib.sha256(cpp_bytes).hexdigest()
    manifest = {
        "schema": "flagmega.artifact/v3",
        "status": "executable",
        "codegen_backend": "cpp",
        "target": "spacemit-k3",
        "anchor_bucket_id": "prefill",
        "sections": [],
        "buckets": [
            {
                "id": "decode",
                "final_text": "buckets/decode/ir/final.script",
                "sections": [],
            },
            {
                "id": "prefill",
                "final_text": "buckets/prefill/ir/final.script",
                "sections": [
                    {"name": "codegen.source", "path": "programs/prefill_main.cpp", "sha256": cpp_sha},
                ],
            },
        ],
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (artifact / "artifact.json").write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()

    monkeypatch.setattr(artifacts_mod.fm, "load_artifact", lambda path, backend=None: (manifest, None))
    bundle = tmp_path / "published"
    result = artifacts_mod.publish(tmp_path, artifact=artifact, output=bundle)

    assert result["artifact_sha256"] == digest
    assert "generated/generated_kernels.cpp" in result["files"]
    assert (bundle / "generated" / "generated_kernels.cpp").read_bytes() == cpp_bytes
    assert artifacts_mod.verify_published(bundle, expected_best_sha256=digest) == []

