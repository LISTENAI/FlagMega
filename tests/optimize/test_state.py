# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The run state machine: stage order, attempts, verification, and stopping."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import DecisionRequired, StateError, TaskError

from .conftest import FAKE_DIGEST, KERNEL_BOUNDARY, make_measurement, record_profile_job


def to_kernel_loops(harness, *, kernel: str = "k", no_sota: bool = False):
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.to_kernel_loops([h.plan_kernel(kernel, no_sota=no_sota)])
    return h


def to_decide(harness, *, value: float = 38.0, **overrides):
    h = harness(**overrides)
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.loop(kernel="k", value=value)
    return h


# ---------------------------------------------------------------------------
# persistence


def test_ensure_state_bootstraps_once(harness) -> None:
    h = harness()
    state = state_mod.ensure_state(h.work, now=h.at(5))
    assert state["schema"] == state_mod.STATE_SCHEMA
    assert state["revision"] == 0
    assert state["created_at"] == h.at(0)
    assert state["phase"] == "BASELINE"

    events = state_mod.read_events(h.work)
    assert [record["event"]["type"] for record in events] == ["task_frozen"]
    assert events[0]["revision"] == 0
    assert events[0]["event"]["sha256"] == state["task_sha256"]


def test_apply_event_increments_revision_and_appends(harness) -> None:
    h = harness()
    h.baseline(hours=1)

    events = state_mod.read_events(h.work)
    assert [record["revision"] for record in events] == list(range(len(events)))
    assert events[-1]["event"]["type"] == "record_measurement"
    assert h.state["revision"] == len(events) - 1

    saved = json.loads(state_mod.state_path(h.work).read_text(encoding="utf-8"))
    assert saved["revision"] == h.state["revision"]
    assert saved["measurements"]["baseline"]["value"] == 20.0


def test_unicode_line_separators_round_trip_through_the_event_log(harness) -> None:
    """A note keeps U+2028/U+2029; they are not JSONL record separators."""

    h = harness()
    note = "first line second line third line"
    h.baseline(note=note)
    state = state_mod.load_state(h.work)
    assert state["measurements"]["baseline"]["note"] == note


def test_a_stale_snapshot_is_repaired_from_the_event_log(harness) -> None:
    """The event is the source of truth: a crash before the snapshot write loses nothing."""

    h = harness()
    stale = state_mod.state_path(h.work).read_text(encoding="utf-8")
    h.baseline()
    state_mod.state_path(h.work).write_text(stale, encoding="utf-8")

    state = state_mod.load_state(h.work)
    assert state["revision"] == h.state["revision"]
    assert state["measurements"]["baseline"]["id"] == "baseline-1"

    before = state["revision"]
    h.begin()
    assert h.state["revision"] == before + 1
    records = state_mod.read_events(h.work)
    assert [record["revision"] for record in records] == list(range(len(records)))


def test_a_gap_in_the_event_log_is_an_error(harness) -> None:
    h = harness()
    h.baseline()
    path = state_mod.events_path(h.work)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[1]["revision"] = 5
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    state_mod.state_path(h.work).write_text(
        json.dumps({**h.state, "revision": 0}), encoding="utf-8"
    )
    with pytest.raises(StateError, match="skips from revision 0 to 5"):
        state_mod.load_state(h.work)


def test_frozen_contract_change_is_refused(harness, manifest) -> None:
    h = harness()
    h.baseline()
    document = manifest(goal={"target": 99.0}, stop={"target_metric": 99.0})
    task_mod.task_path(h.work).write_text(yaml.safe_dump(document), encoding="utf-8")
    task_mod.freeze_task(h.work)

    with pytest.raises(StateError, match="frozen task contract changed"):
        h.apply({"type": "start_stage1"})


def test_freeze_contract_refuses_to_change_a_live_run(harness, manifest) -> None:
    h = harness()
    h.baseline()
    frozen_before = task_mod.frozen_path(h.work).read_text(encoding="utf-8")

    # Re-freezing the same contract is a no-op.
    assert state_mod.freeze_contract(h.work)["task"] == "demo"

    document = manifest(goal={"target": 99.0}, stop={"target_metric": 99.0})
    task_mod.task_path(h.work).write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(TaskError, match="would change it"):
        state_mod.freeze_contract(h.work)
    assert task_mod.frozen_path(h.work).read_text(encoding="utf-8") == frozen_before


# ---------------------------------------------------------------------------
# measurements


def test_measurement_validation(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="at least 2 runs"):
        h.baseline(runs=[20.0])
    with pytest.raises(StateError, match="task unit"):
        h.baseline(unit="tok/s")
    with pytest.raises(StateError, match="task metric"):
        h.baseline(metric="latency_ms")
    with pytest.raises(StateError, match="unknown key"):
        h.baseline(bogus=1)
    with pytest.raises(StateError, match="unknown key"):
        h.baseline(loop="g001")
    with pytest.raises(StateError, match="finite number"):
        h.baseline(value="fast")
    with pytest.raises(StateError, match="non-empty"):
        h.baseline(hardware="")
    with pytest.raises(StateError, match="higher or lower"):
        h.baseline(direction="sideways")
    with pytest.raises(StateError, match="must match the task direction"):
        h.baseline(direction="lower")


def test_the_value_is_the_statistic_of_the_runs(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="not the median of its runs"):
        h.baseline(value=20.0, runs=[20.0, 20.1])

    measurement = make_measurement(kind="baseline", id="baseline-1", runs=[19.0, 21.0, 20.5])
    del measurement["value"]
    measurement["job"] = h.job(measurement["runs"])
    h.apply({"type": "record_measurement", "measurement": measurement})
    assert h.state["measurements"]["baseline"]["value"] == 20.5
    assert h.state["measurements"]["baseline"]["statistic"] == "median"


def test_a_verified_measurement_must_cite_the_job_that_produced_it(harness) -> None:
    h = harness()
    measurement = make_measurement(kind="baseline", id="baseline-1", value=20.0)
    with pytest.raises(StateError, match="must cite the job"):
        h.apply({"type": "record_measurement", "measurement": measurement})

    measurement["job"] = "j-never-dispatched"
    with pytest.raises(StateError, match="which was never recorded"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_verified_measurement_cannot_cite_a_failed_job(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j-failed", "action": "command", "job_file": "jobs/j-failed"})
    h.apply({"type": "job_finished", "job_id": "j-failed", "status": "failed", "exit_code": 1})

    measurement = make_measurement(kind="baseline", id="baseline-1", value=20.0, job="j-failed")
    with pytest.raises(StateError, match="ended as 'failed'"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_the_measurement_runs_must_match_the_jobs_runs_json(harness) -> None:
    """A number typed in is refused when the job recorded different runs."""

    h = harness()
    job = h.job([20.0, 20.2])
    measurement = make_measurement(kind="baseline", id="baseline-1", runs=[20.0, 20.1])
    del measurement["value"]
    measurement["job"] = job
    with pytest.raises(StateError, match="run 2 is 20.2, not 20.1"):
        h.apply({"type": "record_measurement", "measurement": measurement})

    measurement["runs"] = [20.0, 20.2]
    state = h.apply({"type": "record_measurement", "measurement": measurement})
    assert state["measurements"]["baseline"]["value"] == pytest.approx(20.1)


def test_a_verified_measurement_records_the_jobs_raw_timings(harness) -> None:
    """The state keeps the per-run times the throughput figures derive from."""

    h = harness()
    h.baseline(value=20.0, runs_ms=[49.5, 50.0, 50.5])
    baseline = state_mod.load_state(h.work)["measurements"]["baseline"]
    assert baseline["runs_ms"] == [49.5, 50.0, 50.5]


def test_the_jobs_timings_must_be_one_positive_time_per_run(harness) -> None:
    h = harness()
    job = h.job([20.0, 20.1, 20.2], runs_ms=[50.0, 50.1])
    measurement = make_measurement(
        kind="baseline", id="baseline-1", value=20.1, runs=[20.0, 20.1, 20.2], job=job
    )
    with pytest.raises(StateError, match="runs_ms must list one timing"):
        h.apply({"type": "record_measurement", "measurement": measurement})

    job = h.job([20.0, 20.1, 20.2], runs_ms=[50.0, 0.0, 50.2])
    measurement["job"] = job
    with pytest.raises(StateError, match="runs_ms\\[2\\] must be a positive finite number"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_timing_evidence_is_attached_from_the_job_when_the_state_lacks_it(harness) -> None:
    """A measurement recorded before timings were kept still gets them from its job."""

    h = harness()
    h.baseline(value=20.0, runs_ms=[49.0, 50.0, 51.0])
    state = state_mod.load_state(h.work)
    state["measurements"]["baseline"].pop("runs_ms")
    state_mod.attach_timing_evidence(state)
    assert state["measurements"]["baseline"]["runs_ms"] == [49.0, 50.0, 51.0]


def test_a_job_without_timings_leaves_the_evidence_absent(harness) -> None:
    h = harness()
    h.baseline(value=20.0, timed=False)
    state = state_mod.load_state(h.work)
    assert "runs_ms" not in state["measurements"]["baseline"]
    state_mod.attach_timing_evidence(state)
    assert "runs_ms" not in state["measurements"]["baseline"]


def test_a_kernel_measurement_cannot_contradict_the_jobs_numerics(harness) -> None:
    h = to_kernel_loops(harness)
    h.attempt("k")
    job = h.job([0.9, 0.91], numerics="fail")
    measurement = make_measurement(
        kind="kernel_result",
        id="k-r1",
        kernel="k",
        metric="latency_ms",
        unit="ms",
        direction="lower",
        boundary=KERNEL_BOUNDARY,
        value=0.905,
        runs=[0.9, 0.91],
        numerics="pass",
        job=job,
    )
    with pytest.raises(StateError, match="reported numerics 'fail'"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_measurement_needs_the_worker_receipt(harness) -> None:
    h = harness()
    job = h.job([20.0, 20.1])
    (h.work / ".local" / "optimize" / "jobs" / job / "done.json").unlink()

    measurement = make_measurement(kind="baseline", id="baseline-1", value=20.0, job=job)
    with pytest.raises(StateError, match="worker receipt is missing"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_measurement_needs_the_worker_runs_file(harness) -> None:
    h = harness()
    job = h.job([20.0, 20.1])
    (h.work / ".local" / "optimize" / "jobs" / job / "runs.json").unlink()

    measurement = make_measurement(kind="baseline", id="baseline-1", value=20.0, job=job)
    with pytest.raises(StateError, match="recorded no runs.json"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_kernel_measurement_needs_the_jobs_numerical_verdict(harness) -> None:
    h = to_kernel_loops(harness)
    h.attempt("k")
    job = h.job([0.9, 0.91])  # result.json carries no numerical verdict

    measurement = make_measurement(
        kind="kernel_result",
        id="k-r1",
        kernel="k",
        metric="latency_ms",
        unit="ms",
        direction="lower",
        boundary=KERNEL_BOUNDARY,
        value=0.905,
        runs=[0.9, 0.91],
        numerics="pass",
        job=job,
    )
    with pytest.raises(StateError, match="no numerical verdict"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_job_must_belong_to_the_loop_it_proves(tmp_path) -> None:
    """A job from the previous big loop cannot prove this loop's kernel."""

    directory = tmp_path / "job"
    directory.mkdir()
    measurement = make_measurement(
        kind="kernel_result",
        id="k-r1",
        kernel="k",
        metric="latency_ms",
        unit="ms",
        direction="lower",
        boundary=KERNEL_BOUNDARY,
        value=0.9,
        job="j1",
    )
    (directory / "runs.json").write_text(json.dumps({"runs": measurement["runs"]}), encoding="utf-8")
    (directory / "result.json").write_text(
        json.dumps({"status": "succeeded", "numerics": measurement["numerics"]}), encoding="utf-8"
    )
    (directory / "done.json").write_text(
        json.dumps(
            {
                "schema": "flagmega.optimize.job.done/v1",
                "job_id": "j1",
                "status": "succeeded",
                "exit_code": 0,
            }
        ),
        encoding="utf-8",
    )
    state = {
        "policy": {
            "metric": "tokens_per_s",
            "unit": "tokens/s",
            "boundary": KERNEL_BOUNDARY,
            "direction": "higher",
        },
        "jobs": {"j1": {"status": "succeeded", "job_file": str(directory), "loop": "g001"}},
        "loop": {"id": "g002"},
        "kernels": {},
    }
    with pytest.raises(StateError, match="dispatched in loop 'g001', not in loop 'g002'"):
        state_mod.normalize_measurement(state, measurement)


def test_a_measurement_of_an_archived_kernel_can_still_be_disputed(harness) -> None:
    """The archive keeps every figure's measurements addressable."""

    h = harness(goal={"target": 60.0}, stop={"target_metric": 60.0})
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.loop(kernel="k_attn", value=38.0)
    h.close("s1_pass")
    h.loop(kernel="k_mlp", value=38.3, hours=1)
    assert "k_attn" in h.state["kernel_archive"]

    h.apply(
        {
            "type": "verify_measurement",
            "id": "k_attn-result-1",
            "status": "disputed",
            "note": "the card was shared with another process",
        }
    )
    result = h.state["kernel_archive"]["k_attn"]["results"][0]
    assert result["status"] == "disputed"
    assert result["note"] == "the card was shared with another process"


def test_an_archived_measurement_id_stays_reserved(harness) -> None:
    """A later plan cannot reuse an id a pinned figure still cites."""

    h = harness(goal={"target": 60.0}, stop={"target_metric": 60.0})
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.loop(kernel="k_attn", value=38.0)
    h.close("s1_pass")
    h.loop(kernel="k_mlp", value=38.3, hours=1)
    h.close("continue", hours=1)
    h.to_kernel_loops([h.plan_kernel("k3")])

    with pytest.raises(StateError, match="already recorded"):
        h.kernel_result("k3", 0.5, id="k_attn-result-1")


def test_a_mean_statistic_is_honoured(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="statistic must be one of"):
        h.baseline(statistic="max", runs=[19.0, 21.0])
    h.baseline(statistic="mean", value=20.0, runs=[19.0, 21.0])
    assert h.state["measurements"]["baseline"]["value"] == 20.0


def test_end_to_end_measurements_use_the_task_boundary(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="does not match the task boundary"):
        h.baseline(boundary="prefill + decode, 512 tokens")


def test_measurement_ids_are_unique_across_the_run(harness) -> None:
    h = harness()
    h.baseline()
    with pytest.raises(StateError, match="already recorded"):
        h.sota_e2e(id="baseline-1")


def test_per_operator_measurements_state_their_direction(harness) -> None:
    h = to_kernel_loops(harness)
    h.attempt("k")
    measurement = make_measurement(
        id="k-r1", kind="kernel_result", kernel="k", metric="latency_ms", unit="ms",
        boundary=KERNEL_BOUNDARY, value=0.9,
    )
    with pytest.raises(StateError, match="must state its direction"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_a_baseline_with_failed_numerics_cannot_pass_the_gate(harness) -> None:
    h = harness()
    h.baseline(numerics="fail")
    with pytest.raises(StateError, match="baseline gate failed"):
        h.begin()


def test_baseline_and_sota_phases(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    with pytest.raises(StateError, match="before stage 1 starts"):
        h.baseline(id="baseline-2")
    h.sota_e2e()
    assert h.state["measurements"]["sota_e2e"]["value"] == 40.0


# ---------------------------------------------------------------------------
# stage order


def test_stage1_requires_a_passing_baseline_gate(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="baseline gate failed"):
        h.begin()

    h.baseline()
    h.begin()
    assert h.state["phase"] == "S1"
    assert h.state["gates"]["s0"]["pass"] is True

    with pytest.raises(StateError, match="BASELINE"):
        h.begin()


def test_loop_requires_an_active_stage_and_reports_its_id(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    assert h.state["loop"]["id"] == "g001"
    assert h.state["loop"]["baseline_best"] == 20.0
    assert h.state["stage"] == "PROFILE"
    assert h.state["budget"]["big_loops"] == 1
    assert h.state["budget"]["s1_loops"] == 1
    assert h.state["budget"]["stage1_started_at"] == h.at(0)

    with pytest.raises(StateError, match="already active"):
        h.start()


def test_stage_order_is_enforced(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    with pytest.raises(StateError, match="only legal next stage is GRAPH_PLAN"):
        h.advance("KERNEL_LOOPS")
    with pytest.raises(StateError, match="record profile results"):
        h.advance("GRAPH_PLAN")

    h.profile()
    h.advance("GRAPH_PLAN")
    with pytest.raises(StateError, match="record a plan"):
        h.advance("KERNEL_LOOPS")


# ---------------------------------------------------------------------------
# profiling evidence


def to_profile(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    return h


def _record_profile(h, job_id: str, path):
    document = json.loads(path.read_text(encoding="utf-8"))
    return h.apply(
        {"type": "record_profile", "profile": document, "path": str(path), "job": job_id}
    )


def test_best_artifact_prefers_the_best_scoring_measurement() -> None:
    good = "a" * 64
    worse = "b" * 64
    state = {
        "measurements": {"top": {"artifact_sha256": good}},
        "artifacts": {
            "loops": {
                "g001": {"artifact_sha256": good, "verified": True},
                "g002": {"artifact_sha256": worse, "verified": True},
            },
        },
    }

    assert state_mod.best_artifact_digest(state) == good


def test_best_artifact_falls_back_to_latest_when_unmeasured() -> None:
    good = "a" * 64
    worse = "b" * 64
    state = {
        "measurements": {},
        "artifacts": {
            "loops": {
                "g001": {"artifact_sha256": good, "verified": True},
                "g002": {"artifact_sha256": worse, "verified": True},
            },
        },
    }

    assert state_mod.best_artifact_digest(state) == worse


def test_best_artifact_falls_back_to_baseline() -> None:
    baseline = "c" * 64
    state = {
        "measurements": {"baseline": {"artifact_sha256": baseline}},
        "artifacts": {"loops": {}},
    }

    assert state_mod.best_artifact_digest(state) == baseline


def test_a_profile_must_cite_a_recorded_job(harness) -> None:
    h = to_profile(harness)
    _, path = record_profile_job(h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["job"]["id"] = "job-unknown"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(StateError, match="job 'job-unknown', which was never recorded"):
        _record_profile(h, "job-unknown", path)


def test_a_profile_job_must_belong_to_the_current_loop(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    outside = h.job([1.0, 1.0])
    h.start()
    _, path = record_profile_job(
        h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST, job_id=outside
    )
    with pytest.raises(StateError, match="dispatched in loop"):
        _record_profile(h, outside, path)


def test_a_profile_must_live_inside_the_capture_job(harness) -> None:
    h = to_profile(harness)
    job_id, path = record_profile_job(h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST)
    elsewhere = h.work / "profile.json"
    elsewhere.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(StateError, match="inside job"):
        _record_profile(h, job_id, elsewhere)


def test_a_profile_must_describe_the_artifact_to_ship(harness) -> None:
    h = to_profile(harness)
    job_id, path = record_profile_job(h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["artifact"]["sha256"] = "a" * 64
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(StateError, match="current best artifact"):
        _record_profile(h, job_id, path)


def test_a_profile_is_refused_when_the_artifact_changed_after_capture(harness) -> None:
    h = to_profile(harness)
    job_id, path = record_profile_job(h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST)
    (h.work / "artifact" / "artifact.json").write_bytes(b"rebuilt")
    with pytest.raises(StateError, match="changed since capture"):
        _record_profile(h, job_id, path)


def test_a_profile_must_run_on_the_task_device(harness) -> None:
    h = to_profile(harness)
    job_id, path = record_profile_job(
        h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST, device="AMD Instinct MI300"
    )
    with pytest.raises(StateError, match="task device"):
        _record_profile(h, job_id, path)


def test_a_profile_must_not_distort_the_workload(harness) -> None:
    h = to_profile(harness)
    job_id, path = record_profile_job(
        h.work, artifact=h.work / "artifact", digest=FAKE_DIGEST, overhead_pct=250.0
    )
    with pytest.raises(StateError, match="slowed the workload"):
        _record_profile(h, job_id, path)


# ---------------------------------------------------------------------------
# plans


def to_graph_plan(harness, hotspots=("k",)):
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile(hotspots=list(hotspots))
    h.advance("GRAPH_PLAN")
    h.analysis()
    return h


def test_plan_validation(harness) -> None:
    h = to_graph_plan(harness)

    with pytest.raises(StateError, match="non-empty list"):
        h.plan([])
    with pytest.raises(StateError, match="duplicate kernel id"):
        h.plan([h.plan_kernel("k"), h.plan_kernel("k")])
    with pytest.raises(StateError, match="pin a SOTA measurement"):
        h.plan([{"id": "k"}])
    with pytest.raises(StateError, match="unknown key"):
        entry = h.plan_kernel("k")
        entry["bogus"] = 1
        h.plan([entry])
    with pytest.raises(StateError, match="sota names"):
        entry = h.plan_kernel("k")
        entry["sota"]["kernel"] = "other"
        h.plan([entry])
    with pytest.raises(StateError, match="SOTA must be verified"):
        entry = h.plan_kernel("k")
        entry["sota"]["status"] = "provisional"
        h.plan([entry])
    with pytest.raises(StateError, match="sota_per_op"):
        entry = h.plan_kernel("k")
        entry["sota"]["kind"] = "kernel_result"
        entry["sota"]["numerics"] = "pass"
        h.plan([entry])

    h.plan([h.plan_kernel("k")])
    assert h.state["kernels"]["k"]["status"] == "open"
    h.advance("KERNEL_LOOPS")


def test_a_kernel_cannot_both_pin_a_sota_and_claim_no_sota(harness) -> None:
    h = to_graph_plan(harness)
    entry = h.plan_kernel("k")
    entry["no_sota"] = True
    entry["no_sota_reason"] = "none found"
    with pytest.raises(StateError, match="cannot both pin a SOTA and claim no_sota"):
        h.plan([entry])


def test_no_sota_needs_a_reason(harness) -> None:
    h = to_graph_plan(harness)
    entry = h.plan_kernel("k", no_sota=True)
    del entry["no_sota_reason"]
    with pytest.raises(StateError, match="no_sota needs no_sota_reason"):
        h.plan([entry])

    entry = h.plan_kernel("k")
    entry["no_sota_reason"] = "stray"
    with pytest.raises(StateError, match="only valid with no_sota"):
        h.plan([entry])

    h.plan([h.plan_kernel("k", no_sota=True)])
    assert h.state["kernels"]["k"]["status"] == "no_sota"
    assert "searched vllm" in h.state["kernels"]["k"]["no_sota_reason"]


def test_the_plan_must_account_for_every_profiled_hotspot(harness) -> None:
    h = to_graph_plan(harness, hotspots=("attn", "rope", "lm_head"))
    with pytest.raises(StateError, match="does not cover profiled hotspot\\(s\\) lm_head, rope"):
        h.plan([h.plan_kernel("attn")])
    with pytest.raises(StateError, match="unplanned"):
        h.plan([h.plan_kernel("attn")], unplanned={"rope": ""})

    h.plan(
        [h.plan_kernel("attn", covers=["rope"])],
        unplanned={"lm_head": "GEMM already at the cuBLAS roofline"},
    )
    assert h.state["kernels"]["attn"]["covers"] == ["rope"]


def test_a_per_op_sota_can_be_pinned_after_the_plan(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.loop(kernel="k", value=38.0)
    h.close("s1_pass")

    h.start()
    h.profile(hotspots=["fresh"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    h.plan([{"id": "fresh", "spec": "s2"}])  # S2 plans may omit a SOTA
    assert h.state["kernels"]["fresh"]["sota"] is None
    sota = h.plan_kernel("fresh")["sota"]
    sota["job"] = h.job(sota["runs"])
    h.apply({"type": "record_measurement", "measurement": sota})
    assert h.state["kernels"]["fresh"]["sota"]["value"] == 1.0
    with pytest.raises(StateError, match="already has a SOTA"):
        h.apply({"type": "record_measurement", "measurement": {**sota, "id": "sota-again"}})


# ---------------------------------------------------------------------------
# small loops


def test_no_sota_kernel_accepts_an_attempt_and_a_result(harness) -> None:
    h = to_kernel_loops(harness, no_sota=True)
    row = gates.kernel_row(h.state, "k", h.state["kernels"]["k"], "s2")
    assert not row["ok"]

    h.attempt("k")
    h.kernel_result("k", 0.9, attempt=False, id="k-result")

    record = h.state["kernels"]["k"]
    assert record["attempts"] == 1
    (result,) = record["results"]
    assert result["id"] == "k-result"
    assert result["attempt"] == 1
    assert record["best"] == record["latest"] == result

    row = gates.kernel_row(h.state, "k", record, "s1")
    assert row["status"] == "no_sota"
    assert row["ok"]
    row = gates.kernel_row(h.state, "k", record, "s2")
    assert row["status"] == "measured"
    assert row["ok"]


def test_no_sota_kernel_attempts_respect_the_limit(harness) -> None:
    h = to_kernel_loops(harness, no_sota=True)
    limit = gates.policy_of(h.state)["max_attempts_per_kernel"]
    for _ in range(limit):
        h.attempt("k")
    with pytest.raises(StateError, match=f"used all {limit} attempts"):
        h.attempt("k")


def test_attempts_are_capped_per_kernel_per_loop(harness) -> None:
    h = to_kernel_loops(harness)
    for _ in range(4):
        h.attempt("k")
    with pytest.raises(StateError, match="used all 4 attempts"):
        h.attempt("k")
    with pytest.raises(StateError, match="not part of the current plan"):
        h.attempt("nope")

    h.kernel_result("k", 0.9)
    assert h.state["kernels"]["k"]["results"][-1]["attempt"] == 4
    with pytest.raises(StateError, match="already qualified"):
        h.attempt("k")


def test_a_kernel_result_needs_an_open_attempt(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="start an attempt for kernel 'k' first"):
        h.kernel_result("k", 0.9, attempt=False)
    h.attempt("k")
    h.kernel_result("k", 0.9, attempt=False)
    assert h.state["kernels"]["k"]["results"][-1]["attempt"] == 1


def test_kernel_results_gate_the_integrate_stage(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="not part of the current plan"):
        h.kernel_result("nope", 1.0, attempt=False)

    h.kernel_result("k", 1.1)
    assert h.state["kernels"]["k"]["status"] == "open"
    with pytest.raises(StateError, match="kernels are not ready"):
        h.advance("INTEGRATE")

    h.kernel_result("k", 0.9)
    assert h.state["kernels"]["k"]["status"] == "qualified"
    h.integrate()

    with pytest.raises(StateError, match="verified artifact for this loop"):
        h.advance("VERIFY_MEASURE")
    h.artifact(verified=False)
    with pytest.raises(StateError, match="verified artifact for this loop"):
        h.advance("VERIFY_MEASURE")

    h.artifact()
    h.advance("VERIFY_MEASURE")
    with pytest.raises(StateError, match="at least one verified candidate"):
        h.advance("DECIDE")
    h.candidate(30.0, status="provisional")
    with pytest.raises(StateError, match="at least one verified candidate"):
        h.advance("DECIDE")
    h.candidate(38.0)
    h.advance("DECIDE")


def test_a_replan_returns_to_graph_plan(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="reason"):
        h.apply({"type": "replan"})
    h.apply({"type": "replan", "reason": "attention needs a split-k variant"})
    assert h.state["stage"] == "GRAPH_PLAN"
    assert h.state["plan"] is None
    assert h.state["loop"]["replans"] == 1
    h.plan([h.plan_kernel("k")])
    h.advance("KERNEL_LOOPS")


def test_disputing_the_kernel_winner_falls_back_to_the_runner_up(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.98, id="k-a")
    h.kernel_result("k", 0.80, id="k-b")
    assert h.state["kernels"]["k"]["best"]["id"] == "k-b"

    h.apply({"type": "verify_measurement", "id": "k-b", "status": "disputed", "note": "L2 was warm"})
    assert h.state["kernels"]["k"]["best"]["id"] == "k-a"
    assert h.state["kernels"]["k"]["status"] == "qualified"


def test_kernel_results_from_another_device_do_not_count(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.5, hardware="NVIDIA H800")
    row = gates.kernel_rows(h.state)[0]
    assert row["ok"] is False
    assert "not the task device" in row["detail"]


# ---------------------------------------------------------------------------
# integrate and measure


def test_an_artifact_is_recorded_at_the_integrate_stage(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="INTEGRATE"):
        h.artifact()

    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    record = h.state["artifacts"]["loops"][h.state["loop"]["id"]]
    assert record["artifact_sha256"] == FAKE_DIGEST
    assert record["verified"] is True
    assert record["verify_exit_code"] == 0


def test_an_artifact_record_carries_a_digest_and_a_verify_receipt(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.9)
    h.integrate()
    base = {
        "type": "record_artifact", "path": "artifact", "artifact_sha256": FAKE_DIGEST,
        "generalization": {"ok": True, "summary": "ok"}, "architecture": {"ok": True, "summary": "ok"},
    }
    with pytest.raises(StateError, match="sha256 of artifact.json"):
        h.apply({**base, "artifact_sha256": "abc", "verify_exit_code": 0, "verified": True})
    with pytest.raises(StateError, match="exit code of `flagmega artifact verify`"):
        h.apply({**base, "verified": True})
    with pytest.raises(StateError, match="must match the verify exit code"):
        h.apply({**base, "verify_exit_code": 50, "verified": True})
    with pytest.raises(StateError, match="must match the verify exit code"):
        h.apply({**base, "verify_exit_code": 0, "verified": False})


def test_candidates_are_measured_against_the_loop_artifact(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="VERIFY_MEASURE"):
        h.candidate(30.0)

    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    other = "0" * 64
    with pytest.raises(StateError, match="different artifact"):
        h.candidate(30.0, artifact_sha256=other)
    h.candidate(30.0)
    candidate = h.state["measurements"]["candidates"][-1]
    assert candidate["artifact_sha256"] == FAKE_DIGEST
    assert candidate["loop"] == "g001"


def test_candidate_measurements_need_numerics(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="numerics"):
        h.candidate(30.0, numerics=None)


def test_best_moves_only_on_a_gain_above_the_noise(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(38.0)
    h.candidate(38.5)  # +1.3%, inside the 2% noise band
    measurements = h.state["measurements"]
    assert measurements["best"]["value"] == 38.0
    assert measurements["top"]["value"] == 38.5

    h.candidate(39.0)  # +2.6% over the best
    assert h.state["measurements"]["best"]["value"] == 39.0


def test_verify_measurement_promotes_and_disputes(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(30.0, status="provisional")
    assert h.state["measurements"]["best"] is None

    h.apply({"type": "verify_measurement", "id": "cand-1", "status": "verified"})
    assert h.state["measurements"]["best"]["value"] == 30.0

    h.candidate(35.0)
    assert h.state["measurements"]["best"]["value"] == 35.0

    h.apply(
        {
            "type": "verify_measurement",
            "id": "cand-2",
            "status": "disputed",
            "note": "thermal throttling during the run",
        }
    )
    assert h.state["measurements"]["best"]["value"] == 30.0

    with pytest.raises(StateError, match="not recorded"):
        h.apply({"type": "verify_measurement", "id": "missing", "status": "verified"})
    with pytest.raises(StateError, match="needs a note"):
        h.apply({"type": "verify_measurement", "id": "cand-1", "status": "disputed"})


def test_a_single_run_cannot_be_promoted_to_verified(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(30.0, status="provisional", runs=[30.0])
    with pytest.raises(StateError, match="cannot be verified"):
        h.apply({"type": "verify_measurement", "id": "cand-1", "status": "verified"})


def test_verify_measurement_promotes_a_kernel_result(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("k", 0.95, status="provisional", id="k-result")
    assert h.state["kernels"]["k"]["status"] == "open"

    h.apply({"type": "verify_measurement", "id": "k-result", "status": "verified"})
    assert h.state["kernels"]["k"]["status"] == "qualified"

    h.apply(
        {
            "type": "verify_measurement",
            "id": "k-result",
            "status": "disputed",
            "note": "cache flush was missing",
        }
    )
    assert h.state["kernels"]["k"]["best"] is None
    assert h.state["kernels"]["k"]["status"] == "open"


def test_kernel_best_survives_the_same_spec_only(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.loop(kernel="k", value=38.0)
    h.close("s1_pass")
    assert h.state["kernels"]["k"]["best"]["value"] == 1.0

    h.start()
    h.profile(hotspots=["k"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    h.plan([h.plan_kernel("k", sota_value=1.0, spec="v1")])
    assert h.state["kernels"]["k"]["best"]["value"] == 1.0
    assert h.state["kernels"]["k"]["attempts"] == 0  # attempts restart with the loop

    other = harness()
    other.baseline()
    other.begin()
    other.sota_e2e()
    other.loop(kernel="k", value=38.0)
    other.close("s1_pass")
    other.start()
    other.profile(hotspots=["k"])
    other.advance("GRAPH_PLAN")
    other.analysis()
    other.plan([other.plan_kernel("k", sota_value=1.0, spec="v2")])
    assert other.state["kernels"]["k"]["best"] is None
    assert other.state["kernel_archive"] == {}


# ---------------------------------------------------------------------------
# decisions


def test_close_loop_requires_decide_and_matches_the_state(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="closed from the DECIDE stage"):
        h.close("s1_pass")

    h.kernel_result("k", 0.9)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(30.0)
    h.advance("DECIDE")

    with pytest.raises(StateError, match="contradicts the recorded state"):
        h.close("s1_pass")


def test_s1_blocked_asks_the_user_and_unblock_resumes(harness) -> None:
    h = to_decide(harness, value=30.0)
    h.close("s1_blocked")
    assert h.state["phase"] == "BLOCKED_USER"
    question = h.state["questions"][-1]
    assert "S1 did not reach the gate" in question["text"]
    assert question["options"] == ["extend stage 1", "waive failing checks", "stop and report"]
    assert h.state["blocked_from"] == {"phase": "S1", "stage": None, "at": h.at(0), "question": "q001"}
    assert h.state["gates"]["s1"]["pass"] is False

    h.unblock("extend stage 1", stage1_extra_hours=4)
    assert h.state["phase"] == "S1"
    assert h.state["budget"]["stage1_extra_hours"] == 4.0
    assert h.state["questions"][-1]["answer"] == "extend stage 1"
    assert h.state["loop"] is None

    h.start()
    assert h.state["loop"]["id"] == "g002"


def test_s1_pass_moves_to_s2(harness) -> None:
    h = to_decide(harness, value=38.0)
    h.close("s1_pass")

    assert h.state["phase"] == "S2"
    assert h.state["gates"]["s1"]["pass"] is True
    history = h.state["history"][-1]
    assert history["outcome"] == "s1_pass"
    assert history["gained"] is True
    assert history["best_after"] == 38.0
    assert h.state["budget"]["no_gain_rounds"] == 0


def test_s2_requires_a_passing_s1_gate(harness) -> None:
    h = harness()
    state = copy.deepcopy(h.state)
    state["phase"] = "S2"
    with pytest.raises(StateError, match="passing s1 gate"):
        state_mod.transition(state, {"type": "start_loop"}, now=h.at(0))


def test_the_stage1_budget_asks_the_user_before_another_loop(harness) -> None:
    h = to_decide(harness, value=30.0, budgets={"stage1_hours": 2})
    h.close("s1_blocked")
    h.unblock("one more loop")
    with pytest.raises(DecisionRequired, match="stage 1 time budget is exhausted"):
        h.start(hours=3.0)

    h.block("extend stage 1 by 4h?", ["yes", "no"], hours=3.0)
    h.unblock("yes", hours=3.0, stage1_extra_hours=4)
    h.start(hours=3.0)
    assert h.state["loop"]["id"] == "g002"


def test_the_stage2_budget_refuses_a_new_loop(harness) -> None:
    h = to_decide(harness, value=38.0, stop={"target_metric": 100.0, "max_hours": 2.0}, goal={"target": 100.0})
    h.close("s1_pass")
    with pytest.raises(DecisionRequired, match="stage 2 budget is exhausted"):
        h.start(hours=3.0)


def test_a_continue_keeps_the_phase_and_counts_no_gain(harness) -> None:
    h = to_decide(harness, value=38.0, stop={"target_metric": 100.0}, goal={"target": 100.0})
    h.close("s1_pass")
    h.loop(kernel="k", value=38.0, no_sota=True)
    h.close("continue")
    assert h.state["phase"] == "S2"
    assert h.state["budget"]["no_gain_rounds"] == 1
    assert h.state["history"][-1]["gained"] is False


def test_the_s2_verdict_is_recorded_as_the_stop_kind(harness) -> None:
    h = to_decide(harness, value=38.0)
    h.close("s1_pass")
    h.loop(kernel="k", value=45.0, no_sota=True)
    h.close("s2_done")
    assert h.state["phase"] == "DONE"
    assert h.state["stop_reason"] == "target_met"
    assert h.state["stop_kind"] == "target_met"
    assert h.state["gates"]["s2"]["pass"] is True


# ---------------------------------------------------------------------------
# questions and waivers


def test_block_and_unblock_restore_the_active_loop(harness) -> None:
    h = to_kernel_loops(harness)
    with pytest.raises(StateError, match="not blocked on a question"):
        h.unblock("anything")

    h.block("which kernel first?", ["attention", "mlp"])
    assert h.state["phase"] == "BLOCKED_USER"
    assert h.state["blocked_from"] == {
        "phase": "S1", "stage": "KERNEL_LOOPS", "at": h.at(0), "question": "q001"
    }

    h.unblock("attention")
    assert h.state["phase"] == "S1"
    assert h.state["stage"] == "KERNEL_LOOPS"
    assert isinstance(h.state["loop"], dict)
    h.kernel_result("k", 0.9)


def test_block_is_refused_before_stage_one(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="cannot block in phase 'BASELINE'"):
        h.block("question", [])


def test_a_blocked_run_refuses_workflow_steps(harness) -> None:
    h = to_kernel_loops(harness)
    h.block("which kernel first?", [])
    with pytest.raises(StateError, match="waiting on the user"):
        h.attempt("k")
    with pytest.raises(StateError, match="waiting on the user"):
        h.advance("INTEGRATE")
    # Bookkeeping for jobs that were already running is still accepted.
    h.apply({"type": "record_job", "job_id": "j1", "action": "command"})


def test_paused_time_does_not_count_against_the_budget(harness) -> None:
    h = to_kernel_loops(harness)
    h.block("which kernel first?", [], hours=1.0)
    assert gates.active_hours(h.state, h.at(5.0), "S1") == pytest.approx(1.0)
    h.unblock("attention", hours=5.0)
    assert h.state["budget"]["paused_hours"] == pytest.approx(4.0)
    assert h.state["budget"]["paused_s1_hours"] == pytest.approx(4.0)
    assert gates.active_hours(h.state, h.at(6.0), "S1") == pytest.approx(2.0)


def test_waivers_are_answers_to_an_open_question(harness) -> None:
    h = to_decide(harness, value=30.0)
    with pytest.raises(StateError, match="ask first with `opt block`"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": ["e2e_ratio"], "reason": "why"})

    h.close("s1_blocked")
    with pytest.raises(StateError, match="gate must be one of"):
        h.apply({"type": "waive_gate", "gate": "s9", "checks": ["e2e_ratio"], "reason": "why"})
    with pytest.raises(StateError, match="only its gate can be waived"):
        h.apply({"type": "waive_gate", "gate": "s2", "checks": ["e2e_ratio"], "reason": "why"})
    with pytest.raises(StateError, match="at least one failing check"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": [], "reason": "why"})
    with pytest.raises(StateError, match="'all' is not accepted"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": ["all"], "reason": "why"})
    with pytest.raises(StateError, match="cannot be waived"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": ["artifact"], "reason": "why"})
    with pytest.raises(StateError, match="kernels is not a failing s1 check"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": ["kernels"], "reason": "why"})
    with pytest.raises(StateError, match="reason"):
        h.apply({"type": "waive_gate", "gate": "s1", "checks": ["e2e_ratio"]})

    h.apply({"type": "waive_gate", "gate": "s1", "checks": ["e2e_ratio"], "reason": "accept 75% for now"})
    grant = gates.waiver_grants(h.state, "s1")[-1]
    assert grant["check"] == "e2e_ratio"
    assert grant["question"] == "q001"
    assert h.state["phase"] == "BLOCKED_USER"


def test_an_s1_waiver_in_the_answer_moves_the_run_to_s2(harness) -> None:
    h = to_decide(harness, value=30.0)
    h.close("s1_blocked")
    h.unblock(
        "accept 75% of SOTA for this release",
        waive={"checks": ["e2e_ratio"], "reason": "user accepted 75% for this release"},
    )
    assert h.state["phase"] == "S2"
    gate = h.state["gates"]["s1"]
    assert gate["pass"] is True and gate["waived"] is True


def test_a_kernels_waiver_covers_only_the_kernels_that_failed(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.to_kernel_loops([h.plan_kernel("attn"), h.plan_kernel("rope", sota_value=0.5)])
    h.kernel_result("attn", 1.0)
    h.kernel_result("rope", 0.6)  # 83% of SOTA
    h.block("rope is at 83% of SOTA after the attempts; accept it?", ["accept", "replan"])
    h.unblock("accept rope at 83%", waive={"checks": ["kernels"], "reason": "rope is not on the critical path"})
    assert gates.waiver_grants(h.state, "s1")[-1]["kernels"] == ["rope"]
    h.integrate()

    # The waiver does not stretch to a kernel that fails later.
    state = copy.deepcopy(h.state)
    state["kernels"]["attn"]["best"]["numerics"] = "fail"
    assert gates.kernels_waived(state, "s1") is False


def test_finish_and_report(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    with pytest.raises(StateError, match="after the run is finished"):
        h.report()
    with pytest.raises(StateError, match="is a gate verdict"):
        h.finish("target_met")

    h.finish("user asked to stop")
    assert h.state["phase"] == "DONE"
    assert h.state["stop_reason"] == "user asked to stop"
    assert h.state["stop_kind"] == "manual"
    assert gates.verdict(h.state) == "stopped"
    with pytest.raises(StateError, match="run is finished"):
        h.finish("again")

    gate = gates.evaluate(h.state, "done", now=h.at(0))
    assert gate["pass"] is False
    assert next(entry for entry in gate["checks"] if entry["id"] == "report")["ok"] is False
    assert next(entry for entry in gate["checks"] if entry["id"] == "s2_gate")["ok"] is True

    h.report()
    assert h.state["report"]["verdict"] == "stopped"
    gate = gates.evaluate(h.state, "done", now=h.at(0))
    assert gate["pass"] is True, gate["summary"]


def test_finish_answers_an_open_question(harness) -> None:
    h = to_kernel_loops(harness)
    h.block("stop here?", ["yes", "no"])
    h.finish("user stopped after the S1 gap")
    assert h.state["phase"] == "DONE"
    assert h.state["questions"][-1]["answer"] == "user stopped after the S1 gap"
    assert h.state["blocked_from"] is None


def test_record_gate_stores_a_diagnostic_not_a_receipt(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="stage must be one of"):
        h.apply({"type": "record_gate", "stage": "s9"})
    with pytest.raises(StateError, match="stage must be one of"):
        h.apply({"type": "record_gate", "gate": {"stage": "s1", "pass": True}})

    h.apply({"type": "record_gate", "stage": "s1"})
    assert h.state["diagnostics"]["s1"]["pass"] is False
    assert "s1" not in h.state["gates"]


def test_job_lifecycle(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "codex.exec", "label": "attn"})
    assert h.state["jobs"]["j1"]["status"] == "running"

    with pytest.raises(StateError, match="already recorded"):
        h.apply({"type": "record_job", "job_id": "j1", "action": "codex.exec"})

    h.apply(
        {
            "type": "job_finished",
            "job_id": "j1",
            "status": "succeeded",
            "exit_code": 0,
            "result": "result.json",
        }
    )
    assert h.state["jobs"]["j1"]["status"] == "succeeded"
    assert h.state["jobs"]["j1"]["result"] == "result.json"
    with pytest.raises(StateError, match="already ended"):
        h.apply({"type": "job_finished", "job_id": "j1", "status": "failed"})

    with pytest.raises(StateError, match="never recorded"):
        h.apply({"type": "job_finished", "job_id": "j2", "status": "failed"})

    h.apply({"type": "record_job", "job_id": "j2", "action": "codex.exec"})
    with pytest.raises(StateError, match="unknown job status"):
        h.apply({"type": "job_finished", "job_id": "j2", "status": "weird"})


def test_parallel_jobs_are_capped(harness) -> None:
    h = harness(budgets={"max_parallel_jobs": 1})
    h.apply({"type": "record_job", "job_id": "j1", "action": "command"})
    with pytest.raises(StateError, match="max_parallel_jobs is 1"):
        h.apply({"type": "record_job", "job_id": "j2", "action": "command"})
    h.apply({"type": "job_finished", "job_id": "j1", "status": "succeeded"})
    h.apply({"type": "record_job", "job_id": "j2", "action": "command"})


def test_lower_is_better_end_to_end(harness) -> None:
    h = harness(
        metric={
            "name": "latency_ms",
            "direction": "lower",
            "unit": "ms",
            "boundary": "end-to-end decode step",
        },
        goal={"target": 5.0},
        stop={"target_metric": 5.0},
    )
    h.baseline(value=100.0)
    h.begin()
    h.sota_e2e(value=50.0)
    h.to_kernel_loops([h.plan_kernel("k", sota_value=50.0)])
    h.kernel_result("k", 48.0)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(48.0)
    h.advance("DECIDE")

    decision = gates.decide(h.state, now=h.at(0))
    assert decision["outcome"] == "s1_pass", decision["rationale"]
    h.close("s1_pass")
    assert h.state["measurements"]["best"]["value"] == 48.0


def test_a_new_loop_starts_without_the_previous_profile_and_plan(harness) -> None:
    h = to_decide(harness, value=30.0)
    h.close("s1_blocked")
    h.unblock("extend stage 1", stage1_extra_hours=4)

    h.start()
    assert h.state["profile"] is None
    assert h.state["plan"] is None
    with pytest.raises(StateError, match="record profile results"):
        h.advance("GRAPH_PLAN")


def test_a_measurement_may_cite_a_runs_document_inside_its_job(harness) -> None:
    """One job that measures several arms keeps one runs.json per arm."""

    h = harness()
    job = h.job([20.0, 20.1])
    directory = h.work / ".local" / "optimize" / "jobs" / job / "measurements" / "arm-1"
    directory.mkdir(parents=True)
    (directory / "runs.json").write_text(
        json.dumps({"runs": [30.0, 30.2], "runs_ms": [33.3, 33.1], "unit": "tokens/s"}),
        encoding="utf-8",
    )

    measurement = make_measurement(kind="baseline", id="baseline-1", runs=[30.0, 30.2], job=job)
    del measurement["value"]
    measurement["runs_document"] = "measurements/arm-1/runs.json"
    state = h.apply({"type": "record_measurement", "measurement": measurement})

    assert state["measurements"]["baseline"]["value"] == pytest.approx(30.1)
    assert state["measurements"]["baseline"]["runs_ms"] == pytest.approx([33.3, 33.1])


def test_a_runs_document_may_not_escape_its_job(harness) -> None:
    h = harness()
    job = h.job([20.0, 20.1])
    measurement = make_measurement(kind="baseline", id="baseline-1", runs=[20.0, 20.1], job=job)
    del measurement["value"]
    measurement["runs_document"] = "../../../runs.json"

    with pytest.raises(StateError, match="inside the cited job"):
        h.apply({"type": "record_measurement", "measurement": measurement})


def test_s2_sota_reference_requires_a_verified_record_for_the_same_kernel(harness) -> None:
    h = to_graph_plan(harness)
    h.plan([h.plan_kernel("k")])
    old = h.state["kernels"]["k"]["sota"]
    state = copy.deepcopy(h.state)
    state["phase"] = "S2"
    state["loop"] = {"id": "g002"}
    state["history"] = [{"loop": "g001"}]
    state["kernel_archive"] = state["kernels"]
    state["kernels"] = {}
    entry = {"sota": f" {old['id']} "}
    assert state_mod._plan_sota(state, "k", entry, 0, h.at(0))[0] == old

    with pytest.raises(StateError, match="not recorded"):
        state_mod._plan_sota(state, "k", {"sota": "missing"}, 0, h.at(0))
    with pytest.raises(StateError, match="names 'k'"):
        state_mod._plan_sota(state, "other-kernel", entry, 0, h.at(0))
    state["kernel_archive"]["k"]["sota"]["status"] = "disputed"
    with pytest.raises(StateError, match="must be verified"):
        state_mod._plan_sota(state, "k", entry, 0, h.at(0))
    state["kernel_archive"]["k"]["sota"]["status"] = "verified"
    job_path = state["jobs"][old["job"]]["job_file"]
    (Path(job_path) / "done.json").unlink()
    with pytest.raises(StateError, match="worker receipt is missing"):
        state_mod._plan_sota(state, "k", entry, 0, h.at(0))


@pytest.mark.parametrize("phase,kind", [
    ("S1", "sota_per_op"), ("S2", "candidate"), ("S2", "kernel_result"),
])
def test_jobs_from_an_earlier_loop_still_require_same_loop_for_other_measurements(harness, phase, kind) -> None:
    h = to_graph_plan(harness)
    old = h.plan_kernel("k")["sota"]
    old["job"] = h.job(old["runs"])
    state = state_mod.load_state(h.work)
    state.update(phase=phase, loop={"id": "g002"}, history=[{"loop": "g001"}])
    if kind == "candidate":
        measurement = h._e2e(kind, {"id": "new-candidate", "value": 39.0, "numerics": "pass", "job": old["job"]})
    else:
        measurement = {**old, "kind": kind, "numerics": "pass"}
    with pytest.raises(StateError, match="dispatched in loop 'g001', not in loop 'g002'"):
        state_mod.normalize_measurement(state, measurement)


def test_s2_sota_must_cite_a_job_from_a_known_loop(harness) -> None:
    h = to_graph_plan(harness)
    sota = h.plan_kernel("k")["sota"]
    sota["job"] = h.job(sota["runs"])
    state = state_mod.load_state(h.work)
    state.update(phase="S2", loop={"id": "g002"})
    with pytest.raises(StateError, match="dispatched in loop 'g001', not in loop 'g002'"):
        state_mod.normalize_measurement(state, sota)
