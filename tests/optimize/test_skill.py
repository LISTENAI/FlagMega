# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The developer skill must describe the CLI that exists.

An agent follows ``skills/flagmega-developer`` literally, so every
``flagmega opt`` command the skill prints must parse with the real parser, the
example plan must be accepted by the real state machine, and every prompt must
name the ``result.json`` a codex job is failed without.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

import flagmega.cli as cli

from .conftest import record_bench_job

SKILL = Path(__file__).resolve().parents[2] / "skills" / "flagmega-developer"
PROMPTS = sorted((SKILL / "assets" / "prompts").glob("*.md"))
ROOT = SKILL.parents[1]
DOCS = sorted((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md", ROOT / "README.zh-CN.md"]
MAX_SKILL_LINES = 150
_FENCE = re.compile(r"```(?:sh|bash)?\n(.*?)```", re.S)
_INLINE = re.compile(r"`(flagmega opt [^`]+)`")
_PLACEHOLDER = re.compile(r"<[^<>]+>|\[[A-Z_]+\]|\.\.\.")


def _markdown() -> list[Path]:
    return sorted(SKILL.rglob("*.md"))


def _commands(text: str) -> list[str]:
    """Every ``flagmega opt`` command line in code fences and inline code."""

    found = []
    for block in _FENCE.findall(text):
        joined = block.replace("\\\n", " ")
        found += [line.strip() for line in joined.splitlines() if line.strip().startswith("flagmega opt ")]
    found += _INLINE.findall(text)
    return found


def _argv(command: str) -> list[str] | None:
    """The argv to parse, with placeholders filled, or ``None`` when it is a synopsis line."""

    if "|" in command.split("#")[0]:
        return None  # a synopsis such as `brief | status [--json]`
    command = command.split("  #")[0].strip()
    command = _PLACEHOLDER.sub("X", command)
    command = re.sub(r"\[([^\]]*)\]", r"\1", command)  # optional groups: keep their flags
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    return argv[1:]


def test_the_skill_entry_point_is_short_and_names_the_contract() -> None:
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= MAX_SKILL_LINES
    assert text.startswith("---\nname: flagmega-developer\ndescription: ")
    for phrase in ("flagmega opt brief", "flagmega opt wait --any", "Never poll", "flagmega opt block"):
        assert phrase in text


@pytest.mark.parametrize("path", _markdown(), ids=lambda path: str(path.relative_to(SKILL)))
def test_every_documented_opt_command_parses(path, capsys) -> None:
    """A full invocation must parse; a bare mention (no flags) must name a real subcommand."""

    parser = cli._parser()
    checked = 0
    for command in _commands(path.read_text(encoding="utf-8")):
        argv = _argv(command)
        if argv is None:
            continue
        mention = not any(item.startswith("-") for item in argv)
        try:
            args = parser.parse_args([*argv, "--help"] if mention else argv)
        except SystemExit as exit_:
            if mention and exit_.code == 0:
                checked += 1
                continue
            pytest.fail(f"{path.name}: `{command}` does not parse (exit {exit_.code})")
        assert args.command == "opt", command
        checked += 1
    capsys.readouterr()
    if path.name in {"SKILL.md", "workflow.md"}:
        assert checked >= 5, f"{path.name}: expected documented commands, found {checked}"


@pytest.mark.parametrize("path", DOCS, ids=lambda path: str(path.relative_to(ROOT)))
def test_every_documented_opt_command_parses_in_the_docs(path, capsys) -> None:
    """The CLI reference and the guides must print commands the parser accepts."""

    parser = cli._parser()
    for command in _commands(path.read_text(encoding="utf-8")):
        if "SUBCOMMAND" in command:
            continue  # the CLI reference's synopsis line
        argv = _argv(command)
        if argv is None:
            continue
        mention = not any(item.startswith("-") for item in argv)
        try:
            args = parser.parse_args([*argv, "--help"] if mention else argv)
        except SystemExit as exit_:
            if mention and exit_.code == 0:
                continue
            pytest.fail(f"{path.name}: `{command}` does not parse (exit {exit_.code})")
        assert args.command == "opt", command
    capsys.readouterr()


def test_no_skill_file_points_at_the_retired_layout() -> None:
    retired = ("references/agents/", "scripts/workspace.py", "render_workspace_figures.py",
               "render_kernel_swimlane.py", "dashboard.md as the sole", "eight registered types")
    for path in _markdown():
        text = path.read_text(encoding="utf-8")
        for needle in retired:
            assert needle not in text, f"{path.relative_to(SKILL)} mentions {needle!r}"


def test_every_relative_link_in_the_skill_resolves() -> None:
    link = re.compile(r"\]\(([^)\s#]+)(?:#[^)]*)?\)")
    for path in _markdown():
        for target in link.findall(path.read_text(encoding="utf-8")):
            if "://" in target:
                continue
            assert (path.parent / target).exists(), f"{path.relative_to(SKILL)} links to missing {target}"


@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda path: path.name)
def test_every_prompt_names_result_json_in_the_job_directory(prompt) -> None:
    text = prompt.read_text(encoding="utf-8")
    assert "result.json" in text and "$FLAGMEGA_JOB_DIR" in text
    assert '"status": "succeeded"' in text
    blocks = re.findall(r"```json\n(.*?)```", text, re.S)
    assert blocks, f"{prompt.name} shows no result.json shape"


def test_the_prompts_cover_every_dispatched_role() -> None:
    assert {path.stem for path in PROMPTS} == {"graph-expert", "kernel-expert", "executor", "collector", "verifier"}


def test_the_example_plan_is_accepted_by_the_state_machine(harness) -> None:
    plan = json.loads((SKILL / "assets" / "examples" / "plan.json").read_text(encoding="utf-8"))
    h = harness(device={"model": "RTX 5090"})
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.start()
    hotspots = sorted({hotspot for kernel in plan["kernels"] for hotspot in kernel["covers"]} | set(plan["unplanned"]))
    h.profile(hotspots=hotspots)
    h.advance("GRAPH_PLAN")
    h.analysis()
    record_bench_job(h.work, [0.412, 0.409, 0.411], job_id="j-attn-sota", now=h.at(0))
    state = h.apply({"type": "record_plan", "plan": plan})
    assert sorted(state["kernels"]) == ["attn_decode", "rmsnorm_qkv"]
    assert state["kernels"]["attn_decode"]["sota"]["value"] == pytest.approx(0.411)
    assert state["kernels"]["rmsnorm_qkv"]["no_sota"] is True
