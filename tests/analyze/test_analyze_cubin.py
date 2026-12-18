# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for Triton cubin analysis."""

from flagmega.cli import main


def test_analyze_empty_cubin_cache(tmp_path, capsys):
    assert main(["analyze", "cubin", "--cache-dir", str(tmp_path), "--format", "markdown"]) == 0
    assert "# Cubin analysis" in capsys.readouterr().out


def test_ptx_counts_and_rules(tmp_path, capsys):
    import json

    from flagmega.analyze import collect_cubin_facts, run_cubin_analysis

    (tmp_path / "entry.json").write_text('{"num_regs": 137, "num_warps": 8, "shared": 512}')
    (tmp_path / "__grp__ignore.json").write_text('{"num_regs": 200}')
    (tmp_path / "entry.ptx").write_text(
        ".version 8.0\n.target sm_90a\n.visible .entry entry()\n{\n"
        ".reg .b32 %r<4>;\n.local .align 16 .b8 tmp[64];\n"
        + "ld.global.v2.b32 {%r1, %r2}, [%rd0];\n" * 8
        + "ld.local.b32 %r1, [tmp];\nst.local.b32 [tmp], %r1;\n"
        + "bar.sync 0;\nmbarrier.init.shared.b64 [%r0], 1;\ngriddepcontrol.wait;\nret;\n}\n"
    )
    facts = collect_cubin_facts(tmp_path)
    program, = facts.programs
    assert facts.target == "nvidia-sm90"
    assert program.instruction_source == "ptx"
    assert program.registers == 137
    assert program.stack_frame_bytes == 64
    assert program.local_loads == program.local_stores == 1
    assert program.ld_global_64 == 8
    assert program.instruction_count == 14
    assert program.bar_sync_count == program.mbarrier_count == 1
    assert (program.theoretical_occupancy_waves, program.occupancy_limiter) == (1, "registers")
    assert program.threads_per_cta == 256
    assert {finding.rule for finding in run_cubin_analysis(facts).findings} == {
        "cubin/register-spill", "cubin/low-occupancy", "cubin/narrow-global-loads", "cubin/asymmetric-pdl",
    }

    output = tmp_path / "report.json"
    assert main(["analyze", "cubin", "--cache-dir", str(tmp_path), "--rule", "cubin/register-spill",
                 "--output", str(output), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["schema"] == "flagmega.cli/v1"
    assert envelope["analysis"] == json.loads(output.read_text())
    assert len(envelope["analysis"]["findings"]) == 1


def test_ptx_fallback_limits_facts_to_entry_function(tmp_path):
    from flagmega.analyze.cubin import collect_cubin_facts

    (tmp_path / "entry.ptx").write_text(
        ".target sm_90a\n"
        ".visible .entry entry() .reqntid 128 { .reg .b32 %r<552>; "
        "ld.global.L1::evict_first.L2::cache_hint.v4.b32 {%r1,%r2,%r3,%r4}, [%rd1], %rd2; "
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r0], [%rd0], [%r1]; ret; }\n"
        ".visible .func helper() { .reg .b32 %r<240>; "
        "ld.global.b32 %r1, [%rd2]; st.local.b32 [%rd2], %r1; ret; }"
    )
    (program,) = collect_cubin_facts(tmp_path).programs
    assert program.symbol == "entry"
    # Virtual PTX .reg declarations must not be reported as physical registers or occupancy.
    assert program.registers is None
    assert program.theoretical_occupancy_waves is None
    assert program.threads_per_cta == 128
    assert (program.ld_global_128, program.tma_bulk_loads, program.ld_global_32_or_less, program.local_stores) == (
        1, 1, 0, 0,
    )


def test_sm90_sass_pdl_and_triton36_ptxas_spill_metadata(tmp_path):
    from flagmega.analyze import collect_cubin_facts, run_cubin_analysis

    (tmp_path / "pdl.cubin").write_bytes(b"cubin")
    (tmp_path / "pdl.json").write_text(
        '{"num_warps": 4, "shared": 0, "target": {"backend": "cuda", "arch": 90}, '
        '"ptxas_stack_frame_bytes": 32, "ptxas_spill_load_bytes": 16, "ptxas_spill_store_bytes": 16}'
    )
    sass = (
        "Resource usage:\n Function pdl:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n"
        "code for sm_90a\n Function : pdl\n"
        " /*0000*/ ACQBULK ;\n"
        " /*0010*/ LDG.E.EF.128 R4, desc[UR6][R50.64] ;\n"
        " /*0020*/ PREEXIT ;\n"
        " /*0030*/ EXIT ;\n"
    )
    (program,) = collect_cubin_facts(tmp_path, disassemble=True, runner=lambda argv: sass).programs
    assert (program.registers, program.theoretical_occupancy_waves) == (64, 8)
    assert (program.ld_global_128, program.pdl_wait_count, program.pdl_launch_dependents_count) == (1, 1, 1)
    assert program.pdl_release_position == "mid"
    assert (program.local_loads, program.local_stores) == (1, 1)
    assert {f.rule for f in run_cubin_analysis(collect_cubin_facts(tmp_path)).findings} == {"cubin/register-spill"}


def test_sass_disassembly_and_fallback(tmp_path):
    import subprocess

    from flagmega.analyze.cubin import collect_cubin_facts

    (tmp_path / "entry.cubin").write_bytes(b"fake cubin")
    (tmp_path / "entry.json").write_text('{"n_regs": 32, "num_warps": 4, "target":{"backend":"cuda","arch":120}}')
    (tmp_path / "entry.ptx").write_text(".entry entry() { ld.global.v4.u32 {%r1,%r2,%r3,%r4}, [%rd0]; ret; }")
    sass = """
arch = sm_120
 Function entry:
    REG:130 STACK:16 SHARED:0 SMEM:2048
 Function : unrelated
    /*0000*/ LDL R4, [R1] ;
 Function : entry
    /*0000*/ GRIDDEPCONTROL.LAUNCH_DEPENDENTS ;
    /*0010*/ @P0 LDG.E.128 R4, [R2.64] ;
    /*0020*/ UTMALDG.2D [UR2] ;
    /*0030*/ BAR.SYNC 0 ;
    /*0040*/ EXIT ;
"""
    calls = []

    def runner(argv):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=sass)

    (program,) = collect_cubin_facts(tmp_path, disassemble=True, runner=runner).programs
    assert calls == [["cuobjdump", "--dump-resource-usage", "--dump-sass", str(tmp_path / "entry.cubin")]]
    assert (program.target, program.registers, program.stack_frame_bytes) == ("nvidia-sm120", 130, 16)
    assert (program.shared_memory_bytes, program.local_loads, program.instruction_count) == (2048, 0, 5)
    assert program.ld_global_128 == program.tma_bulk_loads == program.bar_sync_count == 1
    assert program.pdl_release_position == "prologue"

    def missing(argv):
        raise FileNotFoundError(argv[0])

    (program,) = collect_cubin_facts(tmp_path, disassemble=True, runner=missing).programs
    assert program.instruction_source == "ptx"
    assert (program.registers, program.ld_global_128, program.instruction_count) == (32, 1, 2)
    (tmp_path / "entry.sass").write_text(sass)
    assert collect_cubin_facts(tmp_path, disassemble=True, runner=missing).programs[0].instruction_source == "sass"


def test_cache_specializations_targets_and_pinned_evidence(tmp_path):
    import json

    import pytest

    from flagmega.analyze import collect_cubin_facts, load_cubin_evidence, write_cubin_evidence
    from flagmega.analyze.cubin import estimate_occupancy
    from flagmega.errors import ArtifactError

    cache = tmp_path / "cache"
    for partition, sm in (("c", 120), ("a", 89), ("b", 89)):
        group = cache / partition
        group.mkdir(parents=True)
        (group / "entry.json").write_text(json.dumps({"num_warps": 4, "target": f"sm_{sm}", "shared": 0}))
    facts = collect_cubin_facts(cache, target="sm89")
    assert [item.source_files[".json"] for item in facts.programs] == ["a/entry.json", "b/entry.json"]
    assert all(item.instruction_source == "metadata" for item in facts.programs)
    assert estimate_occupancy("sm89", 16, 40 * 1024, 4) == (2, "shared_memory")
    assert estimate_occupancy("sm120", 16, 0, 4) == (12, "warps")
    assert estimate_occupancy("sm90", 16, 0, 4) == (16, "warps")
    assert estimate_occupancy("gfx1100", 16, 0, 4) == (None, None)
    path = tmp_path / "evidence"
    pinned = write_cubin_evidence(facts, path)
    assert load_cubin_evidence(path) == facts
    (path / "manifest.json").write_text(json.dumps({**pinned, "target": "sm90"}))
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        load_cubin_evidence(path)


def test_cubin_only_infers_target_and_shared_bytes_from_cuobjdump(tmp_path):
    from flagmega.analyze.cubin import collect_cubin_facts

    (tmp_path / "entry.cubin").write_bytes(b"cub")
    sass = (
        "Resource usage:\n Common:\n  GLOBAL:0\n Function entry:\n"
        "  REG:40 STACK:0 SHARED:16384 LOCAL:0 CONSTANT[0]:592\n"
        "\n\tcode for sm_90a\n\t\tFunction : entry\n"
        " /*0000*/ EXIT ; /* 0x000000000000794d */\n"
    )
    (program,) = collect_cubin_facts(tmp_path, disassemble=True, runner=lambda argv: sass).programs
    assert program.target == "nvidia-sm90"
    assert program.shared_memory_bytes == 16384
    assert program.instruction_source == "sass"


def test_artifact_filter_exact_and_unambiguous_prefix(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from flagmega.analyze import cubin

    artifact = SimpleNamespace(
        kernels=[SimpleNamespace(entry_symbol=name, num_warps=4) for name in ("kernel_1", "kernel_2")],
        target="nvidia-sm90", artifact="artifact", manifest_sha256="a" * 64,
    )

    def collect(path, *, verify_rdata_payload):
        assert path == "artifact"
        assert verify_rdata_payload is False
        return artifact

    monkeypatch.setattr(cubin, "collect_artifact_facts", collect)
    for symbol in ("kernel", "kernel_1", "kernel_2_specialization", "other"):
        (tmp_path / f"{symbol}.ptx").write_text(f".target sm_90\n.entry {symbol}() {{ ret; }}")
    facts = cubin.collect_cubin_facts(tmp_path, artifact="artifact", verify_rdata_payload=False)
    assert [program.symbol for program in facts.programs] == ["kernel_1", "kernel_2_specialization"]
    assert facts.manifest_sha256 == "a" * 64
