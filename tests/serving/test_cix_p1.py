from flagmega.serving import hardware


def _make_env(tmp_path, board="CIX Phecda Board", cpuinfo="CPU part\t: 0xd80\nCPU part : 0xd81\n"):
    board_path = tmp_path / "board_name"
    board_path.write_text(board + "\n", encoding="utf-8")
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "cpuinfo").write_text(cpuinfo, encoding="utf-8")
    (proc / "meminfo").write_text("MemTotal:       16384000 kB\n", encoding="utf-8")
    return board_path, proc


def test_detect_cix_p1(tmp_path):
    board_path, proc = _make_env(tmp_path)
    prof = hardware._detect_cix_p1(machine="aarch64", board_path=board_path, proc_root=proc)
    assert prof is not None
    assert (prof.vendor, prof.target, prof.hardware, prof.arch, prof.device, prof.device_name) == (
        "cix",
        "cpu-aarch64",
        "armv9-cix-p1",
        "armv9",
        "cpu",
        "CIX P1",
    )
    assert prof.compute_capability is None and prof.detected is True


def test_explicit_cix_p1_registration():
    resolved = hardware.resolve_hardware(hardware="cix-p1")
    assert resolved.hardware == "armv9-cix-p1"
    assert resolved.target == "cpu-aarch64"


def test_non_target_returns_none(tmp_path):
    board_path, proc = _make_env(tmp_path)
    assert hardware._detect_cix_p1(machine="x86_64", board_path=board_path, proc_root=proc) is None
    board_path.write_text("Other Board\n", encoding="utf-8")
    assert hardware._detect_cix_p1(machine="aarch64", board_path=board_path, proc_root=proc) is None
    board_path.write_text("CIX Phecda Board\n", encoding="utf-8")
    (proc / "cpuinfo").write_text("CPU part\t: 0xd80\n", encoding="utf-8")
    assert hardware._detect_cix_p1(machine="aarch64", board_path=board_path, proc_root=proc) is None
    assert hardware._detect_cix_p1(machine="aarch64", board_path=tmp_path / "missing", proc_root=proc) is None


def test_detect_hardware_cpu_routes_to_cix_p1(monkeypatch):
    expected = hardware.resolve_hardware(hardware="cix-p1")
    monkeypatch.setattr(hardware, "_detect_cix_p1", lambda: expected)
    assert hardware.detect_hardware("cpu") is expected
