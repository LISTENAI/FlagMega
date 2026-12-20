# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Espressif C++20 to NOMMU Linux bFLT toolchain."""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.errors import CodegenError

_DEFAULT_ROOT = Path("/var/tmp/esp32p4-gy-build")
BASELINE_ISA = "rv32imac_zicsr_zifencei"
FPU_ISA = "rv32imafc_zicsr_zifencei"
PIE_ISA = FPU_ISA + "_xesppie"


def toolchain_paths():
    esp_bin = _DEFAULT_ROOT / "idf-tools/tools/riscv32-esp-elf/esp-14.2.0_20251107/riscv32-esp-elf/bin"
    return (
        Path(os.environ.get("ESP32P4_CXX", esp_bin / "riscv32-esp-elf-g++")),
        Path(os.environ.get("ESP32P4_CC", _DEFAULT_ROOT / "out/buildroot/host/bin/riscv32-buildroot-linux-uclibc-gcc")),
    )


def build_runner(source, output, include_dir, provenance, *, isa=None, objects=()):
    cxx, cc = toolchain_paths()
    isa = os.environ.get("ESP32P4_ISA", FPU_ISA) if isa is None else isa
    if isa not in (BASELINE_ISA, FPU_ISA, PIE_ISA):
        raise CodegenError(f"Unsupported ESP32P4_ISA {isa!r}.")
    runner = Path(__file__).with_name("runner.c")
    flags = []
    if isa in (FPU_ISA, PIE_ISA):
        flags.append("-DFLAGMEGA_ENABLE_FPU")
    if isa == PIE_ISA:
        flags.append("-DFLAGMEGA_ENABLE_PIE")

    def run(command):
        argv = list(map(str, command))
        try:
            result = subprocess.run(argv, capture_output=True, text=True, check=False)
        except OSError as error:
            raise CodegenError(f"Cannot run ESP32-P4 toolchain {argv[0]}: {error}") from error
        provenance["commands"].append({
            "argv": argv, "actual_exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
        })
        if result.returncode != 0:
            raise CodegenError(f"ESP32-P4 build failed.\nCommand: {' '.join(argv)}\n{result.stderr}")
        return result.stdout.strip()

    output.parent.mkdir(parents=True, exist_ok=True)
    provenance.update(isa=isa, commands=[], started_UTC=datetime.now(timezone.utc).isoformat())
    provenance["compilers"] = {"cxx": run((cxx, "--version")), "cc": run((cc, "--version"))}
    with TemporaryDirectory(prefix=".esp32p4-", dir=output.parent) as build:
        kernels = Path(build) / "kernels.o"
        main = Path(build) / "runner.o"
        executable = Path(build) / output.name
        run((cxx, "-std=c++20", "-O3", f"-march={isa}", "-mabi=ilp32", "-ffp-contract=off",
             "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics", "-fPIC",
             "-DFTT_ARCH_ESPRESSIF_ESP32P4", f"-I{include_dir}", "-c", source, "-o", kernels))
        run((cc, "-O3", f"-march={BASELINE_ISA}", "-mabi=ilp32", "-fPIC", *flags, "-c", runner, "-o", main))
        run((cc, "-Wl,-elf2flt=-r", "-Wl,-elf2flt=-s65536", main, kernels, *objects, "-o", executable, "-lm"))
        with executable.open("rb") as handle:
            if handle.read(4) != b"bFLT":
                raise CodegenError("ESP32-P4 linker did not emit a bFLT executable.")
        executable.replace(output)
    provenance["completed_UTC"] = datetime.now(timezone.utc).isoformat()
    return output
