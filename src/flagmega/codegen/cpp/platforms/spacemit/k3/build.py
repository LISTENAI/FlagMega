# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build small native artifacts with the K3's own C++ toolchain."""

import hashlib
import io
import json
import os
import platform
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from flagmega.errors import CodegenError

BUILD_HOST_ENV = "FLAGMEGA_K3_BUILD_HOST"
# This translation unit runs on both core types. Keep specialized vector
# extensions out of the compiler's ISA so it cannot emit them in shared code.
ISA = "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb"
FLAGS = ("-std=c++20", "-O3", "-pipe", f"-march={ISA}", "-DFTT_ARCH_SPACEMIT_K3",
         "-DFTT_SPACEMIT_IME2", "-pthread")

# Send sources on stdin and reserve stdout for the linked binary. Compiler
# diagnostics and provenance travel separately on stderr.
_BUILD = """
import hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile, tempfile

with tempfile.TemporaryDirectory(prefix="flagmega-k3-") as directory:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        archive.extractall(directory, filter="data")
    os.chdir(directory)
    argv = json.loads(sys.argv[1])
    compiler = pathlib.Path(shutil.which(argv[0])).resolve()
    version = subprocess.check_output([str(compiler), "--version"], text=True)
    result = subprocess.run(argv, capture_output=True, text=True, errors="replace")
    facts = dict(argv=argv, machine=os.uname().machine, actual_exit_code=result.returncode,
                 stdout=result.stdout, stderr=result.stderr,
                 compiler=dict(path=str(compiler), version=version.strip(),
                               sha256=hashlib.sha256(compiler.read_bytes()).hexdigest()))
    print(json.dumps(facts), file=sys.stderr, flush=True)
    result.check_returncode()
    with open("output", "rb") as binary:
        shutil.copyfileobj(binary, sys.stdout.buffer)
"""


def is_riscv_elf(header: bytes, *, shared: bool = True) -> bool:
    elf_type = int.from_bytes(header[16:18], "little")
    return (len(header) >= 64 and header[:7] == b"\x7fELF\x02\x01\x01"
            and int.from_bytes(header[18:20], "little") == 243
            and elf_type in ((3,) if shared else (2, 3)))


def build_library(source, output, include_dir, provenance):
    argv = [
        "g++", *FLAGS, "-DFTT_SPACEMIT_SPERT", "-ffp-contract=off", "-fPIC", "-shared", "-Iinclude",
        "generated_kernels.cpp", "-o", "output", "-lspert", "-ldl",
    ]
    return _build(source, output, include_dir, provenance, argv, "generated_kernels.cpp")


def build_runner(output, include_dir, provenance):
    source = Path(__file__).with_name("runner.c")
    argv = [
        "g++", *FLAGS, "-Iinclude", "-x", "c++", "runner.c", "-o", "output",
        "-ldl", "-lpthread", "-lm", "-l:libjson-c.so.5",
    ]
    return _build(source, output, include_dir, provenance, argv, "runner.c")


def _build(source, output, include_dir, provenance, argv, source_name):
    local = platform.machine() == "riscv64"
    host = "" if local else os.environ.get(BUILD_HOST_ENV, "").strip()
    if not local and not host:
        raise CodegenError(
            f"Building SpacemiT K3 native binaries from {platform.machine()} requires a RISC-V host "
            f"(set {BUILD_HOST_ENV}=<ssh-host> or run directly on a SpacemiT K3 board)."
        )
    worker = ["python3", "-c", _BUILD, json.dumps(argv)]
    command = worker if local else [
        "ssh", "-o", "BatchMode=yes", host, shlex.join(["nice", "-n", "19", *worker]),
    ]
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz") as archive:
        archive.add(source, arcname=source_name, recursive=False)
        archive.add(include_dir, arcname="include")
    provenance.update(
        host=platform.node() if local else host,
        source_bundle_sha256=hashlib.sha256(bundle.getbuffer()).hexdigest(),
        started_UTC=datetime.now(timezone.utc).isoformat(),
    )
    try:
        result = subprocess.run(command, input=bundle.getvalue(), capture_output=True, check=False)
    except OSError as error:
        raise CodegenError(f"Could not start SpacemiT K3 build: {error}") from error
    provenance["completed_UTC"] = datetime.now(timezone.utc).isoformat()
    diagnostics = result.stderr.decode(errors="replace")
    for line in diagnostics.splitlines():
        if line.startswith('{"argv":'):
            provenance.update(json.loads(line))
            break
    if result.returncode:
        raise CodegenError(f"SpacemiT K3 build failed ({result.returncode}).\n{diagnostics}")
    shared = source_name == "generated_kernels.cpp"
    if provenance.get("machine") != "riscv64" or not is_riscv_elf(result.stdout[:64], shared=shared):
        raise CodegenError("SpacemiT K3 build did not return a valid ELF64 RISC-V binary.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as staged:
        temporary = Path(staged.name)
        try:
            staged.write(result.stdout)
            staged.flush()
            os.fchmod(staged.fileno(), 0o755)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return output
