# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pin the libflagmega_rt C API version: header, built library and contract agree.

FMR_API_VERSION is a load-time compatibility gate for host programs (llama.cpp's
ggml-flagos provider refuses a different major version). Bumping it is an ABI
change tied to the interfaces in flagmega_rt.h. API 3 adds the native
manifest reader, weight CRC, and library verification.
"""

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

import flagmega.runtime as runtime_package


NATIVE = Path(runtime_package.__file__).parent / "native"
CURRENT_API_VERSION = 3


def _header_version() -> int:
    header = (NATIVE / "flagmega_rt.h").read_text("utf-8")
    match = re.search(r"^#define FMR_API_VERSION (\d+)$", header, re.MULTILINE)
    assert match, "flagmega_rt.h must define FMR_API_VERSION"
    return int(match.group(1))


def test_header_pins_api_version_3():
    assert _header_version() == CURRENT_API_VERSION


def test_built_library_reports_the_header_version(tmp_path):
    compiler = os.environ.get("CC") or shutil.which("cc")
    if compiler is None:
        pytest.skip("A host C compiler is required to build libflagmega_rt")
    library = tmp_path / "libflagmega_rt.so"
    result = subprocess.run(
        ["bash", str(NATIVE / "build.sh"), str(library)],
        env={**os.environ, "CC": compiler},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    handle = ctypes.CDLL(str(library))
    handle.fmr_api_version.restype = ctypes.c_int
    assert handle.fmr_api_version() == _header_version() == CURRENT_API_VERSION