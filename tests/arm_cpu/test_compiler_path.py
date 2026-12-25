# Copyright (c) 2026 FlagMega Contributors.
# SPDX-License-Identifier: Apache-2.0

import shutil
import sys

import pytest

import flagmega.codegen.cpp.build


def test_compiler_path(monkeypatch):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("c++ not found")
    monkeypatch.setenv("FLAGMEGA_CPU_CXX", "c++")
    actual = str(
        flagmega.codegen.cpp.build.resolve_toolchain("cpu-aarch64").compiler
    )
    assert actual == cxx and actual.startswith("/")


def test_explicit_relative_compiler_path(tmp_path, monkeypatch):
    compiler = tmp_path / "local-cxx"
    compiler.symlink_to(sys.executable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLAGMEGA_CPU_CXX", "./local-cxx")
    assert flagmega.codegen.cpp.build.resolve_toolchain("cpu-aarch64").compiler == compiler
