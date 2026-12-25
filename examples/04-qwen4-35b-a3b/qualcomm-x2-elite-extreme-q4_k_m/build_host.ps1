# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Builds the shared Windows ARM64 FastRPC transport and FlagMega native runtime into $OUT, after `. .\env.ps1`.
$ErrorActionPreference = "Stop"
& (Join-Path $FM "src\flagmega\runtime\device\hexagon_host\windows\build.ps1") -OutDir $OUT -ClangCl $CLANG_CL
