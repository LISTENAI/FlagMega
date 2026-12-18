# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ source configuration shared with implementation selection."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

from flagmega.errors import CodegenError


@dataclass(frozen=True)
class CppCodegenConfig:
    """Tuning values shared by every entry in one C++ source package."""

    block_threads: int | None = None
    tiled_depth: int = 2
    use_sme: bool = True
    sme_slots: int = 4
    sme_pad: int = 0
    qkv_tiled: bool = False
    qkv_hoist: bool = False
    qkv_pair: bool = True
    narrow_loads: bool = False

    def __post_init__(self) -> None:
        if self.block_threads is not None and (type(self.block_threads) is not int or self.block_threads <= 0):
            raise CodegenError("CppCodegenConfig.block_threads must be a positive integer or None.")
        if type(self.tiled_depth) is not int or self.tiled_depth <= 0:
            raise CodegenError("CppCodegenConfig.tiled_depth must be a positive integer.")
        if type(self.sme_slots) is not int or self.sme_slots <= 0:
            raise CodegenError("CppCodegenConfig.sme_slots must be a positive integer.")
        if type(self.sme_pad) is not int or self.sme_pad < 0:
            raise CodegenError("CppCodegenConfig.sme_pad must be a non-negative integer.")
        for item in fields(self):
            if type(item.default) is bool and type(getattr(self, item.name)) is not bool:
                raise CodegenError(f"CppCodegenConfig.{item.name} must be a boolean.")

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> CppCodegenConfig:
        if not isinstance(data, Mapping) or data.keys() != {item.name for item in fields(cls)}:
            raise CodegenError("Invalid C++ codegen configuration.")
        return cls(**data)

    @classmethod
    def from_env_or_defaults(cls, env: Mapping[str, str] | None = None) -> CppCodegenConfig:
        source = os.environ if env is None else env

        def int_env(name: str, default: int) -> int:
            raw = source.get(name)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError as error:
                raise CodegenError(f"{name} must be an integer.") from error

        return cls(
            block_threads=int_env("FLAGMEGA_CPP_BLOCK_THREADS", 0) if "FLAGMEGA_CPP_BLOCK_THREADS" in source else None,
            tiled_depth=int_env("FLAGMEGA_CPP_TILED_DEPTH", 2),
            use_sme=source.get("FLAGMEGA_CPP_SME", "1") == "1",
            sme_slots=int_env("FLAGMEGA_CPP_SME_SLOTS", 4),
            sme_pad=int_env("FLAGMEGA_CPP_SME_PAD", 0),
            qkv_tiled=source.get("FLAGMEGA_CPP_QKV_TILED", "0") == "1",
            qkv_hoist=source.get("FLAGMEGA_CPP_QKV_HOIST", "0") == "1",
            qkv_pair=source.get("FLAGMEGA_CPP_QKV_PAIR", "1") == "1",
            narrow_loads=source.get("FLAGMEGA_CPP_NARROW_LOADS", "0") == "1",
        )


def validate_cpp_max_registers(
    value: int | None, *, target: str, codegen_backend: str = "cpp",
    emit_executable: bool = True,
) -> None:
    """Reject unsupported resource requests before compilation or output writes."""
    if value is None:
        return
    if type(value) is not int or not 1 <= value <= 255:
        raise CodegenError("cpp_max_registers must be an integer between 1 and 255.")
    if (codegen_backend != "cpp" or not emit_executable
            or str(target) not in {"nvidia-sm89", "nvidia-sm90", "nvidia-sm120"}):
        raise CodegenError(
            "cpp_max_registers requires an executable NVIDIA C++ artifact."
        )
