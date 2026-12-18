# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call identities and verified arguments for source template encoders."""

import re
from collections.abc import Mapping

from flagmega.errors import CodegenError


def call_runtime_arguments(raw) -> list[str]:
    arguments: list[str] = []
    for group in ("inputs", "outputs", "workspaces"):
        parameters = raw.get(group, ())
        if not isinstance(parameters, (tuple, list)):
            raise CodegenError(f"TIR call has no {group!r} parameter list.")
        for parameter in parameters:
            if not isinstance(parameter, Mapping):
                raise CodegenError("TIR call parameter binding must be a mapping.")
            buffers = parameter.get("buffers", ())
            if not isinstance(buffers, (tuple, list)):
                raise CodegenError("TIR call buffer binding must be a sequence.")
            for binding in buffers:
                if not isinstance(binding, Mapping):
                    raise CodegenError("TIR call buffer binding must be a mapping.")
                abi = binding.get("abi")
                if not isinstance(abi, Mapping):
                    raise CodegenError("TIR call buffer has no physical ABI.")
                if binding.get("runtime_value_kind") == "immediate":
                    continue
                argument = binding.get("runtime_argument")
                if not isinstance(argument, str):
                    raise CodegenError("TIR call buffer has no runtime argument.")
                if argument not in arguments:
                    arguments.append(argument)
                for dependency in binding.get("address_arguments", ()):
                    if dependency not in arguments:
                        arguments.append(dependency)
    return arguments


def call_symbol(function_name: str, ordinal: int, call_id: str) -> str:
    function_stem = re.sub(
        r"[^a-zA-Z0-9_]+", "_", function_name
    ).strip("_").lower()
    call_stem = re.sub(
        r"[^a-zA-Z0-9_]+", "_", call_id
    ).strip("_").lower()
    return f"_flagmega_{function_stem}_call_{ordinal}_{call_stem}"


def call_metadata(raw, function_name, ordinal):
    if not isinstance(raw, Mapping):
        raise CodegenError("TIR kernel_calls entries must be mappings.")
    family = str(raw.get("family", ""))
    facts = raw.get("facts", {})
    if not isinstance(facts, Mapping):
        raise CodegenError("TIR call facts must be a mapping.")
    internal_grid_barriers = facts.get("internal_grid_barriers", 0)
    if (
        isinstance(internal_grid_barriers, bool)
        or not isinstance(internal_grid_barriers, int)
        or internal_grid_barriers < 0
    ):
        raise CodegenError(
            "TIR internal_grid_barriers fact must be a non-negative integer."
        )
    call = {
        **dict(raw),
        "ordinal": ordinal,
        "call": str(raw.get("call", "")),
        "symbol": call_symbol(
            function_name, ordinal, str(raw.get("call", ""))
        ),
        "family": family,
        "variant": str(raw.get("variant", "")),
        "execution_kind": str(raw.get("execution_kind", "")),
        "internal_grid_barriers": internal_grid_barriers,
        "arguments": call_runtime_arguments(raw),
    }
    call["signature"] = ", ".join(call["arguments"])
    return call


def encoder_arguments(raw, family, owned_pool_origins, readonly_device_views):
    encoder_raw = raw
    if owned_pool_origins:
        encoder_raw = {**raw, "owned_pool_origins": owned_pool_origins}
    if readonly_device_views:
        device_views = {}
        for argument in raw.get("inputs", ()):
            for binding in argument.get("buffers", ()):
                view = readonly_device_views.get(binding["actual"])
                if view is not None:
                    if family != "dense_matmul_glu" or argument["formal"] not in {"gate_weight", "up_weight"}:
                        raise CodegenError("Readonly device view reached an incompatible family operand.")
                    device_views[argument["formal"]] = view
        if device_views:
            encoder_raw = {**encoder_raw, "readonly_device_views": device_views}
    return encoder_raw
