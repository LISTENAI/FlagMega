# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and normalize explicit native program launch requests."""

import keyword
from collections.abc import Mapping

from flagmega.errors import IRVerificationError
from flagmega.ir.schemas.launch_geometry import is_register_budget


def _supports_static_shared(capability):
    """Accept a declared target capability or the NVIDIA compiler option."""
    if "enable_static_shared" in getattr(capability, "supported_program_compile_options", ()):
        return True
    supports = getattr(capability, "supports_program_compile_option", None)
    return supports is not None and supports("enable_static_shared")


def _valid_symbol(symbol):
    return (
        isinstance(symbol, str)
        and symbol.isidentifier()
        and not keyword.iskeyword(symbol)
        and not symbol.startswith("_flagmega_build_")
        and symbol not in {"FLAGMEGA_KERNEL_PROGRAMS", "FLAGMEGA_FUNCTION_OFFSET_TABLES", "FLAGMEGA_PROGRAM_EXECUTION"}
    )


def target_kernel_programs(module, capability):
    """Normalize explicit target requests while enforcing machine limits."""
    raw = module.metadata.get("kernel_program_partition")
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or not raw:
        raise IRVerificationError("Kernel program partition must be a non-empty sequence.", stage=module.stage)
    from flagmega.ir.schemas.program_execution import verify_program_execution
    execution = verify_program_execution(module)
    programs = []
    symbols = set()
    for request in raw:
        if not isinstance(request, Mapping) or set(request) - {
            "symbol",
            "calls",
            "num_warps",
            "grid",
            "depends_on",
            "tasks_per_owner",
            "execution_mesh",
            "program_kind",
            "data_placement",
            "launch_recipe",
            "maxnreg",
            "function",
            "enable_static_shared",
            "launch_pdl",
            "requires_grid_wide_sync",
        }:
            raise IRVerificationError("Kernel program request has unknown fields.", stage=module.stage)
        symbol = request.get("symbol")
        calls = request.get("calls")
        warps = request.get("num_warps")
        if not _valid_symbol(symbol) or symbol in symbols:
            raise IRVerificationError("Kernel program symbols must be unique Python identifiers.", stage=module.stage)
        if not isinstance(calls, (tuple, list)) or not calls or any(not isinstance(c, str) or not c for c in calls):
            raise IRVerificationError(
                "Kernel program calls must be a non-empty sequence of call ids.", stage=module.stage
            )
        if (
            type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
            or warps * capability.warp_size > capability.max_threads_per_block
        ):
            raise IRVerificationError(
                "Kernel program num_warps exceeds the target resource contract.", stage=module.stage
            )
        # num_warps is owned by TIR/Kernel and constrained by Distribution: see
        # ir/tir/execution/execution_function.py. It is validated per program because the
        # register budget is a property of the program, not of the operators,
        # so it must be re-derived after a partition change rather than
        # inherited from a whole-model figure.
        grid = request.get("grid")
        tasks = request.get("tasks_per_owner", 1)
        if type(tasks) is not int or tasks < 1:
            raise IRVerificationError("Kernel program tasks_per_owner must be a positive integer.", stage=module.stage)
        if grid is not None and (
            not isinstance(grid, (tuple, list))
            or len(grid) != 3
            or any(type(value) is not int or value <= 0 for value in grid)
        ):
            raise IRVerificationError("Kernel program grid must contain three positive integers.", stage=module.stage)
        symbols.add(symbol)
        maxnreg = _verify_launch_options(request, capability, module.stage)
        mesh_fields = {"execution_mesh", "program_kind", "data_placement"}
        present = mesh_fields.intersection(request)
        if present and present != mesh_fields:
            raise IRVerificationError(
                "Execution program mesh/kind/data mapping must be supplied together.", stage=module.stage
            )
        if present:
            from flagmega.abi.package.package_plan import verify_program_mesh
            from flagmega.ir.schemas.execution_mesh import KernelProgramKind
            verify_program_mesh(module, request)
            try:
                KernelProgramKind(request['program_kind'])
            except (ValueError, TypeError) as exc:
                raise IRVerificationError('Unknown kernel program kind.', stage=module.stage) from exc
        programs.append(
            {
                "symbol": symbol,
                "calls": tuple(calls),
                "num_warps": warps,
                **({"function": request["function"]} if execution is not None else {}),
                **({key: request[key] for key in mesh_fields} if present else {}),
                **({"launch_recipe": request["launch_recipe"]} if "launch_recipe" in request else {}),
                **({"launch_pdl": request["launch_pdl"]} if "launch_pdl" in request else {}),
                **({"maxnreg": maxnreg} if maxnreg is not None else {}),
                **(
                    {key: request[key] for key in ("enable_static_shared", "requires_grid_wide_sync") if key in request}
                ),
                **({"grid": tuple(request["grid"])} if "grid" in request else {}),
                **({"tasks_per_owner": tasks} if "tasks_per_owner" in request else {}),
                **(
                    {"depends_on": tuple(request["depends_on"])}
                    if "depends_on" in request and isinstance(request["depends_on"], (tuple, list))
                    else {}
                ),
            }
        )
    from flagmega.ir.schemas.program_order import program_ancestors
    program_ancestors(raw)
    return tuple(programs)


def _verify_launch_options(request, capability, stage):
    if 'launch_pdl' in request and (
            type(request['launch_pdl']) is not bool
            or 'launch_pdl' not in getattr(capability, 'supported_program_compile_options', ())
            or (request['launch_pdl'] and not getattr(capability, 'supports_pdl', False))):
        raise IRVerificationError("launch_pdl requires a strict bool and a PDL-capable target.", stage=stage)
    maxnreg = request.get('maxnreg')
    if maxnreg is not None and (not is_register_budget(maxnreg)
            or 'maxnreg' not in getattr(capability, 'supported_program_compile_options', ())):
        raise IRVerificationError('Program register cap is unsupported by this target/resource contract.', stage=stage)
    if 'enable_static_shared' in request and (
        type(request['enable_static_shared']) is not bool or not _supports_static_shared(capability)
    ):
        raise IRVerificationError('Program enable_static_shared must be a supported strict bool.', stage=stage)
    if request.get('launch_pdl') and request.get('requires_grid_wide_sync') is True:
        raise IRVerificationError('PDL programs cannot require grid-wide synchronization.', stage=stage)
    if 'requires_grid_wide_sync' in request and type(request['requires_grid_wide_sync']) is not bool:
        raise IRVerificationError('Program requires_grid_wide_sync must be a strict bool.', stage=stage)
    return maxnreg
