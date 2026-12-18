# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility API for target-specific compilation controls."""

from flagmega.runtime.hal import builtin_device_hal


def compilation_options(contract, target="nvidia-sm90", **options):
    return builtin_device_hal(target).compilation_options(contract, target, **options)


def compilation_knobs(target="nvidia-sm90"):
    return builtin_device_hal(target).compilation_knobs(target)
