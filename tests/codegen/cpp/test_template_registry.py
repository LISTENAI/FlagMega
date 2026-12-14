# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.cpp.templates import CppKernelTemplateSpec, CppTemplateRegistry


def test_custom_root_orders_candidates_by_specialization_before_layout(tmp_path):
    registry = CppTemplateRegistry(tmp_path)
    spec = CppKernelTemplateSpec("embedding", "decode", "nvidia", "sm90")
    cat_arch = "kernels/embedding/embedding/platforms/nvidia/sm90/decode.cpp.jinja"
    flat_arch = "kernels/embedding/platforms/nvidia/sm90/decode.cpp.jinja"
    cat_platform = "kernels/embedding/embedding/platforms/nvidia/decode.cpp.jinja"
    flat_platform = "kernels/embedding/platforms/nvidia/decode.cpp.jinja"
    cat_generic = "kernels/embedding/embedding/decode.cpp.jinja"
    flat_generic = "kernels/embedding/decode.cpp.jinja"

    for relative in (cat_generic, flat_arch):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert registry.resolve(spec) == flat_arch

    (tmp_path / flat_arch).unlink()
    (tmp_path / cat_generic).unlink()
    for relative in (flat_generic, cat_platform):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert registry.resolve(spec) == cat_platform
    assert registry.candidates(spec) == (
        cat_arch, flat_arch, cat_platform, flat_platform, cat_generic, flat_generic,
    )
