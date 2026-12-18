# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import targets
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def test_iluvatar_target_resolves_platform_templates():
    target = targets.get_target("iluvatar-bi-v150")
    assert (target.codegen_platform, target.codegen_architecture) == ("iluvatar", "bi_v150")
    spec = KernelTemplateSpec(
        "dense_matmul", "packed_k_major_gemv", target.codegen_platform, target.codegen_architecture,
    )
    assert TritonTemplateRegistry().resolve(spec) == (
        "kernels/matmul/dense_matmul/platforms/iluvatar/bi_v150/packed_k_major_gemv.py.jinja"
    )
