# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


@pytest.mark.parametrize(("family", "variant"), [
    *((family, "q8_r003_v2") for family in (
        "q8_1_prepare", "iq4_q8_glu", "iq4_q8_interleaved", "iq4_q8_projection",
    )),
    *((family, "q8_r006_consumer_barrier_v3") for family in (
        "iq4_q8_glu", "iq4_q8_interleaved", "iq4_q8_projection",
    )),
    *(("iq4_q8_glu", variant) for variant in (
        "r006_glu_persistent_v1", "r006_glu_transport_t1", "r006_glu_transport_t2",
        "r006_glu_transport_t3", "r047_glu_occupancy_v1", "r047_glu_occupancy_ws_v1",
    )),
    ("iq4_q8_projection", "r006_glu_transport_t3"),
])
def test_retained_iq4_template_imports_resolve(family, variant):
    has_two_banks = family == "iq4_q8_glu" or variant == "r006_glu_transport_t3"
    banks = ("gate", "up") if has_two_banks else ("gate",)
    pointers = ("q8", "weight0", "weight1", "out0", "out1")
    segments = (128, 32, 8, 8) if variant == "r006_glu_transport_t2" else (170,)
    channels = [
        dict(
            name=bank, reader_parameter=f"{bank}_reader", writer_parameter=f"{bank}_writer",
            fields=[dict(name=f"{bank}_s{i}") for i in range(len(segments))],
        )
        for bank in banks
    ]
    call = dict(
        family=family, variant=variant, symbol="test_kernel",
        pointers=pointers, signature=", ".join(pointers),
        constexprs={"ROWS": 2}, cta_warps=8,
        pipeline_channels=channels,
        pipeline_producer_parameters=tuple(c["writer_parameter"] for c in channels),
        pipeline_consumer_parameters=tuple(c["reader_parameter"] for c in channels),
        pipeline_commits_per_invocation=2, persistent_commits_per_column=1,
        transport_descriptors=tuple(f"{bank}_map{i}" for bank in banks for i in range(len(segments))),
        transport_segments=segments, transport_kind="tma",
        transport_block_shape=(1, 256, 16), transport_n=17408, transport_k=5120,
        transport_mode={"iq4_q8_projection": 0, "iq4_q8_interleaved": 2}.get(family, 1),
        packet_mode="cached_tables", consumer_mode="compute", barrier_batch_g=1,
        rows_per_transaction=1, producer_warps=1, producer_pipeline="serial",
        single_epoch=False, cp_merged_tail=False, cp_aligned_carrier=False,
        diagnostic_no_output=False,
    )
    # The occupancy renderer's legacy warp-specialized path includes the
    # standalone template using the original occupancy variant name.
    if variant.startswith("r047_"):
        call.update(variant="r047_glu_occupancy_v1", transport_kind="cp_async", transport_descriptors=())

    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, variant), {"render_calls": [call]},
    )
    tree = ast.parse(rendered.source, filename=rendered.template)
    assert any(isinstance(node, ast.FunctionDef) for node in tree.body)
    imports = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module and node.module.startswith("flagmega.")
    ]
    assert imports
    # Execute only the imports. Resolving the named objects requires no GPU.
    exec(compile(ast.Module(body=imports, type_ignores=[]), rendered.template, "exec"), {})
