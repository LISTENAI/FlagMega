# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega import ir
from flagmega.cli import main
from tests.gdn.recurrent_helpers import recurrent_case


@pytest.mark.parametrize("tokens", [1, 3])
def test_ascend_contiguous_recurrence_has_affine_state_and_no_core_workspace(tmp_path, capsys, tokens):
    _, attrs, types, _ = recurrent_case(tokens=tokens, dimension=64, value_dimension=64)
    checkpoint = tmp_path / "imported.py"
    artifact = tmp_path / "artifact"

    class Recurrent(ir.Module):
        def forward(self):
            inputs = {name: self.input(name, value_type, id=name) for name, value_type in types.items()}
            result = ir.F.nn.gated_delta_net_recurrent_core(**inputs, **attrs, name="recurrent")
            self.function("main", tuple(inputs.values()), (ir.F.tensors.get_item(result, 0),))

    ir.emit_module(Recurrent(dialect="high_level", stage="imported", entry="main").build(), checkpoint)

    assert main(["resume", "--input", str(checkpoint), "--target", "ascend-910",
                 "--emit-executable", "--output", str(artifact), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()
    source = (artifact / "generated_kernels.py").read_text()
    ast.parse(source)
    assert "# flagmega-kernel: gdn_recurrent/contiguous platform=ascend architecture=c220" in source
    assert "v_offsets[:, None] * 64 + key_offsets[None, :]" in source
    assert source.count("tl.debug_barrier()") == (tokens > 1)
    assert "core_scratch" not in source
    for forbidden in ("libdevice", "tle.gpu", "inline_asm_elementwise", "tl.div_rn", "uint8 >>",
                      "tl.uint16", "tl.uint32", "tl.uint64", "tl.float64"):
        assert forbidden not in source


def test_ascend_checked_compile_options_validate_pipeline_depth():
    from flagmega.errors import ArtifactError
    from flagmega.runtime._legacy_residency import apply_program_compile_options

    spec = {"compile_options": {"num_stages": 2}}
    apply_program_compile_options(None, spec, "ascend-910", {"num_stages": 2})
    with pytest.raises(ArtifactError, match="conflict"):
        apply_program_compile_options(None, spec, "ascend-910", {"num_stages": 1})
    with pytest.raises(ArtifactError, match="Invalid Ascend launch option"):
        apply_program_compile_options(
            None, {"compile_options": {"num_stages": True}}, "ascend-910", {"num_stages": 1},
        )
