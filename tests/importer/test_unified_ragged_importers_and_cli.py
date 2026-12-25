# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.cli import main


@pytest.mark.parametrize("command", ["import", "compile"])
def test_import_cli_exposes_dynamic_options(command, capsys):
    with pytest.raises(SystemExit, match="0"):
        main([command, "--help"])
    help_text = capsys.readouterr().out
    assert "--mode " not in help_text
    assert "--num-tokens" not in help_text
    for option in ("--buckets", "--no-shape-bucket", "--max-num-seqs", "--max-batched-tokens", "--entry", "--bucket"):
        assert option in help_text


@pytest.mark.parametrize("command", ["import", "compile"])
def test_import_cli_rejects_legacy_mode(command, capsys, tmp_path):
    args = [command, "--model", "unused", "--output", str(tmp_path / "unused")]
    if command == "compile":
        args += ["--target", "nvidia-sm120"]
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--mode", "decode-1"])
    assert "unrecognized arguments: --mode decode-1" in capsys.readouterr().err


@pytest.mark.full_model
def test_llama_dynamic_import_and_multi_bucket_executable(tmp_path, capsys):
    import json

    from safetensors.torch import save_file

    from flagmega.ir import DimVar, load_module
    from flagmega.ir.schemas.decode_geometry import is_exact_single_token
    from tests.importer.llama3.test_llama3_importer import _checkpoint, _config

    config = _config(num_hidden_layers=1)
    source = _checkpoint(config)
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(config))
    save_file({key: source.load_tensor(key) for key in source.keys}, checkpoint / "model.safetensors")

    imported = tmp_path / "imported.py"
    model_args = ["--model", str(checkpoint), "--full-model", "--buckets", "1,2-16"]
    assert main(["import", *model_args, "--output", str(imported), "--json"]) == 0
    assert main(["verify", str(imported), "--expect-stage", "imported",
                 "--expect-dialect", "high_level", "--json"]) == 0
    module = load_module(imported)
    assert module.function_map["main"].parameters[:3] == ("input_ids", "positions", "logits_indices")
    assert module.node_map["input_ids"].type.shape == (DimVar("tokens", 1, 16),)
    assert module.metadata["shape_bucket"]["schema"] == "flagmega.shape-bucket/v2"
    assert not is_exact_single_token(module)

    output = tmp_path / "artifact"
    assert main(["compile", *model_args, "--target", "nvidia-sm120", "--emit-executable",
                 "--output", str(output), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(output), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert [bucket["ranges"]["tokens"] for bucket in manifest["buckets"]] == [[1, 1], [2, 16]]


@pytest.mark.full_model
def test_qwen35_moe_multibucket_shares_verified_readonly_image(tmp_path, capsys):
    import json

    from safetensors.torch import save_file

    from tests.importer.qwen3_5_moe.helpers import checkpoint, configuration

    source = checkpoint(configuration(("linear_attention", "full_attention")), with_values=True)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(source.config)))
    save_file({key: source.load_tensor(key) for key in source.keys}, model / "model.safetensors")
    output = tmp_path / "artifact"
    assert main(["compile", "--model", str(model), "--full-model", "--max-num-seqs", "2",
                 "--buckets", "1,2-16", "--target", "nvidia-sm120", "--emit-executable",
                 "--output", str(output), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(output), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert [bucket["ranges"]["tokens"] for bucket in manifest["buckets"]] == [[1, 1], [2, 16]]
    assert manifest["shared_readonly"]["segment_nbytes"] > 0


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5_moe"])
def test_import_refines_geometry_without_staticizing_intervals(family, tmp_path, capsys):
    import json

    from safetensors.torch import save_file

    from flagmega.ir import DimConst, DimVar, load_module
    from flagmega.ir.schemas.decode_geometry import is_exact_single_token
    from tests.importer.qwen3_5_moe.helpers import checkpoint as moe_checkpoint
    from tests.integration.qwen3.helpers import full_checkpoint

    source = full_checkpoint() if family == "qwen3" else moe_checkpoint(with_values=True)
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(dict(source.config)))
    save_file({key: source.load_tensor(key) for key in source.keys}, checkpoint / "model.safetensors")

    path = tmp_path / "imported.py"
    model_args = ["--model", str(checkpoint), "--full-model", "--buckets", "1,2-16", "--max-num-seqs", "4"]
    status = main(["import", *model_args, "--output", str(path), "--json"])
    assert status == 0, capsys.readouterr()
    assert main(["verify", str(path), "--expect-stage", "imported", "--expect-dialect", "high_level"]) == 0
    module = load_module(path)
    assert module.node_map["positions"].type.shape == (DimVar("tokens", 1, 16),)
    assert module.node_map["logits_indices"].type.shape == (DimVar("logits_rows", 1, 4),)
    for bucket, axis in (("decode", DimConst(1)), ("2-16", DimVar("tokens", 2, 16))):
        refined = tmp_path / f"{bucket}.py"
        status = main(["stage", "bind-shape-buckets", "--input", str(path), "--target", "nvidia-sm120",
                       "--bucket", bucket, "--output", str(refined), "--json"])
        assert status == 0, capsys.readouterr()
        assert main(["verify", str(refined), "--expect-stage", "shape_buckets_bound",
                     "--expect-dialect", "high_level"]) == 0
        module = load_module(refined)
        assert module.node_map["input_ids"].type.shape == (axis,)
        assert is_exact_single_token(module) is (bucket == "decode")
