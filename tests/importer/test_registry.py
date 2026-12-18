# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.errors import ImporterError
from flagmega.importer import ModelImporterRegistry, ModelImporterSpec, importer_registry


def _layer(_source, _layer, _revision):
    return "layer"


def _model(_source, _revision):
    return "model"


def test_importer_registry_resolves_architecture_or_model_type():
    registry = ModelImporterRegistry()
    spec = registry.register(
        ModelImporterSpec(
            "unit",
            frozenset({"UnitArchitecture"}),
            frozenset({"unit"}),
            _layer,
            _model,
        ))

    assert registry.resolve({"architectures": ["UnitArchitecture"]}, full_model=False) is spec
    assert registry.resolve({"model_type": "unit"}, full_model=True) is spec


def test_importer_registry_rejects_ambiguous_config_instead_of_first_match():
    registry = ModelImporterRegistry()
    registry.register(ModelImporterSpec(
        "architecture-match",
        frozenset({"ArchitectureA"}),
        frozenset(),
        _layer,
    ))
    registry.register(ModelImporterSpec(
        "model-type-match",
        frozenset(),
        frozenset({"model_b"}),
        _layer,
    ))

    with pytest.raises(ImporterError, match="ambiguous.*architecture-match.*model-type-match"):
        registry.resolve(
            {"architectures": ["ArchitectureA"], "model_type": "model_b"},
            full_model=False,
        )


def test_importer_registry_reports_missing_full_model_capability():
    registry = ModelImporterRegistry()
    registry.register(ModelImporterSpec(
        "layer-only",
        frozenset(),
        frozenset({"layer_only"}),
        _layer,
    ))

    with pytest.raises(ImporterError, match="no full-model importer"):
        registry.resolve({"model_type": "layer_only"}, full_model=True)


def test_builtin_registry_rejects_contradictory_qwen_identity():
    with pytest.raises(ImporterError, match="ambiguous.*qwen3.*qwen3.5"):
        importer_registry.resolve(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3_5",
            },
            full_model=False,
        )


def test_numerical_profiles_are_explicit_immutable_and_never_silently_fall_back():
    transform = lambda module: ("profiled", module)
    profiles = {"unit-runtime-v1": transform}
    spec = ModelImporterSpec("unit", frozenset(), frozenset({"unit"}), _layer, numerical_profiles=profiles)
    profiles.clear()
    assert spec.numerical_transform("unit-runtime-v1")("ir") == ("profiled", "ir")
    assert spec.numerical_transform("default")("ir") == "ir"
    assert spec.numerical_transform("nncase")("ir") == "ir"
    with pytest.raises(TypeError):
        spec.numerical_profiles["new"] = transform
    with pytest.raises(ImporterError, match="does not support numerical profile"):
        spec.numerical_transform("unit-runtime-v2")


@pytest.mark.parametrize("profiles", [{"default": lambda value: value}, {"nncase": lambda value: value},
                                      {"bad": None}, {"": lambda value: value}])
def test_importer_rejects_invalid_numerical_profile_registration(profiles):
    with pytest.raises(ImporterError, match="Numerical profiles require"):
        ModelImporterSpec("unit", frozenset(), frozenset({"unit"}), _layer, numerical_profiles=profiles)


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4exp"])
def test_qwen4_registry_supports_full_model_decode(model_type):
    spec = importer_registry.resolve({"model_type": model_type}, full_model=True)
    assert spec.name == "qwen4_moe"
    assert "decode-1" in spec.execution_modes


def test_execution_modes_extend_registry_and_cli(monkeypatch):
    from flagmega import cli
    from flagmega.importer.core.model import register_builtin_importers
    from flagmega.importer.core.registry import EXECUTION_MODES

    registry = ModelImporterRegistry()
    register_builtin_importers(registry)
    assert [spec.name for spec in registry.specs] == [spec.name for spec in importer_registry.specs]
    for actual, expected in zip(registry.specs, importer_registry.specs, strict=True):
        assert actual.architectures == expected.architectures
        assert actual.model_types == expected.model_types
        assert actual.execution_modes == expected.execution_modes
    assert registry.execution_modes == tuple(sorted(EXECUTION_MODES))
    registry.register_execution_mode("external-step")
    spec = registry.register(ModelImporterSpec(
        "unit", frozenset(), frozenset({"unit"}), _layer, execution_modes=frozenset({"unit-step"}),
    ))
    assert registry.execution_modes == tuple(sorted((*EXECUTION_MODES, "external-step", "unit-step")))
    assert registry.resolve({"model_type": "unit"}, full_model=False) is spec
    monkeypatch.setattr(cli, "importer_registry", registry)
    for command in ("import", "compile"):
        argv = [command, "--model", "checkpoint", "--mode", "unit-step", "--output", "out"]
        if command == "compile":
            argv.extend(["--target", "nvidia-sm90"])
        assert cli._parser().parse_args(argv).mode == "unit-step"


@pytest.mark.parametrize("mode", ["", "Uppercase", "-leading", "with space", "under_score", 17])
def test_importer_spec_rejects_invalid_execution_mode(mode):
    with pytest.raises(ImporterError, match="canonical identifiers"):
        ModelImporterSpec("unit", frozenset(), frozenset({"unit"}), _layer, execution_modes=[mode])
