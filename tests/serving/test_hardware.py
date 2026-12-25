# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from flagmega.errors import ArtifactError
from flagmega.serving.hardware import (
    HardwareProfile,
    detect_hardware,
    parse_hardware_spec,
    resolve_hardware,
    select_matching_variant,
)


def _fake_cuda_torch(*, name, major, minor, sm_count, total_memory=16 * 1024**3, hip=None, corex=False, gcn_arch=""):
    props = SimpleNamespace(
        name=name,
        major=major,
        minor=minor,
        multi_processor_count=sm_count,
        total_memory=total_memory,
        gcnArchName=gcn_arch,
    )
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda device: props,
    )
    return SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip=hip), corex=corex)


def _fake_ascend_torch(*, name, cube_core_num, total_memory=64 * 1024**3):
    props = SimpleNamespace(name=name, cube_core_num=cube_core_num, total_memory=total_memory)
    cuda = SimpleNamespace(is_available=lambda: False)
    npu = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda device: props)
    return SimpleNamespace(cuda=cuda, npu=npu, version=SimpleNamespace(hip=None))


def test_detect_nvidia_rtx5060ti_and_h800():
    torch_5060ti = _fake_cuda_torch(name="NVIDIA GeForce RTX 5060 Ti", major=12, minor=0, sm_count=36)
    profile = detect_hardware(torch_module=torch_5060ti)
    assert profile.vendor == "nvidia"
    assert profile.target == "nvidia-sm120"
    assert profile.hardware == "nvidia-rtx5060ti"
    assert profile.device == "cuda:0"
    assert profile.detected is True
    assert profile.match_keys()[:2] == ("nvidia-rtx5060ti", "rtx5060ti")
    # Architecture-only tokens are never used as card-model fallback keys.
    assert "nvidia-sm120" not in profile.match_keys()

    torch_h800 = _fake_cuda_torch(
        name="NVIDIA H800 80GB HBM3", major=9, minor=0, sm_count=132, total_memory=80 * 1024**3
    )
    h800 = detect_hardware("cuda:1", torch_module=torch_h800)
    assert h800.target == "nvidia-sm90"
    assert h800.hardware == "nvidia-h800-sxm"
    assert h800.device == "cuda:1"


def test_detect_amd_rocm_iluvatar_ascend_and_cpu(monkeypatch):
    monkeypatch.setattr("flagmega.serving.hardware.platform.machine", lambda: "x86_64")
    torch_amd = _fake_cuda_torch(
        name="AMD Radeon AI PRO R9700", major=12, minor=0, sm_count=64, hip="6.4.0", gcn_arch="gfx1201:sramecc+:xnack-"
    )
    amd = detect_hardware(torch_module=torch_amd)
    assert amd.vendor == "amd"
    assert amd.target == "amd-gfx1201"
    assert amd.hardware == "amd-r9700"

    torch_395 = _fake_cuda_torch(
        name="Radeon 8060S Graphics", major=11, minor=5, sm_count=20,
        total_memory=96 * 1024**3, hip="7.2.0", gcn_arch="gfx1151",
    )
    amd_395 = detect_hardware(torch_module=torch_395)
    assert amd_395.vendor == "amd"
    assert amd_395.target == "amd-gfx1151"
    assert amd_395.hardware == "amd-ryzen-ai-max-395"
    assert parse_hardware_spec("8060s") == ("amd", "amd-gfx1151", "gfx1151", "amd-ryzen-ai-max-395")
    assert parse_hardware_spec("ryzen-ai-max-395") == ("amd", "amd-gfx1151", "gfx1151", "amd-ryzen-ai-max-395")

    # Other gfx1151 SKUs (e.g. 32-CU Radeon 8050S) and ambiguous gfx1151 names must NOT map to 395.
    torch_8050s = _fake_cuda_torch(
        name="Radeon 8050S Graphics", major=11, minor=5, sm_count=16,
        total_memory=64 * 1024**3, hip="7.2.0", gcn_arch="gfx1151",
    )
    amd_8050s = detect_hardware(torch_module=torch_8050s)
    assert amd_8050s.target == "amd-gfx1151"
    assert amd_8050s.hardware == "amd-radeon-8050s-graphics"
    assert amd_8050s.hardware != "amd-ryzen-ai-max-395"

    torch_generic_gfx1151 = _fake_cuda_torch(
        name="AMD Radeon Graphics", major=11, minor=5, sm_count=16,
        total_memory=64 * 1024**3, hip="7.2.0", gcn_arch="gfx1151",
    )
    amd_generic = detect_hardware(torch_module=torch_generic_gfx1151)
    assert amd_generic.target == "amd-gfx1151"
    assert amd_generic.hardware == "amd-radeon-graphics"

    torch_corex = _fake_cuda_torch(name="Iluvatar BI-V150", major=7, minor=1, sm_count=32, corex=True)
    corex = detect_hardware(torch_module=torch_corex)
    assert corex.vendor == "iluvatar"
    assert corex.target == "iluvatar-bi-v150"
    assert corex.hardware == "iluvatar-bi-v150"

    torch_ascend = _fake_ascend_torch(name="Ascend910B3", cube_core_num=20)
    ascend = detect_hardware(torch_module=torch_ascend)
    assert ascend.vendor == "ascend"
    assert ascend.target == "ascend-910"
    assert ascend.hardware == "ascend-910b-20aic"
    assert ascend.device == "npu:0"

    torch_cpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    cpu = detect_hardware(torch_module=torch_cpu)
    assert cpu.vendor == "cpu"
    assert cpu.hardware == "cpu"


def test_explicit_hardware_requires_exact_card_model_and_rejects_arch_only():
    assert parse_hardware_spec("5060ti") == ("nvidia", "nvidia-sm120", "sm120", "nvidia-rtx5060ti")
    assert parse_hardware_spec("h800") == ("nvidia", "nvidia-sm90", "sm90", "nvidia-h800-sxm")
    assert parse_hardware_spec("r9700") == ("amd", "amd-gfx1201", "gfx1201", "amd-r9700")

    resolved = resolve_hardware(hardware="rtx5060ti", device="cuda:2")
    assert resolved.target == "nvidia-sm120"
    assert resolved.hardware == "nvidia-rtx5060ti"
    assert resolved.device == "cuda:2"
    assert resolved.detected is False

    # Bare architecture targets must be rejected in favor of a specific card model.
    with pytest.raises(ArtifactError, match="architecture target, not a specific hardware card model"):
        resolve_hardware(hardware="nvidia-sm120")

    with pytest.raises(ArtifactError, match="architecture target, not a specific hardware card model"):
        resolve_hardware(hardware="amd-gfx1201")

    with pytest.raises(ArtifactError, match="Unknown hardware card model"):
        resolve_hardware(hardware="nonexistent-gpu-9999")


def test_variant_selection_requires_exact_card_model_without_arch_fallback():
    profile = HardwareProfile(
        vendor="nvidia",
        target="nvidia-sm120",
        hardware="nvidia-rtx5060ti",
        arch="sm120",
        device="cuda:0",
        vram_bytes=16 * 1024**3,
        detected=True,
    )
    variants = [
        {"id": "sm90-h800-bf16", "target": "nvidia-sm90", "hardware": ["nvidia-h800-sxm"], "path": "h800"},
        {"id": "sm120-rtx5090-nvfp4", "target": "nvidia-sm120", "hardware": ["nvidia-rtx5090"], "path": "5090"},
        {"id": "sm120-generic", "target": "nvidia-sm120", "hardware": [], "path": "sm120"},
        {
            "id": "rtx5060ti-iq4",
            "target": "nvidia-sm120",
            "hardware": ["nvidia-rtx5060ti"],
            "quantization": "iq4",
            "path": "5060ti-iq4",
        },
        {
            "id": "rtx5060ti-nvfp4",
            "target": "nvidia-sm120",
            "hardware": ["nvidia-rtx5060ti"],
            "quantization": "nvfp4",
            "path": "5060ti-nvfp4",
        },
    ]
    assert select_matching_variant(variants, profile)["id"] == "rtx5060ti-iq4"
    assert select_matching_variant(variants, profile, variant_hint="nvfp4")["id"] == "rtx5060ti-nvfp4"

    # Without an exact RTX 5060 Ti variant, neither RTX 5090 nor generic sm120 may be selected.
    with pytest.raises(ArtifactError, match="exact hardware card model 'nvidia-rtx5060ti'"):
        select_matching_variant(variants[:3], profile)

    # Explicitly requesting another card's variant without matching --hardware is rejected.
    with pytest.raises(ArtifactError, match="does not match hardware card model"):
        select_matching_variant(variants, profile, variant_hint="sm90-h800-bf16")

    # CPU profile without explicit --hardware instructs user to pass --hardware.
    cpu_profile = HardwareProfile("cpu", "cpu", "cpu", "cpu", "cpu", detected=True)
    with pytest.raises(ArtifactError, match="Pass --hardware"):
        select_matching_variant(variants, cpu_profile)


def test_qualcomm_x2_elite_extreme_resolution_and_matching():
    assert parse_hardware_spec("x2ee") == ("qualcomm", "hexagon-v81", "v81", "qualcomm-x2-elite-extreme")
    assert parse_hardware_spec("x2e94100") == ("qualcomm", "hexagon-v81", "v81", "qualcomm-x2-elite-extreme")
    assert parse_hardware_spec("x2-elite") == ("qualcomm", "hexagon-v81", "v81", "qualcomm-x2-elite")

    resolved = resolve_hardware(hardware="qualcomm-x2-elite-extreme")
    assert resolved.vendor == "qualcomm"
    assert resolved.target == "hexagon-v81"
    assert resolved.arch == "v81"
    assert resolved.device == "hexagon:0"
    assert "hexagon-v81" not in resolved.match_keys()

    with pytest.raises(ArtifactError, match="architecture target, not a specific hardware card model"):
        resolve_hardware(hardware="hexagon-v81")

    x2ee_profile = HardwareProfile(
        vendor="qualcomm",
        target="hexagon-v81",
        hardware="qualcomm-x2-elite-extreme",
        arch="v81",
        device="hexagon:0",
        vram_bytes=48 * 1024**3,
        detected=True,
    )
    variants = [
        {"id": "nvidia-rtx5060ti-nvfp4", "target": "nvidia-sm120", "hardware": ["nvidia-rtx5060ti"], "quantization": "nvfp4"},
        {
            "id": "qualcomm-x2-elite-extreme-q4_k_m",
            "target": "hexagon-v81",
            "hardware": ["qualcomm-x2-elite-extreme"],
            "quantization": "q4_k_m",
            "min_vram_gb": 48,
            "backend": "hexagon-ggml",
        },
    ]
    assert select_matching_variant(variants, x2ee_profile)["id"] == "qualcomm-x2-elite-extreme-q4_k_m"
    assert select_matching_variant(variants, x2ee_profile, variant_hint="q4_k_m")["id"] == "qualcomm-x2-elite-extreme-q4_k_m"


@pytest.mark.parametrize("name", ["Iluvatar MR-V100", "MR100", "Iluvatar MR100"])
def test_corex_mr100_card_selection(name):
    torch = _fake_cuda_torch(name=name, major=7, minor=1, sm_count=16, corex=True)
    profile = detect_hardware(torch_module=torch)
    assert profile.hardware == "iluvatar-mr100"
    assert profile.target == "iluvatar-mr100"
    assert profile.arch == "ivcore11"
    assert "iluvatar-bi-v150" not in profile.match_keys()
    assert resolve_hardware(hardware=name).hardware == profile.hardware
    variant = {"id": "mr100-w4a16", "hardware": ["iluvatar-mr100"], "target": "iluvatar-mr100"}
    assert select_matching_variant([variant], profile) == variant
    with pytest.raises(ArtifactError):
        select_matching_variant([variant], resolve_hardware(hardware="bi-v150"))
