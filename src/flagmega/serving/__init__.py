# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone artifact-backed text generation and Ollama-compatible serving."""

from .block_manager import PagedKVBlockManager, RecurrentStateSlotManager
from .continuous_engine import ContinuousBatchEngine
from .engine import GenerationResult, TextGenerationEngine
from .hardware import HardwareProfile, detect_hardware, resolve_hardware
from .hub import ArtifactVariant, DownloadedArtifact, ParsedModelRef, download_hub_artifact, parse_model_ref
from .manager import ModelManager, ServeConfig
from .metrics import GenerationMetrics
from .sampling import SamplingConfig
from .scheduler import ContinuousBatchScheduler
from .server import OllamaServer
from .store import InstalledModel, ModelStore

__all__ = [
    "ArtifactVariant",
    "ContinuousBatchEngine",
    "ContinuousBatchScheduler",
    "DownloadedArtifact",
    "GenerationMetrics",
    "GenerationResult",
    "HardwareProfile",
    "InstalledModel",
    "ModelManager",
    "ModelStore",
    "OllamaServer",
    "PagedKVBlockManager",
    "ParsedModelRef",
    "RecurrentStateSlotManager",
    "SamplingConfig",
    "ServeConfig",
    "TextGenerationEngine",
    "detect_hardware",
    "download_hub_artifact",
    "parse_model_ref",
    "resolve_hardware",
]
