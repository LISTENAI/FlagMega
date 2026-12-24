# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model importers. Qwen3.5/3.8 support is registered explicitly."""

from flagmega.importer.core.checkpoint import (
    Checkpoint,
    DirectoryCheckpoint,
    GGUFCheckpoint,
    MemoryCheckpoint,
    TensorByteRange,
    TensorInfo,
    checkpoint_from_path,
)
from flagmega.importer.core.model import apply_numerical_profile, import_model, import_model_layer, importer_registry
from flagmega.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.importer.core.source import (
    SOURCE_LOCATION_SCHEMA,
    ImportSourceLocation,
    attach_import_source_locations,
    source_location_of,
)
from flagmega.importer.ggml_decoder import GgmlDecoderConfig, GgmlDecoderImporter
from flagmega.importer.gguf_in_place import InPlaceGGUFCheckpoint
from flagmega.importer.models.qwen3.importer import (
    Qwen3LayerConfig,
    Qwen3LayerImporter,
    Qwen3ModelImporter,
    import_qwen3_layer,
    import_qwen3_model,
)
from flagmega.importer.models.qwen3_5.common import Qwen35Layer0Importer, Qwen35LayerConfig, import_qwen3_8_layer0
from flagmega.importer.models.qwen3_5.config import Qwen35MoeConfig
from flagmega.importer.models.qwen3_5.dense import supports_sm120_ordinary_decode as supports_sm120_ordinary_decode
from flagmega.importer.models.qwen3_5.dflash import DFlashImporter, import_dflash
from flagmega.importer.models.qwen3_5.moe import Qwen35MoeImporter
from flagmega.importer.models.qwen3_5.mtp import Qwen35MTPImporter, import_qwen35_mtp
from flagmega.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3, VLLM_INDUCTOR_LEVEL3
from flagmega.importer.qwen4_exp import Qwen4ExpConfig, Qwen4ExpImporter

__all__ = [
    "Checkpoint",
    "DirectoryCheckpoint",
    "GGUFCheckpoint",
    "MemoryCheckpoint",
    "ModelImporterRegistry",
    "ModelImporterSpec",
    "ImportSourceLocation",
    "SOURCE_LOCATION_SCHEMA",
    "Qwen3LayerConfig",
    "Qwen3LayerImporter",
    "Qwen3ModelImporter",
    "Qwen35Layer0Importer",
    "Qwen35LayerConfig",
    "Qwen35MTPImporter",
    "import_qwen35_mtp",
    "DFlashImporter",
    "import_dflash",
    "Qwen35MoeConfig",
    "Qwen35MoeImporter",
    "GgmlDecoderConfig",
    "GgmlDecoderImporter",
    "InPlaceGGUFCheckpoint",
    "Qwen4ExpConfig",
    "Qwen4ExpImporter",
    "TensorInfo",
    "TensorByteRange",
    "checkpoint_from_path",
    "attach_import_source_locations",
    "apply_numerical_profile",
    "VLLM_INDUCTOR_LEVEL3",
    "VLLM_AE10_INDUCTOR_LEVEL3",
    "import_model",
    "import_model_layer",
    "importer_registry",
    "source_location_of",
    "import_qwen3_layer",
    "import_qwen3_model",
    "import_qwen3_8_layer0",
]
