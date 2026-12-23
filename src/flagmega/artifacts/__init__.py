# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.artifacts.cache_admission import rebind_rdata_cache_entry
from flagmega.artifacts.manifest import ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_V3, ArtifactSection, module_abi
from flagmega.artifacts.rdata import (
    RDATA_INDEX_SCHEMA,
    pack_rdata,
    read_rdata_index,
    verify_rdata,
)
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION,
    load_artifact,
    verify_artifact,
    verify_multi_bucket_artifact,
)
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, ServeExportResult, verify_serve_artifact

__all__ = [
    "ARTIFACT_SCHEMA",
    "ARTIFACT_SCHEMA_V3",
    "ARTIFACT_VERSION",
    "RDATA_INDEX_SCHEMA",
    "SERVE_ARTIFACT_SCHEMA",
    "ArtifactSection",
    "ServeExportResult",
    "load_artifact",
    "module_abi",
    "pack_rdata",
    "read_rdata_index",
    "rebind_rdata_cache_entry",
    "refresh_artifact_codegen",
    "verify_artifact",
    "verify_multi_bucket_artifact",
    "verify_rdata",
    "verify_serve_artifact",
    "write_artifact",
    "write_multi_bucket_artifact",
]


def __getattr__(name):
    if name in {"refresh_artifact_codegen", "write_artifact", "write_multi_bucket_artifact"}:
        from flagmega.artifacts import module

        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
