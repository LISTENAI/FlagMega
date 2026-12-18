# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Section identities shared by packaged code generators."""

from flagmega.abi.programs.contracts import PROGRAM_SOURCE_KIND, program_source_records, program_source_section_name
from flagmega.abi.programs.contracts import verify_program_source_sections as verify_program_source_sections
from flagmega.contracts.codegen import ArtifactSectionSpec


def program_source_sections(codegen):
    return tuple(ArtifactSectionSpec(program_source_section_name(record), PROGRAM_SOURCE_KIND, record["source"])
                 for record in program_source_records(codegen))


