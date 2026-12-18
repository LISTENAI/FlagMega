# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interprocedural propagation of declared storage alignment contracts.

Alignment constrains a physical buffer, and an aggregate value owns one
buffer per tensor leaf.  A requirement is therefore recorded against a leaf
identity, which for a plain tensor value is the value id itself, so the common
case stays keyed exactly as before.  A requirement declared against a whole
aggregate (a ``Ref`` kernel operand, say) still applies to all of its leaves;
``effective_alignment`` reads both and returns the stricter one.
"""

from flagmega.ir.bufferization.storage_alignment import (
    _add as _add,
)
from flagmega.ir.bufferization.storage_alignment import (
    _declared_requirements as _declared_requirements,
)
from flagmega.ir.bufferization.storage_alignment import (
    _leaves as _leaves,
)
from flagmega.ir.bufferization.storage_alignment import (
    _output_parameter_leaves as _output_parameter_leaves,
)
from flagmega.ir.bufferization.storage_alignment import (
    _propagate as _propagate,
)
from flagmega.ir.bufferization.storage_alignment import (
    _result_leaves as _result_leaves,
)
from flagmega.ir.bufferization.storage_alignment import (
    _unify as _unify,
)
from flagmega.ir.bufferization.storage_alignment import (
    _value_leaf_pairs as _value_leaf_pairs,
)
from flagmega.ir.bufferization.storage_alignment import (
    _view_leaf_pairs as _view_leaf_pairs,
)
from flagmega.ir.bufferization.storage_alignment import (
    effective_alignment as effective_alignment,
)
from flagmega.ir.bufferization.storage_alignment import (
    storage_alignment_requirements as storage_alignment_requirements,
)
from flagmega.ir.bufferization.storage_alignment import (
    transfer_source_alignment_requirements as transfer_source_alignment_requirements,
)
from flagmega.ir.bufferization.storage_alignment import (
    validate_storage_alignments as validate_storage_alignments,
)
