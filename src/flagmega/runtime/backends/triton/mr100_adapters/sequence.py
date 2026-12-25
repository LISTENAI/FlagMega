# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native adapter operations exposed to the experimental paired schedule."""

from copy import copy
from dataclasses import replace
from enum import Enum, auto

from flagmega.abi.programs.sequence_launch import SequenceEntry


class SequenceKind(Enum):
    COMPACT = auto()
    GEMV = auto()
    MOE = auto()
    GDN = auto()
    HC = auto()
    FAST = auto()
    FUSED = auto()
    SCORE = auto()
    QSA = auto()


class NativeSequencePeer:
    """Keep the operation and library shared, and give each invocation its own roots."""

    sequence_kind: SequenceKind

    @property
    def operation(self):
        return self._op

    @property
    def native_library(self):
        return self._adapter._cdll

    def for_sequence(self, entry: SequenceEntry, pools):
        adapter = copy(self._adapter)
        adapter._static = dict(self._adapter._static)
        for index, tensor in pools.items():
            if index in adapter._static:
                original = adapter._static[index]
                if original.nbytes != tensor.nbytes or original.device != tensor.device:
                    raise RuntimeError("Sequence workspace does not match the prepared allocation.")
                adapter._static[index] = replace(original, ptr=tensor.data_ptr(), keepalive=tensor)
        return type(self)(self._wrapped.for_sequence(entry, pools), adapter, self.operation)

    def launch_sequence(self, *args, stream):
        self.launch(*args, stream=stream)
