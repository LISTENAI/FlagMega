# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""No-copy per-invocation projection into a shared GPU function ABI."""

from flagmega.errors import RuntimeContractError


def project_arguments(bindings, roots):
    result = []
    for binding in bindings:
        kind = binding["kind"]
        if kind == "immediate":
            value = binding["value"]
        else:
            value = roots[binding["source"]]
            if kind == "pointer":
                import torch

                dtype = getattr(torch, binding["dtype"])
                offset = binding["byte_offset"]
                if "linear_source" in binding:
                    offset += int(roots[binding["linear_source"]]) * int(binding["linear_stride_bytes"])
                # Offset/scope units are bytes. The CTA displacement remains
                # in the wrapper, so this is the unselected parent frame.
                byte_view = value.view(torch.uint8).reshape(-1)
                remaining = byte_view.numel() - offset
                if offset < 0 or remaining < 0 or offset % dtype.itemsize:
                    raise RuntimeContractError("Shared GPU argument is outside its scalar-aligned root allocation.")
                value = byte_view.narrow(0, offset, remaining // dtype.itemsize * dtype.itemsize).view(dtype)
            elif kind == "scalar_argument":
                # An identity binding must preserve bool and signed zero.
                # Only rebased descriptor origins carry a nonzero addend.
                if binding["add"]:
                    value += binding["add"]
            elif kind != "argument":
                raise RuntimeContractError("Unknown shared GPU entry argument binding.")
        result.append(value)
    return tuple(result)


class BoundProgram:
    """Own scratch per invocation while sharing the compiled specialization."""

    sequence_kind = None

    def __init__(self, prepared, bindings, dynamic_indices, root_dynamic_indices, *, static_roots=None):
        self.prepared = prepared
        self._all_bindings = tuple(bindings)
        self._dynamic_indices = tuple(dynamic_indices)
        self._bindings = tuple(bindings[i] for i in self._dynamic_indices)
        self._root_dynamic = tuple(root_dynamic_indices)
        self._static_roots = {} if static_roots is None else dict(static_roots)

    def for_sequence(self, entry, pools):
        """Reproject only the mutable roots selected by the compiler for this entry."""
        replacements = {}
        for view in entry.views:
            if view.argument in self._dynamic_indices:
                continue
            value = pools[view.root]
            if view.dtype is not None:
                binding = {"kind": "pointer", "source": view.root,
                           "byte_offset": view.byte_offset, "dtype": view.dtype}
                value, = project_arguments((binding,), pools)
            replacements[view.argument] = value
        roots = {i: pools.get(i, value) for i, value in self._static_roots.items()}
        return BoundProgram(
            self.prepared.with_static_arguments(replacements), self._all_bindings,
            self._dynamic_indices, self._root_dynamic, static_roots=roots,
        )

    def launch_sequence(self, *args, stream):
        self.launch(*args, stream=stream)

    def __getattr__(self, name):
        return getattr(self.prepared, name)

    def launch(self, *arguments, stream=None, **options):
        if len(arguments) != len(self._root_dynamic):
            raise RuntimeContractError("Shared GPU program requires the complete dynamic root ABI.")
        roots = {**self._static_roots, **dict(zip(self._root_dynamic, arguments, strict=True))}
        self.prepared.launch(*project_arguments(self._bindings, roots), stream=stream, **options)
