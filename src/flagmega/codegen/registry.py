# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registered code generation backends and their package identities."""

from flagmega.contracts.codegen import CodegenBackend, load_codegen_backend_registry


class CodegenBackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, CodegenBackend] = {}

    def register(self, backend: CodegenBackend) -> CodegenBackend:
        if backend.name in self._backends:
            raise ValueError(f"Codegen backend {backend.name!r} is already registered.")
        self._backends[backend.name] = backend
        return backend

    def get(self, name: str) -> CodegenBackend:
        try:
            return self._backends[name]
        except KeyError as error:
            raise ValueError(f"Unknown codegen backend {name!r}; expected one of {list(self.names)}.") from error

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends))

    @property
    def backends(self) -> tuple[CodegenBackend, ...]:
        return tuple(self._backends[name] for name in self.names)

    def resolve_optional(self, name: str | None) -> CodegenBackend | None:
        return None if name is None else self.get(name)



def default_codegen_backends() -> CodegenBackendRegistry:
    """Return the registry assembled by the default compiler host."""
    return load_codegen_backend_registry()
