# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Content-addressed cache for successful source parsing results."""

from __future__ import annotations

import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


class ParseCache:
    """Cache per-file parse facts, so an edit invalidates just its own inputs."""

    def __init__(self, root: Path, kind: str, version: str) -> None:
        self.path = root / ".ruff_cache" / f"flagmega-{kind}.json"
        self.version = f"{sys.implementation.cache_tag}:{version}"
        self.previous: dict[str, tuple[str, Any]] = {}
        self.items: dict[str, tuple[str, Any]] = {}
        try:
            data = json.loads(self.path.read_bytes())
            if data["version"] == self.version:
                self.previous = {name: tuple(value) for name, value in data["files"].items()}
        except (OSError, TypeError, KeyError, ValueError):
            pass

    def get(self, path: Path, text: str) -> tuple[str, Any]:
        name = path.as_posix()
        digest = sha256(text.encode()).hexdigest()
        previous = self.previous.get(name)
        if previous is not None and previous[0] == digest:
            self.items[name] = previous
            return digest, previous[1]
        return digest, None

    def put(self, path: Path, digest: str, value: Any) -> None:
        self.items[path.as_posix()] = (digest, value)

    def save(self) -> None:
        if self.items == self.previous:
            return
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
                temp = Path(stream.name)
                json.dump({"version": self.version, "files": self.items}, stream, separators=(",", ":"))
            os.replace(temp, self.path)
        except OSError:
            pass
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
