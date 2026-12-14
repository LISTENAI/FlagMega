"""Build an immutable native-IQ4 trial for an AMD RDNA GPU through the FlagMega workflow."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

TUTORIAL = Path(__file__).resolve().parent
sys.path.insert(0, str(TUTORIAL / 'protocol'))
from download_checkpoint import FILENAME, REVISION  # noqa: E402  (shared checkpoint pin)


def repository_root(start):
    """The FlagMega checkout: the first ancestor holding pyproject.toml and the developer skill."""
    for candidate in (start, *start.parents):
        if (candidate / 'pyproject.toml').is_file() and (candidate / 'skills/flagmega-developer').is_dir():
            return candidate
    raise RuntimeError(f'FlagMega repository root not found above {start}')


REPO = repository_root(TUTORIAL)
PACKAGE = REPO / 'src/flagmega'
LOCAL = TUTORIAL / '.local'
SKILL = REPO / 'skills/flagmega-developer/SKILL.md'
TARGETS = {'gfx1201': 'amd-gfx1201', 'gfx1100': 'amd-gfx1100'}
