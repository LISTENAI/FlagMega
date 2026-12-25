# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.serving.arm_ggml import (
    ARM_GGML_BACKEND,
    render_arm_ggml,
    require_arm_file,
    verify_configured_arm_ggml,
)
from flagmega.serving.ggml import LlamaServerSession, pick_free_port


class ArmGgmlSession(LlamaServerSession):
    def __init__(self, root: str | Path, ctx_size: int | None = None) -> None:
        root_path = Path(root).resolve()
        self._server_path = require_arm_file("FLAGMEGA_ARM_SERVER")
        self._backend_path = require_arm_file("GGML_BACKEND_PATH")
        self._rt_library = require_arm_file("FLAGMEGA_RT_LIBRARY")
        bundle = verify_configured_arm_ggml(root_path)
        self._gguf_path = bundle.gguf
        compiled_capacity = bundle.provider["context"]
        capacity = compiled_capacity if ctx_size is None else ctx_size
        if type(capacity) is not int or not (0 < capacity <= compiled_capacity):
            raise ArtifactError(f"ARM ggml ctx_size must be between 1 and {compiled_capacity}, got {capacity!r}.")
        super().__init__(
            backend=ARM_GGML_BACKEND, target=bundle.provider["target"], capacity=capacity,
            vocab_size=bundle.module.metadata.get("vocab_size"),
        )
        self._workers = bundle.provider["workers"]
        self._state_dir = tempfile.TemporaryDirectory(prefix="flagmega-arm-ggml-")
        self._state_path = Path(self._state_dir.name)
        try:
            render_arm_ggml(root_path, self._gguf_path, self._state_path, bundle.provider)
            self._start_process(startup_timeout_s=120)
        except BaseException:
            self.close()
            raise

    def _start_process(self, *, startup_timeout_s: float) -> None:
        port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper()}
        env.update(
            {
                "GGML_BACKEND_PATH": str(self._backend_path),
                "FLAGMEGA_RT_LIBRARY": str(self._rt_library),
                "FLAGOS_CPU_AARCH64_POOL": "file",
                "FLAGOS_CPU_AARCH64_FM_MANIFEST": str(self._state_path / "ggml-cpu.manifest"),
                "FLAGOS_CPU_AARCH64_SHARE_MAP": str(self._state_path / "share.map"),
                "FTT_MOE_SCHEDULE": "slot",
                "FTT_PREFILL_RELAXED": "1",
                "OMP_WAIT_POLICY": "passive",
                "FLAGOS_CPU_AARCH64_RDATA_POPULATE": "1",
                "FTT_PF_BYTES": "32768",
                "FTT_MOE_TAIL": "15",
                "FTT_CPU_BALANCE_TAIL": "15",
                "FLAGOS_CPU_AARCH64_FM_WORKERS": str(self._workers),
                "FLAGOS_CPU_AARCH64_PLE_WILLNEED": "0",
            }
        )
        cmd = [
            str(self._server_path),
            "--ctx-checkpoints",
            "0",
            "-m",
            str(self._gguf_path),
            "-ngl",
            "99",
            "-ot",
            ".*=FlagOS:CPU-AArch64:0",
            "-fa",
            "on",
            "-ctk",
            "bf16",
            "-ctv",
            "bf16",
            "-t",
            str(self._workers),
            "-c",
            str(self.capacity),
            "-np",
            "1",
            "-b",
            "512",
            "-ub",
            "512",
            "-fit",
            "off",
            "--no-warmup",
            "--no-webui",
            "--no-cache-prompt",
            "--no-context-shift",
            "--no-mmproj",
            "--cache-ram",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        self._proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=None)
        self._wait_ready(startup_timeout_s, require_ready_status=True)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._state_dir.cleanup()
