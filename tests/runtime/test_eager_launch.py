# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flagmega import ir as fm
from flagmega.runtime.programs import call_graph_runtime
from flagmega.runtime.core import module as runtime_module
from flagmega.runtime.backends.cpp.module import create_cpp_tir_runtime


@pytest.fixture
def runtime_args(monkeypatch):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    tensor = fm.tensor_type("float32", (4,))
    source = builder.var("source", tensor, id="source")
    output = builder.call("math.silu", (source,), tensor, id="output")
    builder.function("main", (source,), (output,))
    module = builder.build(entry="main")
    entry = SimpleNamespace(
        parameters=(("source", ("input_buffer",)),),
        outputs=(("output", ("output_buffer",)),),
    )
    plan = SimpleNamespace(function_map={"main": entry})
    monkeypatch.setattr(call_graph_runtime, "verify_buffer_plan", lambda _: plan)
    manifest = {
        "codegen": {
            "runtime_binding": {
                "arguments": (
                    {"name": "source", "buffer": "input_buffer"},
                    {"name": "output", "buffer": "output_buffer"},
                ),
                "pools": (),
                "signature": ("source", "output"),
            },
            "dynamic_argument_indices": (0, 1),
        },
    }
    return None, manifest, module, None


def test_cpp_adapter_run_launches_eagerly(runtime_args, monkeypatch):
    runtime = create_cpp_tir_runtime(*runtime_args)
    runtime._mark_loaded("cpu")
    runtime._mark_prepared()
    library = Mock()
    monkeypatch.setattr(runtime, "_cpp_library", lambda: library)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    source = torch.ones(4)

    output = runtime.run(source, stream=42)

    library.launch.assert_called_once_with((source.data_ptr(), output.data_ptr()), 42, scratch=0)


def test_custom_adapter_run_preserves_launch_signature(runtime_args):
    class CustomAdapter(runtime_module.GeneratedTirSingleTensorModule):
        def _launch_external(self, arguments, *, stream=None):
            self.launch(arguments, stream=stream)

    runtime = CustomAdapter(*runtime_args)
    runtime._mark_loaded("cpu")
    runtime.launch = Mock()
    source = torch.ones(4)

    output = runtime.run(source, stream=42)

    runtime.launch.assert_called_once_with((source, output), stream=42)


def test_triton_run_bypasses_graph_replay(runtime_args, monkeypatch):
    runtime = runtime_module.create_tir_runtime(*runtime_args)
    runtime._mark_loaded("cpu")
    runtime._step_graph_compatible = True
    replay = Mock(return_value=True)
    enqueue = Mock()
    monkeypatch.setattr(runtime, "_replay_step_graph", replay)
    monkeypatch.setattr(runtime, "_enqueue_external", enqueue)
    source = torch.ones(4)

    output = runtime.run(source, stream=42)
    replay.assert_not_called()
    enqueue.assert_called_once_with((source, output), stream=42)

    runtime.run_into(output, source, stream=42)
    replay.assert_called_once_with((source, output), 42)
    assert enqueue.call_count == 1
