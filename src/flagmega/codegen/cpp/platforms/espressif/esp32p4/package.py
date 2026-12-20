# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project the fixed single-hart runtime binding into the bFLT runner ABI."""

from math import prod

from flagmega.errors import CodegenError
from flagmega.ir import DType, verify_buffer_plan

TARGET = "espressif-esp32p4"
RUNNER_NAME = "artifact_runner.bflt"
RUNNER_TEMPLATE = "entrypoints/platforms/espressif/esp32p4/launch.cpp.jinja"


def runner_layout(module, descriptor):
    events = descriptor["entry_events"]
    if (tuple(descriptor["grid"]) != (1, 1, 1) or descriptor["distributed_entry"]
            or descriptor["device_functions"]
            or any(event["kind"] not in {"tir.kernel_call", "barrier"} for event in events)):
        raise CodegenError("ESP32-P4 requires a flat, single-hart kernel call graph.", stage=module.stage)
    binding = descriptor["runtime_binding"]
    if any(value.get("alias") or value["storage"] in {"scalar", "rdata", "workspace"}
           for value in binding["values"]):
        raise CodegenError("ESP32-P4 requires independent external tensor bindings.", stage=module.stage)
    plan = verify_buffer_plan(module)
    arguments = {}
    for argument in binding["arguments"]:
        buffer = plan.buffer_map[argument["buffer"]]
        if buffer.dtype != DType.FLOAT32 or buffer.mem_span.nbytes != 4 * prod(buffer.shape):
            raise CodegenError("ESP32-P4 runner requires fixed FP32 input and output tensors.", stage=module.stage)
        arguments[argument["name"]] = {
            "name": argument["value"], "role": {"parameter": "i", "result": "o"}[argument["role"]],
            "nbytes": buffer.mem_span.nbytes, "alignment": max(4, buffer.alignment),
        }
    alignments = {space.name: space.granularity for space in plan.memory_spaces}
    for physical in plan.physical_buffers:
        if physical.memory_space in alignments:
            space = physical.memory_space
            alignments[space] = max(alignments[space], physical.alignment)
    for pool in binding["pools"]:
        storage = pool["storage"]
        if pool.get("chip_sharded") or "scope" in pool or "expert_bank" in pool:
            raise CodegenError("ESP32-P4 runner requires a single allocation per memory pool.", stage=module.stage)
        arguments[pool["name"]] = {
            "name": storage, "role": "r" if storage == "rdata" else "w",
            "nbytes": pool["nbytes"], "alignment": max(4, alignments[storage]),
        }
    return {
        "arguments": [arguments[name] for name in descriptor["signature_arguments"]],
        "operators": [event["call"] for event in events if event["kind"] == "tir.kernel_call"],
    }
