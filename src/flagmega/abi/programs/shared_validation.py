# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild shared program argument projections from physical call edges."""

from flagmega.abi.memory.function_pool_abi import bank_row_strides, plan_function_pool_abis, typed_call_bindings
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import ArtifactError
from flagmega.ir import verify_buffer_plan

_BINDING_ERROR = "Shared GPU entry bindings differ from the typed physical call ABI."


class SharedProgramBindings:
    def __init__(self, module, abi, codegen):
        self.module = module
        self.bindings = abi.source_data()["runtime_bindings"]
        self.root = self.bindings[module.entry]
        runtime_binding = codegen.get("runtime_binding", {})
        self.root = {
            **self.root,
            "listenai_typed_pool_views": runtime_binding.get("listenai_typed_pool_views", ()),
        }
        self.typed_function_views = {
            str(function["function"]): tuple(function.get("listenai_typed_pool_views", ()))
            for function in codegen.get("device_functions", ())
        }
        self.calls = {event["call"]: event for event in self.root["call_abi"]["events"]
                      if event["kind"] == "function_call"}
        rows = bank_row_strides(module, verify_buffer_plan(module))
        self.plans, tables = plan_function_pool_abis(self.bindings, rows, entry=module.entry)
        if plain_package_value(codegen.get("function_offset_tables", [])) != tables:
            raise ArtifactError("Function offset tables differ from the typed physical call ABI.")
        self.indices = {name: index for index, name in enumerate(codegen["signature_arguments"])}
        self.descriptors = {self.indices[spec["name"]]
                            for spec in codegen.get("host_tensor_descriptor_specs", ())}

    def verify(self, spec, formals):
        function = spec.get("entry_function")
        supplied = spec["argument_bindings"]
        if function is None:
            self._verify_root_arguments(supplied)
            return
        calls = spec["calls"]
        physical = self.calls.get(calls[0]) if len(calls) == 1 else None
        if physical is None or physical["callee"] != function:
            raise ArtifactError(_BINDING_ERROR)
        callee = self.bindings[function]
        expected = typed_call_bindings(
            self.module, self.root, formals, callee, physical, self.plans.get(function),
        )
        if function in self.typed_function_views:
            from flagmega.abi.platforms.listenai.typed_pool_views import typed_view_call_binding

            expected.update({
                str(view["name"]): typed_view_call_binding(self.root, view, physical)
                for view in self.typed_function_views[function]
            })
        for formal, actual in zip(formals, supplied, strict=True):
            typed = expected.get(formal)
            if typed is None:
                if formal in self.indices:
                    typed = {"kind": "argument", "source": formal}
                elif actual.get("kind") == "argument" and actual.get("source") in self.descriptors:
                    # Descriptor names are instance-specific and already carry
                    # a verified root and source declaration.
                    continue
                else:
                    raise ArtifactError(f"{_BINDING_ERROR} Missing formal {formal!r}.")
            if typed["kind"] != "immediate":
                typed = {**typed, "source": self.indices[typed["source"]]}
                if "linear_source" in typed:
                    typed["linear_source"] = self.indices[typed["linear_source"]]
            if plain_package_value(actual) != typed:
                raise ArtifactError(_BINDING_ERROR)

    def _verify_root_arguments(self, supplied):
        bank = {pool["name"] for pool in self.root["pools"] if "expert_bank" in pool}
        expected = [{"kind": "argument", "source": index} for name, index in self.indices.items() if name not in bank]
        if plain_package_value(supplied) != expected:
            raise ArtifactError(_BINDING_ERROR)
