# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def test_public_namespaces_import():
    import flagmega
    import flagmega.diagnostics
    import flagmega.egraph
    import flagmega.evaluator
    import flagmega.importer
    import flagmega.ir
    import flagmega.passes
    import flagmega.pattern_match
    import flagmega.rules
    import flagmega.runtime
    import flagmega.targets

    assert flagmega.__version__.startswith("0.1")
    assert flagmega.load is flagmega.runtime.load
    assert flagmega.DumpFlags.PassIR is flagmega.DumpFlags.PASS_IR
