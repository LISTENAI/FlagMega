# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Record the tutorial's q8_1 activation choice in the editable IR.

``--q8-activations on`` is a numerical choice, so it lives in the typed IR:
every native IQ4_XS ``math.block_scaled_matmul`` and ``nn.matmul_glu`` gets
``activation_quantization='q8_1_rne'`` (see docs/design/05-numerics-and-gates.md),
and the module metadata records the acceptance criteria the tutorial checks.
The attribute is part of the semantic hash, survives resume, and is sealed in
the artifact's IR; the RDNA templates implement exactly the calls that carry it.
"""

from dataclasses import replace

Q8_1_RNE = 'q8_1_rne'
ACCEPTANCE = {
    'schema': 'flagmega.numerical-acceptance/v1',
    'activation_quantization': Q8_1_RNE,
    'reference': 'llama.cpp 4413a192410fad1f054e9216114087a3e01527a0 HIP (MMVQ q8_1 activations), same GGUF',
    'workloads': ['synthetic32', 'chinese64'],
    'tokens': ('greedy tokens equal the reference; the first difference may be a reference top-2 near-tie '
               '(margin below 0.1) where FlagMega emits the reference second choice, after which the '
               'contexts differ'),
    'logits': 'finite',
}


def _encoding(node):
    if node.op == 'math.block_scaled_matmul':
        return node.attrs.get('weight_encoding')
    if node.op == 'nn.matmul_glu':
        return node.attrs.get('gate_weight_encoding')
    return None


def record_q8_1_activations(module):
    """The module with q8_1_rne activations on every native IQ4_XS GEMV/GLU, and the count."""
    from flagmega.ir import verify_module

    count = 0
    nodes = []
    for node in module.nodes:
        if _encoding(node) == 'IQ4_XS':
            node = replace(node, attrs={**dict(node.attrs), 'activation_quantization': Q8_1_RNE})
            count += 1
        nodes.append(node)
    metadata = {**dict(module.metadata), 'numerical_acceptance': ACCEPTANCE}
    return verify_module(replace(module, nodes=tuple(nodes), metadata=metadata)), count
