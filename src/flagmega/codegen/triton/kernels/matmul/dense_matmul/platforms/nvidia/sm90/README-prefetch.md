# Ordered packed BF16 MMA prefetch

Optional `packed_k_major_mma_prefetch` for packed BF16 weights. It keeps the M16/N16, K32 MMA
sequence and one FP32 accumulator; only operand movement changes. Weights are staged in
XOR-swizzled shared rows to avoid the bank conflicts seen with plain 2048-byte rows.

The GLM profile selects it; the generic SM90 catalog does not.

Source: [`packed_k_major_mma_prefetch.py.jinja`](packed_k_major_mma_prefetch.py.jinja) · Notes: [Kernel families](../../../../../../../../../../docs/internals/kernels.md)
