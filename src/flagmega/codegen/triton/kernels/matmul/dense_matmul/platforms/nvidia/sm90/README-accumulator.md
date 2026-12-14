# Ordered BF16 MMA accumulator

Optional `packed_k_major_mma_accumulator` for packed K-major BF16 weights. Its semantic
accumulator is FP32; `accumulation_splits` must be a power of two and K must be divisible by
`splits * block_k`. Partitions merge with `libdevice.add_rn` in ascending order.

`weight_load_layout` selects the coalesced N8/K16 load layout or the older direct layout.

Source: [`packed_k_major_mma_accumulator.py.jinja`](packed_k_major_mma_accumulator.py.jinja) · Notes: [Kernel families](../../../../../../../../../../docs/internals/kernels.md)
