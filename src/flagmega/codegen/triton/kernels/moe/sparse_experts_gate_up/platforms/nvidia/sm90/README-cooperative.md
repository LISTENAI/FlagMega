# Ordered FP8 scale-block cooperation

Optional `cooperative_wgmma` for `nn.sparse_experts_gate_up`. It distributes K128 raw dots
across the chip, publishes partials and activation scales, then each original owner merges
its real K blocks in order with one FP32 FMA per block. The FP8 dot and BF16 roundings are
unchanged.

Requires fixed extents, K divisible by 128, BF16 activations, FP8 E4M3 weights, and FP32
128×128 scales.

Source: [`cooperative_wgmma.py.jinja`](cooperative_wgmma.py.jinja) · Notes: [Kernel families](../../../../../../../../../../docs/internals/kernels.md)
