# Complete-K FP8 gate/up

Optional `complete_k_wgmma`. It quantizes each `(token, route, K128)` once, publishes FP8
activations and FP32 scales, then accumulates every K block in one output task — no partials
and no final K merge. N32 uses M64 and N64 uses M128 to retain the native FP8 WGMMA method.

Not installed in the accepted full-model profile; register and measure it explicitly.

Source: [`complete_k_wgmma.py.jinja`](complete_k_wgmma.py.jinja) · Notes: [Kernel families](../../../../../../../../../../docs/internals/kernels.md)
