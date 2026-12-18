# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Warp layout and Q8_1 packet construction."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def _warp_lanes(WARPS: tl.constexpr, E: tl.constexpr):
    warp = gpu.set_layout(tl.broadcast_to(tl.arange(0, WARPS)[:, None], (WARPS, 32)), E)
    lane = gpu.set_layout(tl.broadcast_to(tl.arange(0, 32)[None, :], (WARPS, 32)), E)
    return warp, lane


@triton.jit
def _q8_lanes(x):
    # Same H003-N-v2 arithmetic as q8_quantize_lanes, on the caller's layout.
    a=tl.inline_asm_elementwise('''{
.reg .b32 b; and.b32 b,$1,0x7fffffff;
add.rn.ftz.f32 $0,b,0f80000000;
}''',constraints='=f,f',args=[x],dtype=tl.float32,is_pure=True,pack=1)
    for i in tl.static_range(5):
        a=tl.inline_asm_elementwise('''{
.reg .b32 b;
shfl.sync.bfly.b32 b,$1,$2,0x1f,0xffffffff;
max.ftz.f32 $0,$1,b;
}''',constraints='=f,f,r',args=[a,16>>i],dtype=tl.float32,is_pure=False,pack=1)
    d,r,v,q=tl.inline_asm_elementwise('''{
.reg .pred zero; .reg .b32 bits,h; .reg .f32 dd,rr,vv,t,f;
.reg .s32 qq;
setp.eq.f32 zero,$4,0f00000000; @zero bra ZERO;
mul.rn.ftz.f32 dd,$4,0f3C010204;
rcp.approx.ftz.f32 rr,dd;
mul.rn.ftz.f32 vv,rr,$5;
mov.b32 bits,vv; and.b32 h,bits,0x80000000; or.b32 h,h,0x3f000000;
add.rz.ftz.f32 t,vv,h;
cvt.rzi.f32.f32 f,t;
// Identity bit transport prevents ptxas from folding FRND + F2I into
// a single conversion and dropping the frozen F2I.FTZ instruction.
shfl.sync.bfly.b32 bits,f,0,0x1f,0xffffffff;
mov.b32 f,bits;
cvt.rzi.ftz.s32.f32 qq,f;
// Sum the sign-extended published byte, including on unsupported inputs.
shl.b32 qq,qq,24; shr.s32 qq,qq,24;
// Publish outputs only after consuming both inputs: no early-clobber alias.
mov.b32 $0,dd; mov.b32 $1,rr; mov.b32 $2,vv; mov.b32 $3,qq;
bra END;
ZERO: mov.b32 $0,0; mov.b32 $1,0; mov.b32 $2,0; mov.b32 $3,0;
END:
}''',constraints='=f,=f,=f,=r,f,f',args=[a,x],
        dtype=(tl.float32,tl.float32,tl.float32,tl.int32),is_pure=False,pack=1)
    sq=q
    for i in tl.static_range(5):
        sq=tl.inline_asm_elementwise('''{
.reg .b32 b;
shfl.sync.bfly.b32 b,$1,$2,0x1f,0xffffffff;
add.s32 $0,$1,b;
}''',constraints='=r,r,r',args=[sq,16>>i],dtype=tl.int32,is_pure=False,pack=1)
    # PTX f16x2 takes the high source first: dsum high, original F32 d low.
    # Half conversion is RN-even with gradual underflow and no saturation.
    header=tl.inline_asm_elementwise('''{
.reg .f32 s,ds;
cvt.rn.f32.s32 s,$2;
mul.rn.ftz.f32 ds,$1,s;
cvt.rn.f16x2.f32 $0,ds,$1;
}''',constraints='=r,f,r',args=[d,sq],dtype=tl.uint32,is_pure=True,pack=1)
    return q, header
