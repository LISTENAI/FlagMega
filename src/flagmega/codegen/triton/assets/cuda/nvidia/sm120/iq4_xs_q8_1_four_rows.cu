// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Four-row IQ4/Q8 consumer: preserve the K partition and FP32 reduction tree.
// Native four-warp consumers remove the idle producer partition and TLE
// pointer/layout bookkeeping. Token rows share each decoded weight packet.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void packets(unsigned word, int &a, int &b) {
    asm("{\n"
        ".reg .b32 sel,idx,lo,hi,t0,t1;\n"
        "shr.u32 idx,%2,16;\n"
        "and.b32 sel,%2,0x88888888; shr.u32 sel,sel,1; or.b32 sel,sel,0x32103210;\n"
        "and.b32 lo,%2,0x7777; prmt.b32 lo,%3,%4,lo;\n"
        "and.b32 hi,%2,0x7777; prmt.b32 hi,%5,%6,hi;\n"
        "prmt.b32 t0,lo,hi,sel; shr.u32 sel,sel,16;\n"
        "and.b32 lo,idx,0x7777; prmt.b32 lo,%3,%4,lo;\n"
        "and.b32 hi,idx,0x7777; prmt.b32 hi,%5,%6,hi;\n"
        "prmt.b32 t1,lo,hi,sel;\n"
        "prmt.b32 %0,t0,t1,0x6420; prmt.b32 %1,t0,t1,0x7531;\n}"
        : "=r"(a),"=r"(b):"r"(word),"r"(0xbfad9881u),"r"(0xf6eaddcfu),
          "r"(0x26190d01u),"r"(0x71594535u));
}

__device__ __forceinline__ int dot4(int a,int b,int c) {
    int d; asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(d):"r"(a),"r"(b),"r"(c)); return d;
}
__device__ __forceinline__ float half_value(unsigned x) {
    __half_raw h; h.x=x&65535; return __half2float(h);
}
__device__ __forceinline__ float glu(float gate,float up) {
    float value;
    asm("{ .reg .f32 neg,e,t,s;\n"
        "sub.rn.f32 neg,0f00000000,%1;\n"
        "mul.rn.f32 e,neg,0f3FB8AA3B; ex2.approx.f32 t,e;\n"
        "add.rn.f32 s,t,0f3F800000; div.full.f32 t,%1,s;\n"
        "mul.rn.f32 %0,%2,t; }":"=f"(value):"f"(gate),"f"(up));
    return value;
}

template<int T,int K,int C,bool G>
__device__ __forceinline__ void consumer(
    const unsigned *__restrict__ W,const unsigned *__restrict__ U,
    const unsigned *__restrict__ Q,void *Y,void *Z,int N,int mode,int f32,int grid,int tile) {
    __shared__ float partial[C][T][G?2:1][128];
    const int tid=threadIdx.x, warp=tid/32,lane=tid%32,g=tid%8;
    for(int rowit=0;rowit<(N+grid*C-1)/(grid*C);++rowit) {
        const int rowbase=(tile+rowit*grid)*C;
        float p[C][T]={},u[C][T]={};
        // Inline the bounded future-column prefetch; no polling producer warp.
        if constexpr(G) {
            const int future=rowbase+2*grid;
            if(warp==0 && future<N && lane*128<(K/256)*136) {
                const char *wp=(const char*)W+size_t(future)*(K/256)*136+lane*128;
                const char *up=(const char*)U+size_t(future)*(K/256)*136+lane*128;
                asm volatile("prefetch.global.L2 [%0];"::"l"(wp));
                asm volatile("prefetch.global.L2 [%0];"::"l"(up));
            }
        }
        #pragma unroll 1
        for(int it=0;it<(K/256+15)/16;++it) {
            const int kb=tid/8+16*it;
            if(kb<K/256) {
                const int qb=(8*kb+g)*9;
                #pragma unroll
                for(int c=0;c<C;++c) {
                    const int row=rowbase+c;
                    const int base=row*(K/256)*34+kb*34;
                    const unsigned h=__ldg(W+base),s=__ldg(W+base+1);
                    const int sg=int(((s>>(8*(g/2)+4*(g%2)))&15)|(((h>>(16+2*g))&3)<<4))-32;
                    unsigned uh=0,us=0;int ug=0;
                    if constexpr(G) {
                        uh=__ldg(U+base);us=__ldg(U+base+1);
                        ug=int(((us>>(8*(g/2)+4*(g%2)))&15)|(((uh>>(16+2*g))&3)<<4))-32;
                    }
                    int acc[T]={},ua[T]={};
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        int a,b,aa=0,bb=0;
                        packets(__ldg(W+base+2+4*g+j),a,b);
                        if constexpr(G) packets(__ldg(U+base+2+4*g+j),aa,bb);
                        #pragma unroll
                        for(int t=0;t<T;++t) {
                            const int qr=qb+t*(K/32)*9;
                            const int q0=__ldg(Q+qr+1+j),q1=__ldg(Q+qr+5+j);
                            acc[t]=dot4(b,q1,dot4(a,q0,acc[t]));
                            if constexpr(G) ua[t]=dot4(bb,q1,dot4(aa,q0,ua[t]));
                        }
                    }
                    #pragma unroll
                    for(int t=0;t<T;++t) {
                        const float dx=half_value(__ldg(Q+qb+t*(K/32)*9));
                        p[c][t]=__fmaf_rn(__fmul_rn(half_value(h),dx),__int2float_rn(acc[t]*sg),p[c][t]);
                        if constexpr(G) u[c][t]=__fmaf_rn(__fmul_rn(half_value(uh),dx),__int2float_rn(ua[t]*ug),u[c][t]);
                    }
                }
            }
        }
        #pragma unroll
        for(int c=0;c<C;++c) {
            #pragma unroll
            for(int t=0;t<T;++t) {
                partial[c][t][0][tid]=p[c][t];
                if constexpr(G) partial[c][t][1][tid]=u[c][t];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int c=0;c<C;++c) {
            #pragma unroll
            for(int tb=0;tb<(T+3)/4;++tb) {
                const int t=4*tb+warp;
                if(t<T) {
                    float a=partial[c][t][0][lane],b=0;
                    if constexpr(G) b=partial[c][t][1][lane];
                    #pragma unroll
                    for(int w=1;w<4;++w) {
                        a=__fadd_rn(a,partial[c][t][0][lane+32*w]);
                        if constexpr(G) b=__fadd_rn(b,partial[c][t][1][lane+32*w]);
                    }
                    #pragma unroll
                    for(int d=16;d;d>>=1) {
                        a=__fadd_rn(a,__shfl_xor_sync(0xffffffff,a,d));
                        if constexpr(G) b=__fadd_rn(b,__shfl_xor_sync(0xffffffff,b,d));
                    }
                    if(lane==0 && rowbase+c<N) {
                        float value=G?glu(a,b):a;
                        int col=rowbase+c,width=N;void *out=Y;
                        if(mode==2) { width=N/2;col=(rowbase+c)/512*256+(rowbase+c)%256; if((rowbase+c)%512>=256)out=Z; }
                        if(f32) ((float*)out)[t*width+col]=value;
                        else ((__nv_bfloat16*)out)[t*width+col]=__float2bfloat16_rn(value);
                    }
                }
            }
        }
        __syncthreads();
    }
}


#ifndef FM_COLS
#define FM_COLS 2
#endif

extern "C" __global__ __launch_bounds__(128,6) void four_rows(
    const unsigned *W, const unsigned *Q, void *Y, void *Z
#ifdef FM_VIRTUAL_CTA
    , int tile
#endif
) {
#ifndef FM_VIRTUAL_CTA
    const int tile=blockIdx.x;
#endif
    consumer<4, FM_K, FM_COLS, false>(W,W,Q,Y,Z,FM_N,FM_MODE,FM_F32,FM_N/FM_COLS,tile);
}
