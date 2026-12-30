#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// MAGI-2 canonical asym_w4a8_int8, group_size=16, ConvRot=256.
// Original implementation: unpack nibbles -> E4M3 scale -> nearbyint +
// clamp -> FP32 channel scale -> H256/16 -> FP16. Two candidate paths:
// 1) bitwise-unpack, same FP32 torch/cuBLAS rotation by caller;
// 2) exact integer butterfly until final FP32 channel scale/16,
//    mathematically equivalent but can differ from baseline FP32 rounding.

__device__ __forceinline__ float decode_e4m3(uint8_t b) {
    const unsigned e=(b >> 3) & 15u, m=b & 7u;
    if (e==15u && m==7u) return __int_as_float(0x7fffffff);
    if (e==0u) {
        float v = float(m) * 0.001953125f;
        return (b & 128u) ? -v : v;
    }
    return __uint_as_float(((unsigned(b)&128u)<<24u) | ((e+120u)<<23u) | (m<<20u));
}

__device__ __forceinline__ float quant_level(const uint8_t *q,const uint8_t *sr,
      const float *cb, int64_t idx) {
    unsigned p = __ldg(q+(idx>>1));
    unsigned c = (p >> (4u*(idx&1u))) & 15u;
    float level = __fmul_rn(__ldg(cb+c),decode_e4m3(__ldg(sr+(idx>>4))));
    // Quantization levels match torch.round().clamp(-127,127), tie-even.
    if (isnan(level)) return level;
    level = nearbyintf(level);
    return fmaxf(-127.0f,fminf(127.0f,level));
}

__global__ void unpack_kernel(const uint8_t *__restrict__ q,
         const uint8_t *__restrict__ sr,const float *__restrict__ sc,
         const float *__restrict__ cb,float *__restrict__ out,
         int N,int K) {
    int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < int64_t(N)*K)
        out[i] = __fmul_rn(quant_level(q,sr,cb,i),__ldg(sc+i/K));
}

template<int SHIFT>
__device__ __forceinline__ int h4_lane(int x) {
    const unsigned m=0xffffffffu;
    int a=__shfl_xor_sync(m,x,SHIFT);
    int b=__shfl_xor_sync(m,x,SHIFT*2);
    int c=__shfl_xor_sync(m,x,SHIFT*3);
    return x+a+b-c;
}

__global__ void butterfly_kernel(const uint8_t *__restrict__ q,
         const uint8_t *__restrict__ sr,const float *__restrict__ sc,
         const float *__restrict__ cb,__half *__restrict__ out,
         int N,int K) {
    const int lane=threadIdx.x&31;
    const int64_t warp=int64_t(blockIdx.x)*(blockDim.x/32)+(threadIdx.x>>5);
    const int64_t base=warp*256;
    if (base>=int64_t(N)*K) return; // whole warp returns together
    const float channel=__ldg(sc+base/K);
    int v[8], a[8], b[8];
    bool bad=!isfinite(channel);
    #pragma unroll
    for(int j=0;j<8;++j) {
        float level=quant_level(q,sr,cb,base+lane+j*32);
        bad |= isnan(level);
        v[j]=isnan(level)?0:__float2int_rn(level);
    }
    if(__any_sync(0xffffffffu,bad)) {
        // A single NaN contributes to all 256 outputs. Non-finite channel
        // scale is not supported by the integer transform. The caller
        // preflights real weights; produce explicit NaN instead of hidden
        // integer overflow, so probes/denoising guards reject bad models.
        #pragma unroll
        for(int j=0;j<8;++j) out[base+lane+j*32]=__float2half_rn(__int_as_float(0x7fffffff));
        return;
    }
    // H4 = J - 2P(reverse), H256 = H4^(tensor 4); integer sums <= 32512.
    #pragma unroll
    for(int j=0;j<8;++j) v[j]=h4_lane<1>(v[j]);
    #pragma unroll
    for(int j=0;j<8;++j) v[j]=h4_lane<4>(v[j]);
    // Third radix-4 digit spans lane bit 4 and register index bit 0.
    #pragma unroll
    for(int j=0;j<8;++j) {
        int c=v[j^1];
        a[j]=v[j]+__shfl_xor_sync(0xffffffffu,v[j],16)+c-__shfl_xor_sync(0xffffffffu,c,16);
    }
    // Fourth digit spans register index bits 1 and 2.
    #pragma unroll
    for(int j=0;j<8;++j) b[j]=a[j]+a[j^2]+a[j^4]-a[j^6];
    const float scaled=__fmul_rn(channel,0.0625f);
    #pragma unroll
    for(int j=0;j<8;++j) out[base+lane+j*32]=__float2half_rn(__fmul_rn(float(b[j]),scaled));
}

extern "C" int magi_w4a8_unpack_sm70(const void *q,const void *sr,const void *sc,
       const void *cb,void *out,int n,int k,void *stream) {
    if(n<=0 || k<=0 || k%16) return cudaErrorInvalidValue;
    const int64_t num=int64_t(n)*k;
    unpack_kernel<<<(num+255)/256,256,0,(cudaStream_t)stream>>>(
       (const uint8_t*)q,(const uint8_t*)sr,(const float*)sc,(const float*)cb,
       (float*)out,n,k);
    return int(cudaGetLastError());
}
extern "C" int magi_w4a8_butterfly_sm70(const void *q,const void *sr,const void *sc,
       const void *cb,void *out,int n,int k,void *stream) {
    if(n<=0 || k<=0 || k%256) return cudaErrorInvalidValue;
    const int64_t groups=int64_t(n)*k/256;
    butterfly_kernel<<<(groups+3)/4,128,0,(cudaStream_t)stream>>>(
       (const uint8_t*)q,(const uint8_t*)sr,(const float*)sc,(const float*)cb,
       (__half*)out,n,k);
    return int(cudaGetLastError());
}