#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// B1 W4A16 symmetric group-32. Input, scales and output are BF16.
// Routing, address generation, math and the output store all live in this kernel.
using B2 = __bf16 __attribute__((ext_vector_type(2)));
using B4 = __bf16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
extern "C" __device__ F4 matrix_mad(B4, B4, F4) asm("llvm.bi.matrix.mad.f32x4.bf16x4");

__device__ __forceinline__ unsigned unpack(unsigned byte, B2 scale) {
    // Each BF16 lane represents 128 + nibble. Subtract 136 to center INT4.
    unsigned bits = 0x43004300u | (byte & 15u) | ((byte & 240u) << 12);
    B2 positive = __builtin_bit_cast(B2, bits);
    B2 offset = __builtin_bit_cast(B2, 0x43084308u);
#if defined(__IX_ARCH__)
    B2 val = __ivcorex_hmul2_bf16(__ivcorex_hsub2_bf16(positive, offset), scale);
#else
    B2 val = (positive - offset) * scale;
#endif
    return __builtin_bit_cast(unsigned, val);
}

__device__ __forceinline__ F4 compute_group(F4 acc, uint4 words, unsigned sb,
        const __bf16* x, int lane) {
    B2 scale = __builtin_bit_cast(B2, sb | (sb << 16));
    int shift = (lane / 16) * 8;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned lo = half ? words.z : words.x;
        unsigned hi = half ? words.w : words.y;
        U2 pair = {unpack((lo >> shift) & 255u, scale), unpack((hi >> shift) & 255u, scale)};
        __bf16 a = x[16 * half + lane % 16];
        acc = matrix_mad(B4{a,a,a,a}, __builtin_bit_cast(B4, pair), acc);
    }
    return acc;
}

// Stage 16-byte W4 packets. The XOR version permutes the group-dependent row
// address on both write and read. Multiple N tiles have independent accumulators.
template<int K, int G, int Tiles, bool Swizzle>
__device__ __forceinline__ void shared_dot(F4 (&acc)[Tiles], const uint4* w,
        const unsigned short* scales, const __bf16* x, int lane) {
    constexpr int rows = 16 * Tiles;
    constexpr int pitch = rows + (K == 512 && !Swizzle ? 1 : 0);
    __shared__ uint4 packets[G][pitch];
    __shared__ unsigned short factors[G][pitch];
    for (int first = 0; first < K/32; first += G) {
        #pragma unroll
        for (int i = lane; i < rows*G; i += 64) {
            int row = i/G, g = i%G;
            int col = Swizzle ? row ^ (g & 7) : row;
            int at = row*(K/32) + first + g;
            packets[g][col] = w[at];
            factors[g][col] = scales[at];
        }
        __syncthreads();
        #pragma unroll
        for (int g=0; g<G; ++g) {
            #pragma unroll
            for (int t=0; t<Tiles; ++t) {
                int row = t*16 + lane%16;
                int col = Swizzle ? row ^ (g & 7) : row;
                acc[t] = compute_group(acc[t], packets[g][col], factors[g][col], x+(first+g)*32, lane);
            }
        }
        __syncthreads();
    }
}

// A wave reads four consecutive K groups for each of sixteen rows. Producers
// keep packets in registers; shuffle maps producer lanes to MMA operand lanes.
template<int K, int Tiles, int Blocks>
__device__ __forceinline__ void shuffle_dot(F4 (&acc)[Tiles], const uint4* w,
        const unsigned short* scales, const __bf16* x, int lane) {
    for (int first=0; first<K/32; first+=4*Blocks) {
        uint4 packet[Tiles][Blocks];
        unsigned sb[Tiles][Blocks];
        #pragma unroll
        for (int t=0;t<Tiles;++t) {
            #pragma unroll
            for (int b=0;b<Blocks;++b) {
                int at = (t*16+lane/4)*(K/32) + first + 4*b + lane%4;
                packet[t][b] = w[at];
                sb[t][b] = scales[at];
            }
        }
        #pragma unroll
        for (int b=0;b<Blocks;++b) {
            #pragma unroll
            for (int g=0;g<4;++g) {
                int src = (lane%16)*4 + g;
                #pragma unroll
                for (int t=0;t<Tiles;++t) {
                    uint4 p = packet[t][b];
                    uint4 v = make_uint4(__shfl(p.x,src,64),__shfl(p.y,src,64),
                                         __shfl(p.z,src,64),__shfl(p.w,src,64));
                    acc[t]=compute_group(acc[t],v,__shfl(sb[t][b],src,64),x+(first+4*b+g)*32,lane);
                }
            }
        }
    }
}

template<int N, int K, int Tiles, int Groups, int Method, typename Id>
__global__ void w4_expert(const void* xp, const uint4* weights, const unsigned short* scales,
                          const Id* ids, const float* prob, void* yp) {
    int route=blockIdx.y, lane=threadIdx.x, row=blockIdx.x*(16*Tiles);
    int64_t first=(static_cast<int64_t>(ids[route])*N+row)*(K/32);
    auto x=static_cast<const __bf16*>(xp)+(N==2048 ? route*K : 0);
    F4 acc[Tiles]={};
    if constexpr (Method==2) shuffle_dot<K,Tiles,Groups>(acc,weights+first,scales+first,x,lane);
    else shared_dot<K,Groups,Tiles,Method==1>(acc,weights+first,scales+first,x,lane);
    if(lane<16) {
        #pragma unroll
        for(int t=0;t<Tiles;++t)
            static_cast<__bf16*>(yp)[route*N+row+16*t+lane]=
                static_cast<__bf16>(acc[t][0]*(N==2048 ? prob[route] : 1.0f));
    }
}

template<int N,int K,typename Id>
int launch(int cfg,const void* x,const void* w,const void* s,const void* ids,const float* p,void* y,cudaStream_t stream) {
#define RUN(T,G,M) w4_expert<N,K,T,G,M,Id><<<dim3(N/(16*T),8),64,0,stream>>>(x,static_cast<const uint4*>(w),static_cast<const unsigned short*>(s),static_cast<const Id*>(ids),p,y)
    switch(cfg) {
        case 0: RUN(1,(K==512 ? 16 : 8),0); break;
        case 1: RUN(1,8,1); break;
        case 2: RUN(1,16,1); break;
        case 3: RUN(2,8,0); break;
        case 4: RUN(2,8,1); break;
        case 5: RUN(2,16,1); break;
        case 6: RUN(1,1,2); break;
        case 7: RUN(1,2,2); break;
        case 8: RUN(1,4,2); break;
        case 9: RUN(2,2,2); break;
        default: return -1;
    }
#undef RUN
    return cudaGetLastError();
}
extern "C" int mr100_w4(int n,int wide,int cfg,const void* x,const void* w,const void* s,
        const void* ids,const float* p,void* y,cudaStream_t stream) {
    if (n==1024 && !wide) return launch<1024,2048,int>(cfg,x,w,s,ids,p,y,stream);
    if (n==1024 && wide) return launch<1024,2048,int64_t>(cfg,x,w,s,ids,p,y,stream);
    if (n==2048 && !wide) return launch<2048,512,int>(cfg,x,w,s,ids,p,y,stream);
    if (n==2048 && wide) return launch<2048,512,int64_t>(cfg,x,w,s,ids,p,y,stream);
    return -1;
}
