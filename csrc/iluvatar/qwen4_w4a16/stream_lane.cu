// W4A16 group-32 on MR-V100. Keep the release unpack and matrix_mad operations.
#include "native_expert.cu"

template<int N,int K,int Waves,int Lookahead,bool Packed,typename Id>
__global__ void streaming_project(const void *xp,const void *wp,const unsigned short *sc,
                                  const Id *ids,const float *pr,void *yp) {
    const int lane=threadIdx.x % 64;
    const int tile=blockIdx.x*Waves + threadIdx.x/64;
    const int route=blockIdx.y;
    const int expert=ids[route];
    const auto *x=static_cast<const __bf16*>(xp)+(N==2048 ? route : route/8)*K;
    const auto ix=(static_cast<int64_t>(expert)*(N/16)+tile)*(K/32);
    F4 acc={};
    for(int first=0;first<K/32;first+=Lookahead) {
        unsigned data[Lookahead],scales[Lookahead];
        #pragma unroll
        for(int j=0;j<Lookahead;++j) {
            const int g=first+j;
            if constexpr(Packed) {
                data[j]=static_cast<const unsigned*>(wp)[(ix+g)*64+lane];
                scales[j]=sc[(static_cast<int64_t>(expert)*N+tile*16+lane%16)*(K/32)+g];
            } else {
                auto at=static_cast<int64_t>(expert)*N*(K/32)+(tile*16+lane%16)*(K/32)+g;
                uint4 raw=static_cast<const uint4*>(wp)[at];
                int shift=(lane/16)*8;
                data[j]=((raw.x>>shift)&255)|(((raw.y>>shift)&255)<<8)|
                        (((raw.z>>shift)&255)<<16)|(((raw.w>>shift)&255)<<24);
                scales[j]=sc[at];
            }
        }
        #pragma unroll
        for(int j=0;j<Lookahead;++j) {
            unsigned word=data[j];
            unsigned sb=scales[j];
            B2 scale=__builtin_bit_cast(B2,sb|(sb<<16));
            #pragma unroll
            for(int half=0;half<2;++half) {
                U2 pair={unpack((word>>(16*half))&255,scale),unpack((word>>(16*half+8))&255,scale)};
                __bf16 a=x[(first+j)*32+half*16+lane%16];
                acc=matrix_mad(B4{a,a,a,a},__builtin_bit_cast(B4,pair),acc);
            }
        }
    }
    if(lane<16)
        static_cast<__bf16*>(yp)[route*N+tile*16+lane]=
            (__bf16)(acc[0]*(N==2048 ? pr[route] : 1.0f));
}

template<int N,int K,typename Id,bool P>
int launch_stream(int cfg,int routes,const void*x,const void*w,const void*s,const void*ids,
                  const float*pr,void*y,cudaStream_t stream) {
#define STREAM(W,L) streaming_project<N,K,W,L,P,Id><<<dim3(N/(16*W),routes),64*W,0,stream>>>(x,w,static_cast<const unsigned short*>(s),static_cast<const Id*>(ids),pr,y)
#define WIDTH(BASE,W) case BASE: STREAM(W,1);break;case BASE+1:STREAM(W,2);break;case BASE+2:STREAM(W,4);break;case BASE+3:STREAM(W,8);break
    switch(cfg) { WIDTH(0,1); WIDTH(4,2); WIDTH(8,4); WIDTH(12,8); default:return -1; }
#undef WIDTH
#undef STREAM
    return cudaGetLastError();
}
extern "C" int mr_stream(int n,int wide,int cfg,int routes,const void*x,const void*w,const void*s,
                         const void*ids,const float*pr,void*y,cudaStream_t stream) {
    if(routes!=8 && routes!=16) return -1;
#define DISPATCH(N,K,T) (cfg>=16 ? launch_stream<N,K,T,true>(cfg-16,routes,x,w,s,ids,pr,y,stream) : launch_stream<N,K,T,false>(cfg,routes,x,w,s,ids,pr,y,stream))
    if(n==1024 && !wide) return DISPATCH(1024,2048,int);
    if(n==1024 && wide) return DISPATCH(1024,2048,int64_t);
    if(n==2048 && !wide) return DISPATCH(2048,512,int);
    if(n==2048 && wide) return DISPATCH(2048,512,int64_t);
    return -1;
}
