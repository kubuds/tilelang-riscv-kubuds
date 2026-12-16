// wave 54 probe: single 8-core stream Grid{8} GEMV vs 4-core Grid{4}.
#define GGML_COMMON_DECL_CPP
#include "ggml.h"
#include "ggml-common.h"
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "ggml-spacemit/repack.h"
#include "spert.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
static double now_ms(){using namespace std::chrono;return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count();}
int main(){
    setvbuf(stdout,nullptr,_IONBF,0);
    const int N=151936, K=1024;
    size_t wbytes=(size_t)N*(K/32)*18;
    void* src=aligned_alloc(64,wbytes);
    std::mt19937 rng(7);
    for(size_t i=0;i<wbytes;i+=18){*(_Float16*)((uint8_t*)src+i)=(_Float16)0.01f;for(int j=0;j<16;j++)((uint8_t*)src)[i+2+j]=(uint8_t)(rng()&255);}
    ggml_init_params ip={(size_t)wbytes+16*1024*1024,nullptr,false};
    ggml_context* ctx=ggml_init(ip);
    ggml_tensor* t=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,K,N);
    memcpy(t->data,src,wbytes);
    int rc=ggml::cpu::riscv64_spacemit::repack<block_q4_0,32,32>(t,src,wbytes);
    free(src);
    printf("repack rc=%d N=%d K=%d\n",rc,N,K);
    float* x=(float*)aligned_alloc(64,K*4);
    for(int i=0;i<K;i++)x[i]=(float)((i%7)-3)*0.1f;
    float* y=(float*)aligned_alloc(64,N*4);
    float* ref=(float*)aligned_alloc(64,N*4);
    size_t a_row=(K/32)*spacemit_kernels::q8_blk_size(32,true);
    uint8_t* qa=(uint8_t*)aligned_alloc(64,a_row*16);
    double bytes=(double)N*(K/32)*18;
    auto run=[&](spert::Stream& s,uint32_t nw,float* out)->double{
        int reps=8; double best=1e9;
        for(int r=0;r<reps;r++){
            double t0=now_ms();
            auto f=s.launch(spert::Grid{nw},[](spert::Context* c,uint8_t* qa,size_t a_row,const float* x,const void* w,float* y,int N,int K,int nw){
                uint32_t ith=c->program_id(0);
                int nt=N/32; int per=(nt+(int)nw-1)/(int)nw;
                int tb=(int)ith*per, te=std::min(nt,tb+per);
                if(tb>=te)return;
                uint8_t* qai=qa+(size_t)ith*a_row;
                spacemit_kernels::rvv::quantize_a_row_i8(32,x,K,qai);
                int n0=tb*32,n1=te*32;
                const size_t g=(size_t)(K/32)*576;
                const uint8_t* bp=(const uint8_t*)w+(size_t)(n0/32)*g;
                spacemit_kernels::ime2::gemm_kernel_i8i4(32,qai,bp,nullptr,y+n0,1,(size_t)(n1-n0),K/32,N);
            },qa,a_row,x,t->data,out,N,K,(int)nw);
            f.sync();
            double dt=now_ms()-t0; if(r>0&&dt<best)best=dt;
        }
        return best;
    };
    {
        spert::StreamConfig c; c.n_cores=4; c.core_ids={0,1,2,3};
        spert::Stream s(c);
        if(!s.valid()){printf("s4 invalid\n");return 1;}
        double dt=run(s,4,ref);
        printf("4w cluster0: %.3f ms  %.2f GB/s\n",dt,bytes/dt/1e6);
    }
    {
        spert::StreamConfig c; c.n_cores=8; c.core_ids={0,1,2,3,4,5,6,7};
        spert::Stream s(c);
        printf("s8 valid=%d granted=%u\n",(int)s.valid(),s.core_count());
        if(s.valid()){
            double dt=run(s,8,y);
            int mism=0; for(int i=0;i<N;i++) if(y[i]!=ref[i]) mism++;
            printf("8w stream Grid{8}: %.3f ms  %.2f GB/s  mism=%d\n",dt,bytes/dt/1e6,mism);
        }
    }
    printf("done\n");
    return 0;
}
