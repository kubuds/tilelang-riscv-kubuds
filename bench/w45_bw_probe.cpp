#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <riscv_vector.h>
#include "spert.hpp"
static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint8_t *g_buf[2];
static const size_t SZ = 96ull<<20;
static double g_ms[2];
static volatile uint8_t g_sink;
static void run_prog(spert::Context* ctx, int slot, int reps){
    const uint32_t pid = ctx->program_id(0);
    uint8_t *base = g_buf[slot] + (size_t)pid * (SZ/4);
    size_t len = SZ/4;
    size_t vl = __riscv_vsetvl_e8m8(1024);
    vuint8m8_t acc = __riscv_vmv_v_x_u8m8(0, vl);
    double t0 = now_ms();
    for (int r=0;r<reps;++r){
        for (size_t off=0; off+1024<=len; off+=1024){
            vuint8m8_t v = __riscv_vle8_v_u8m8(base+off, vl);
            acc = __riscv_vxor_vv_u8m8(acc, v, vl);
        }
    }
    double t1 = now_ms();
    uint8_t tmp[1024];
    __riscv_vse8_v_u8m8(tmp, acc, vl);
    if (tmp[0] == 0xAA && tmp[1] == 0xBB) g_sink = tmp[2];
    if(pid==0) g_ms[slot] = t1-t0;
}
int main(int argc,char**argv){
    int reps = argc>1?atoi(argv[1]):3;
    for(int i=0;i<2;i++){ g_buf[i]=(uint8_t*)aligned_alloc(4096,SZ); memset(g_buf[i],i+1,SZ); }
    spert::StreamConfig c1; c1.n_cores=4; spert::Stream s1(c1);
    spert::StreamConfig c2; c2.n_cores=4; spert::Stream s2(c2);
    printf("s1=%d s2=%d\n",(int)s1.valid(),(int)s2.valid());
    if(!s1.valid()||!s2.valid()) return 1;
    { auto w=s1.launch(spert::Grid{4u},run_prog,0,1); w.sync(); }
    { auto f=s1.launch(spert::Grid{4u},run_prog,0,reps); f.sync(); }
    double t4=g_ms[0];
    g_ms[0]=g_ms[1]=0;
    auto a=s1.launch(spert::Grid{4u},run_prog,0,reps);
    auto b=s2.launch(spert::Grid{4u},run_prog,1,reps);
    a.sync(); b.sync();
    double t8=g_ms[0]>g_ms[1]?g_ms[0]:g_ms[1];
    double bytes=(double)SZ*reps;
    printf("4 cores: %.2f ms  %.2f GB/s\n",t4, bytes/(t4*1e-3)/1e9);
    printf("8 cores (2x4, 2 bufs): %.2f ms  %.2f GB/s total\n",t8, 2*bytes/(t8*1e-3)/1e9);
    return 0;
}
