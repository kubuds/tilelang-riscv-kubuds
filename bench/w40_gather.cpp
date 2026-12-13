// w40 gather probe: vrgather.vv cost by SEW/LMUL, with a dependency chain.
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <cmath>
#include "spert.hpp"
static inline double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
alignas(64) static uint8_t g_a[1024], g_b[1024];
alignas(64) static uint16_t g_h[512];
static double g_ph[16];
extern "C" void w40e_get_ph(double* o){ memcpy(o,g_ph,sizeof(g_ph)); }
static void g_prog(spert::Context* ctx,int iters){
    if(ctx->program_id(0)!=0) return;
    for(int i=0;i<1024;++i){ g_a[i]=(uint8_t)(i*7); g_b[i]=(uint8_t)(i*13); }
    for(int i=0;i<512;++i) g_h[i]=(uint16_t)(i*3);
    double t; volatile uint8_t sink=0;
    { // u8 m2, 64 lanes (two 128-B windows)
        size_t vl=__riscv_vsetvl_e8m2(128);
        vuint8m2_t v=__riscv_vle8_v_u8m2(g_a,vl), ix=__riscv_vid_v_u8m2(vl);
        vuint8m2_t ix2=__riscv_vand_vx_u8m2(ix,63,vl);
        t=now_ms(); vuint8m2_t r=v;
        for(int i=0;i<iters;++i){ r=__riscv_vrgather_vv_u8m2(r,ix2,vl); }
        g_ph[0]=(now_ms()-t)/iters; sink=(uint8_t)__riscv_vmv_x_s_u8m1_u8(__riscv_vget_u8m1(r,0)); }
    { // u8 m4, 128 lanes over 512 B
        size_t vl=__riscv_vsetvl_e8m4(128);
        vuint8m4_t v=__riscv_vle8_v_u8m4(g_a,vl), ix=__riscv_vid_v_u8m4(vl);
        vuint8m4_t ix2=__riscv_vand_vx_u8m4(ix,127,vl);
        t=now_ms(); vuint8m4_t r=v;
        for(int i=0;i<iters;++i){ r=__riscv_vrgather_vv_u8m4(r,ix2,vl); }
        g_ph[1]=(now_ms()-t)/iters; sink=(uint8_t)__riscv_vmv_x_s_u8m1_u8(__riscv_vget_u8m1(r,0)); }
    { // u8 m1, 128 lanes over 128 B
        size_t vl=__riscv_vsetvl_e8m1(128);
        vuint8m1_t v=__riscv_vle8_v_u8m1(g_a,vl), ix=__riscv_vid_v_u8m1(vl);
        vuint8m1_t ix2=__riscv_vand_vx_u8m1(ix,127,vl);
        t=now_ms(); vuint8m1_t r=v;
        for(int i=0;i<iters;++i){ r=__riscv_vrgather_vv_u8m1(r,ix2,vl); }
        g_ph[2]=(now_ms()-t)/iters; sink=(uint8_t)__riscv_vmv_x_s_u8m1_u8(r); }
    { // u16 m4 (64 lanes) over 256 u16
        size_t vl=__riscv_vsetvl_e16m4(64);
        vuint16m4_t v=__riscv_vle16_v_u16m4(g_h,vl), ix=__riscv_vid_v_u16m4(vl);
        t=now_ms(); vuint16m4_t r=v;
        for(int i=0;i<iters;++i){ r=__riscv_vrgather_vv_u16m4(r,ix,vl); }
        g_ph[3]=(now_ms()-t)/iters; sink=(uint8_t)__riscv_vmv_x_s_u16m1_u16(__riscv_vget_u16m1(r,0)); }
    { // baseline: u8 m2 add
        size_t vl=__riscv_vsetvl_e8m2(128);
        vuint8m2_t v=__riscv_vle8_v_u8m2(g_a,vl), ix=__riscv_vle8_v_u8m2(g_b,vl);
        t=now_ms(); vuint8m2_t r=v;
        for(int i=0;i<iters;++i){ r=__riscv_vadd_vv_u8m2(r,ix,vl); }
        g_ph[4]=(now_ms()-t)/iters; sink=(uint8_t)__riscv_vmv_x_s_u8m1_u8(__riscv_vget_u8m1(r,0)); }
    g_ph[5]=(double)sink;
}
extern "C" int w40e_run(void* stream,int iters){ spert::Stream* st=(spert::Stream*)stream; auto f=st->launch(spert::Grid{4u},g_prog,iters); f.sync(); return 0; }
