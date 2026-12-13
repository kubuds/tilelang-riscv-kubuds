// w40 fix probe: (A) silu sigmoid reciprocal via vfrec7 + 2 Newton steps,
// (B) pack interleave via one e16m4 vrgather over the 4-row window.
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <cmath>
#include "spert.hpp"
static inline double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static inline float scale_of(float mx){ _Float16 h=(_Float16)(mx>1e-12f?mx/127.0f:1.0f); if((float)h<=0.f)h=(_Float16)1.0f; return (float)h; }
static inline float amax128(const float* s){ size_t vl=__riscv_vsetvl_e32m4(128); vfloat32m4_t v=__riscv_vle32_v_f32m4(s,vl); vfloat32m1_t sd=__riscv_vfmv_v_f_f32m1(0.f,__riscv_vsetvl_e32m1(32)); return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v,vl),sd,vl)); }
static inline void quant128(const float* s,float sc,int8_t* d){ size_t vl=__riscv_vsetvl_e32m4(128); vfloat32m4_t v=__riscv_vle32_v_f32m4(s,vl); vfloat32m4_t q=__riscv_vfmul_vf_f32m4(v,1.0f/sc,vl); vint32m4_t qi=__riscv_vfcvt_x_f_v_i32m4(q,vl); qi=__riscv_vmax_vx_i32m4(qi,-127,vl); qi=__riscv_vmin_vx_i32m4(qi,127,vl); vint16m2_t q16=__riscv_vncvt_x_x_w_i16m2(qi,vl); vint8m1_t q8=__riscv_vncvt_x_x_w_i8m1(q16,vl); __riscv_vse8_v_i8m1(d,q8,vl); }
static inline void pack128(const uint8_t* src,uint8_t* dlo,uint8_t* dhi){ size_t vl=__riscv_vsetvl_e8m1(128); vuint8m1_t v=__riscv_vle8_v_u8m1(src,vl); vuint8m1_t vh=__riscv_vsrl_vx_u8m1(v,4,vl); vuint8m1_t vid=__riscv_vid_v_u8m1(vl); vuint8m1_t ie=__riscv_vsll_vx_u8m1(vid,1,vl); vuint8m1_t io=__riscv_vadd_vx_u8m1(ie,1,vl); vl=__riscv_vsetvl_e8m1(64); vuint8m1_t e=__riscv_vrgather_vv_u8m1(v,ie,vl); vuint8m1_t o=__riscv_vrgather_vv_u8m1(v,io,vl); vuint8m1_t lo=__riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e,15,vl),__riscv_vsll_vx_u8m1(o,4,vl),vl); __riscv_vse8_v_u8m1(dlo,lo,vl); e=__riscv_vrgather_vv_u8m1(vh,ie,vl); o=__riscv_vrgather_vv_u8m1(vh,io,vl); vuint8m1_t hi=__riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e,15,vl),__riscv_vsll_vx_u8m1(o,4,vl),vl); __riscv_vse8_v_u8m1(dhi,hi,vl); }

static inline void pack_group_scalar(const int8_t* tmp,const float* sc,uint8_t* gb){ uint8_t blk[128] __attribute__((aligned(64))); for(int g=0;g<2;++g){ for(int kb=0;kb<4;++kb){ for(int sub=0;sub<2;++sub){ for(int r=0;r<4;++r){ const int8_t* src=tmp+(g*8+sub*4+r)*128+kb*32; for(int j=0;j<32;++j) blk[r*32+j]=(uint8_t)src[j]; } pack128(blk,gb+g*1152+kb*128+sub*64,gb+g*1152+512+kb*128+sub*64);} } _Float16* va=(_Float16*)(gb+g*1152+1024); for(int r=0;r<8;++r){ _Float16 h=(_Float16)sc[g*8+r]; for(int j=0;j<8;++j) va[r*8+j]=h; } } }

// gather over 512 B = 256 u16 lanes; output 128 B = 64 u16 lanes
static inline void pack_group_vec(const int8_t* tmp,const float* sc,uint8_t* gb){
    uint8_t blk[128] __attribute__((aligned(64)));
    for(int g=0;g<2;++g){
        for(int kb=0;kb<4;++kb){
            for(int sub=0;sub<2;++sub){
                const int r0=g*8+sub*4;
                vuint16m4_t w = __riscv_vle16_v_u16m4((const uint16_t*)(tmp+(size_t)r0*128), 256);
                vuint16m4_t ii = __riscv_vid_v_u16m4(64);
                vuint16m4_t k  = __riscv_vsrl_vx_u16m4(ii,4,64);          // k = lane/16 -> row
                vuint16m4_t jj = __riscv_vand_vx_u16m4(ii,15,64);         // lane%16 -> u16 col
                vuint16m4_t idx = __riscv_vadd_vx_u16m4(__riscv_vsll_vx_u16m4(k,6,64), kb*16, 64);
                idx = __riscv_vadd_vv_u16m4(idx, jj, 64);
                vuint16m4_t r = __riscv_vrgather_vv_u16m4(w, idx, 64);
                __riscv_vse16_v_u16m4((uint16_t*)blk, r, 64);
                pack128(blk, gb+g*1152+kb*128+sub*64, gb+g*1152+512+kb*128+sub*64);
            }
        }
        _Float16* va=(_Float16*)(gb+g*1152+1024); for(int r=0;r<8;++r){ _Float16 h=(_Float16)sc[g*8+r]; for(int j=0;j<8;++j) va[r*8+j]=h; }
    }
}

template<int DIV>
static inline vfloat32m4_t silu_row(const float* gr,const float* ur){
    const float L2E=1.4426950408889634f,LN2=0.6931471805599453f;
    size_t vl=__riscv_vsetvl_e32m4(128);
    vfloat32m4_t x=__riscv_vle32_v_f32m4(gr,vl), uu=__riscv_vle32_v_f32m4(ur,vl);
    vfloat32m4_t t=__riscv_vfneg_v_f32m4(x,vl);
    vfloat32m4_t kl=__riscv_vfmul_vf_f32m4(t,L2E,vl);
    kl=__riscv_vfmax_vf_f32m4(kl,-126.0f,vl); kl=__riscv_vfmin_vf_f32m4(kl,126.0f,vl);
    vint32m4_t ki=__riscv_vfcvt_x_f_v_i32m4(kl,vl); vfloat32m4_t kf=__riscv_vfcvt_f_x_v_f32m4(ki,vl);
    vfloat32m4_t rr=__riscv_vfsub_vv_f32m4(t,__riscv_vfmul_vf_f32m4(kf,LN2,vl),vl);
    vfloat32m4_t p=__riscv_vfmv_v_f_f32m4(1.0f/720.0f,vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(1.0f/120.0f,vl),vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(1.0f/24.0f,vl),vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(1.0f/6.0f,vl),vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(0.5f,vl),vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(1.0f,vl),vl);
    p=__riscv_vfmadd_vv_f32m4(p,rr,__riscv_vfmv_v_f_f32m4(1.0f,vl),vl);
    ki=__riscv_vadd_vx_i32m4(ki,127,vl); ki=__riscv_vsll_vx_i32m4(ki,23,vl);
    vfloat32m4_t e=__riscv_vfmul_vv_f32m4(p,__riscv_vreinterpret_v_i32m4_f32m4(ki),vl);
    vfloat32m4_t den=__riscv_vfadd_vf_f32m4(e,1.0f,vl);
    vfloat32m4_t sig;
    if(DIV==0){ sig=__riscv_vfrdiv_vf_f32m4(den,1.0f,vl); }
    else {
        sig=__riscv_vfrec7_v_f32m4(den,vl);
        sig=__riscv_vfmul_vv_f32m4(sig,__riscv_vfsub_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f,vl),__riscv_vfmul_vv_f32m4(den,sig,vl),vl),vl);
        sig=__riscv_vfmul_vv_f32m4(sig,__riscv_vfsub_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f,vl),__riscv_vfmul_vv_f32m4(den,sig,vl),vl),vl);
    }
    return __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x,sig,vl),uu,vl);
}
template<int DIV>
static void silu_rows(const float* g,const float* u,int K,float* rows){
    for(int r=0;r<16;++r) for(int gi=0;gi<K/128;++gi)
        __riscv_vse32_v_f32m4(rows+(size_t)gi*128, silu_row<DIV>(g+(size_t)r*K+(size_t)gi*128, u+(size_t)r*K+(size_t)gi*128), 128);
}
static void silu_pack(const float* g,const float* u,int K,uint8_t* out,int vecpack,int div){
    const int ng=K/128; int8_t tmp[16*128] __attribute__((aligned(64))); float row[128] __attribute__((aligned(64)));
    for(int gi=0;gi<ng;++gi){ uint8_t* gb=out+(size_t)gi*2304; float sc[16];
        for(int r=0;r<16;++r){ const float* gr=g+(size_t)r*K+(size_t)gi*128; const float* ur=u+(size_t)r*K+(size_t)gi*128;
            vfloat32m4_t vv = div? silu_row<1>(gr,ur) : silu_row<0>(gr,ur);
            __riscv_vse32_v_f32m4(row,vv,128);
            float s=scale_of(amax128(row)); sc[r]=s; quant128(row,s,tmp+r*128);}
        if(vecpack) pack_group_vec(tmp,sc,gb); else pack_group_scalar(tmp,sc,gb); }
}

static float g_gu[2][16*3072];
static float g_rows[16*3072], g_row0[16*3072];
static uint8_t g_out[(3072/128)*2304+4096], g_out2[(3072/128)*2304+4096];
static double g_ph[16];
extern "C" void w40d_get_ph(double* o){ memcpy(o,g_ph,sizeof(g_ph)); }
static void probe_prog(spert::Context* ctx,int reps){
    if(ctx->program_id(0)!=0) return;
    uint32_t s=77u;
    for(size_t i=0;i<sizeof(g_gu[0])/4;++i){ s=s*1664525u+1013904223u; g_gu[0][i]=((s>>8)*(1.0f/16777216.0f)-0.5f)*8.0f; s=s*1664525u+1013904223u; g_gu[1][i]=((s>>8)*(1.0f/16777216.0f)-0.5f)*8.0f; }
    double t;
    t=now_ms(); for(int r=0;r<reps;++r) silu_rows<0>(g_gu[0],g_gu[1],3072,g_rows); g_ph[0]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_rows<1>(g_gu[0],g_gu[1],3072,g_rows); g_ph[1]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_pack(g_gu[0],g_gu[1],3072,g_out,0,0); g_ph[2]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_pack(g_gu[0],g_gu[1],3072,g_out,0,1); g_ph[3]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_pack(g_gu[0],g_gu[1],3072,g_out,1,0); g_ph[4]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_pack(g_gu[0],g_gu[1],3072,g_out,1,1); g_ph[5]=(now_ms()-t)/reps;
    silu_rows<0>(g_gu[0],g_gu[1],3072,g_rows);
    silu_rows<1>(g_gu[0],g_gu[1],3072,g_row0);
    float mx=0; for(size_t i=0;i<16*3072;++i){ float d=fabsf(g_row0[i]-g_rows[i]); float m=fabsf(g_rows[i])+1e-9f; if(d/m>mx) mx=d/m; }
    g_ph[6]=mx;
    silu_pack(g_gu[0],g_gu[1],3072,g_out,0,0);
    silu_pack(g_gu[0],g_gu[1],3072,g_out2,1,0);
    g_ph[7]=(double)(memcmp(g_out,g_out2,(3072/128)*2304)==0);
}
extern "C" int w40d_run(void* stream,int reps){ spert::Stream* st=(spert::Stream*)stream; auto f=st->launch(spert::Grid{4u},probe_prog,reps); f.sync(); return 0; }
