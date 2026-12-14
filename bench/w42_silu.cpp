// w42: f16-domain silu for the 0.6B prefill FFN fused silu+A16 pack.
// A = wave-41 kernel (f16 staging, f32 ALU).  B = f16 ALU (clamp +-10.4).
// C = f32 ALU, vfrdiv -> vfrec7 + 2 Newton (wave-40 candidate d, t clamp +-80).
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
static inline float amax128_f16(const _Float16* s){ size_t vl=__riscv_vsetvl_e16m2(128); vfloat16m2_t v=__riscv_vle16_v_f16m2(s,vl); vfloat16m1_t sd=__riscv_vfmv_v_f_f16m1((_Float16)0.f,__riscv_vsetvl_e16m1(16)); vfloat16m1_t m=__riscv_vfredmax_vs_f16m2_f16m1(__riscv_vfabs_v_f16m2(v,vl),sd,vl); return (float)__riscv_vfmv_f_s_f16m1_f16(m); }
static inline void quant128_f16(const _Float16* s,float scf,int8_t* d){ _Float16 sc=(_Float16)scf; size_t vl=__riscv_vsetvl_e16m2(128); vfloat16m2_t v=__riscv_vle16_v_f16m2(s,vl); vfloat16m2_t q=__riscv_vfmul_vf_f16m2(v,(_Float16)(1.0f/(float)sc),vl); vint16m2_t qi=__riscv_vfcvt_x_f_v_i16m2(q,vl); qi=__riscv_vmax_vx_i16m2(qi,-127,vl); qi=__riscv_vmin_vx_i16m2(qi,127,vl); vint8m1_t q8=__riscv_vncvt_x_x_w_i8m1(qi,vl); __riscv_vse8_v_i8m1(d,q8,vl); }
static inline void pack128(const uint8_t* src,uint8_t* dlo,uint8_t* dhi){ size_t vl=__riscv_vsetvl_e8m1(128); vuint8m1_t v=__riscv_vle8_v_u8m1(src,vl); vuint8m1_t vh=__riscv_vsrl_vx_u8m1(v,4,vl); vuint8m1_t vid=__riscv_vid_v_u8m1(vl); vuint8m1_t ie=__riscv_vsll_vx_u8m1(vid,1,vl); vuint8m1_t io=__riscv_vadd_vx_u8m1(ie,1,vl); vl=__riscv_vsetvl_e8m1(64); vuint8m1_t e=__riscv_vrgather_vv_u8m1(v,ie,vl); vuint8m1_t o=__riscv_vrgather_vv_u8m1(v,io,vl); vuint8m1_t lo=__riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e,15,vl),__riscv_vsll_vx_u8m1(o,4,vl),vl); __riscv_vse8_v_u8m1(dlo,lo,vl); e=__riscv_vrgather_vv_u8m1(vh,ie,vl); o=__riscv_vrgather_vv_u8m1(vh,io,vl); vuint8m1_t hi=__riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e,15,vl),__riscv_vsll_vx_u8m1(o,4,vl),vl); __riscv_vse8_v_u8m1(dhi,hi,vl); }
static inline void pack_group(const int8_t* tmp,const float* sc,uint8_t* gb){ uint8_t blk[128] __attribute__((aligned(64))); for(int g=0;g<2;++g){ for(int kb=0;kb<4;++kb){ for(int sub=0;sub<2;++sub){ for(int r=0;r<4;++r){ const int8_t* src=tmp+(g*8+sub*4+r)*128+kb*32; for(int j=0;j<32;++j) blk[r*32+j]=(uint8_t)src[j]; } pack128(blk,gb+g*1152+kb*128+sub*64,gb+g*1152+512+kb*128+sub*64);} } _Float16* va=(_Float16*)(gb+g*1152+1024); for(int r=0;r<8;++r){ _Float16 h=(_Float16)sc[g*8+r]; for(int j=0;j<8;++j) va[r*8+j]=h; } } }

// A: wave-41 path verbatim (f16 load, f32 ALU, f32 row, f32 quant)
static void silu41(const _Float16* g,const _Float16* u,int K,uint8_t* out){
    const int ng=K/128; int8_t tmp[16*128] __attribute__((aligned(64))); float row[128] __attribute__((aligned(64)));
    const float L2E=1.4426950408889634f,LN2=0.6931471805599453f;
    for(int gi=0;gi<ng;++gi){ uint8_t* gb=out+(size_t)gi*2304; float sc[16];
        for(int r=0;r<16;++r){ const _Float16* gr=g+(size_t)r*K+(size_t)gi*128; const _Float16* ur=u+(size_t)r*K+(size_t)gi*128;
            size_t vl=__riscv_vsetvl_e16m2(128);
            vfloat32m4_t x=__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(gr,vl),vl);
            vfloat32m4_t uu=__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ur,vl),vl);
            vfloat32m4_t t=__riscv_vfneg_v_f32m4(x,vl); vfloat32m4_t kl=__riscv_vfmul_vf_f32m4(t,L2E,vl);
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
            vfloat32m4_t sig=__riscv_vfrdiv_vf_f32m4(den,1.0f,vl);
            __riscv_vse32_v_f32m4(row,__riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x,sig,vl),uu,vl),vl);
            float s=scale_of(amax128(row)); sc[r]=s; quant128(row,s,tmp+r*128);
        }
        pack_group(tmp,sc,gb);
    }
}

// B: f16-domain silu. t clamped to +-10.4 keeps k in [-15,15]; the 2^k bit
// construction saturates to 0 at k=-15 (mean +10.4 -> sig 1-3e-5) and the
// clamp makes x < -10.4 a small constant tail instead of underflow garbage.
static void silu_f16all(const _Float16* g,const _Float16* u,int K,uint8_t* out){
    const int ng=K/128; int8_t tmp[16*128] __attribute__((aligned(64))); _Float16 row[128] __attribute__((aligned(64)));
    const _Float16 L2E=(_Float16)1.4426950408889634f,LN2=(_Float16)0.6931471805599453f;
    for(int gi=0;gi<ng;++gi){ uint8_t* gb=out+(size_t)gi*2304; float sc[16];
        for(int r=0;r<16;++r){ const _Float16* gr=g+(size_t)r*K+(size_t)gi*128; const _Float16* ur=u+(size_t)r*K+(size_t)gi*128;
            size_t vl=__riscv_vsetvl_e16m2(128);
            vfloat16m2_t x=__riscv_vle16_v_f16m2(gr,vl); vfloat16m2_t uu=__riscv_vle16_v_f16m2(ur,vl);
            vfloat16m2_t t=__riscv_vfneg_v_f16m2(x,vl);
            t=__riscv_vfmax_vf_f16m2(t,(_Float16)-10.4f,vl); t=__riscv_vfmin_vf_f16m2(t,(_Float16)10.4f,vl);
            vfloat16m2_t kl=__riscv_vfmul_vf_f16m2(t,L2E,vl);
            vint16m2_t ki=__riscv_vfcvt_x_f_v_i16m2(kl,vl); vfloat16m2_t kf=__riscv_vfcvt_f_x_v_f16m2(ki,vl);
            vfloat16m2_t rr=__riscv_vfsub_vv_f16m2(t,__riscv_vfmul_vf_f16m2(kf,LN2,vl),vl);
            vfloat16m2_t p=__riscv_vfmv_v_f_f16m2((_Float16)(1.0f/720.0f),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(1.0f/120.0f),vl),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(1.0f/24.0f),vl),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(1.0f/6.0f),vl),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(0.5f),vl),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(1.0f),vl),vl);
            p=__riscv_vfmadd_vv_f16m2(p,rr,__riscv_vfmv_v_f_f16m2((_Float16)(1.0f),vl),vl);
            vuint16m2_t bits=__riscv_vreinterpret_v_i16m2_u16m2(__riscv_vadd_vx_i16m2(ki,15,vl));
            bits=__riscv_vsll_vx_u16m2(bits,10,vl);
            vfloat16m2_t e=__riscv_vfmul_vv_f16m2(p,__riscv_vreinterpret_v_u16m2_f16m2(bits),vl);
            vfloat16m2_t den=__riscv_vfadd_vf_f16m2(e,(_Float16)(1.0f),vl);
            vfloat16m2_t sig=__riscv_vfrdiv_vf_f16m2(den,(_Float16)(1.0f),vl);
            __riscv_vse16_v_f16m2(row,__riscv_vfmul_vv_f16m2(__riscv_vfmul_vv_f16m2(x,sig,vl),uu,vl),vl);
            float s=scale_of(amax128_f16(row)); sc[r]=s; quant128_f16(row,s,tmp+r*128);
        }
        pack_group(tmp,sc,gb);
    }
}

// C: f32 ALU (f16 load), vfrdiv -> vfrec7 + two Newton, t clamp +-80 (NaN fix)
static void silu_rec7(const _Float16* g,const _Float16* u,int K,uint8_t* out){
    const int ng=K/128; int8_t tmp[16*128] __attribute__((aligned(64))); float row[128] __attribute__((aligned(64)));
    const float L2E=1.4426950408889634f,LN2=0.6931471805599453f;
    for(int gi=0;gi<ng;++gi){ uint8_t* gb=out+(size_t)gi*2304; float sc[16];
        for(int r=0;r<16;++r){ const _Float16* gr=g+(size_t)r*K+(size_t)gi*128; const _Float16* ur=u+(size_t)r*K+(size_t)gi*128;
            size_t vl=__riscv_vsetvl_e16m2(128);
            vfloat32m4_t x=__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(gr,vl),vl);
            vfloat32m4_t uu=__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ur,vl),vl);
            vfloat32m4_t t=__riscv_vfneg_v_f32m4(x,vl);
            t=__riscv_vfmax_vf_f32m4(t,-80.0f,vl); t=__riscv_vfmin_vf_f32m4(t,80.0f,vl);
            vfloat32m4_t kl=__riscv_vfmul_vf_f32m4(t,L2E,vl);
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
            vfloat32m4_t sig=__riscv_vfrec7_v_f32m4(den,vl);
            sig=__riscv_vfmul_vv_f32m4(sig,__riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den,sig,vl),2.0f,vl),vl);
            sig=__riscv_vfmul_vv_f32m4(sig,__riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den,sig,vl),2.0f,vl),vl);
            __riscv_vse32_v_f32m4(row,__riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x,sig,vl),uu,vl),vl);
            float s=scale_of(amax128(row)); sc[r]=s; quant128(row,s,tmp+r*128);
        }
        pack_group(tmp,sc,gb);
    }
}

static const int GSZ=16*3072;
static _Float16 g_guA[2][16*3072], g_guB[2][16*3072];
static uint8_t g_outA[3][(3072/128)*2304], g_outB[3][(3072/128)*2304];
static double g_ph[8];
extern "C" void w42c_get_ph(double* o){ memcpy(o,g_ph,sizeof(g_ph)); }
extern "C" void w42c_get_out(int which,uint8_t* o){ memcpy(o, g_outA[which], (3072/128)*2304); }
extern "C" void w42c_get_outB(int which,uint8_t* o){ memcpy(o, g_outB[which], (3072/128)*2304); }
static void fillA(){ uint32_t s=321u; for(int i=0;i<GSZ;++i){ s=s*1664525u+1013904223u; float a=((s>>8)*(1.0f/16777216.0f)-0.5f)*8.0f; s=s*1664525u+1013904223u; float b=((s>>8)*(1.0f/16777216.0f)-0.5f)*8.0f; g_guA[0][i]=(_Float16)a; g_guA[1][i]=(_Float16)b; } }
static void fillB(){ uint32_t s=777u; for(int i=0;i<GSZ;++i){ s=s*1664525u+1013904223u; float a=((s>>8)*(1.0f/16777216.0f)-0.5f)*80.0f; s=s*1664525u+1013904223u; float b=((s>>8)*(1.0f/16777216.0f)-0.5f)*80.0f; g_guB[0][i]=(_Float16)a; g_guB[1][i]=(_Float16)b; } }
static void probe_prog(spert::Context* ctx,int reps){
    if(ctx->program_id(0)!=0) return;
    fillA(); fillB();
    silu41(g_guA[0],g_guA[1],3072,g_outA[0]); silu_f16all(g_guA[0],g_guA[1],3072,g_outA[1]); silu_rec7(g_guA[0],g_guA[1],3072,g_outA[2]);
    silu41(g_guB[0],g_guB[1],3072,g_outB[0]); silu_f16all(g_guB[0],g_guB[1],3072,g_outB[1]); silu_rec7(g_guB[0],g_guB[1],3072,g_outB[2]);
    double t;
    t=now_ms(); for(int r=0;r<reps;++r) silu41(g_guA[0],g_guA[1],3072,g_outA[0]); g_ph[0]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_f16all(g_guA[0],g_guA[1],3072,g_outA[1]); g_ph[1]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_rec7(g_guA[0],g_guA[1],3072,g_outA[2]); g_ph[2]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_f16all(g_guA[0],g_guA[1],3072,g_outA[1]); g_ph[3]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu41(g_guB[0],g_guB[1],3072,g_outB[0]); g_ph[4]=(now_ms()-t)/reps;
    t=now_ms(); for(int r=0;r<reps;++r) silu_f16all(g_guB[0],g_guB[1],3072,g_outB[1]); g_ph[5]=(now_ms()-t)/reps;
}
extern "C" int w42c_run(void* stream,int reps){ spert::Stream* st=(spert::Stream*)stream; auto f=st->launch(spert::Grid{4u},probe_prog,reps); f.sync(); return 0; }
