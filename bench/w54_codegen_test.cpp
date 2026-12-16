#include <cstdio>
#include <cstring>
#include <cmath>
#include <riscv_vector.h>
static const int NH=16, HD=128;
static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}
static inline void rope_v(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    const int half = hd / 2; int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t av = __riscv_vle32_v_f32m2(v + d, vl);
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(v + half + d, vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cosT + (size_t)pos * half + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sinT + (size_t)pos * half + d, vl);
        __riscv_vse32_v_f32m2(v + d, __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(av, c, vl), __riscv_vfmul_vv_f32m2(bv, s, vl), vl), vl);
        __riscv_vse32_v_f32m2(v + half + d, __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(av, s, vl), __riscv_vfmul_vv_f32m2(bv, c, vl), vl), vl);
        d += (int)vl;
    }
}
static float g_q[NH*HD], g_q2[NH*HD], w[HD], cosT[512], sinT[512];
int main(){
    for(int i=0;i<NH*HD;i++){ g_q[i]=sinf(i*0.37f)*3.1f; g_q2[i]=g_q[i]; }
    for(int i=0;i<HD;i++){ w[i]=0.5f+0.01f*i; } for(int i=0;i<512;i++){ cosT[i]=cosf(i*0.01f); sinT[i]=sinf(i*0.01f); }
    // single-style: 4 workers, h=ith;h<NH;h+=4
    for(int ith=0;ith<4;ith++) for(int h=ith;h<NH;h+=4){ rmsnorm(g_q+h*HD,w,g_q+h*HD,HD,1e-6f); rope_v(g_q+h*HD,HD,3,cosT,sinT); }
    // dual-style: 8 workers, h=2gw..2gw+2
    for(int gw=0;gw<8;gw++) for(int h=2*gw;h<2*gw+2;++h){ rmsnorm(g_q2+h*HD,w,g_q2+h*HD,HD,1e-6f); rope_v(g_q2+h*HD,HD,3,cosT,sinT); }
    double md=0; int nz=0; int first=-1;
    for(int i=0;i<NH*HD;i++){ double d=fabs((double)g_q[i]-g_q2[i]); if(d>0){nz++; if(first<0)first=i;} if(d>md)md=d; }
    printf("single-vs-dual maxdiff %.3e nz %d first %d\n", md, nz, first);
    return 0;
}
