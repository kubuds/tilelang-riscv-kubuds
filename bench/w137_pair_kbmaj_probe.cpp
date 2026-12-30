#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include "spert.hpp"
extern "C" int tl_prefill_attn_smt2(void*, void*, const void*, const void*, const void*, float*, int, int, int, long, long);
extern "C" int tl_prefill_attn_smt2_qs(void*, void*, const void*, const void*, const void*, float*, int, int, int, long, long, int);
extern "C" void tl_prefill_attn_set_a16(void*, int);
extern "C" void tl_prefill_attn_set_owrite(int tok0);
extern "C" void tl_prefill_attn_set_a8(void* a8, long stride, int nb, int bk, int blkb, int tok0, int nreal);
static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint32_t rng=7;
static float fr(){ rng=rng*1664525u+1013904223u; return ((rng>>8)*(1.0f/16777216.0f)-0.5f); }
int main(int argc,char**argv){
  const int N = argc>1?atoi(argv[1]):1024;
  const int reps = argc>2?atoi(argv[2]):8;
  const int a16 = argc>3?atoi(argv[3]):0;
  const char *tag = argc>4?argv[4]:nullptr;
  const int NH = argc>5?atoi(argv[5]):16;
  const int NKV = argc>6?atoi(argv[6]):8;
  const int tok0 = argc>7?atoi(argv[7]):-1;
  const int a8on = argc>8?atoi(argv[8]):0;
  const int qs = argc>9?atoi(argv[9]):1;
  const int HD=128;
  const int stride = 2*(3072/256)*2080;
  const int nb8 = (NH*HD)/256;
  _Float16 *Q=(_Float16*)aligned_alloc(64,(size_t)NH*N*HD*2);
  _Float16 *K=(_Float16*)aligned_alloc(64,(size_t)NKV*N*HD*2);
  _Float16 *V=(_Float16*)aligned_alloc(64,(size_t)NKV*N*HD*2);
  float *O=(float*)aligned_alloc(64,(size_t)N*NH*HD*4);
  uint8_t *A16=(uint8_t*)aligned_alloc(64,(size_t)(N/16)*NH*2304+4096);
  uint8_t *A8=(uint8_t*)aligned_alloc(64,(size_t)(N/16)*stride+4096);
  if(!Q||!K||!V||!O||!A16||!A8){printf("alloc fail\n");return 1;}
  for(size_t i=0;i<(size_t)NH*N*HD;i++) Q[i]=(_Float16)(fr()*0.5f);
  for(size_t i=0;i<(size_t)NKV*N*HD;i++){ K[i]=(_Float16)(fr()*0.5f); V[i]=(_Float16)(fr()*0.5f); }
  memset(O,0,(size_t)N*NH*HD*4); memset(A16,0,(size_t)(N/16)*NH*2304); memset(A8,0,(size_t)(N/16)*stride);
  spert::StreamConfig c1; c1.n_cores=4; spert::Stream st(c1);
  spert::StreamConfig c2; c2.n_cores=4; spert::Stream st2(c2);
  if(!st.valid()||!st2.valid()){printf("stream invalid\n");return 1;}
  tl_prefill_attn_set_a16(a16?A16:nullptr, N);
  if(tok0>=0) tl_prefill_attn_set_owrite(tok0);
  if(a8on) tl_prefill_attn_set_a8(A8, stride, nb8, 256, 2080, tok0, N);
  auto run = [&]() {
    if (qs > 1) return tl_prefill_attn_smt2_qs(&st,&st2,Q,K,V,O,N,NH,NH/NKV,(long)NH*HD,HD,qs);
    return tl_prefill_attn_smt2(&st,&st2,Q,K,V,O,N,NH,NH/NKV,(long)NH*HD,HD);
  };
  int rc=run();
  if(rc){printf("rc=%d\n",rc);return 1;}
  run();
  double best=1e9, sum=0;
  for(int r=0;r<reps;r++){
    double t0=now_ms();
    run();
    double dt=now_ms()-t0; if(dt<best)best=dt; sum+=dt;
  }
  printf("N=%d nh=%d nkv=%d qs=%d a16=%d a8=%d tok0=%d min %.3f mean %.3f ms/layer\n",N,NH,NKV,qs,a16,a8on,tok0,best,sum/reps);
  if(tag){
    char fn[256];
    snprintf(fn,sizeof(fn),"%s.o",tag);
    FILE*f=fopen(fn,"wb"); if(f){fwrite(O,4,(size_t)N*NH*HD,f);fclose(f);}
    if(a16){ snprintf(fn,sizeof(fn),"%s.a16",tag);
      f=fopen(fn,"wb"); if(f){fwrite(A16,1,(size_t)(N/16)*NH*2304,f);fclose(f);} }
    if(a8on){ snprintf(fn,sizeof(fn),"%s.a8",tag);
      f=fopen(fn,"wb"); if(f){fwrite(A8,1,(size_t)(N/16)*stride,f);fclose(f);} }
  }
  return 0;
}
