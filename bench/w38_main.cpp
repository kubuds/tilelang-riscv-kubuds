// w38 phase probe main: Qwen3-0.6B attention shape, two 4-core streams.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include "spert.hpp"
extern "C" int tl_prefill_attn_smt2(void*, void*, const void*, const void*, const void*, float*, int, int, int, long, long);
extern "C" void w38_get_ph(double*);
static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint32_t rng=7;
static float fr(){ rng=rng*1664525u+1013904223u; return ((rng>>8)*(1.0f/16777216.0f)-0.5f)*1.0f; }
int main(int argc,char**argv){
  const int N = argc>1?atoi(argv[1]):1024;
  const int reps = argc>2?atoi(argv[2]):8;
  const int HD=128, NH=16, NKV=8;
  _Float16 *Q=(_Float16*)aligned_alloc(64,(size_t)NH*N*HD*2);
  _Float16 *K=(_Float16*)aligned_alloc(64,(size_t)NKV*N*HD*2);
  _Float16 *V=(_Float16*)aligned_alloc(64,(size_t)NKV*N*HD*2);
  float *O=(float*)aligned_alloc(64,(size_t)N*NH*HD*4);
  for(size_t i=0;i<(size_t)NH*N*HD;i++) Q[i]=(_Float16)(fr()*0.5f);
  for(size_t i=0;i<(size_t)NKV*N*HD;i++){ K[i]=(_Float16)(fr()*0.5f); V[i]=(_Float16)(fr()*0.5f); }
  memset(O,0,(size_t)N*NH*HD*4);
  spert::StreamConfig c1; c1.n_cores=4; spert::Stream st(c1);
  spert::StreamConfig c2; c2.n_cores=4; spert::Stream st2(c2);
  if(!st.valid()||!st2.valid()){ printf("stream invalid %d %d\n",st.valid(),st2.valid()); return 1; }
  int rc=tl_prefill_attn_smt2(&st,&st2,Q,K,V,O,N,NH,NH/NKV,(long)NH*HD,HD);
  if(rc){ printf("rc=%d\n",rc); return 1; }
  double best=1e9, sum=0; int n=0;
  for(int r=0;r<reps;r++){ double a=now_ms(); tl_prefill_attn_smt2(&st,&st2,Q,K,V,O,N,NH,NH/NKV,(long)NH*HD,HD); double d=now_ms()-a; if(d<best)best=d; sum+=d; n++; }
  double ph[10]; w38_get_ph(ph);
  const char* nm[8]={"pack_k","pack_v","pack_q","copykv","qk","softmax","pv","epilogue"};
  printf("N=%d reps=%d  per-layer min %.2f ms  mean %.2f ms\n",N,reps,best,sum/n);
  double tot=0; for(int i=0;i<8;i++) tot+=ph[i];
  for(int i=0;i<8;i++) printf("  %-9s %7.2f ms  %5.1f%%\n",nm[i],ph[i],100.0*ph[i]/(tot>0?tot:1));
  printf("  sum %.2f ms (worker 0, one call)\n",tot);
  if(argc>3){ FILE*f=fopen(argv[3],"wb"); fwrite(O,4,(size_t)N*NH*HD,f); fclose(f); printf("  dumped %s\n",argv[3]); }
  return 0;
}
