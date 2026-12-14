#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "spert.hpp"
extern "C" int w42c_run(void * stream, int reps);
extern "C" void w42c_get_ph(double * out);
extern "C" void w42c_get_out(int which, unsigned char * o);
extern "C" void w42c_get_outB(int which, unsigned char * o);
static const int OSZ=(3072/128)*2304;
static void cmp(const char* tag, unsigned char* a, unsigned char* b){
    int diff=0, maxd=0; long first=-1;
    for(int i=0;i<OSZ;++i){ int d=abs((int)a[i]-(int)b[i]); if(d){ ++diff; if(first<0) first=i; if(d>maxd) maxd=d; } }
    printf("%s  bytes differing %6d / %d (%.2f%%)  maxdiff %d  first %ld\n", tag, diff, OSZ, 100.0*diff/OSZ, maxd, first);
}
int main(int argc,char**argv){
    int reps=argc>1?atoi(argv[1]):16;
    spert::StreamConfig c1; c1.n_cores=4; spert::Stream st(c1);
    if(!st.valid()){ printf("stream invalid\n"); return 1; }
    w42c_run(&st,reps);
    double ph[8]; w42c_get_ph(ph);
    printf("A silu41 f32ALU   %7.1f us\n", ph[0]*1e3);
    printf("B f16 all         %7.1f us   speedup %.2fx\n", ph[1]*1e3, ph[0]/ph[1]);
    printf("C rec7+2N f32     %7.1f us   speedup %.2fx\n", ph[2]*1e3, ph[0]/ph[2]);
    printf("B repeat          %7.1f us\n", ph[3]*1e3);
    static unsigned char A[3][OSZ], B[3][OSZ];
    for(int i=0;i<3;++i){ w42c_get_out(i,A[i]); w42c_get_outB(i,B[i]); }
    cmp("data[-4,4]  B-vs-A", A[0], A[1]);
    cmp("data[-4,4]  C-vs-A", A[0], A[2]);
    cmp("data[-40,40] B-vs-A", B[0], B[1]);
    cmp("data[-40,40] C-vs-A", B[0], B[2]);
    return 0;
}
