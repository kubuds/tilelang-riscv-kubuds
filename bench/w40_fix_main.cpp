#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40d_run(void * stream, int reps);
extern "C" void w40d_get_ph(double * out);
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 16;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40d_run(&st, reps);
    double ph[16]; w40d_get_ph(ph);
    printf("silu rows  vfrdiv      %7.1f us\n", ph[0]*1e3);
    printf("silu rows  rec7+2NR    %7.1f us   %.2fx\n", ph[1]*1e3, ph[0]/ph[1]);
    printf("silu+pack  div  scalar %7.1f us\n", ph[2]*1e3);
    printf("silu+pack  NR   scalar %7.1f us   %.2fx\n", ph[3]*1e3, ph[2]/ph[3]);
    printf("silu+pack  div  vecgath%7.1f us\n", ph[4]*1e3);
    printf("silu+pack  NR   vecgath%7.1f us   %.2fx\n", ph[5]*1e3, ph[2]/ph[5]);
    printf("NR max relative diff    %.3e\n", ph[6]);
    return 0;
}
