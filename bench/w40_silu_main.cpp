#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40c_run(void * stream, int reps);
extern "C" void w40c_get_ph(double * out);
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 16;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40c_run(&st, reps);
    double ph[16]; w40c_get_ph(ph);
    printf("silu+pack full      %7.1f us\n", ph[0]*1e3);
    printf("silu rows only      %7.1f us  (poly+div)\n", ph[1]*1e3);
    printf("  no vfrdiv         %7.1f us\n", ph[2]*1e3);
    printf("  no poly           %7.1f us\n", ph[3]*1e3);
    printf("  repeat (mode0)    %7.1f us\n", ph[4]*1e3);
    printf("pack+absmax+quant   %7.1f us (full - rows)\n", (ph[0]-ph[1])*1e3);
    return 0;
}
