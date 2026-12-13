#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40b_run(void * stream, int reps);
extern "C" void w40b_get_ph(double * out);
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 16;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40b_run(&st, reps);
    double ph[16]; w40b_get_ph(ph);
    printf("qpack K=1024  mem-row %7.1f us   reg-row %7.1f us   %.2fx\n", ph[0]*1e3, ph[1]*1e3, ph[0]/ph[1]);
    printf("qpack K=2048  mem-row %7.1f us   reg-row %7.1f us   %.2fx\n", ph[2]*1e3, ph[3]*1e3, ph[2]/ph[3]);
    printf("silu  K=3072  mem-row %7.1f us   reg-row %7.1f us   %.2fx\n", ph[4]*1e3, ph[5]*1e3, ph[4]/ph[5]);
    printf("bitwise qpack %s  silu %s\n", ph[6] > 0.5 ? "EQUAL" : "DIFF", ph[7] > 0.5 ? "EQUAL" : "DIFF");
    return 0;
}
