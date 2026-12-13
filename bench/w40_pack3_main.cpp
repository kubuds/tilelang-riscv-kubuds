#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40f_run(void * stream, int reps);
extern "C" void w40f_get_ph(double * out);
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 16;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40f_run(&st, reps);
    double ph[16]; w40f_get_ph(ph);
    printf("qpack K=1024  scalar %7.1f us   slide %7.1f us   %.2fx\n", ph[0]*1e3, ph[1]*1e3, ph[0]/ph[1]);
    printf("qpack K=2048  scalar %7.1f us   slide %7.1f us   %.2fx\n", ph[2]*1e3, ph[3]*1e3, ph[2]/ph[3]);
    printf("bitwise %s  first diff %d  ndiff %.0f\n", ph[4] > 0.5 ? "EQUAL" : "DIFF", (int)ph[5], ph[6]);
    return 0;
}
