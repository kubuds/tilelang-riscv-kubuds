#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40e_run(void * stream, int iters);
extern "C" void w40e_get_ph(double * out);
int main(int argc, char ** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 2000;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40e_run(&st, iters);
    double ph[16]; w40e_get_ph(ph);
    printf("vrgather u8 m2 (128B grp, 128 lanes): %7.1f ns/op\n", ph[0]*1e6);
    printf("vrgather u8 m4 (512B grp, 128 lanes): %7.1f ns/op\n", ph[1]*1e6);
    printf("vrgather u8 m1 (128B grp, 128 lanes): %7.1f ns/op\n", ph[2]*1e6);
    printf("vrgather u16 m4 (256 u16, 64 lanes):  %7.1f ns/op\n", ph[3]*1e6);
    printf("u8 m2 vadd baseline                 : %7.1f ns/op\n", ph[4]*1e6);
    return 0;
}
