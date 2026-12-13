#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "spert.hpp"
extern "C" int w40a_run(void * stream, int iters);
extern "C" void w40a_get_ph(double * out);
int main(int argc, char ** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 20000;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40a_run(&st, iters);
    double ph[16]; w40a_get_ph(ph);
    // ph[] = ms per lane (3-op kernels) or ms per op
    printf("f32 m4  3-op: %7.4f ns/lane  -> %6.1f lanes/ns/op\n", ph[0] * 1e6, 1.0 / (ph[0] * 1e6 / 3.0));
    printf("f32 m8  3-op: %7.4f ns/lane  -> %6.1f lanes/ns/op\n", ph[1] * 1e6, 1.0 / (ph[1] * 1e6 / 3.0));
    printf("f16 m8  3-op: %7.4f ns/lane  -> %6.1f lanes/ns/op\n", ph[2] * 1e6, 1.0 / (ph[2] * 1e6 / 3.0));
    printf("u8  m8  3-op: %7.4f ns/lane  -> %6.1f lanes/ns/op\n", ph[3] * 1e6, 1.0 / (ph[3] * 1e6 / 3.0));
    printf("vfredmax m4 : %7.1f ns/op\n", ph[4] * 1e6);
    printf("vfcvt pair  : %7.4f ns/lane -> %6.1f lanes/ns/op\n", ph[5] * 1e6, 1.0 / (ph[5] * 1e6));
    printf("vfrdiv.vf m4: %7.1f ns/op (%5.1f ns/lane)\n", ph[6] * 1e6, ph[6] * 1e6 / 128.0);
    printf("vrgather u8 : %7.1f ns/op (%5.1f ns/lane)\n", ph[7] * 1e6, ph[7] * 1e6 / 128.0);
    return 0;
}
