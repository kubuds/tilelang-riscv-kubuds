#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "spert.hpp"
extern "C" int w40_run(void * stream, int reps);
extern "C" void w40_get_ph(double * out);
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 16;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w40_run(&st, reps);
    double ph[16]; w40_get_ph(ph);
    const char * nm[8] = {"qpack K=1024 v0", "qpack K=1024 v1", "qpack K=2048 v0", "qpack K=2048 v1",
                          "silu  K=3072 v0", "silu  K=3072 v1", "rms16  HID=1024 v0", "rms16  HID=1024 v1"};
    for (int i = 0; i < 8; i += 2) {
        printf("%-20s %8.1f us   %-20s %8.1f us   speedup %.2fx\n",
               nm[i], ph[i] * 1e3, nm[i + 1], ph[i + 1] * 1e3, ph[i] / ph[i + 1]);
    }
    printf("bitwise qpack K=2048 %s, silu K=3072 %s\n",
           ph[8] > 0.5 ? "EQUAL" : "DIFF", ph[9] > 0.5 ? "EQUAL" : "DIFF");
    return 0;
}
