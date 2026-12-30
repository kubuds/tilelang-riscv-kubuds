/* Print the vector length the hardware actually reports.
 *
 * VLEN is a hardware property that /proc/cpuinfo does not expose for RVV: the
 * isa string shows "v" and "zve64d", but not whether the register file is 256
 * or 512 bits wide.  vsetvlmax_e32m1 returns VLEN/32 lanes for e32m1, so the
 * probe is authoritative and cheap.  Used by testing/riscv/k1/k1_caps.py.
 *
 * Build (on the board): gcc -march=rv64gcv -O2 probe_vlmax.c -o probe_vlmax
 */
#include <riscv_vector.h>
#include <stdio.h>

int main(void) {
  printf("vlmax_e8m1=%zu vlmax_e32m1=%zu vlmax_e32m2=%zu vlmax_e32m4=%zu\n",
         __riscv_vsetvlmax_e8m1(), __riscv_vsetvlmax_e32m1(),
         __riscv_vsetvlmax_e32m2(), __riscv_vsetvlmax_e32m4());
  return 0;
}
