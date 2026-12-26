// wave 114 reference wrapper: the X100 helper's own a8_set_row on fp32 rows.
#include "x100_ffn.h"
extern "C" void w114_ref_row(void * a8, int K, int row, const float * x, int valid) {
    x100ffn::a8_set_row((uint8_t *)a8, K, row, x, valid);
}
