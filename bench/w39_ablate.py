"""Regenerate the wave-39 prefill-attention ablation variants from the engine kernel.

Usage (on the board, from the repo root):
    python3 bench/w39_ablate.py [kernel.cpp]   # writes bench/w39_v_<name>.cpp
The patterns target the wave-38 kernel, i.e. the wave-39 tree with `git show 0eb26ad:riscv/prefill_attn_smt.cpp > /tmp/w38_kernel.cpp` first.
    compile each with w39_main.cpp (see BUILD_NOTES entry 69)

Measured on K3, N=1024, two 4-core streams (ms/layer, min of 8 reps):
    base 6.75 | exp 6.76 | max 5.08 | mask 6.67 | store 6.55 | noresc 6.37 | serial 6.37 |
    norowmax 5.21 | one-gather rowmax 6.02 | hoisted indices 6.49 | final (indices+slide rowmax) 6.10
The exp/max/store/serial/g1 arms are timing-only (their output is wrong); g1 and norowmax show the
cost of the vrgather rounds, serial keeps the max pass but removes the load->max->exp dependency.
"""
import os
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "riscv", "prefill_attn_smt.cpp")
src = open(SRC).read()

def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:60])
    return s.replace(old, new)

variants = {}

i = src.index("static inline vfloat32m2_t vexp_e(vfloat32m2_t x, size_t vl) {")
j = src.index("}", src.index("return __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(e), vl);", i))
variants["exp"] = src[:i] + \
    "static inline vfloat32m2_t vexp_e(vfloat32m2_t x, size_t vl) {\n    return __riscv_vfmul_vf_f32m2(x, 0.5f, vl);\n}" + src[j+1:]

old_max = """                        vfloat32m2_t tmax = ld32(sh, vl);
                        for (int j = 1; j < 8; j++)
                            tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(w.s + (j >> 1) * 512 + H * 128 + (j & 1) * 64, vl), vl);
                        vfloat32m2_t tm = __riscv_vfmul_vf_f32m2(tmax, 0.08838834764831845f, vl);
                        vfloat32m2_t m8 = rowmax8_e(tm, __riscv_vle32_v_u32m2(g_ix1, vl),
                                                    __riscv_vle32_v_u32m2(g_ix2, vl),
                                                    __riscv_vle32_v_u32m2(g_ix4, vl), vl);
                        float *ms = w.ms + g8 * 64;
                        vfloat32m2_t mold = ld32(ms, vl);
                        vfloat32m2_t mv = __riscv_vfmax_vv_f32m2(m8, mold, vl);
                        vbool16_t chg = __riscv_vmfne_vv_f32m2_b16(mv, mold, vl);
                        const int need_scale = __riscv_vfirst_m_b16(chg, vl) >= 0;
                        vfloat32m2_t avec = vexp(__riscv_vfsub_vv_f32m2(mold, mv, vl), vl);
                        st32(ms, mv, vl);"""
new_max = """                        float *ms = w.ms + g8 * 64;
                        vfloat32m2_t mv = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                        vfloat32m2_t avec = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                        const int need_scale = 0;"""
variants["max"] = rep(src, old_max, new_max)

old_mask = """                        if (kb * BN + BN - 1 > rh) {
                            for (int j = 0; j < 8; j++) {
                                float *sj = w.s + (j >> 1) * 512 + H * 128 + (j & 1) * 64;
                                vint32m2_t kv = __riscv_vadd_vx_i32m2(__riscv_vle32_v_i32m2(g_offE, vl), kb * BN + j * 8, vl);
                                vbool16_t msk = __riscv_vmsgt_vx_i32m2_b16(kv, rh, vl);
                                vfloat32m2_t tj = ld32(sj, vl);
                                tj = __riscv_vfmerge_vfm_f32m2(tj, -1e30f, msk, vl);
                                st32(sj, tj, vl);
                            }
                        }"""
variants["mask"] = rep(src, old_mask, "")

variants["store"] = rep(src,
"""                            __riscv_vse16_v_f16m1(w.pt + j * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);""",
"""                            (void)pj;""")

old_chain = """                        vbool16_t chg = __riscv_vmfne_vv_f32m2_b16(mv, mold, vl);
                        const int need_scale = __riscv_vfirst_m_b16(chg, vl) >= 0;
                        vfloat32m2_t avec = vexp(__riscv_vfsub_vv_f32m2(mold, mv, vl), vl);
                        st32(ms, mv, vl);"""
new_chain = """                        vbool16_t chg = __riscv_vmfne_vv_f32m2_b16(mv, mold, vl);
                        const int need_scale = 0; (void)chg;
                        vfloat32m2_t avec = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                        st32(ms, mv, vl);
                        mv = __riscv_vfmv_v_f_f32m2(0.0f, vl);"""
variants["serial"] = rep(src, old_chain, new_chain)

variants["g1"] = rep(src,
"""    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x1, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x2, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x4, vl), vl);""",
"""    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x1, vl), vl);""")

here = os.path.dirname(os.path.abspath(__file__))
for name, text in variants.items():
    open(os.path.join(here, "w39_v_%s.cpp" % name), "w").write(text)
    print("wrote bench/w39_v_%s.cpp" % name)
