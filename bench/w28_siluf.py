"""Wave 28: fused silu + A16 pack A/B (block-mode prefill).

Loads Qwen3-0.6B once through qwen_prefill_cli, then prefills with
qwen_prefill_set_siluf(1), (0), (1). The fused kernel (siluf=1) computes
silu(g)*u straight into the int8 A16 layout, so the f32 silu output is never
written to memory; siluf=0 keeps the wave-27 path (silu_mul_v over 16 rows,
then m16_qpack128). Arithmetic is unchanged, so the logits must be bitwise
identical between the two arms.
"""
import ctypes, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import qwen_prefill_cli as q

text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
all_ids = q.bpe.encode(text)
q.lib.qwen_prefill_set_siluf.argtypes = [ctypes.c_int]
ns = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "128,1024").split(",")]
for n in ns:
    ids = all_ids[:n]
    runs = []
    for mode in (1, 0, 1):
        q.lib.qwen_prefill_set_siluf(mode)
        f, t = q.prefill_new(ids)
        lg = q.logits[:q.VOCAB].copy()
        fb = q.LAST.get("fb")
        print(f"N={n} siluf={mode} {t*1e3:8.1f} ms qkv {q.LAST['qkv_ms']:6.1f} ffn {q.LAST['ffn_ms']:6.1f}"
              + ("" if not fb else f" o {fb[0]:.1f} res {fb[1]:.1f} nq {fb[2]:.1f} gu {fb[3]:.1f} silu {fb[4]:.1f} dn {fb[5]:.1f} bar {fb[6]:.1f} q {fb[7]:.1f}")
              + f" first {f}")
        runs.append((mode, lg))
    print(f"N={n} logit maxdiff siluf1_vs_0 {np.abs(runs[0][1]-runs[1][1]).max():.3e}  repeat {np.abs(runs[0][1]-runs[2][1]).max():.3e}")
