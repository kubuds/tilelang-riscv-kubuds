"""Per-layer timing of tl_prefill_attn_smt (4 workers) vs tl_prefill_attn_smt2
(8 workers, two 4-core streams). Same process, Qwen3-0.6B shape, causal.
Usage: python3 bench_prefill_attn_8w.py [lib.so] [N] [reps]
"""
import ctypes
import sys
import time
import numpy as np

HD, NH, NKV = 128, 16, 8
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10

rng = np.random.default_rng(7)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O1 = np.zeros((N, NH * HD), np.float32)
O2 = np.zeros((N, NH * HD), np.float32)

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt.argtypes = sig
lib.tl_prefill_attn_smt2.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:]
lib.tl_prefill_attn_smt2.restype = ctypes.c_int
st = lib.qwen_prefill_stream()
st2 = lib.qwen_prefill_stream2()
assert st and st2

def call2():
    rc = lib.tl_prefill_attn_smt2(ctypes.c_void_p(st), ctypes.c_void_p(st2), Q.ctypes.data,
                                  K.ctypes.data, V.ctypes.data, O2.ctypes.data, N, NH,
                                  NH // NKV, NH * HD, HD)
    assert rc == 0, rc

def call1():
    rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data,
                                 V.ctypes.data, O1.ctypes.data, N, NH, NH // NKV,
                                 NH * HD, HD)
    assert rc == 0, rc

call1(); call2()   # warm
t1, t2 = [], []
for _ in range(REPS):
    a = time.perf_counter(); call1(); t1.append(time.perf_counter() - a)
    a = time.perf_counter(); call2(); t2.append(time.perf_counter() - a)
t1.sort(); t2.sort()
print(f"N={N} reps={REPS} same process, warm")
print(f"4 workers: min {t1[0]*1e3:.2f} ms  med {t1[len(t1)//2]*1e3:.2f} ms  per layer")
print(f"8 workers: min {t2[0]*1e3:.2f} ms  med {t2[len(t2)//2]*1e3:.2f} ms  per layer")
print(f"speedup med {t1[len(t1)//2]/t2[len(t2)//2]:.2f}x  maxabs O1-O2 {np.abs(O1-O2).max():.3e}")
