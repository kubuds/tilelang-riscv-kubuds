"""Bitwise check of the wave-24 uneven q split (DS-7B shape: NH 28, NKV 4, nkvg 7).

qs=1 (tl_prefill_attn_smt, one KV head per worker) vs qs=2
(tl_prefill_attn_smt2_qs, 8 workers, 4+3 q heads per KV head) on the same fp16
Q/K/V must be bitwise identical. Prints the numpy fp32 reference error and the
per-layer time of both. Both streams come from the libds7b.so graph accessors.

Usage: python3 test_attn_qsplit7b.py [libds7b.so] [N]
"""
import ctypes
import sys
import time
import numpy as np

HD, NH, NKV = 128, 28, 4          # DeepSeek-R1-Distill-Qwen-7B
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libds7b.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128

rng = np.random.default_rng(1234)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O1 = np.zeros((N, NH * HD), np.float32)
O2 = np.zeros((N, NH * HD), np.float32)

lib = ctypes.CDLL(LIB)
lib.ds7b_stream.restype = ctypes.c_void_p
lib.ds7b_prefill_stream2.restype = ctypes.c_void_p
lib.tl_prefill_attn_tcm.restype = ctypes.c_ulonglong
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt2_qs.restype = ctypes.c_int
sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt.argtypes = sig
lib.tl_prefill_attn_smt2_qs.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:] + [ctypes.c_int]
st = lib.ds7b_stream()
st2 = lib.ds7b_prefill_stream2()
assert st and st2, "streams"

def run(fn, *args):
    rc = fn(*args)
    assert rc == 0, rc

def both(O):
    return (ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
            O.ctypes.data, N, NH, NH // NKV, NH * HD, HD)

run(lib.tl_prefill_attn_smt, *both(O1))
t0 = time.perf_counter()
for _ in range(3):
    run(lib.tl_prefill_attn_smt, *both(O1))
t1 = time.perf_counter()
run(lib.tl_prefill_attn_smt2_qs, ctypes.c_void_p(st), ctypes.c_void_p(st2), *both(O2)[1:], 2)
t2 = time.perf_counter()
for _ in range(3):
    run(lib.tl_prefill_attn_smt2_qs, ctypes.c_void_p(st), ctypes.c_void_p(st2), *both(O2)[1:], 2)
t3 = time.perf_counter()

same = np.array_equal(O2.view(np.uint32), O1.view(np.uint32))
nkv_g = NH // NKV
mask = np.triu(np.ones((N, N), dtype=bool), 1)
R = np.zeros_like(O1)
for h in range(NH):
    q = Q[h].astype(np.float32)
    k = K[h // nkv_g].astype(np.float32)
    v = V[h // nkv_g].astype(np.float32)
    s = (q @ k.T) * (1.0 / np.sqrt(HD))
    s[mask] = -np.inf
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    R[:, h * HD:(h + 1) * HD] = p @ v
d = np.abs(O2 - R)
print(f"N={N} bitwise_equal={same} ref_maxabs={d.max():.3e} "
      f"rel={np.sqrt((d**2).sum() / (R**2).sum()):.3e} tcm={lib.tl_prefill_attn_tcm()}")
print(f"N={N} qs1 {1000*(t1-t0)/3:.2f} ms  qs2 {1000*(t3-t2)/3:.2f} ms per layer")
