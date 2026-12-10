"""Bitwise check of the wave-22 q-head-split attention entries (DS-1.5B shape).

Same fp16 Q/K/V through tl_prefill_attn_smt (qs=1), tl_prefill_attn_smt_qs
(qs=2, one stream) and tl_prefill_attn_smt2_qs (qs=3, two streams); the three
outputs must be bitwise identical because each q head is computed by the same
code on the same packed K/V. Also reports the numpy fp32 reference error.

Usage: python3 test_attn_qsplit.py [lib.so] [N]
"""
import ctypes
import sys
import numpy as np

HD, NH, NKV = 128, 12, 2          # DeepSeek-R1-Distill-Qwen-1.5B
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128

rng = np.random.default_rng(1234)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O1 = np.zeros((N, NH * HD), np.float32)
O2 = np.zeros((N, NH * HD), np.float32)
O3 = np.zeros((N, NH * HD), np.float32)

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
lib.tl_prefill_attn_tcm.restype = ctypes.c_ulonglong
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt_qs.restype = ctypes.c_int
lib.tl_prefill_attn_smt2_qs.restype = ctypes.c_int
sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt.argtypes = sig
lib.tl_prefill_attn_smt_qs.argtypes = sig + [ctypes.c_int]
lib.tl_prefill_attn_smt2_qs.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:] + [ctypes.c_int]
st = lib.qwen_prefill_stream()
st2 = lib.qwen_prefill_stream2()
assert st and st2, "streams"

def run(fn, *args):
    rc = fn(*args)
    assert rc == 0, rc

run(lib.tl_prefill_attn_smt, ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
    O1.ctypes.data, N, NH, NH // NKV, NH * HD, HD)
run(lib.tl_prefill_attn_smt_qs, ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
    O2.ctypes.data, N, NH, NH // NKV, NH * HD, HD, 2)
run(lib.tl_prefill_attn_smt2_qs, ctypes.c_void_p(st), ctypes.c_void_p(st2), Q.ctypes.data,
    K.ctypes.data, V.ctypes.data, O3.ctypes.data, N, NH, NH // NKV, NH * HD, HD, 3)

def bits(a):
    return a.view(np.uint32)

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

for name, O in (("qs2_single", O2), ("qs3_two", O3)):
    same = np.array_equal(bits(O), bits(O1))
    d = np.abs(O - R)
    print(f"N={N} {name}: bitwise_equal={same} ref_maxabs={d.max():.3e} "
          f"rel={np.sqrt((d**2).sum() / (R**2).sum()):.3e}")
d = np.abs(O2 - O3)
print(f"N={N} qs2_vs_qs3 maxabs={d.max():.3e} tcm={lib.tl_prefill_attn_tcm()}")
