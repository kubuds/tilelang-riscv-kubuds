"""Two-stream (8 A100 workers) check of tl_prefill_attn_smt2.

Runs the same fp16 Q/K/V through the single-stream kernel and the two-stream
kernel and compares against each other and a numpy fp32 reference.
Usage: python3 test_prefill_attn_smt2.py [lib.so] [N]
"""
import ctypes
import sys
import numpy as np

HD, NH, NKV = 128, 16, 8
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256

rng = np.random.default_rng(1234)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O1 = np.zeros((N, NH * HD), np.float32)
O2 = np.zeros((N, NH * HD), np.float32)

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
lib.tl_prefill_attn_tcm.restype = ctypes.c_ulonglong
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt2.restype = ctypes.c_int
sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt.argtypes = sig
lib.tl_prefill_attn_smt2.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:]
st = lib.qwen_prefill_stream()
st2 = lib.qwen_prefill_stream2()
assert st and st2, "streams"

def run(fn, *args):
    rc = fn(*args)
    assert rc == 0, rc

run(lib.tl_prefill_attn_smt, ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
    O1.ctypes.data, N, NH, NH // NKV, NH * HD, HD)
run(lib.tl_prefill_attn_smt2, ctypes.c_void_p(st), ctypes.c_void_p(st2), Q.ctypes.data,
    K.ctypes.data, V.ctypes.data, O2.ctypes.data, N, NH, NH // NKV, NH * HD, HD)

nkv_g = NH // NKV
mask = np.triu(np.ones((N, N), dtype=bool), 1)
R = np.zeros((N, NH * HD), np.float32)
for h in range(NH):
    q = Q[h].astype(np.float32)
    k = K[h // nkv_g].astype(np.float32)
    v = V[h // nkv_g].astype(np.float32)
    s = (q @ k.T) * (1.0 / np.sqrt(HD))
    s[mask] = -np.inf
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    R[:, h * HD:(h + 1) * HD] = p @ v

for name, O in (("smt", O1), ("smt2", O2)):
    d = np.abs(O - R)
    print(f"{name}: N={N} maxabs={d.max():.3e} rel={np.sqrt((d**2).sum() / (R**2).sum()):.3e}")
d12 = np.abs(O1 - O2)
print(f"smt vs smt2: maxabs={d12.max():.3e} bitwise_equal={np.array_equal(O1, O2)} tcm={lib.tl_prefill_attn_tcm()}")
