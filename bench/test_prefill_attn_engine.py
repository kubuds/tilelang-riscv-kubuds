"""Kernel-level check of tl_prefill_attn_smt (engine entry).

Random fp16 Q/K/V, GQA NH=16 NKV=8, causal, N a multiple of 64. The reference is
numpy fp32 computed from the same fp16 inputs.
Usage: python3 test_prefill_attn_engine.py [lib.so] [N]
"""
import ctypes
import sys
import numpy as np

HD, NH, NKV = 128, 16, 8
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128

rng = np.random.default_rng(1234)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O = np.zeros((N, NH * HD), np.float32)

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.tl_prefill_attn_tcm.restype = ctypes.c_ulonglong
lib.tl_prefill_attn_smt.restype = ctypes.c_int
lib.tl_prefill_attn_smt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_long, ctypes.c_long]
st = lib.qwen_prefill_stream()
assert st, "no spert stream"
rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                             O.ctypes.data, N, NH, NH // NKV, NH * HD, HD)
assert rc == 0, rc

nkv_g = NH // NKV
mask = np.triu(np.ones((N, N), dtype=bool), 1)
R = np.zeros_like(O)
for h in range(NH):
    q = Q[h].astype(np.float32)
    k = K[h // nkv_g].astype(np.float32)
    v = V[h // nkv_g].astype(np.float32)
    s = (q @ k.T) * (1.0 / np.sqrt(HD))
    s[mask] = -np.inf
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    R[:, h * HD:(h + 1) * HD] = p @ v
d = np.abs(O - R)
print(f"N={N} NH={NH} NKV={NKV} maxabs={d.max():.3e} rel={np.sqrt((d**2).sum() / (R**2).sum()):.3e} tcm={lib.tl_prefill_attn_tcm()}")
