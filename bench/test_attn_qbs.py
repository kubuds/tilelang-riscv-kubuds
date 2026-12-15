"""Bitwise check of the wave-50 q-block pair split attention entry.

DeepSeek-1.5B shape (NH=12 NKV=2, qs=3 -> 6 tasks before) and DS-7B shape
(NH=28 NKV=4, qs=2 -> 8 uneven tasks before).  The old two-stream q-slice call
and tl_prefill_attn_smt2_qs_bs (qs=2, qbs=2) must be bitwise identical because
every q block is computed by the same code on the same packed K/V; both are
also compared against a numpy fp32 reference.
Usage: python3 test_attn_qbs.py [lib.so] [N]
"""
import ctypes
import sys
import numpy as np

HD = 128
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
lib.tl_prefill_attn_tcm.restype = ctypes.c_ulonglong
sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt2_qs.restype = ctypes.c_int
lib.tl_prefill_attn_smt2_qs.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:] + [ctypes.c_int]
lib.tl_prefill_attn_smt2_qs_bs.restype = ctypes.c_int
lib.tl_prefill_attn_smt2_qs_bs.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + sig[1:] + [ctypes.c_int, ctypes.c_int]
st = lib.qwen_prefill_stream()
st2 = lib.qwen_prefill_stream2()
assert st and st2, "streams"

for which, NH, NKV, oqs in (("ds1", 12, 2, 3), ("ds7", 28, 4, 2)):
    rng = np.random.default_rng(1234)
    Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
    K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    O1 = np.zeros((N, NH * HD), np.float32)
    O2 = np.zeros_like(O1)
    rc = lib.tl_prefill_attn_smt2_qs(ctypes.c_void_p(st), ctypes.c_void_p(st2),
                                     Q.ctypes.data, K.ctypes.data, V.ctypes.data, O1.ctypes.data,
                                     N, NH, NH // NKV, NH * HD, HD, oqs)
    assert rc == 0, rc
    rc = lib.tl_prefill_attn_smt2_qs_bs(ctypes.c_void_p(st), ctypes.c_void_p(st2),
                                        Q.ctypes.data, K.ctypes.data, V.ctypes.data, O2.ctypes.data,
                                        N, NH, NH // NKV, NH * HD, HD, 2, 2)
    assert rc == 0, rc
    same = np.array_equal(O1.view(np.uint32), O2.view(np.uint32))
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
    rel = float(np.sqrt((d ** 2).sum() / (R ** 2).sum()))
    print(f"{which} N={N} NH={NH} NKV={NKV} qs{oqs} vs qs2_qbs2 bitwise_equal={same} "
          f"ref_maxabs={d.max():.3e} rel={rel:.3e}")
    assert same, f"{which} N={N} not bitwise equal"
print("TCM", lib.tl_prefill_attn_tcm())
