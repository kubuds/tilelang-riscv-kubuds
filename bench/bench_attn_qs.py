"""Per-layer timing of the q-head-split attention entries (DS-1.5B shape).

qs1 = tl_prefill_attn_smt (wave 21 path, 2 of 4 workers busy)
qs2 = tl_prefill_attn_smt_qs(qs=2), one stream, 4 workers x 3 q heads
qs3 = tl_prefill_attn_smt2_qs(qs=3), two streams, 6 workers x 2 q heads
qs4 = tl_prefill_attn_smt2_qs(qs=4), two streams, 8 tasks 2+2+1+1 q heads (wave25: slower than qs3)
Same process, warm, best/mean of 10.
Usage: python3 bench_attn_qs.py [lib.so] [N,N,...]
"""
import ctypes
import sys
import time
import numpy as np

HD, NH, NKV = 128, 12, 2
LIB = sys.argv[1] if len(sys.argv) > 1 else "/work/mahiru/src/tl/libime2bridge.so"
NS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "128,256,512,1024").split(",")]

lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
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
assert st and st2

rng = np.random.default_rng(7)
for N in NS:
    Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
    K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    O = np.zeros((N, NH * HD), np.float32)
    args = [ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
            O.ctypes.data, N, NH, NH // NKV, NH * HD, HD]
    fns = [("qs1", lib.tl_prefill_attn_smt, args),
           ("qs2", lib.tl_prefill_attn_smt_qs, args + [2]),
           ("qs3_1s", lib.tl_prefill_attn_smt_qs, args + [3]),
           ("qs2_2s", lib.tl_prefill_attn_smt2_qs,
            [ctypes.c_void_p(st), ctypes.c_void_p(st2)] + args[1:] + [2]),
           ("qs3_2s", lib.tl_prefill_attn_smt2_qs,
            [ctypes.c_void_p(st), ctypes.c_void_p(st2)] + args[1:] + [3]),
           ("qs4_2s", lib.tl_prefill_attn_smt2_qs,
            [ctypes.c_void_p(st), ctypes.c_void_p(st2)] + args[1:] + [4]),
           ("qs2_2s_end", lib.tl_prefill_attn_smt2_qs,
            [ctypes.c_void_p(st), ctypes.c_void_p(st2)] + args[1:] + [2])]
    out = []
    for name, fn, a in fns:
        for _ in range(2):
            assert fn(*a) == 0
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            assert fn(*a) == 0
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        out.append((name, ts[0], sum(ts) / len(ts)))
    print(f"N={N}: " + "  ".join(f"{n} best {b:.2f} mean {m:.2f} ms" for n, b, m in out))
