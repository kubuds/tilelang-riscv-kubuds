"""wave 113 direct check of the attention epilogue consumer split.

Runs tl_prefill_attn_smt with random fp16 Q/K/V (NH=16 NKV=8 HD=128), an A16
output buffer and owrite_tok0 set, and dumps A16 + O to npy files:
  python3 w113_attn_owrite_probe.py <lib.so> <out_prefix>
Compare a pre-wave library against the new one: for each (N, tok0) the A16
blocks with token block < tok0/16 and the fp32 O rows >= tok0 must be bitwise
equal, the A16 blocks after tok0 and the O rows before tok0 must be untouched
(-999 sentinel for O, zero for A16), and O must contain no NaN.
"""
import ctypes, sys
import numpy as np
LIB = sys.argv[1]
OUT = sys.argv[2]
HD, NH, NKV = 128, 16, 8
lib = ctypes.CDLL(LIB)
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.tl_prefill_attn_set_a16.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.tl_prefill_attn_set_owrite.argtypes = [ctypes.c_int]
lib.tl_prefill_attn_smt.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_long]*2
lib.tl_prefill_attn_smt.restype = ctypes.c_int
st = lib.qwen_prefill_stream()
assert st
for N, tok0 in [(256, 64), (256, 208), (1024, 784)]:
    rng = np.random.default_rng(77 + N + tok0)
    Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
    K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    O = np.full((N, NH * HD), -999.0, np.float32)
    A16 = np.zeros(((N // 16), NH, 2304), np.uint8)
    lib.tl_prefill_attn_set_a16(ctypes.c_void_p(A16.ctypes.data), N)
    lib.tl_prefill_attn_set_owrite(tok0)
    rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                                 O.ctypes.data, N, NH, NH // NKV, NH * HD, HD)
    assert rc == 0, rc
    np.save("%s_N%d_t%d_a16.npy" % (OUT, N, tok0), A16)
    np.save("%s_N%d_t%d_o.npy" % (OUT, N, tok0), O)
    print("done", LIB, N, tok0)
