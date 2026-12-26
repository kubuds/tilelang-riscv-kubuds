import ctypes, sys
import numpy as np
LIB, REF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
lib = ctypes.CDLL(LIB)
ref = ctypes.CDLL(REF)
ref.w114_ref_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.qwen_prefill_stream2.restype = ctypes.c_void_p
lib.tl_prefill_attn_set_a16.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.tl_prefill_attn_set_owrite.argtypes = [ctypes.c_int]
lib.tl_prefill_attn_set_a8.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.tl_prefill_attn_a8_written.restype = ctypes.c_int
ASIG = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
lib.tl_prefill_attn_smt2.argtypes = ASIG
lib.tl_prefill_attn_smt2.restype = ctypes.c_int
lib.tl_prefill_attn_smt2_qs.argtypes = ASIG + [ctypes.c_int]
lib.tl_prefill_attn_smt2_qs.restype = ctypes.c_int
sA = lib.qwen_prefill_stream(); sB = lib.qwen_prefill_stream2()
assert sA and sB
HD = 128; BK = 256; BLKB = 2080; SENT = -999.0
# wave 116: direct A8 epilogue for nkvg=4 (qwen4/qwen8 shape) and
# nkvg=8 with qs=4 (qwen25_3b shape).  Per case: NH, NKV, qs, FF, N, tok0, nreal
CASES = [
    (32, 8, 1, 9728, 256, 64, 256),
    (32, 8, 1, 9728, 1024, 784, 1024),
    (32, 8, 1, 9728, 256, 128, 250),
    (16, 2, 4, 11008, 256, 64, 256),
    (16, 2, 4, 11008, 1024, 784, 1024),
    (16, 2, 4, 11008, 256, 128, 250),
]
ok = True
def run_smt(NH, NKV, nkvg, qs, Q, K, V, O, N):
    if qs > 1:
        rc = lib.tl_prefill_attn_smt2_qs(sA, sB, Q, K, V, O, N, NH, nkvg, NH * HD, HD, qs)
    else:
        rc = lib.tl_prefill_attn_smt2(sA, sB, Q, K, V, O, N, NH, nkvg, NH * HD, HD)
    assert rc == 0, rc
for NH, NKV, qs, FF, N, tok0, nreal in CASES:
    OK = NH * HD
    nkvg = NH // NKV
    NB = OK // BK
    STRIDE = 2 * (FF // BK) * BLKB
    USED = 2 * NB * BLKB
    rng = np.random.default_rng(700 + NH * 3 + N + tok0 + nreal)
    Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
    K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    nb_tok = N // 16
    O_old = np.full((N, OK), SENT, np.float32)
    A16_old = np.zeros((nb_tok, NH, 2304), np.uint8)
    lib.tl_prefill_attn_set_a8(None, 0, 0, 0, 0, -1, 0)
    lib.tl_prefill_attn_set_a16(ctypes.c_void_p(A16_old.ctypes.data), nreal)
    lib.tl_prefill_attn_set_owrite(tok0)
    run_smt(NH, NKV, nkvg, qs, Q.ctypes.data, K.ctypes.data, V.ctypes.data, O_old.ctypes.data, N)
    tb0 = tok0 // 16
    xb = nb_tok - tb0
    A8_ref = np.zeros(24 * STRIDE, np.uint8)
    for tb in range(tb0, nb_tok):
        base = A8_ref[(tb - tb0) * STRIDE:(tb - tb0 + 1) * STRIDE]
        for r in range(16):
            grow = tb * 16 + r
            assert O_old[grow, 0] != SENT, "old path must write O for x100 rows"
            ref.w114_ref_row(ctypes.c_void_p(base.ctypes.data), OK, r,
                             ctypes.c_void_p(O_old[grow].ctypes.data), 1 if grow < nreal else 0)
    O_new = np.full((N, OK), SENT, np.float32)
    A16_new = np.zeros((nb_tok, NH, 2304), np.uint8)
    A8_new = np.full(24 * STRIDE, 0xA5, np.uint8)
    lib.tl_prefill_attn_set_a16(ctypes.c_void_p(A16_new.ctypes.data), nreal)
    lib.tl_prefill_attn_set_owrite(tok0)
    lib.tl_prefill_attn_set_a8(ctypes.c_void_p(A8_new.ctypes.data), STRIDE, NB, BK, BLKB, tok0, nreal)
    run_smt(NH, NKV, nkvg, qs, Q.ctypes.data, K.ctypes.data, V.ctypes.data, O_new.ctypes.data, N)
    written = lib.tl_prefill_attn_a8_written()
    a = A8_new[:xb * STRIDE].reshape(xb, STRIDE)
    b = A8_ref[:xb * STRIDE].reshape(xb, STRIDE)
    a8_eq = np.array_equal(a[:, :USED], b[:, :USED])
    gap_ok = bool((a[:, USED:] == 0xA5).all())
    tail_ok = bool((A8_new[xb * STRIDE:] == 0xA5).all())
    a16_eq = np.array_equal(A16_new, A16_old)
    O_eq = np.array_equal(O_new[:tok0], O_old[:tok0])
    O_hi_sent = bool((O_new[tok0:] == SENT).all())
    if not a8_eq:
        d = np.abs(a[:, :USED].astype(np.int16) - b[:, :USED].astype(np.int16))
        idx = np.argwhere(d > 0)[:5]
        print("a8 diff n=%d first %s vals %s vs %s" % (int((d > 0).sum()), idx.tolist(),
              [int(a[tuple(i)]) for i in idx], [int(b[tuple(i)]) for i in idx]), flush=True)
    print("NH=%d NKV=%d nkvg=%d qs=%d FF=%d N=%d tok0=%d nreal=%d written=%d a8_eq=%s gap=%s tail=%s a16_eq=%s O_lo_eq=%s O_hi_sent=%s" % (
        NH, NKV, nkvg, qs, FF, N, tok0, nreal, written, a8_eq, gap_ok, tail_ok, a16_eq, O_eq, O_hi_sent), flush=True)
    ok = ok and a8_eq and gap_ok and tail_ok and a16_eq and O_eq and O_hi_sent and written == 1
print("PROBE", "PASS" if ok else "FAIL")
