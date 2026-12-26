import ctypes, sys
import numpy as np
LIB = sys.argv[1]
REF = sys.argv[2]
OUT = sys.argv[3]
HD, NH, NKV = 128, 16, 8
OK = NH * HD          # 2048
FF = 3072             # qwen06 x100 stride = 2*(FF/BK)*2080
BK = 256
BLKB = 2080
NB = OK // BK         # 8
STRIDE = 2 * (FF // BK) * BLKB
USED = 2 * NB * BLKB  # 33280: rows 0-7 + 8-15 tiles of the o_proj K=2048 A8 row
lib = ctypes.CDLL(LIB)
ref = ctypes.CDLL(REF)
ref.w114_ref_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.qwen_prefill_stream.restype = ctypes.c_void_p
lib.tl_prefill_attn_set_a16.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.tl_prefill_attn_set_owrite.argtypes = [ctypes.c_int]
lib.tl_prefill_attn_set_a8.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.tl_prefill_attn_a8_written.restype = ctypes.c_int
lib.tl_prefill_attn_smt.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_long] * 2
lib.tl_prefill_attn_smt.restype = ctypes.c_int
st = lib.qwen_prefill_stream()
assert st
SENT = -999.0
ok = True
def cmp_blocks(newb, refb, xb):
    a = newb[:xb * STRIDE].reshape(xb, STRIDE)
    b = refb[:xb * STRIDE].reshape(xb, STRIDE)
    eq = np.array_equal(a[:, :USED], b[:, :USED])
    gap_ok = bool((a[:, USED:] == 0xA5).all())
    tail_ok = bool((newb[xb * STRIDE:] == 0xA5).all())
    if not eq:
        d = np.abs(a[:, :USED].astype(np.int16) - b[:, :USED].astype(np.int16))
        idx = np.argwhere(d > 0)[:5]
        print('a8 diff n=%d first idx %s vals new %s ref %s' % (
            int((d > 0).sum()), idx.tolist(),
            [int(a[tuple(i)]) for i in idx], [int(b[tuple(i)]) for i in idx]))
    return eq, gap_ok, tail_ok
for N, tok0, nreal in [(256, 64, 256), (1024, 784, 1024), (256, 128, 250)]:
    rng = np.random.default_rng(77 + N + tok0 + nreal)
    Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
    K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
    nb_tok = N // 16
    # --- old path (wave 113): a16 on + owrite tok0 (no a8) ---
    O_old = np.full((N, OK), SENT, np.float32)
    A16_old = np.zeros((nb_tok, NH, 2304), np.uint8)
    lib.tl_prefill_attn_set_a8(None, 0, 0, 0, 0, -1, 0)
    lib.tl_prefill_attn_set_a16(ctypes.c_void_p(A16_old.ctypes.data), nreal)
    lib.tl_prefill_attn_set_owrite(tok0)
    rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                                 O_old.ctypes.data, N, NH, NH // NKV, OK, HD)
    assert rc == 0, rc
    # --- reference A8 from O_old rows via the helper's own a8_set_row ---
    tb0 = tok0 // 16
    xb = nb_tok - tb0
    A8_ref = np.zeros(24 * STRIDE, np.uint8)
    for tb in range(tb0, nb_tok):
        base = A8_ref[(tb - tb0) * STRIDE:(tb - tb0 + 1) * STRIDE]
        for r in range(16):
            grow = tb * 16 + r
            assert O_old[grow, 0] != SENT, "old path must write O for x100 blocks"
            ref.w114_ref_row(ctypes.c_void_p(base.ctypes.data), OK, r,
                             ctypes.c_void_p(O_old[grow].ctypes.data), 1 if grow < nreal else 0)
    # --- new path: a8 direct + a16 on + owrite tok0 ---
    O_new = np.full((N, OK), SENT, np.float32)
    A16_new = np.zeros((nb_tok, NH, 2304), np.uint8)
    A8_new = np.full(24 * STRIDE, 0xA5, np.uint8)
    lib.tl_prefill_attn_set_a16(ctypes.c_void_p(A16_new.ctypes.data), nreal)
    lib.tl_prefill_attn_set_owrite(tok0)
    lib.tl_prefill_attn_set_a8(ctypes.c_void_p(A8_new.ctypes.data), STRIDE, NB, BK, BLKB, tok0, nreal)
    rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                                 O_new.ctypes.data, N, NH, NH // NKV, OK, HD)
    assert rc == 0, rc
    written = lib.tl_prefill_attn_a8_written()
    a8_eq, gap_ok, tail_ok = cmp_blocks(A8_new, A8_ref, xb)
    a16_eq = np.array_equal(A16_new, A16_old)
    O_eq = np.array_equal(O_new[:tok0], O_old[:tok0])
    O_hi_sent = bool((O_new[tok0:] == SENT).all())
    print('N=%d tok0=%d nreal=%d written=%d a8_eq=%s gap_untouched=%s tail_untouched=%s a16_eq=%s O_lo_eq=%s O_hi_sentinel=%s' % (
        N, tok0, nreal, written, a8_eq, gap_ok, tail_ok, a16_eq, O_eq, O_hi_sent), flush=True)
    ok = ok and a8_eq and gap_ok and tail_ok and a16_eq and O_eq and O_hi_sent and written == 1
    np.save('%s_a8_new_%d_%d_%d.npy' % (OUT, N, tok0, nreal), A8_new[:xb * STRIDE])
    np.save('%s_a8_ref_%d_%d_%d.npy' % (OUT, N, tok0, nreal), A8_ref[:xb * STRIDE])
# --- a16 off path: blocks < tok0 write O, x100 blocks A8 only ---
N, tok0, nreal = 256, 128, 256
rng = np.random.default_rng(1234)
Q = (rng.standard_normal((NH, N, HD)) * 0.5).astype(np.float16)
K = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
V = (rng.standard_normal((NKV, N, HD)) * 0.5).astype(np.float16)
O_old = np.full((N, OK), SENT, np.float32)
lib.tl_prefill_attn_set_a8(None, 0, 0, 0, 0, -1, 0)
lib.tl_prefill_attn_set_a16(None, 0)
lib.tl_prefill_attn_set_owrite(-1)
rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                             O_old.ctypes.data, N, NH, NH // NKV, OK, HD)
assert rc == 0, rc
tb0 = tok0 // 16
xb = N // 16 - tb0
A8_ref = np.zeros(24 * STRIDE, np.uint8)
for tb in range(tb0, N // 16):
    base = A8_ref[(tb - tb0) * STRIDE:(tb - tb0 + 1) * STRIDE]
    for r in range(16):
        grow = tb * 16 + r
        ref.w114_ref_row(ctypes.c_void_p(base.ctypes.data), OK, r,
                         ctypes.c_void_p(O_old[grow].ctypes.data), 1)
O_new = np.full((N, OK), SENT, np.float32)
A8_new = np.full(24 * STRIDE, 0xA5, np.uint8)
lib.tl_prefill_attn_set_a16(None, 0)
lib.tl_prefill_attn_set_owrite(tok0)
lib.tl_prefill_attn_set_a8(ctypes.c_void_p(A8_new.ctypes.data), STRIDE, NB, BK, BLKB, tok0, nreal)
rc = lib.tl_prefill_attn_smt(ctypes.c_void_p(st), Q.ctypes.data, K.ctypes.data, V.ctypes.data,
                             O_new.ctypes.data, N, NH, NH // NKV, OK, HD)
assert rc == 0, rc
eq_lo = np.array_equal(O_new[:tok0], O_old[:tok0])
eq_a8, gap_ok, tail_ok = cmp_blocks(A8_new, A8_ref, xb)
hi_sent = bool((O_new[tok0:] == SENT).all())
print('a16off N=%d tok0=%d O_lo_eq=%s a8_eq=%s gap=%s tail=%s O_hi_sentinel=%s' % (
    N, tok0, eq_lo, eq_a8, gap_ok, tail_ok, hi_sent), flush=True)
ok = ok and eq_lo and eq_a8 and gap_ok and tail_ok and hi_sent
print('PROBE', 'PASS' if ok else 'FAIL')
