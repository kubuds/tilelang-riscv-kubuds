"""wave 54: Qwen3-0.6B decode A/B single-stream vs dual-cluster (two spert streams).
Fills the KV cache with the blocked prefill engine to N tokens, then decodes
`steps` greedy tokens with arm=0/1, records logits npy (md5) and ms/token.
Same process, alternating rounds; arms reset KV via a fresh prefill each round.
"""
import ctypes, hashlib, os, sys, time
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HID, NH, NKV, HD, FF, NL, VOCAB = 1024, 16, 8, 128, 3072, 28, 151936
MAXT = 2048
LIB = os.environ.get("QWEN_LIB", "/work/mahiru/src/tl/libime2bridge.w54.so")
NS = [int(x) for x in os.environ.get("W54_NS", "128,1024").split(",")]
STEPS = int(os.environ.get("W54_STEPS", "16"))
REPS = int(os.environ.get("W54_REPS", "3"))
TAG = os.environ.get("W54_TAG", "w54")
MODEL = "/work/mahiru/models/Qwen3-0.6B-allq4_0.gguf"
OUT = "/work/mahiru/tl-campaign/work/w54"

lib = ctypes.CDLL(LIB)
lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.qwen_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
lib.qwen_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
if hasattr(lib, "qwen_decode_set_dual"):
    lib.qwen_decode_set_dual.argtypes = [ctypes.c_int]
    lib.qwen_decode_get_dual.restype = ctypes.c_int
else:
    print("lib has no qwen_decode_set_dual", LIB, flush=True)
    sys.exit(1)

g = GGUF(MODEL)
bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
print("lib", LIB, "load", os.getloadavg()[0], flush=True)

def repack(name):
    dims, tt, data = g.read(name)
    K, N = dims[0], dims[1]
    p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
    assert lib.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
    return p

t0 = time.time()
W, an, fn, qn, kn = [], [], [], [], []
for l in range(NL):
    W.append([repack(f"blk.{l}.{n}.weight") for n in
              ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")])
    an.append(g.deq(f"blk.{l}.attn_norm.weight").reshape(-1))
    fn.append(g.deq(f"blk.{l}.ffn_norm.weight").reshape(-1))
    qn.append(g.deq(f"blk.{l}.attn_q_norm.weight").reshape(-1))
    kn.append(g.deq(f"blk.{l}.attn_k_norm.weight").reshape(-1))
nf = g.deq("output_norm.weight").reshape(-1)
lm = repack("token_embd.weight")
_, _, EMB = g.read("token_embd.weight")
print("weights loaded %.1f s" % (time.time() - t0), flush=True)

def embed(tok):
    r = EMB[tok * 576:(tok + 1) * 576]
    q = np.frombuffer(r, dtype=np.uint8).reshape(32, 18)
    d = q[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = q[:, 2:]
    lo = ((qs & 0xF).astype(np.int16) - 8).astype(np.float32)
    hi = ((qs >> 4).astype(np.int16) - 8).astype(np.float32)
    w = np.empty((32, 32), dtype=np.float32)
    w[:, :16] = lo * d
    w[:, 16:] = hi * d
    return w.reshape(HID)

freq = 1.0 / (g.theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
ang = np.arange(MAXT, dtype=np.float32)[:, None] * freq[None, :]
cosT, sinT = np.cos(ang).astype(np.float32).copy(), np.sin(ang).astype(np.float32).copy()
KC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
VC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
xv = np.zeros(HID, dtype=np.float32)
logits = np.zeros(VOCAB + 1, dtype=np.float32)
xb = np.zeros((MAXT, HID), dtype=np.float32)
ptrs = []
for l in range(NL):
    for m in W[l]: ptrs.append(m.ctypes.data)
    ptrs += [an[l].ctypes.data, fn[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
         xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

def prefill(ids):
    KC[:] = 0; VC[:] = 0
    for i, t in enumerate(ids):
        xb[i] = embed(t)
    rc = lib.qwen_prefill_fwd(arr, xb.ctypes.data, len(ids), MAXT)
    assert rc == 0, rc

def decode_run(ids, steps):
    prefill(ids)
    cur = int(np.argmax(logits[:VOCAB]))
    lgs = []
    times = []
    for i in range(steps):
        xv[:] = embed(cur)
        logits[:] = 0
        t = time.perf_counter()
        rc = lib.qwen_graph_fwd(arr, len(ids) + i, MAXT)
        dt = time.perf_counter() - t
        assert rc == 0, rc
        lg = logits[:VOCAB].copy()
        lgs.append(lg)
        times.append(dt)
        cur = int(np.argmax(lg))
    return np.array(lgs), times

text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
all_ids = bpe.encode(text)
# warmup
lib.qwen_decode_set_dual(0)
lg0, _ = decode_run(all_ids[:16], 2)
lib.qwen_decode_set_dual(1)
lg1, _ = decode_run(all_ids[:16], 2)
print("warmup maxdiff", np.abs(lg0 - lg1).max(), flush=True)

for n in NS:
    ids = all_ids[:n]
    res = {0: [], 1: []}
    for arm in (0, 1):
        lib.qwen_decode_set_dual(arm)
        lgs, ts = decode_run(ids, STEPS)
        res[arm] = (lgs, ts)
        md = hashlib.md5(lgs.tobytes()).hexdigest()[:8]
        print(f"N={n} arm={arm} med_ms {np.median(ts)*1e3:.2f} min {np.min(ts)*1e3:.2f} "
              f"tok/s {1/np.median(ts):.1f} md5 {md}", flush=True)
        np.save(f"{OUT}/{TAG}_n{n}_arm{arm}.npy", lgs)
    d = np.abs(res[0][0] - res[1][0]).max()
    same_ids = all(int(np.argmax(a)) == int(np.argmax(b)) for a, b in zip(res[0][0], res[1][0]))
    print(f"N={n} AB maxdiff {d:.3e} greedy_same {same_ids} "
          f"ratio {np.median(res[0][1])/np.median(res[1][1]):.3f}", flush=True)
    # alternating timing rounds
    tmed = {0: [], 1: []}
    for r in range(REPS):
        for arm in (0, 1):
            lib.qwen_decode_set_dual(arm)
            _, ts = decode_run(ids, STEPS)
            tmed[arm].append(float(np.median(ts) * 1e3))
    print(f"N={n} rounds arm0 {['%.2f'%x for x in tmed[0]]} arm1 {['%.2f'%x for x in tmed[1]]} "
          f"med_ratio {np.median(tmed[0])/np.median(tmed[1]):.3f}", flush=True)
