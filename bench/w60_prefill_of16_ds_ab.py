"""wave 60: DS-1.5B / DS-7B prefill same-process A/B for the of16 knob.

Arms: of16=0 (f32 o_proj/down staging + scalar residual, wave-58 path) vs
of16=1 (f16 staging via m16_gemm_x16 + RVV residual_add_f16_v).  Alternate arm order each rep; assert each arm is
deterministic across reps; save step0 logits npy and print maxdiff + ids.
"""
import ctypes, hashlib, os, sys, time, statistics
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

WHICH = os.environ.get("WHICH", "ds1b")
if WHICH == "ds1b":
    HID, NH, NKV, HD, FF, NL, VOCAB = 1536, 12, 2, 128, 8960, 28, 151936
    LIB = os.environ.get("DS_LIB", "/work/mahiru/src/tl/libime2bridge.w60.so")
    BRIDGE = None
    MODEL = "/work/mahiru/models/deepseek-r1-1.5b/ds1b-allq4_0.gguf"
    MAXT = int(os.environ.get("MAXT", "2048"))
else:
    HID, NH, NKV, HD, FF, NL, VOCAB = 3584, 28, 4, 128, 18944, 28, 152064
    LIB = os.environ.get("DS_LIB", "/work/mahiru/src/tl/libds7b.w60.so")
    BRIDGE = "/work/mahiru/src/tl/libime2bridge.w60.so"
    MODEL = "/work/mahiru/models/deepseek-r1-7b/ds7b-q4_0.gguf"
    MAXT = int(os.environ.get("MAXT", "1280"))
TAG = os.environ.get("W60_TAG", WHICH)
REPS = int(os.environ.get("W60_REPS", "3"))
LENS = [int(x) for x in os.environ.get("W60_NS", "128,256,512,1024").split(",")]
NGEN = int(os.environ.get("W60_NGEN", "16"))
OUT = "/work/mahiru/tl-campaign/work/w60"

if BRIDGE:
    libb = ctypes.CDLL(BRIDGE, mode=ctypes.RTLD_GLOBAL)
    libb.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    rp = libb
    lib = ctypes.CDLL(LIB)
else:
    lib = ctypes.CDLL(LIB)
    lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    rp = lib

P = WHICH
lib_c = lib
getattr(lib, P + "_graph_fwd").argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
getattr(lib, P + "_prefill_fwd").argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
for nm in ("set_blk", "set_attn_qs", "set_attn_qbs", "set_hfuse", "set_qf16", "set_of16"):
    f = getattr(lib, P + "_prefill_" + nm, None)
    if f is not None:
        f.argtypes = [ctypes.c_int]
getattr(lib, P + "_prefill_set_blk")(-1)
getattr(lib, P + "_prefill_set_attn_qs")(-1)
getattr(lib, P + "_prefill_set_attn_qbs")(-1)
if hasattr(lib, P + "_prefill_set_of16"):
    set_of16 = getattr(lib, P + "_prefill_set_of16")
    set_of16.argtypes = [ctypes.c_int]
    get_of16 = getattr(lib, P + "_prefill_get_of16")
    get_of16.restype = ctypes.c_int
else:
    set_of16 = lambda v: None
    get_of16 = lambda: -1
getattr(lib, P + "_prefill_get_times").argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
getattr(lib, P + "_prefill_get_phases").argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
getattr(lib, P + "_prefill_get_qkv_split").argtypes = [ctypes.POINTER(ctypes.c_double)]

g = GGUF(MODEL)
bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
print("lib", LIB, "of16 default", get_of16(), "load", os.getloadavg()[0], flush=True)

def repack(name):
    dims, tt, data = g.read(name)
    K, N = dims[0], dims[1]
    p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
    assert rp.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
    return p

t0 = time.time()
W, bq, bk, bv, an, fn = [], [], [], [], [], []
for l in range(NL):
    W.append([repack(f"blk.{l}.{n}.weight") for n in
              ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")])
    bq.append(g.deq(f"blk.{l}.attn_q.bias").reshape(-1).astype(np.float32))
    bk.append(g.deq(f"blk.{l}.attn_k.bias").reshape(-1).astype(np.float32))
    bv.append(g.deq(f"blk.{l}.attn_v.bias").reshape(-1).astype(np.float32))
    an.append(g.deq(f"blk.{l}.attn_norm.weight").reshape(-1).astype(np.float32))
    fn.append(g.deq(f"blk.{l}.ffn_norm.weight").reshape(-1).astype(np.float32))
nf = g.deq("output_norm.weight").reshape(-1).astype(np.float32)
lm = repack("output.weight")
_, _, EMB = g.read("token_embd.weight")
print(f"weights loaded in {time.time()-t0:.1f} s", flush=True)

def embed(tok):
    r = EMB[tok * (HID // 32) * 18:(tok + 1) * (HID // 32) * 18]
    q = np.frombuffer(r, dtype=np.uint8).reshape(HID // 32, 18)
    d = q[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = q[:, 2:]
    lo = ((qs & 0xF).astype(np.int16) - 8).astype(np.float32)
    hi = ((qs >> 4).astype(np.int16) - 8).astype(np.float32)
    w = np.empty((HID // 32, 32), dtype=np.float32)
    w[:, :16] = lo * d
    w[:, 16:] = hi * d
    return w.reshape(HID)

freq = 1.0 / (g.theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
ang = np.arange(MAXT, dtype=np.float32)[:, None] * freq[None, :]
cosT = np.cos(ang).astype(np.float32).copy()
sinT = np.sin(ang).astype(np.float32).copy()
KC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
VC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
xv = np.zeros(HID, dtype=np.float32)
logits = np.zeros(VOCAB + 1, dtype=np.float32)
xb = np.zeros((MAXT, HID), dtype=np.float32)
ptrs = []
for l in range(NL):
    for m in W[l]:
        ptrs.append(m.ctypes.data)
    ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
             an[l].ctypes.data, fn[l].ctypes.data]
ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
         xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

base = ("The capital of France is Paris and the capital of Italy is Rome. "
        "Once upon a time there was a robot who liked to read books in the "
        "morning sun while the city was still quiet. ")
ids_all = bpe.encode(base)
while len(ids_all) < max(LENS):
    ids_all += bpe.encode(base)
if g.meta.get("tokenizer.ggml.add_bos_token", False):
    ids_all = [int(g.meta.get("tokenizer.ggml.bos_token_id", 151646))] + ids_all

def decode_ids(cur, pos, steps):
    out = []
    for i in range(steps):
        xv[:] = embed(cur)
        assert getattr(lib, P + "_graph_fwd")(arr, pos + i, MAXT) == 0
        cur = int(np.argmax(logits[:VOCAB]))
        out.append(cur)
    return out

arms = [("base", 0), ("o", 1)]
for i, tok in enumerate(ids_all[:16]):
    xb[i] = embed(tok)
assert getattr(lib, P + "_prefill_fwd")(arr, xb.ctypes.data, 16, MAXT) == 0
print("warmup done", flush=True)

results = {}
for N in LENS:
    ids = ids_all[:N]
    for i, tok in enumerate(ids):
        xb[i] = embed(tok)
    xb0 = xb[:N].copy()
    ref = None
    for rep in range(REPS):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for name, qf in order:
            set_of16(qf)
            KC[:] = 0; VC[:] = 0
            xb[:N] = xb0
            t0 = time.perf_counter()
            rc = getattr(lib, P + "_prefill_fwd")(arr, xb.ctypes.data, N, MAXT)
            dt = time.perf_counter() - t0
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            ids_gen = decode_ids(int(np.argmax(lg)), N, NGEN)
            am = ctypes.c_double(); tm = ctypes.c_double()
            getattr(lib, P + "_prefill_get_times")(ctypes.byref(am), ctypes.byref(tm))
            qk = ctypes.c_double(); ff = ctypes.c_double()
            getattr(lib, P + "_prefill_get_phases")(ctypes.byref(qk), ctypes.byref(ff))
            qb = (ctypes.c_double * 8)()
            getattr(lib, P + "_prefill_get_qkv_split")(qb)
            h = hashlib.md5(lg.view(np.uint32).tobytes()).hexdigest()[:8]
            ih = hashlib.md5(np.array(ids_gen, dtype=np.int32).tobytes()).hexdigest()[:8]
            r = results.setdefault((N, name), {"ms": [], "qkv": [], "attn": [], "ffn": [],
                                               "qhead": [], "kvhead": [], "md5": h, "ih": ih,
                                               "ids": ids_gen, "lg": None})
            r["ms"].append(dt * 1e3)
            r["qkv"].append(qk.value); r["attn"].append(am.value); r["ffn"].append(ff.value)
            r["qhead"].append(qb[3]); r["kvhead"].append(qb[4])
            assert r["md5"] == h and r["ih"] == ih, (N, name, r["md5"], h, r["ih"], ih)
            if r["lg"] is None:
                r["lg"] = lg
                np.save(f"{OUT}/{TAG}_{name}_p{N}.npy", lg)
            if ref is None:
                ref = lg
    print(f"== N={N} (load {os.getloadavg()[0]:.2f})", flush=True)
    for name, _ in arms:
        r = results[(N, name)]
        md = np.abs(r["lg"] - ref).max()
        print(f"  {name:5s} min/med {min(r['ms']):7.1f}/{statistics.median(r['ms']):7.1f} "
              f"qkv {statistics.median(r['qkv']):6.1f} attn {statistics.median(r['attn']):6.1f} "
              f"ffn {statistics.median(r['ffn']):7.1f} qhead {statistics.median(r['qhead']):5.1f} "
              f"kvhead {statistics.median(r['kvhead']):4.1f} maxdiff {md:.3e} md5 {r['md5']} "
              f"ids {r['ids'][:4]}..{r['ids'][-1]} idsmd5 {r['ih']}", flush=True)
print("done", flush=True)
