"""wave 55: dual-cluster decode A/B (arm 0 single-stream vs arm 1 two spert streams).
Same-process alternating rounds; fills KV via the blocked prefill engine to N,
then decodes `steps` greedy tokens per arm and records logits npy (md5) + ms/token.
"""
import argparse, ctypes, hashlib, os, sys, time
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HD = 128
TEXT = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 12

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ds1b", "ds7b", "dense3", "dense2"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dims", required=True)
    ap.add_argument("--func", required=True)      # graph_fwd symbol
    ap.add_argument("--prefix", required=True)    # decode setter prefix
    ap.add_argument("--lib", required=True)
    ap.add_argument("--bridge", default="/work/mahiru/src/tl/libime2bridge.w55.so")
    ap.add_argument("--ns", default="128,1024")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--maxt", type=int, default=1280)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w55")
    ap.add_argument("--zero-bias", action="store_true")
    a = ap.parse_args()
    HID, NH, NKV, FF, NL, VOCAB = [int(x) for x in a.dims.split(",")]
    MAXT = a.maxt
    LENS = [int(x) for x in a.ns.split(",")]

    bridge = ctypes.CDLL(a.bridge, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(a.lib)
    bridge.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn = getattr(lib, a.func)
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    setdual = getattr(lib, a.prefix + "_decode_set_dual", None)
    if setdual is not None:
        setdual.argtypes = [ctypes.c_int]
        getdual = getattr(lib, a.prefix + "_decode_get_dual")
        getdual.restype = ctypes.c_int
    else:
        setdual = lambda m: None
        getdual = lambda: 0

    if a.kind in ("ds1b", "ds7b"):
        pfun = getattr(lib, a.kind + "_prefill_fwd")
        pfun.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        for s in ("_prefill_set_blk", "_prefill_set_attn_qs", "_prefill_set_attn_qbs"):
            f = getattr(lib, a.kind + s, None)
            if f is not None:
                f.argtypes = [ctypes.c_int]
                f(-1)
    else:
        pfun = lib.dense_prefill_fwd
        pfun.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                         ctypes.c_int, ctypes.c_int]
        pfun.restype = ctypes.c_int
        pfd = lib.dense_prefill_set_dims; pfd.argtypes = [ctypes.c_int] * 6
        pff = lib.dense_prefill_set_flags; pff.argtypes = [ctypes.c_int]
        pfd(HID, NH, NKV, FF, NL, VOCAB)
        pff(1 if a.kind == "dense3" else 2)

    g = GGUF(a.model)
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
    print("lib", a.lib, "prefix", a.prefix, "load", os.getloadavg()[0], flush=True)

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert bridge.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
        return p

    t0 = time.time()
    qkn = a.kind == "dense3"
    W, bq, bk, bv, an, fnorm, qn, kn = [], [], [], [], [], [], [], []
    for l in range(NL):
        W.append([repack(f"blk.{l}.{n}.weight") for n in
                  ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")])
        if qkn:
            qn.append(g.deq(f"blk.{l}.attn_q_norm.weight").reshape(-1))
            kn.append(g.deq(f"blk.{l}.attn_k_norm.weight").reshape(-1))
        elif a.kind == "dense2" and a.zero_bias:
            bq.append(np.zeros(NH * HD, dtype=np.float32))
            bk.append(np.zeros(NKV * HD, dtype=np.float32))
            bv.append(np.zeros(NKV * HD, dtype=np.float32))
        else:
            bq.append(g.deq(f"blk.{l}.attn_q.bias").reshape(-1))
            bk.append(g.deq(f"blk.{l}.attn_k.bias").reshape(-1))
            bv.append(g.deq(f"blk.{l}.attn_v.bias").reshape(-1))
        an.append(g.deq(f"blk.{l}.attn_norm.weight").reshape(-1))
        fnorm.append(g.deq(f"blk.{l}.ffn_norm.weight").reshape(-1))
    nf = g.deq("output_norm.weight").reshape(-1)
    if "output.weight" in g.tensors:
        lm = repack("output.weight")
    else:
        lm = repack("token_embd.weight")
    _, _, EMB = g.read("token_embd.weight")
    print("weights loaded %.1f s" % (time.time() - t0), flush=True)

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
    cosT, sinT = np.cos(ang).astype(np.float32).copy(), np.sin(ang).astype(np.float32).copy()
    KC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
    VC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
    xv = np.zeros(HID, dtype=np.float32)
    logits = np.zeros(VOCAB + 1, dtype=np.float32)
    xb = np.zeros((MAXT, HID), dtype=np.float32)
    ptrs = []
    for l in range(NL):
        for m in W[l]:
            ptrs.append(m.ctypes.data)
        if qkn:
            ptrs += [an[l].ctypes.data, fnorm[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
        else:
            ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
                     an[l].ctypes.data, fnorm[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

    strm_fn = None
    if a.kind not in ("ds1b", "ds7b"):
        strm_fn = getattr(lib, a.func.replace("_graph_fwd", "_stream"))
        strm_fn.restype = ctypes.c_void_p
        kvp = getattr(lib, a.func.replace("_graph_fwd", "_kv16_prepare"))
        kvs = getattr(lib, "dense_prefill_set_kv16")
        kvp.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        kvp.restype = ctypes.c_int
        kvs.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kk, vv = ctypes.c_void_p(), ctypes.c_void_p()
        assert kvp(MAXT, ctypes.byref(kk), ctypes.byref(vv)) == 0
        kvs(kk, vv)

    ids_all = bpe.encode(TEXT)
    while len(ids_all) < max(LENS):
        ids_all += bpe.encode(TEXT)
    if g.meta.get("tokenizer.ggml.add_bos_token", False):
        ids_all = [int(g.meta.get("tokenizer.ggml.bos_token_id", 151646))] + ids_all

    def prefill(ids):
        n = len(ids)
        for i, t in enumerate(ids):
            xb[i] = embed(t)
        if a.kind in ("ds1b", "ds7b"):
            rc = pfun(arr, xb.ctypes.data, n, MAXT)
        else:
            rc = pfun(strm_fn(), arr, xb.ctypes.data, n, MAXT)
        assert rc == 0, rc

    def decode_run(ids, steps):
        prefill(ids)
        cur = int(np.argmax(logits[:VOCAB]))
        lgs, ts, toks = [], [], []
        for i in range(steps):
            xv[:] = embed(cur)
            logits[:] = 0
            t = time.perf_counter()
            rc = fn(arr, len(ids) + i, MAXT)
            dt = time.perf_counter() - t
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            lgs.append(lg)
            ts.append(dt)
            toks.append(cur)
            cur = int(np.argmax(lg))
        return np.array(lgs), ts, toks

    # warmup both arms (also builds prefill xor blob)
    for arm in (0, 1):
        setdual(arm)
        decode_run(ids_all[:16], 2)
    print("warmup done dual=", getdual(), flush=True)

    out = os.path.join(a.out, os.path.basename(a.lib) + "_" + a.prefix)
    for n in LENS:
        ids = ids_all[:n]
        res = {}
        for arm in (0, 1):
            setdual(arm)
            lgs, ts, toks = decode_run(ids, a.steps)
            res[arm] = (lgs, ts, toks)
            md = hashlib.md5(lgs.tobytes()).hexdigest()[:8]
            print(f"{a.prefix} N={n} arm={arm} med_ms {np.median(ts)*1e3:.2f} min {np.min(ts)*1e3:.2f} "
                  f"md5 {md} toks {toks[:4]}", flush=True)
            np.save(f"{out}_n{n}_arm{arm}.npy", lgs)
        d = np.abs(res[0][0] - res[1][0]).max()
        same_ids = res[0][2] == res[1][2]
        print(f"{a.prefix} N={n} AB maxdiff {d:.3e} greedy_same {same_ids}", flush=True)
        tmed = {0: [], 1: []}
        for r in range(a.reps):
            order = (0, 1) if r % 2 == 0 else (1, 0)
            for arm in order:
                setdual(arm)
                _, ts, _ = decode_run(ids, a.steps)
                tmed[arm].append(float(np.median(ts) * 1e3))
        print(f"{a.prefix} N={n} rounds arm0 {['%.2f'%x for x in tmed[0]]} "
              f"arm1 {['%.2f'%x for x in tmed[1]]} "
              f"med_ratio {np.median(tmed[0])/np.median(tmed[1]):.3f}", flush=True)

if __name__ == "__main__":
    main()
