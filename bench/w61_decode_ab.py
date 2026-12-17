"""wave 61: decode local-head-stage A/B, one arm per process.

Runs the blocked prefill to N, then greedy-decodes `steps` tokens with the
decode graph (dual cluster default on).  TL_DECODE_LOCALHEAD=<0|1> selects the
old (stream-0 head stage + two cross-stream waits) or new (per-worker head
stage, no head-stage waits) path inside the same library.
Saves logits npy + ids and prints md5 + ms/token.
"""
import argparse, ctypes, hashlib, os, sys, time
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HD = 128
TEXT = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["qwen06", "dense3", "dense2"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dims", required=True)          # HID,NH,NKV,FF,NL,VOCAB
    ap.add_argument("--func", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--bridge", default="/work/mahiru/src/tl/libime2bridge.w61.so")
    ap.add_argument("--localhead", type=int, required=True)
    ap.add_argument("--ns", default="128")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--maxt", type=int, default=1280)
    ap.add_argument("--zero-bias", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w61")
    a = ap.parse_args()
    if a.localhead >= 0:
        os.environ["TL_DECODE_LOCALHEAD"] = str(a.localhead)
    HID, NH, NKV, FF, NL, VOCAB = [int(x) for x in a.dims.split(",")]
    MAXT = a.maxt
    LENS = [int(x) for x in a.ns.split(",")]

    bridge = ctypes.CDLL(a.bridge, mode=ctypes.RTLD_GLOBAL)
    bridge.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib = ctypes.CDLL(a.lib)
    fn = getattr(lib, a.func)
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    if a.kind == "qwen06":
        pfun = lib.qwen_prefill_fwd
        pfun.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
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

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert bridge.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
        return p

    t0 = time.time()
    qkn = a.kind in ("dense3", "qwen06")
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
    print("lib", a.lib, "kind", a.kind, "prefix", a.prefix, "lh", a.localhead,
          "weights %.1f s load %.2f" % (time.time() - t0, os.getloadavg()[0]), flush=True)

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
    if a.kind != "qwen06":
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
        ids_all = [int(g.meta.get("tokenizer.ggml.bos_token_id", 128001))] + ids_all

    def prefill(ids):
        n = len(ids)
        for i, t in enumerate(ids):
            xb[i] = embed(t)
        if a.kind == "qwen06":
            rc = pfun(arr, xb.ctypes.data, n, MAXT)
        else:
            rc = pfun(strm_fn(), arr, xb.ctypes.data, n, MAXT)
        assert rc == 0, rc

    # warmup (2 tokens, both prefill and decode)
    prefill(ids_all[:16])
    for i in range(2):
        cur = int(np.argmax(logits[:VOCAB])) if i == 0 else cur
        xv[:] = embed(cur)
        assert fn(arr, 16 + i, MAXT) == 0
        cur = int(np.argmax(logits[:VOCAB]))

    for n in LENS:
        ids = ids_all[:n]
        KC[:] = 0; VC[:] = 0
        prefill(ids)
        cur = int(np.argmax(logits[:VOCAB]))
        lgs, ts, toks = [], [], [cur]
        for i in range(a.steps):
            xv[:] = embed(cur)
            logits[:] = 0
            t = time.perf_counter()
            rc = fn(arr, n + i, MAXT)
            dt = time.perf_counter() - t
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            lgs.append(lg); ts.append(dt)
            cur = int(np.argmax(lg))
            toks.append(cur)
        lg_arr = np.array(lgs); ids_arr = np.array(toks[:-1], dtype=np.int32)
        np.save(f"{a.out}/{a.tag}_n{n}_logits.npy", lg_arr)
        np.save(f"{a.out}/{a.tag}_n{n}_ids.npy", ids_arr)
        md = hashlib.md5(lg_arr.tobytes()).hexdigest()[:8]
        imd = hashlib.md5(ids_arr.tobytes()).hexdigest()[:8]
        print(f"{a.prefix} lh={a.localhead} N={n} med_ms {np.median(ts)*1e3:.3f} "
              f"min_ms {np.min(ts)*1e3:.3f} max_ms {np.max(ts)*1e3:.3f} "
              f"logits_md5 {md} ids_md5 {imd} toks {toks[:4]}", flush=True)

if __name__ == "__main__":
    main()
