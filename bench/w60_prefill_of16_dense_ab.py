"""wave 60: dense prefill same-process A/B for the of16 knob (5 models)."""
import argparse, ctypes, hashlib, os, sys, time, statistics
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
import numpy as np
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HD = 128
TEXT = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 12

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dims", required=True)
    ap.add_argument("--func", required=True)
    ap.add_argument("--lm", choices=["tied", "output"], default="tied")
    ap.add_argument("--zero-bias", action="store_true")
    ap.add_argument("--llama-chat", action="store_true")
    ap.add_argument("--lib", default="/work/mahiru/src/tl/libdense.w60.so")
    ap.add_argument("--bridge", default="/work/mahiru/src/tl/libime2bridge.w60.so")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ngen", type=int, default=16)
    ap.add_argument("--maxt", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w60")
    a = ap.parse_args()
    HID, NH, NKV, FF, NL, VOCAB = [int(x) for x in a.dims.split(",")]
    MAXT = a.maxt
    bridge = ctypes.CDLL(a.bridge, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(a.lib)
    bridge.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn = getattr(lib, a.func)
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    strm_fn = getattr(lib, a.func.replace("_graph_fwd", "_stream"))
    strm_fn.restype = ctypes.c_void_p
    pf = lib.dense_prefill_fwd
    pf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    pf.restype = ctypes.c_int
    pfd = lib.dense_prefill_set_dims; pfd.argtypes = [ctypes.c_int] * 6
    pff = lib.dense_prefill_set_flags; pff.argtypes = [ctypes.c_int]
    if hasattr(lib, "dense_prefill_set_of16"):
        pqf = lib.dense_prefill_set_of16; pqf.argtypes = [ctypes.c_int]
        gqf = lib.dense_prefill_get_of16; gqf.restype = ctypes.c_int
    else:
        pqf = lambda v: None
        gqf = lambda: -1
    lib.dense_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
    lib.dense_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
    lib.dense_prefill_get_qkv_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    g = GGUF(a.model)
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
    print("lib", a.lib, "model", a.model, "of16 default", gqf(), "load", os.getloadavg()[0], flush=True)

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert bridge.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
        return p
    qknorm = a.func.startswith("qwen17") or a.func.startswith("qwen4") or a.func.startswith("qwen8")
    W, bq, bk, bv, an, fnorm, qn, kn = [], [], [], [], [], [], [], []
    for l in range(NL):
        W.append([repack(f"blk.{l}.{n}.weight") for n in
                  ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")])
        an.append(g.deq(f"blk.{l}.attn_norm.weight").reshape(-1))
        fnorm.append(g.deq(f"blk.{l}.ffn_norm.weight").reshape(-1))
        if qknorm:
            qn.append(g.deq(f"blk.{l}.attn_q_norm.weight").reshape(-1))
            kn.append(g.deq(f"blk.{l}.attn_k_norm.weight").reshape(-1))
        else:
            if a.zero_bias:
                bq.append(np.zeros(NH * HD, dtype=np.float32))
                bk.append(np.zeros(NKV * HD, dtype=np.float32))
                bv.append(np.zeros(NKV * HD, dtype=np.float32))
            else:
                bq.append(g.deq(f"blk.{l}.attn_q.bias").reshape(-1))
                bk.append(g.deq(f"blk.{l}.attn_k.bias").reshape(-1))
                bv.append(g.deq(f"blk.{l}.attn_v.bias").reshape(-1))
    nf = g.deq("output_norm.weight").reshape(-1)
    lm = repack("token_embd.weight" if a.lm == "tied" else "output.weight")
    _, _, EMB = g.read("token_embd.weight")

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
    ptrs = []
    for l in range(NL):
        for m in W[l]:
            ptrs.append(m.ctypes.data)
        if qknorm:
            ptrs += [an[l].ctypes.data, fnorm[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
        else:
            ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
                     an[l].ctypes.data, fnorm[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

    if a.llama_chat:
        t2i = {t: i for i, t in enumerate(g.tokens)}
        def sp(name):
            assert name in t2i, name
            return [t2i[name]]
        ids = (sp("<|begin_of_text|>")
               + sp("<|start_header_id|>") + bpe.encode("user") + sp("<|end_header_id|>")
               + bpe.encode("\n\n") + bpe.encode(TEXT) + sp("<|eot_id|>")
               + sp("<|start_header_id|>") + bpe.encode("assistant") + sp("<|end_header_id|>")
               + bpe.encode("\n\n"))
    else:
        ids = bpe.encode(TEXT)
        if g.meta.get("tokenizer.ggml.add_bos_token", False):
            ids = [int(g.meta.get("tokenizer.ggml.bos_token_id", 128001))] + ids
    print("prompt tokens", len(ids), flush=True)

    pfd(HID, NH, NKV, FF, NL, VOCAB)
    flags = 1 if (a.func.startswith("qwen17") or a.func.startswith("qwen4") or a.func.startswith("qwen8")) else 2
    pff(flags)
    pff_ = flags
    kvp = getattr(lib, a.func.replace("_graph_fwd", "_kv16_prepare"), None)
    kvs = getattr(lib, "dense_prefill_set_kv16", None)
    if kvp is not None and kvs is not None:
        kvp.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        kvp.restype = ctypes.c_int
        kvs.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kk, vv = ctypes.c_void_p(), ctypes.c_void_p()
        if kvp(MAXT, ctypes.byref(kk), ctypes.byref(vv)) == 0:
            kvs(kk, vv)
            print("kv16 set", hex(kk.value or 0), flush=True)
        else:
            print("kv16 prepare FAILED", flush=True)
    xb = np.zeros((MAXT, HID), dtype=np.float32)
    for i, t in enumerate(ids[:16]):
        xb[i] = embed(t)
    rc = pf(strm_fn(), arr, xb.ctypes.data, 16, MAXT)
    assert rc == 0, rc
    print("warmup done", flush=True)

    def decode_ids(cur, pos, steps):
        out = []
        for i in range(steps):
            xv[:] = embed(cur)
            assert fn(arr, pos + i, MAXT) == 0
            cur = int(np.argmax(logits[:VOCAB]))
            out.append(cur)
        return out

    res = {}
    for rep in range(a.reps):
        order = [(0, "base"), (1, "o")] if rep % 2 == 0 else [(1, "o"), (0, "base")]
        for qf, name in order:
            pqf(qf)
            KC[:] = 0; VC[:] = 0
            for i, t in enumerate(ids):
                xb[i] = embed(t)
            t0 = time.perf_counter()
            rc = pf(strm_fn(), arr, xb.ctypes.data, len(ids), MAXT)
            dt = time.perf_counter() - t0
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            ids_gen = decode_ids(int(np.argmax(lg)), len(ids), a.ngen)
            am = ctypes.c_double(); tm = ctypes.c_double()
            qm = ctypes.c_double(); fm = ctypes.c_double()
            lib.dense_prefill_get_times(ctypes.byref(am), ctypes.byref(tm))
            lib.dense_prefill_get_phases(ctypes.byref(qm), ctypes.byref(fm))
            qb = (ctypes.c_double * 8)()
            lib.dense_prefill_get_qkv_split(qb)
            h = hashlib.md5(lg.view(np.uint32).tobytes()).hexdigest()[:8]
            ih = hashlib.md5(np.array(ids_gen, dtype=np.int32).tobytes()).hexdigest()[:8]
            r = res.setdefault(name, {"ms": [], "qkv": [], "attn": [], "ffn": [], "qh": [], "kvh": [],
                                      "md5": h, "ih": ih, "ids": ids_gen, "lg": None})
            r["ms"].append(dt * 1e3); r["qkv"].append(qm.value); r["attn"].append(am.value)
            r["ffn"].append(fm.value); r["qh"].append(qb[3]); r["kvh"].append(qb[4])
            assert r["md5"] == h and r["ih"] == ih, (rep, name, r["md5"], h)
            if r["lg"] is None:
                r["lg"] = lg
                np.save(f"{a.out}/{a.tag}_{name}.npy", lg)
    ref = res["base"]["lg"]
    print(f"== {a.tag} N={len(ids)} (load {os.getloadavg()[0]:.2f})", flush=True)
    for name in ("base", "o"):
        r = res[name]
        md = np.abs(r["lg"] - ref).max()
        print(f"  {name:4s} min/med {min(r['ms']):7.1f}/{statistics.median(r['ms']):7.1f} "
              f"qkv {statistics.median(r['qkv']):6.1f} attn {statistics.median(r['attn']):6.1f} "
              f"ffn {statistics.median(r['ffn']):7.1f} qhead {statistics.median(r['qh']):5.1f} "
              f"kvhead {statistics.median(r['kvh']):4.1f} maxdiff {md:.3e} md5 {r['md5']} "
              f"ids {r['ids'][:3]}..{r['ids'][-1]} ih {r['ih']}", flush=True)
if __name__ == "__main__":
    main()
