"""Wave 29: fused silu + A16 pack A/B on the DS-1.5B / DS-7B prefill engines.

Block-mode prefill only (the column split keeps the shared-staging path because
its FF slices are not 128-aligned). The fused kernel computes silu(g)*u
straight into the int8 A16 layout, so the f32 silu output is never written to
or read back from global memory. Arithmetic is unchanged, so the logits must be
bitwise identical between siluf=1 and siluf=0.

Usage: python3 w29_siluf.py ds7b [lens]   |   python3 w29_siluf.py ds1b [lens]
Env: DS_LIB / EMB_LIB override the shared libraries.
"""
import argparse, ctypes, os, sys, time
import numpy as np

sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

MODELS = {
    "ds1b": dict(hid=1536, nh=12, nkv=2, hd=128, ff=8960, nl=28, vocab=151936,
                 model="/work/mahiru/models/deepseek-r1-1.5b/ds1b-allq4_0.gguf",
                 lib=os.environ.get("DS_LIB", "/work/mahiru/src/tl/libime2bridge.so"),
                 sym="ds1b", maxt=2048),
    "ds7b": dict(hid=3584, nh=28, nkv=4, hd=128, ff=18944, nl=28, vocab=152064,
                 model="/work/mahiru/models/deepseek-r1-7b/ds7b-q4_0.gguf",
                 lib=os.environ.get("DS_LIB", "/work/mahiru/src/tl/libds7b.so"),
                 sym="ds7b", maxt=1280),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--lens", default="128,1024")
    ap.add_argument("--order", default="1,0,1", help="siluf arms to run, e.g. 0,1,0")
    ap.add_argument("--dump", default="", help="save each arm logits to <dump>.<mode>.npy")
    a = ap.parse_args()
    M = MODELS[a.model]
    HID, NH, NKV, HD, FF, NL, VOCAB = (M[k] for k in ("hid", "nh", "nkv", "hd", "ff", "nl", "vocab"))
    MAXT = M["maxt"]
    sym = M["sym"]

    libb = ctypes.CDLL(os.environ.get("EMB_LIB", "/work/mahiru/src/tl/libime2bridge.so"))
    lib = ctypes.CDLL(M["lib"])
    libb.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    libb.ime2_repack_q4.restype = ctypes.c_int
    getattr(lib, sym + "_prefill_fwd").argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    getattr(lib, sym + "_prefill_set_blk").argtypes = [ctypes.c_int]
    getattr(lib, sym + "_prefill_set_attn_qs").argtypes = [ctypes.c_int]
    if hasattr(lib, sym + "_prefill_set_siluf"):
        getattr(lib, sym + "_prefill_set_siluf").argtypes = [ctypes.c_int]
    if hasattr(lib, sym + "_prefill_get_siluf"):
        getattr(lib, sym + "_prefill_get_siluf").restype = ctypes.c_int
    getattr(lib, sym + "_prefill_get_times").argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    getattr(lib, sym + "_prefill_get_phases").argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    getattr(lib, sym + "_prefill_get_ffn_split").argtypes = [ctypes.POINTER(ctypes.c_double)]

    g = GGUF(M["model"])
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
    print(f"model {a.model} {M['model']}\nlib {lib._name} theta {g.theta} maxt {MAXT} "
          f"blk {getattr(lib, sym + '_prefill_set_blk')(-1) or ''}", flush=True)

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert libb.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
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
        ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
                 an[l].ctypes.data, fn[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

    base = ("The capital of France is Paris and the capital of Italy is Rome. "
            "Once upon a time there was a robot who liked to read books in the "
            "morning sun while the city was still quiet. ")
    ids_all = bpe.encode(base)
    while len(ids_all) < max(int(x) for x in a.lens.split(",")):
        ids_all += bpe.encode(base)
    if g.meta.get("tokenizer.ggml.add_bos_token", False):
        ids_all = [int(g.meta.get("tokenizer.ggml.bos_token_id", 151646))] + ids_all

    prefill = getattr(lib, sym + "_prefill_fwd")
    set_siluf = getattr(lib, sym + "_prefill_set_siluf", None)
    for Ns in a.lens.split(","):
        n = int(Ns)
        ids = ids_all[:n]
        runs = []
        for mode in [int(x) for x in a.order.split(",")]:
            if set_siluf is not None:
                set_siluf(mode)
            elif mode != 0:
                print(f"lib has no {sym}_prefill_set_siluf; running the default path", flush=True)
            KC[:] = 0; VC[:] = 0
            for i, t in enumerate(ids):
                xb[i] = embed(t)
            t0 = time.perf_counter()
            rc = prefill(arr, xb.ctypes.data, n, MAXT)
            dt = time.perf_counter() - t0
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            if a.dump:
                np.save(f"{a.dump}.{mode}.npy", lg)
            am = ctypes.c_double(); tm = ctypes.c_double()
            getattr(lib, sym + "_prefill_get_times")(ctypes.byref(am), ctypes.byref(tm))
            qk = ctypes.c_double(); ff = ctypes.c_double()
            getattr(lib, sym + "_prefill_get_phases")(ctypes.byref(qk), ctypes.byref(ff))
            fb = (ctypes.c_double * 8)()
            getattr(lib, sym + "_prefill_get_ffn_split")(fb)
            print(f"N={n} siluf={mode} {dt*1e3:8.1f} ms qkv {qk.value:6.1f} attn {am.value:6.1f} "
                  f"ffn {ff.value:7.1f} | ffn o {fb[0]:.1f} res {fb[1]:.1f} nq {fb[2]:.1f} "
                  f"gu {fb[3]:.1f} silu {fb[4]:.1f} dn {fb[5]:.1f} bar {fb[6]:.1f} first {int(np.argmax(lg))}",
                  flush=True)
            runs.append(lg)
        diffs = "  ".join(f"arm0_vs_{i} {np.abs(runs[0]-rg).max():.3e}" for i, rg in enumerate(runs) if i)
        print(f"N={n} logit maxdiff ord{a.order} {diffs}", flush=True)


if __name__ == "__main__":
    main()
