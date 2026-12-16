"""wave 56: Qwen3-0.6B dual decode timing/correctness run for one library.
Saves logits npy + greedy ids; prints median ms/token at each N."""
import argparse, ctypes, hashlib, os, sys, time
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HID, NH, NKV, HD, FF, NL, VOCAB, MAXT = 1024, 16, 8, 128, 3072, 28, 151936, 2048

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--ns", default="128,1024")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w56")
    a = ap.parse_args()
    lib = ctypes.CDLL(a.lib)
    lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    lib.qwen_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    g = GGUF("/work/mahiru/models/Qwen3-0.6B-allq4_0.gguf")
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert lib.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
        return p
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
    def embed(tok):
        r = EMB[tok*576:(tok+1)*576]
        q = np.frombuffer(r, dtype=np.uint8).reshape(32,18)
        d = q[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1,1)
        qs = q[:,2:]
        lo = ((qs & 0xF).astype(np.int16)-8).astype(np.float32)
        hi = ((qs >> 4).astype(np.int16)-8).astype(np.float32)
        w = np.empty((32,32), dtype=np.float32); w[:,:16]=lo*d; w[:,16:]=hi*d
        return w.reshape(HID)
    freq = 1.0 / (g.theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
    ang = np.arange(MAXT, dtype=np.float32)[:, None] * freq[None, :]
    cosT, sinT = np.cos(ang).astype(np.float32).copy(), np.sin(ang).astype(np.float32).copy()
    KC = np.zeros((NL,NKV,MAXT,HD), dtype=np.float32); VC = np.zeros_like(KC)
    xv = np.zeros(HID, dtype=np.float32); logits = np.zeros(VOCAB+1, dtype=np.float32)
    xb = np.zeros((MAXT,HID), dtype=np.float32)
    ptrs = []
    for l in range(NL):
        for m in W[l]: ptrs.append(m.ctypes.data)
        ptrs += [an[l].ctypes.data, fn[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
    text = ("The history of computing is a long story of ideas that became machines. "
            "Early calculators gave way to programmable computers, then to networks, "
            "then to the small devices we carry today. ") * 60
    all_ids = bpe.encode(text)
    print("lib", a.lib, "load", os.getloadavg()[0], flush=True)
    for n in [int(x) for x in a.ns.split(",")]:
        ids = all_ids[:n]
        KC[:] = 0; VC[:] = 0
        for i, t in enumerate(ids): xb[i] = embed(t)
        rc = lib.qwen_prefill_fwd(arr, xb.ctypes.data, len(ids), MAXT)
        assert rc == 0, rc
        cur = int(np.argmax(logits[:VOCAB]))
        lgs = []; times = []; bests = []; toks = [cur]
        for i in range(a.steps):
            xv[:] = embed(cur); logits[:] = 0
            t = time.perf_counter()
            rc = lib.qwen_graph_fwd(arr, n + i, MAXT)
            dt = time.perf_counter() - t
            assert rc == 0, rc
            lg = logits[:VOCAB].copy()
            lgs.append(lg)
            bests.append(int(logits[VOCAB]))
            times.append(dt)
            cur = int(np.argmax(lg))
            toks.append(cur)
        lg_arr = np.array(lgs); ids_arr = np.array(toks, dtype=np.int32)
        np.save(f"{a.out}/{a.tag}_n{n}_logits.npy", lg_arr)
        np.save(f"{a.out}/{a.tag}_n{n}_ids.npy", ids_arr)
        md = hashlib.md5(lg_arr.tobytes()).hexdigest()[:8]
        imd = hashlib.md5(ids_arr.tobytes()).hexdigest()[:8]
        print(f"N={n} med_ms {np.median(times)*1e3:.3f} min_ms {np.min(times)*1e3:.3f} "
              f"logits_md5 {md} ids_md5 {imd} best_match {int(np.sum(np.array(bests) == np.array(toks[1:])))}/{a.steps}",
              flush=True)

if __name__ == "__main__":
    main()
