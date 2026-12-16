"""wave 57: Qwen3-0.6B prefill A/B for one library (4 lengths, 3 reps, logits+ids)."""
import argparse, ctypes, hashlib, os, sys, time
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HID, NH, NKV, HD, FF, NL, VOCAB, MAXT = 1024, 16, 8, 128, 3072, 28, 151936, 2048

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w57")
    ap.add_argument("--ns", default="128,256,512,1024")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=16)
    a = ap.parse_args()
    lib = ctypes.CDLL(a.lib)
    lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    lib.qwen_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ulonglong)]
    lib.qwen_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.qwen_prefill_get_ffn_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.qwen_prefill_get_qkv_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    g = GGUF("/work/mahiru/models/Qwen3-0.6B-allq4_0.gguf")
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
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
    print("lib", a.lib, "load %.1f s loadavg %.2f" % (time.time() - t0, os.getloadavg()[0]), flush=True)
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
    for n in [int(x) for x in a.ns.split(",")]:
        ids = all_ids[:n]
        ts = []
        for r in range(a.reps):
            KC[:] = 0; VC[:] = 0
            for i, t in enumerate(ids): xb[i] = embed(t)
            t = time.perf_counter()
            rc = lib.qwen_prefill_fwd(arr, xb.ctypes.data, n, MAXT)
            ts.append(time.perf_counter() - t)
            assert rc == 0, rc
        am = ctypes.c_double(); tm = ctypes.c_double(); tc = ctypes.c_ulonglong()
        lib.qwen_prefill_get_times(ctypes.byref(am), ctypes.byref(tm), ctypes.byref(tc))
        qk = ctypes.c_double(); ff = ctypes.c_double()
        lib.qwen_prefill_get_phases(ctypes.byref(qk), ctypes.byref(ff))
        qb = (ctypes.c_double * 8)(); lib.qwen_prefill_get_qkv_split(qb)
        fb = (ctypes.c_double * 8)(); lib.qwen_prefill_get_ffn_split(fb)
        lgs = [logits[:VOCAB].copy()]
        cur = int(np.argmax(logits[:VOCAB]))
        toks = [cur]
        for i in range(a.steps):
            xv[:] = embed(cur); logits[:] = 0
            rc = lib.qwen_graph_fwd(arr, n + i, MAXT)
            assert rc == 0, rc
            lgs.append(logits[:VOCAB].copy())
            cur = int(np.argmax(logits[:VOCAB]))
            toks.append(cur)
        la = np.array(lgs); ia = np.array(toks, dtype=np.int32)
        np.save(f"{a.out}/{a.tag}_n{n}_logits.npy", la)
        np.save(f"{a.out}/{a.tag}_n{n}_ids.npy", ia)
        md = hashlib.md5(la.tobytes()).hexdigest()[:8]
        imd = hashlib.md5(ia.tobytes()).hexdigest()[:8]
        print(f"N={n} ttft_ms min {min(ts)*1e3:.1f} med {np.median(ts)*1e3:.1f} "
              f"attn {am.value:.1f} qkv {qk.value:.1f} ffn {ff.value:.1f}", flush=True)
        print(f"  qkv split: nq {qb[0]:.1f} gemm {qb[1]:.1f} qhead {qb[3]:.1f} kvhead {qb[4]:.1f} | "
              f"ffn split: o {fb[0]:.1f} res {fb[1]:.1f} nq {fb[2]:.1f} gu {fb[3]:.1f} silu {fb[4]:.1f} down {fb[5]:.1f}", flush=True)
        print(f"  logits_md5 {md} ids_md5 {imd} first {toks[0]} ids " + " ".join(str(x) for x in toks), flush=True)

if __name__ == "__main__":
    main()
