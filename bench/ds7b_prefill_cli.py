"""DeepSeek-R1-Distill-Qwen-7B on K3: blocked prefill vs token-by-token.

Loads the real all-Q4_0 GGUF once, then for each prompt length N:
  old: ds7b_graph_fwd per prompt token (decode graph, scalar attention)
  new: ds7b_prefill_fwd (m16 GEMM blocks + SMT block attention)
Both leave the same per-layer KV cache at pos 0..N-1; 16 greedy tokens are then
decoded through ds7b_graph_fwd and compared id by id. TTFT is the wall time to
the first token (logits argmax).
"""
import argparse, ctypes, os, sys, time
import numpy as np

sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HID, NH, NKV, HD, FF, NL, VOCAB = 3584, 28, 4, 128, 18944, 28, 152064

libb = ctypes.CDLL(os.environ.get("EMB_LIB", "/work/mahiru/src/tl/libime2bridge.so"))
lib = ctypes.CDLL(os.environ.get("DS_LIB", "/work/mahiru/src/tl/libds7b.so"))
libb.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.ds7b_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
lib.ds7b_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.ds7b_prefill_set_blk.argtypes = [ctypes.c_int]
lib.ds7b_prefill_set_attn_qs.argtypes = [ctypes.c_int]
lib.ds7b_prefill_get_attn_qs.restype = ctypes.c_int
lib.ds7b_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
lib.ds7b_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
lib.ds7b_prefill_get_ffn_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
lib.ds7b_prefill_get_qkv_split.argtypes = [ctypes.POINTER(ctypes.c_double)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/work/mahiru/models/deepseek-r1-7b/ds7b-q4_0.gguf")
    ap.add_argument("--lens", default="128,256,512,1024")
    ap.add_argument("--ngen", type=int, default=16)
    ap.add_argument("--max-t", type=int, default=1280)
    ap.add_argument("--blk", type=int, default=-1, help="-1 auto, 0 column, 1 block round-robin")
    ap.add_argument("--attn-qs", type=int, default=-1, help="q workers per KV head; -1 auto")
    ap.add_argument("--time-decode", type=int, default=0, help="after prefill, time this many decode steps")
    ap.add_argument("--save-logits", default="", help="prefix for npy logit/id dumps")
    ap.add_argument("--skip-old", action="store_true", help="skip the token-by-token old path")
    ap.add_argument("--topk", type=int, default=0, help="print top-k logits for old and new")
    a = ap.parse_args()
    MAXT = a.max_t

    lib.ds7b_prefill_set_blk(a.blk)
    lib.ds7b_prefill_set_attn_qs(a.attn_qs)
    g = GGUF(a.model)
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
    print(f"model {a.model} theta {g.theta} maxt {MAXT} blk {lib.ds7b_prefill_get_blk()} "
          f"attn_qs {lib.ds7b_prefill_get_attn_qs()}")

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
    print(f"weights loaded in {time.time()-t0:.1f} s")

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

    def first_logits():
        return logits[:VOCAB].copy()

    def decode_ids(cur, pos, steps):
        out = []
        for i in range(steps):
            xv[:] = embed(cur)
            assert lib.ds7b_graph_fwd(arr, pos + i, MAXT) == 0
            cur = int(np.argmax(logits[:VOCAB]))
            out.append(cur)
        return out

    def run_old(ids):
        if a.skip_old:
            return None, None, 0.0
        KC[:] = 0; VC[:] = 0
        t0 = time.perf_counter()
        for pos, t in enumerate(ids):
            xv[:] = embed(t)
            assert lib.ds7b_graph_fwd(arr, pos, MAXT) == 0
        dt = time.perf_counter() - t0
        lg = first_logits()
        ids = decode_ids(int(np.argmax(lg)), len(ids), a.ngen)
        return lg, ids, dt

    def run_new(ids):
        KC[:] = 0; VC[:] = 0
        n = len(ids)
        for i, t in enumerate(ids):
            xb[i] = embed(t)
        t0 = time.perf_counter()
        rc = lib.ds7b_prefill_fwd(arr, xb.ctypes.data, n, MAXT)
        dt = time.perf_counter() - t0
        assert rc == 0, rc
        lg = first_logits()
        ids = decode_ids(int(np.argmax(lg)), n, a.ngen)
        if a.time_decode and ids:
            cur = int(ids[-1]); p0 = n + a.ngen
            for j in range(2):
                xv[:] = embed(cur)
                assert lib.ds7b_graph_fwd(arr, p0 + j, MAXT) == 0
                cur = int(np.argmax(logits[:VOCAB]))
            t1 = time.perf_counter()
            seq = [cur]
            for i in range(a.time_decode):
                xv[:] = embed(cur)
                assert lib.ds7b_graph_fwd(arr, p0 + 2 + i, MAXT) == 0
                cur = int(np.argmax(logits[:VOCAB]))
                seq.append(cur)
            tdec = (time.perf_counter() - t1) / a.time_decode
            print(f"   decode pos={n} {tdec*1e3:8.2f} ms/token = {1.0/tdec:5.1f} tok/s")
            print("   ids " + " ".join(str(x) for x in seq))
            if a.save_logits:
                np.save(f"{a.save_logits}-d{n}.npy", logits[:VOCAB].copy())
        if a.save_logits:
            np.save(f"{a.save_logits}-p{n}.npy", lg)
            np.save(f"{a.save_logits}-g{n}.npy", np.array(ids, dtype=np.int32))
        return lg, ids, dt

    print("N, old_ms, new_ms, speedup, logit_maxdiff, ids_match")
    for Ns in a.lens.split(","):
        N = int(Ns)
        ids = ids_all[:N]
        lg_old, ids_old, dt_old = run_old(ids)
        lg_new, ids_new, dt_new = run_new(ids)
        md = float(np.max(np.abs(lg_old - lg_new))) if lg_old is not None else float("nan")
        match = (ids_old == ids_new) if ids_old is not None else "-"
        am = ctypes.c_double(); tm = ctypes.c_double()
        lib.ds7b_prefill_get_times(ctypes.byref(am), ctypes.byref(tm))
        qk = ctypes.c_double(); ff = ctypes.c_double()
        lib.ds7b_prefill_get_phases(ctypes.byref(qk), ctypes.byref(ff))
        fb = (ctypes.c_double * 8)(); qb = (ctypes.c_double * 8)()
        lib.ds7b_prefill_get_ffn_split(fb); lib.ds7b_prefill_get_qkv_split(qb)
        print(f"{N}, {dt_old*1e3:.1f}, {dt_new*1e3:.1f}, {dt_old/dt_new:.2f}, {md:.3e}, "
              f"{match}, qs {lib.ds7b_prefill_get_attn_qs()}")
        if a.topk > 0:
            for tag, lg in (("old", lg_old), ("new", lg_new)):
                idx = np.argpartition(-lg, a.topk)[:a.topk]
                idx = idx[np.argsort(-lg[idx])]
                print(f"   top{a.topk} {tag}: " + " ".join(f"{int(i)}:{lg[i]:.3f}" for i in idx))
        print(f"   phases: qkv {qk.value:.1f} attn {am.value:.1f} ffn {ff.value:.1f} ms; "
              f"qkv split norm {qb[0]:.1f} gemm {qb[1]:.1f} qhead {qb[3]:.1f} kvhead {qb[4]:.1f}; "
              f"ffn split o {fb[0]:.1f} res {fb[1]:.1f} norm {fb[2]:.1f} gu {fb[3]:.1f} "
              f"silu {fb[4]:.1f} down {fb[5]:.1f} bar {fb[6]:.1f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
