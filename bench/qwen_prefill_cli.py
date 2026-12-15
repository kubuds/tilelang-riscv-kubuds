"""Qwen3-0.6B on K3: blocked prefill entry vs the token-by-token graph.

Loads the real all-Q4_0 GGUF once, then for each prompt length N:
  old: qwen_graph_fwd per prompt token (engine path today, logits every token)
  new: qwen_prefill_fwd (one launch per layer phase + host blocked attention)
Both leave the same per-layer KV cache at pos 0..N-1; greedy 16 tokens are then
decoded through qwen_graph_fwd and compared id by id. TTFT is wall time from
the first embedding write to the first sampled token (logits argmax).
"""
import argparse, ctypes, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

MODEL = "/work/mahiru/models/Qwen3-0.6B-allq4_0.gguf"
HID, NH, NKV, HD, FF, NL, VOCAB = 1024, 16, 8, 128, 3072, 28, 151936
MAXT = 2048

lib = ctypes.CDLL(os.environ.get("QWEN_LIB", "/work/mahiru/src/tl/libime2bridge.so"))
lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.qwen_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
lib.qwen_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.qwen_prefill_set_attn.argtypes = [ctypes.c_int]
lib.qwen_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ulonglong)]
lib.qwen_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
lib.qwen_prefill_get_ffn_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
lib.qwen_prefill_get_qkv_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
if hasattr(lib, "qwen_prefill_set_xor"):
    lib.qwen_prefill_set_xor.argtypes = [ctypes.c_int]
    lib.qwen_prefill_get_xor.argtypes = []
    lib.qwen_prefill_get_xor.restype = ctypes.c_int


def set_xor(m):
    if hasattr(lib, "qwen_prefill_set_xor"):
        lib.qwen_prefill_set_xor(m)
        return lib.qwen_prefill_get_xor()
    return -1

LAST = {"attn_ms": 0.0, "tcm": 0, "qkv_ms": 0.0, "ffn_ms": 0.0}


def set_attn(mode):
    lib.qwen_prefill_set_attn(mode)

g = GGUF(MODEL)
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
    for m in W[l]:
        ptrs.append(m.ctypes.data)
    ptrs += [an[l].ctypes.data, fn[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
         xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
arr = (ctypes.c_void_p * len(ptrs))(*ptrs)


def greedy_first():
    return int(np.argmax(logits[:VOCAB]))


def prefill_old(ids):
    KC[:] = 0; VC[:] = 0
    t0 = time.perf_counter()
    for pos, t in enumerate(ids):
        xv[:] = embed(t)
        assert lib.qwen_graph_fwd(arr, pos, MAXT) == 0
    dt = time.perf_counter() - t0
    return greedy_first(), dt


def prefill_new(ids):
    KC[:] = 0; VC[:] = 0
    n = len(ids)
    for i, t in enumerate(ids):
        xb[i] = embed(t)
    t0 = time.perf_counter()
    rc = lib.qwen_prefill_fwd(arr, xb.ctypes.data, n, MAXT)
    dt = time.perf_counter() - t0
    assert rc == 0, rc
    am = ctypes.c_double(); tm = ctypes.c_double(); tc = ctypes.c_ulonglong()
    lib.qwen_prefill_get_times(ctypes.byref(am), ctypes.byref(tm), ctypes.byref(tc))
    LAST["attn_ms"] = am.value
    LAST["tcm"] = tc.value
    qk = ctypes.c_double(); ff = ctypes.c_double()
    lib.qwen_prefill_get_phases(ctypes.byref(qk), ctypes.byref(ff))
    LAST["qkv_ms"], LAST["ffn_ms"] = qk.value, ff.value
    if hasattr(lib, "qwen_prefill_get_ffn_split"):
        fb = (ctypes.c_double * 8)()
        lib.qwen_prefill_get_ffn_split(fb)
        LAST["fb"] = list(fb)
    if hasattr(lib, "qwen_prefill_get_qkv_split"):
        qb = (ctypes.c_double * 8)()
        lib.qwen_prefill_get_qkv_split(qb)
        LAST["qb"] = list(qb)
    return greedy_first(), dt


def decode(cur, pos, steps):
    out = []
    for i in range(steps):
        xv[:] = embed(cur)
        assert lib.qwen_graph_fwd(arr, pos + i, MAXT) == 0
        cur = greedy_first()
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="128,256,512,1024")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--new-only", action="store_true")
    ap.add_argument("--attn", default="smt", choices=["smt", "blas", "both"])
    ap.add_argument("--xor", type=int, default=None, help="1 = pre-XOR weights + nox kernel, 0 = in-kernel XOR, unset = engine default (wave 47: on)")
    ap.add_argument("--xor-ab", action="store_true", help="A/B the pre-XOR GEMM path at each N")
    ap.add_argument("--repeat", type=int, default=0, help="run prefill_new k times, print pairwise logit maxdiff")
    ap.add_argument("--time-decode", type=int, default=0, help="after prefill_new, time this many decode steps")
    ap.add_argument("--save-logits", default="", help="prefix for npy logit dumps after prefill_new")
    args = ap.parse_args()
    print("lib", lib._name, "load", os.getloadavg()[0])
    text = ("The history of computing is a long story of ideas that became machines. "
            "Early calculators gave way to programmable computers, then to networks, "
            "then to the small devices we carry today. ") * 60
    all_ids = bpe.encode(text)
    print("prompt pool", len(all_ids), "ids")
    assert len(all_ids) >= max(int(x) for x in args.ns.split(","))

    warm = all_ids[:8]
    set_attn(0 if args.attn == "blas" else 1)
    if args.xor is not None:
        print("xor state", set_xor(args.xor))
    prefill_old(warm)
    prefill_new(warm)
    if args.xor is not None:
        set_xor(args.xor)
    print("attn modes", args.attn, "xor", lib.qwen_prefill_get_xor() if hasattr(lib, "qwen_prefill_get_xor") else -1)

    if args.repeat:
        for n in [int(x) for x in args.ns.split(",")]:
            ids = all_ids[:n]
            prev = None
            for k in range(args.repeat):
                f, t = prefill_new(ids)
                lg = logits[:VOCAB].copy()
                tag = "" if prev is None else f"  maxdiff_vs_prev {np.abs(lg-prev).max():.3e}"
                print(f"N={n} run{k} {t*1e3:9.1f} ms  first {f}{tag}")
                prev = lg
        return

    if args.xor_ab:
        for n in [int(x) for x in args.ns.split(",")]:
            ids = all_ids[:n]
            print("  xor state ->", set_xor(0))
            f0, t0 = prefill_new(ids); l0 = logits[:VOCAB].copy(); s0 = dict(LAST)
            print("  xor state ->", set_xor(1))
            f1, t1 = prefill_new(ids); l1 = logits[:VOCAB].copy(); s1 = dict(LAST)
            print("  xor state ->", set_xor(0))
            f0b, t0b = prefill_new(ids); l0b = logits[:VOCAB].copy()
            d = np.abs(l0 - l1).max()
            print(f"N={n:4d} xor0 {t0*1e3:8.1f} ms  xor1 {t1*1e3:8.1f} ms  ratio {t0/t1:5.3f}  "
                  f"maxdiff {d:.3e}  repeat {np.abs(l0-l0b).max():.3e}  first {f0}/{f1}  "
                  f"qkv {s0.get('qkv_ms',0):.0f}/{s1.get('qkv_ms',0):.0f} "
                  f"ffn {s0.get('ffn_ms',0):.0f}/{s1.get('ffn_ms',0):.0f}")
            for tag, s in (("xor0", s0), ("xor1", s1)):
                fb = s.get("fb")
                if fb:
                    print(f"  {tag} ffn split: o_proj {fb[0]:.0f} res {fb[1]:.0f} norm+quant {fb[2]:.0f} "
                          f"gate+up {fb[3]:.0f} silu {fb[4]:.0f} down {fb[5]:.0f} barrier {fb[6]:.0f}")
                qb = s.get("qb")
                if qb:
                    print(f"  {tag} qkv split: norm+quant {qb[0]:.0f} gemm {qb[1]:.0f} barrier {qb[2]:.0f} "
                          f"q-head {qb[3]:.0f} kv-head {qb[4]:.0f}")
        return

    if args.diag:
        n = max(int(x) for x in args.ns.split(","))
        ids = all_ids[:n]
        _, ta = prefill_old(ids)
        la = logits[:VOCAB].copy()
        _, tb = prefill_old(ids)
        lb = logits[:VOCAB].copy()
        ho = xv.copy()
        _, tc = prefill_new(ids)
        lc = logits[:VOCAB].copy()
        _, td = prefill_new(ids)
        ld = logits[:VOCAB].copy()
        hn = xb[n - 1].copy()
        def gap(v):
            w = np.argpartition(v[:VOCAB], -2)[-2:]
            w = w[np.argsort(v[w])[::-1]]
            return float(v[w[0]] - v[w[1]]), int(w[0])
        print(f"DIAG N={n} old_repeat maxdiff {np.abs(la-lb).max():.3e} "
              f"({ta*1e3:.0f}/{tb*1e3:.0f} ms)  new_repeat maxdiff {np.abs(lc-ld).max():.3e} "
              f"({tc*1e3:.0f}/{td*1e3:.0f} ms)  old_vs_new {np.abs(la-lc).max():.3e}")
        print(f"DIAG hidden maxdiff {np.abs(ho-hn).max():.3e} rel {np.abs(ho-hn).max()/(np.abs(ho).max()+1e-9):.2e} "
              f"norm {np.abs(ho).max():.2f}  top2gap old {gap(la)[0]:.3f} new {gap(lc)[0]:.3f} ids {gap(la)[1]}/{gap(lc)[1]}")
        return

    modes = {"smt": [1], "blas": [0], "both": [1, 0]}[args.attn]
    for n in [int(x) for x in args.ns.split(",")]:
        ids = all_ids[:n]
        if args.new_only:
            for m in modes:
                set_attn(m)
                first_n, t_new = prefill_new(ids)
                if args.save_logits:
                    np.save(f"{args.save_logits}-p{n}.npy", logits[:VOCAB].copy())
                print(f"N={n:4d} {'smt' if m else 'blas'} new {t_new*1e3:8.1f} ms  first {first_n}  "
                      f"attn {LAST['attn_ms']:7.1f} qkv {LAST['qkv_ms']:8.1f} ffn {LAST['ffn_ms']:8.1f}")
                qb = LAST.get("qb"); fb = LAST.get("fb")
                if qb: print(f"  qkv split ms: norm+quant {qb[0]:.0f} gemm {qb[1]:.0f} barrier {qb[2]:.0f} q-head {qb[3]:.0f} kv-head {qb[4]:.0f}")
                if fb: print(f"  ffn split ms: o_proj {fb[0]:.0f} res {fb[1]:.0f} norm+quant {fb[2]:.0f} gate+up {fb[3]:.0f} silu {fb[4]:.0f} down {fb[5]:.0f} barrier {fb[6]:.0f}")
            if args.time_decode:
                seq = [first_n]
                cur = first_n
                for _ in range(2):
                    xv[:] = embed(cur); lib.qwen_graph_fwd(arr, n, MAXT); cur = greedy_first()
                t0 = time.perf_counter()
                for i in range(args.time_decode):
                    xv[:] = embed(cur)
                    assert lib.qwen_graph_fwd(arr, n + i, MAXT) == 0
                    cur = greedy_first()
                    seq.append(cur)
                dt = (time.perf_counter() - t0) / args.time_decode
                print(f"  decode pos={n} {dt*1e3:8.2f} ms/token = {1.0/dt:5.1f} tok/s")
                print("  ids " + " ".join(str(x) for x in seq))
            if args.save_logits:
                np.save(f"{args.save_logits}-d{n}.npy", logits[:VOCAB].copy())
            continue
        first_o, t_old = prefill_old(ids)
        lg_old = logits[:VOCAB].copy()
        gen_o = decode(first_o, n, args.steps)
        for m in modes:
            set_attn(m)
            first_n, t_new = prefill_new(ids)
            lg_new = logits[:VOCAB].copy()
            gen_n = decode(first_n, n, args.steps)
            d = np.abs(lg_old - lg_new)
            ok = (first_o == first_n) and (gen_o == gen_n)
            tag = "smt" if m else "blas"
            print(f"N={n:4d} {tag:4s} old {t_old*1e3:9.1f} ms  new {t_new*1e3:8.1f} ms  "
                  f"speedup {t_old/t_new:5.2f}x  first {first_o}/{first_n}  "
                  f"ids_match {ok}  attn {LAST["attn_ms"]:7.1f} ms  qkv {LAST['qkv_ms']:8.1f} ffn {LAST['ffn_ms']:8.1f}  "
                  f"logit_maxdiff {d.max():.3e} rel {d.max()/(np.abs(lg_old).max()+1e-9):.2e}  tcm {LAST["tcm"]}")
            if LAST.get("qb"):
                qb = LAST["qb"]
                print(f"  qkv split ms: norm+quant {qb[0]:.0f} gemm {qb[1]:.0f} barrier {qb[2]:.0f} "
                      f"q-head {qb[3]:.0f} kv-head {qb[4]:.0f}")
            if LAST.get("fb"):
                fb = LAST["fb"]
                print(f"  ffn split ms: o_proj {fb[0]:.0f} res {fb[1]:.0f} norm+quant {fb[2]:.0f} "
                      f"gate+up {fb[3]:.0f} silu {fb[4]:.0f} down {fb[5]:.0f} barrier {fb[6]:.0f}")
            if not ok:
                print("  MISMATCH old", [first_o] + gen_o)
                print("  MISMATCH new", [first_n] + gen_n)


if __name__ == "__main__":
    main()
