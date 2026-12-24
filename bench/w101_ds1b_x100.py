"""wave 101 DS-1.5B X100 FFN offload eval: fixed prompt, several N, per-process arm."""
import argparse, ctypes, sys, time
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
import numpy as np
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HID, NH, NKV, HD, FF, NL, VOCAB = 1536, 12, 2, 128, 8960, 28, 151936
BASE = ("The capital of France is Paris and the capital of Italy is Rome. "
        "Once upon a time there was a robot who liked to read books in the "
        "morning sun while the city was still quiet. ")
ZH = ("长颈鹿是一种生活在非洲草原上的偶蹄动物，它的脖子很长，舌头也很长，"
      "可以卷住树叶送进嘴里。长颈鹿的睡眠时间很短，通常站着睡觉。"
      "在舞台少女的世界里，观众就像长颈鹿一样，安静地看着选拔中的每一次闪耀。"
      "今天我们来聊聊怎样把一段很长的提示词喂给语言模型，并且让它回答得又快又准。"
      "首先要把提示词切成词元，然后逐层计算注意力和前馈网络，最后采样下一个词。")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="/work/mahiru/src/tl/libime2bridge.so")
    ap.add_argument("--arm", type=int, default=-1)
    ap.add_argument("--tag", default="r")
    ap.add_argument("--Ns", default="128,256,512,1024")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ngen", type=int, default=16)
    ap.add_argument("--max-t", type=int, default=2048)
    ap.add_argument("--out", default="/work/mahiru/tl-campaign/work/w101")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--prompt", default="base", choices=["base", "zh"])
    a = ap.parse_args()
    MAXT = a.max_t
    lib = ctypes.CDLL(a.lib)
    # symbols come from ime2bridge (w101) for both prefill and decode
    lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ds1b_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    lib.ds1b_prefill_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ds1b_prefill_fwd.restype = ctypes.c_int
    lib.ds1b_prefill_set_x100.argtypes = [ctypes.c_int]
    lib.ds1b_prefill_get_x100.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ds1b_prefill_get_x100_stages.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ds1b_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ds1b_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ds1b_prefill_get_ffn_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ds1b_prefill_set_blk.argtypes = [ctypes.c_int]

    lib.ds1b_prefill_set_blk(-1)
    lib.ds1b_prefill_set_x100(a.arm)

    g = GGUF("/work/mahiru/models/deepseek-r1-1.5b/ds1b-allq4_0.gguf")
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        assert lib.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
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
    print(f"loaded {a.lib} in {time.time()-t0:.1f} s", flush=True)

    def embed(tok):
        r = EMB[tok * (HID // 32) * 18:(tok + 1) * (HID // 32) * 18]
        q = np.frombuffer(r, dtype=np.uint8).reshape(HID // 32, 18)
        d = q[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
        qs = q[:, 2:]
        lo = ((qs & 0xF).astype(np.int16) - 8).astype(np.float32)
        hi = ((qs >> 4).astype(np.int16) - 8).astype(np.float32)
        w = np.empty((HID // 32, 32), dtype=np.float32)
        w[:, :16] = lo * d; w[:, 16:] = hi * d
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
        ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
                 an[l].ctypes.data, fn[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

    TEXTP = ZH if a.prompt == "zh" else BASE
    ids_all = bpe.encode(TEXTP)
    while len(ids_all) < max(int(x) for x in a.Ns.split(",")):
        ids_all += bpe.encode(TEXTP)
    if g.meta.get("tokenizer.ggml.add_bos_token", False):
        ids_all = [int(g.meta.get("tokenizer.ggml.bos_token_id", 151646))] + ids_all

    def run_prefill(ids):
        n = len(ids)
        KC[:] = 0; VC[:] = 0
        for i, t in enumerate(ids):
            xb[i] = embed(t)
        t0 = time.perf_counter()
        rc = lib.ds1b_prefill_fwd(arr, xb.ctypes.data, n, MAXT)
        dt = (time.perf_counter() - t0) * 1e3
        assert rc == 0, rc
        return dt

    def stats(prefix):
        tx = (ctypes.c_double * 3)(); st = (ctypes.c_double * 8)()
        lib.ds1b_prefill_get_x100(tx); lib.ds1b_prefill_get_x100_stages(st)
        print("%s x100 busy=%.1f build=%.0f blocks=%d stages " % (prefix, tx[0], tx[1], int(tx[2])) +
              " ".join("%.2f" % st[i] for i in range(8)), flush=True)
        return tx[2]

    # warmup on the largest N (also builds pre-XOR + int8 weights once)
    Ns = [int(x) for x in a.Ns.split(",")]
    Nmax = max(Ns)
    dt0 = run_prefill(ids_all[:Nmax])
    print("%s warmup N=%d %.1f ms" % (a.tag, Nmax, dt0), flush=True)
    stats(a.tag)

    for N in Ns:
        ids = ids_all[:N]
        times = []
        for r in range(a.reps):
            dt = run_prefill(ids)
            times.append(dt)
        lg = logits[:VOCAB].copy()
        # greedy 16 ids through decode graph (after a fresh prefill at N)
        run_prefill(ids)
        dl = []
        for i in range(a.ngen):
            cur = int(np.argmax(logits[:VOCAB]))
            dl.append(cur)
            xv[:] = embed(cur)
            assert lib.ds1b_graph_fwd(arr, N + i, MAXT) == 0
        am = ctypes.c_double(); tm = ctypes.c_double()
        lib.ds1b_prefill_get_times(ctypes.byref(am), ctypes.byref(tm))
        qk = ctypes.c_double(); ff = ctypes.c_double()
        lib.ds1b_prefill_get_phases(ctypes.byref(qk), ctypes.byref(ff))
        fb = (ctypes.c_double * 8)()
        lib.ds1b_prefill_get_ffn_split(fb)
        print("%s N=%d arm=%d times %s med %.1f ms | phases qkv %.1f attn %.1f ffn %.1f total %.1f | ffn split o %.1f res %.1f norm %.1f gu %.1f silu %.1f down %.1f bar %.1f | ids %s" % (
            a.tag, N, a.arm, "/".join("%.1f" % t for t in times), float(np.median(times)),
            qk.value, am.value, ff.value, tm.value, fb[0], fb[1], fb[2], fb[3], fb[4], fb[5], fb[6],
            " ".join(str(v) for v in dl)), flush=True)
        if not a.no_save:
            np.save("%s/%s_a%d_p%d_lg.npy" % (a.out, a.tag, a.arm, N), lg)
            np.save("%s/%s_a%d_p%d_g.npy" % (a.out, a.tag, a.arm, N), np.array(dl, dtype=np.int32))
    stats(a.tag + " end")

if __name__ == "__main__":
    main()
