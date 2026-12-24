"""wave 100: exact f32 reference forward for Qwen3 dense GGUFs (last-token logits).

Usage: python3 bench/w100_dense_exact.py --model M.gguf --dims HID,NH,NKV,FF,NL,VOCAB \
         --lm tied|output --prompt en_tail|en_mixed --N 521 --out lg.npy
"""
import sys, time, argparse, numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE
HD = 128; EPS = 1e-6
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--dims", required=True)
ap.add_argument("--lm", choices=["tied", "output"], default="tied")
ap.add_argument("--N", type=int, default=128); ap.add_argument("--prompt", default="en_tail"); ap.add_argument("--out", required=True)
a = ap.parse_args()
HID, NH, NKV, FF, NL, VOCAB = [int(x) for x in a.dims.split(",")]
N = a.N
g = GGUF(a.model)
bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
TEXTS = {
 "en_tail": (("The history of computing is a long story of ideas that became machines. "
              "Early calculators gave way to programmable computers, then to networks, "
              "then to the small devices we carry today. "), 60),
 "en_mixed": (("In 1994, a small team of engineers in California began rewriting the way "
               "compilers reason about memory. Their first prototype ran on a workstation "
               "with sixteen megabytes of RAM, and it could translate a thousand lines of "
               "code in a little under a minute. The idea was simple: instead of guessing "
               "which values stay in registers, ask the hardware, then verify the answer "
               "against a formal model. Within a year the technique had spread to three "
               "other projects, and by the end of the decade it was standard practice in "
               "every optimizing compiler that mattered. "), 20),
}
_text, _mul = TEXTS[a.prompt]
ids = bpe.encode(_text * _mul)[:N]; assert len(ids) == N
_, _, EMB = g.read("token_embd.weight")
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
x = np.stack([embed(t) for t in ids]).astype(np.float32)
freq = 1.0 / (g.theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
ang = np.arange(N, dtype=np.float32)[:, None] * freq[None, :]
cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
mask = np.tril(np.ones((N, N), dtype=bool))
def rmsnorm(x, w):
    r = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS)
    return (x * r) * w
def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
def rope(v, cos, sin):
    p, q = v[..., :HD//2], v[..., HD//2:]
    c = cos[:, None, :]; s = sin[:, None, :]
    return np.concatenate([p * c - q * s, p * s + q * c], axis=-1)
rep = NH // NKV
t0 = time.time()
for l in range(NL):
    Wq = g.deq("blk.%d.attn_q.weight" % l).astype(np.float32)
    Wk = g.deq("blk.%d.attn_k.weight" % l).astype(np.float32)
    Wv = g.deq("blk.%d.attn_v.weight" % l).astype(np.float32)
    Wo = g.deq("blk.%d.attn_output.weight" % l).astype(np.float32)
    Wg = g.deq("blk.%d.ffn_gate.weight" % l).astype(np.float32)
    Wu = g.deq("blk.%d.ffn_up.weight" % l).astype(np.float32)
    Wd = g.deq("blk.%d.ffn_down.weight" % l).astype(np.float32)
    an = g.deq("blk.%d.attn_norm.weight" % l).reshape(-1).astype(np.float32)
    fn = g.deq("blk.%d.ffn_norm.weight" % l).reshape(-1).astype(np.float32)
    qn = g.deq("blk.%d.attn_q_norm.weight" % l).reshape(-1).astype(np.float32)
    kn = g.deq("blk.%d.attn_k_norm.weight" % l).reshape(-1).astype(np.float32)
    h = rmsnorm(x, an)
    q = (h @ Wq.T).reshape(N, NH, HD); k = (h @ Wk.T).reshape(N, NKV, HD); v = (h @ Wv.T).reshape(N, NKV, HD)
    q = rope(rmsnorm(q, qn), cos, sin); k = rope(rmsnorm(k, kn), cos, sin)
    o = np.empty((N, NH, HD), dtype=np.float32)
    for hh in range(NH):
        kv = hh // rep
        sc = (q[:, hh, :] @ k[:, kv, :].T) / np.sqrt(HD)
        sc = np.where(mask, sc, -1e30)
        sc -= sc.max(axis=1, keepdims=True)
        sc = np.exp(sc); sc /= sc.sum(axis=1, keepdims=True)
        o[:, hh, :] = sc @ v[:, kv, :]
    x = x + o.reshape(N, NH * HD) @ Wo.T
    h2 = rmsnorm(x, fn)
    x = x + (silu(h2 @ Wg.T) * (h2 @ Wu.T)) @ Wd.T
nf = g.deq("output_norm.weight").reshape(-1).astype(np.float32)
Wout = g.deq("output.weight" if a.lm == "output" else "token_embd.weight").astype(np.float32)
if Wout.shape[0] != VOCAB: Wout = Wout.reshape(VOCAB, HID)
lg = (rmsnorm(x[-1:], nf) @ Wout.T)[0]
np.save(a.out, lg)
print("exact done %.1fs rms %.3f max %.2f" % (time.time() - t0, float(np.sqrt((lg * lg).mean())), float(np.abs(lg).max())), flush=True)
