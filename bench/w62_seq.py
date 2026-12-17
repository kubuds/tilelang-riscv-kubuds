"""wave 62: token-by-token decode sequence harness (bitwise position-wise checks).

Loads a Qwen3-0.6B all-Q4_0 GGUF, runs qwen_graph_fwd once per prompt token at
pos 0..n-1 (KV filled by the decode graph itself), and saves the logits of each
position.  Used to isolate head-stage arithmetic differences (pos 0 has an
identity rope; pos >= 1 exposes rope) and to compare libraries bit for bit.
"""
import argparse, ctypes, hashlib, os, sys
import numpy as np
sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
from gguf_loader import GGUF
from qwen_bpe import QwenBPE
ap = argparse.ArgumentParser()
ap.add_argument("--lib", required=True); ap.add_argument("--lh", type=int, default=0); ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--out", default=".")
a = ap.parse_args()
os.environ["TL_DECODE_LOCALHEAD"] = str(a.lh)
MODEL = "/work/mahiru/models/Qwen3-0.6B-allq4_0.gguf"
HID, NH, NKV, HD, FF, NL, VOCAB = 1024, 16, 8, 128, 3072, 28, 151936
MAXT = 256
lib = ctypes.CDLL(a.lib)
lib.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.qwen_graph_fwd.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
lib.qwen_decode_set_localhead.argtypes = [ctypes.c_int]
lib.qwen_decode_set_localhead(a.lh)
g = GGUF(MODEL); bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])
def repack(name):
    dims, tt, data = g.read(name); K, N = dims[0], dims[1]
    p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
    assert lib.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K) == 0
    return p
W, an, fn, qn, kn = [], [], [], [], []
for l in range(NL):
    W.append([repack(f"blk.{l}.{n}.weight") for n in ("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")])
    an.append(g.deq(f"blk.{l}.attn_norm.weight").reshape(-1)); fn.append(g.deq(f"blk.{l}.ffn_norm.weight").reshape(-1))
    qn.append(g.deq(f"blk.{l}.attn_q_norm.weight").reshape(-1)); kn.append(g.deq(f"blk.{l}.attn_k_norm.weight").reshape(-1))
nf = g.deq("output_norm.weight").reshape(-1); lm = repack("token_embd.weight")
_, _, EMB = g.read("token_embd.weight")
def embed(tok):
    r = EMB[tok * 576:(tok + 1) * 576]
    q = np.frombuffer(r, dtype=np.uint8).reshape(32, 18)
    d = q[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = q[:, 2:]
    lo = ((qs & 0xF).astype(np.int16) - 8).astype(np.float32); hi = ((qs >> 4).astype(np.int16) - 8).astype(np.float32)
    w = np.empty((32, 32), dtype=np.float32); w[:, :16] = lo * d; w[:, 16:] = hi * d
    return w.reshape(HID)
freq = 1.0 / (g.theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
ang = np.arange(MAXT, dtype=np.float32)[:, None] * freq[None, :]
cosT, sinT = np.cos(ang).astype(np.float32).copy(), np.sin(ang).astype(np.float32).copy()
KC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32); VC = np.zeros((NL, NKV, MAXT, HD), dtype=np.float32)
xv = np.zeros(HID, dtype=np.float32); logits = np.zeros(VOCAB + 1, dtype=np.float32)
ptrs = []
for l in range(NL):
    for m in W[l]: ptrs.append(m.ctypes.data)
    ptrs += [an[l].ctypes.data, fn[l].ctypes.data, qn[l].ctypes.data, kn[l].ctypes.data]
ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data, xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
ids = bpe.encode("The history of computing")
while len(ids) < a.n: ids += bpe.encode("The history of computing")
out = np.zeros((a.n, VOCAB), dtype=np.float32)
for pos in range(a.n):
    xv[:] = embed(int(ids[pos]))
    assert lib.qwen_graph_fwd(arr, pos, MAXT) == 0
    out[pos] = logits[:VOCAB]
np.save(os.path.join(a.out, "%s_seq.npy" % a.tag), out)
print("tag", a.tag, "md5", hashlib.md5(out.tobytes()).hexdigest()[:12])
