"""Generic Qwen2/Llama dense CLI for the TileLang/IME2 single-launch graph.

Usage:
  python3 dense_qwen2_cli.py --model M.gguf --dims 2048,16,2,11008,36,151936 \
      --func qwen25_3b_graph_fwd --lm tied --prompt "..." --ngen 32
"""
import argparse
import ctypes
import resource
import sys
import time

sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
import numpy as np
from gguf_loader import GGUF
from qwen_bpe import QwenBPE

HD = 128
MAXT = 512


def main():
    global MAXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dims", required=True, help="HID,NH,NKV,FF,NL,VOCAB")
    ap.add_argument("--lib", default="/work/mahiru/src/tl/libdense.so")
    ap.add_argument("--func", required=True)
    ap.add_argument("--lm", choices=["tied", "output"], default="tied")
    ap.add_argument("--zero-bias", action="store_true")
    ap.add_argument("--llama-chat", action="store_true", help="build Llama-3 chat template with special ids")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ngen", type=int, default=32)
    ap.add_argument("--maxt", type=int, default=512)
    ap.add_argument("--save-logits", default=None)
    ap.add_argument("--print-ids", action="store_true")
    ap.add_argument("--prefill", action="store_true", help="blocked prefill engine (one launch) for the prompt")
    ap.add_argument("--qs", type=int, default=0, help="force the prefill attention q-split (0 auto)")
    a = ap.parse_args()
    HID, NH, NKV, FF, NL, VOCAB = [int(x) for x in a.dims.split(",")]
    MAXT = a.maxt

    bridge = ctypes.CDLL("/work/mahiru/src/tl/libime2bridge.so", mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(a.lib)
    bridge.ime2_repack_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn = getattr(lib, a.func)
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    pf = pfd = pff = None
    strm_fn = None
    if a.prefill:
        strm_fn = getattr(lib, a.func.replace("_graph_fwd", "_stream"))
        strm_fn.restype = ctypes.c_void_p
        pf = lib.dense_prefill_fwd
        pf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int]
        pf.restype = ctypes.c_int
        pfd = lib.dense_prefill_set_dims
        pfd.argtypes = [ctypes.c_int] * 6
        pff = lib.dense_prefill_set_flags
        pff.argtypes = [ctypes.c_int]
        lib.dense_prefill_get_times.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
        pqs = lib.dense_prefill_set_attn_qs
        pqs.argtypes = [ctypes.c_int]
        lib.dense_prefill_get_phases.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2

    g = GGUF(a.model)
    bpe = QwenBPE(g.tokens, g.meta["tokenizer.ggml.merges"])

    def repack(name):
        dims, tt, data = g.read(name)
        K, N = dims[0], dims[1]
        p = np.zeros((N // 32) * (K // 32) * 576, dtype=np.uint8)
        rc = bridge.ime2_repack_q4(ctypes.c_char_p(data), p.ctypes.data, N, K)
        assert rc == 0, (name, rc)
        return p

    W, bq, bk, bv, an, fnorm = [], [], [], [], [], []
    for l in range(NL):
        W.append([repack(f"blk.{l}.{n}.weight") for n in
                  ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")])
        if a.zero_bias:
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
        ptrs += [bq[l].ctypes.data, bk[l].ctypes.data, bv[l].ctypes.data,
                 an[l].ctypes.data, fnorm[l].ctypes.data]
    ptrs += [nf.ctypes.data, cosT.ctypes.data, sinT.ctypes.data, lm.ctypes.data,
             xv.ctypes.data, KC.ctypes.data, VC.ctypes.data, logits.ctypes.data]
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

    if a.llama_chat:
        t2i = {t: i for i, t in enumerate(g.tokens)}

        def sp(name):
            assert name in t2i, f"special token {name} not in vocab"
            return [t2i[name]]

        ids = (sp("<|begin_of_text|>")
               + sp("<|start_header_id|>") + bpe.encode("user") + sp("<|end_header_id|>")
               + bpe.encode("\n\n") + bpe.encode(a.prompt) + sp("<|eot_id|>")
               + sp("<|start_header_id|>") + bpe.encode("assistant") + sp("<|end_header_id|>")
               + bpe.encode("\n\n"))
    else:
        ids = bpe.encode(a.prompt)
        if g.meta.get("tokenizer.ggml.add_bos_token", False):
            ids = [int(g.meta.get("tokenizer.ggml.bos_token_id", 128001))] + ids
    KC[:] = 0
    VC[:] = 0
    t0 = time.perf_counter()
    if a.prefill:
        xb = np.zeros((len(ids), HID), dtype=np.float32)
        for i, t in enumerate(ids):
            xb[i] = embed(t)
        pfd(HID, NH, NKV, FF, NL, VOCAB)
        pff(2)
        if a.qs:
            pqs(a.qs)
        kvp = getattr(lib, a.func.replace("_graph_fwd", "_kv16_prepare"), None)
        kvs = getattr(lib, "dense_prefill_set_kv16", None)
        if kvp is not None and kvs is not None:
            kvp.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
            kvp.restype = ctypes.c_int
            kvs.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            kk, vv = ctypes.c_void_p(), ctypes.c_void_p()
            if kvp(MAXT, ctypes.byref(kk), ctypes.byref(vv)) == 0:
                kvs(kk, vv)
        rc = pf(strm_fn(), arr, xb.ctypes.data, len(ids), MAXT)
        assert rc == 0, ("dense prefill rc", rc)
    else:
        for pos, t in enumerate(ids):
            xv[:] = embed(t)
            assert fn(arr, pos, MAXT) == 0
    pre = time.perf_counter() - t0
    if a.prefill:
        am, tm, qm, fm = (ctypes.c_double() for _ in range(4))
        lib.dense_prefill_get_times(ctypes.byref(am), ctypes.byref(tm))
        lib.dense_prefill_get_phases(ctypes.byref(qm), ctypes.byref(fm))
        print(f"prefill_phases qkv={qm.value:.1f} attn={am.value:.1f} ffn={fm.value:.1f} total={tm.value:.1f} ms")
    if a.save_logits:
        np.save(a.save_logits + ".pre.npy", logits[:VOCAB].copy())
    out = []
    eos = int(g.meta.get("tokenizer.ggml.eos_token_id", -1))
    eot = next((i for i, t in enumerate(g.tokens) if t == "<|eot_id|>"), -1)
    t0 = time.perf_counter()
    for i in range(a.ngen):
        cur = int(np.argmax(logits[:VOCAB]))
        if cur in (eos, eot):
            break
        out.append(cur)
        xv[:] = embed(cur)
        if fn(arr, len(ids) + i, MAXT) != 0:
            break
    dt = time.perf_counter() - t0
    n = max(1, len(out))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"model={a.model} dims={a.dims} lm={a.lm}")
    print(f"prompt_tokens={len(ids)} prefill={pre*1e3:.1f} ms ({len(ids)/pre:.1f} tok/s)")
    print(f"decode={dt/n*1e3:.2f} ms/tok  {n/dt:.2f} tok/s  rss={rss:.0f} MB")
    if a.print_ids:
        print("ids:", out)
    if a.save_logits:
        np.save(a.save_logits + ".gen.npy", logits[:VOCAB].copy())
    print("output:", bpe.decode(out))


if __name__ == "__main__":
    main()
