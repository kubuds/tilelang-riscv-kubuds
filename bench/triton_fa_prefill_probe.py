"""SpacemiT-Triton flash attention at the K3 *prefill* shapes (wave 25).

The Nov FlagGems campaign left an optimized _spacemit flash_attention kernel on
this board (row-stride softmax, causal front/back task alternation, tiered
128x128 tiles, KV split, GQA packing -- i.e. the techniques of the Zhihu
FlashAttention-K3 article).  It was tuned and measured on decode shapes
(q <= 8 rows).  This probe measures it at the engine's prefill geometry:

  Qwen3-0.6B: B=1, H_Q=16, H_KV=8 (GQA g2), N_Q=N_KV=1024, D=128, causal, fp16

Result (2026-12-11, tlrun, load 3.7-4.6): 272.9 ms for the whole layer, i.e.
17.1 ms per q head, against the SMT prefill kernel's 7.22 ms/layer (2 q heads
per worker, 3.6 ms per head).  A 128/128 -> 64/64 tile change is worse
(305.4 ms); the 32 ns per (row, key) pair rate is flat against the Nov decode
battery, so it is the kernel's intrinsic prefill throughput, not a plan choice.

The article's own kernel is not available; its published D=128 causal number is
1.281 ms for ONE head with all eight A100 threads, i.e. ~10.2 core-ms per head.
The SMT kernel does a head in 3.6 core-ms, so the Triton route as available on
this board is 38x slower at prefill and cannot reach the <2 ms/layer goal.

Environment: /work/mahiru/envs/triton313/bin/python with the editable FlagGems
tree (/work/mahiru/flagos/src/FlagGems) that carries the patched kernel; run
through /work/mahiru/tl-campaign/bin/tlrun.sh.  The double launch on a new
footprint is the kernel's own stale-staging workaround (see its header).
"""
import importlib
import json
import os
import time

import torch
import flag_gems

_fa = importlib.import_module("flag_gems.runtime.backend._spacemit.ops.flash_attention")


def ref(q, k, v, s, causal, ref_dtype=torch.float64):
    rep = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(rep, 1).to(ref_dtype)
    vv = v.repeat_interleave(rep, 1).to(ref_dtype)
    sc = q.to(ref_dtype) @ kk.transpose(-1, -2) * s
    if causal:
        i = torch.arange(q.shape[2])[:, None]
        j = torch.arange(k.shape[2])[None, :]
        sc = sc.masked_fill(j > i, float("-inf"))
    return torch.softmax(sc, dim=-1) @ vv


def timeit(fn, visits=5, per=2):
    ts = []
    for _ in range(visits):
        inner = []
        for _ in range(per):
            t0 = time.perf_counter()
            fn()
            inner.append((time.perf_counter() - t0) * 1e3)
        ts.append(min(inner))
    return min(ts)


def run(label, dt, b, hq, hkv, nq, kv, d, causal, check):
    torch.manual_seed(0)
    q = torch.randn(b, hq, nq, d, dtype=dt)
    k = torch.randn(b, hkv, kv, d, dtype=dt)
    v = torch.randn(b, hkv, kv, d, dtype=dt)
    s = 1.0 / (d ** 0.5)
    fast = _fa._fast_applies(q, k, v, None, 0.0)
    md = None
    if check:
        r = ref(q, k, v, s, causal, torch.float64 if check == "f64" else torch.float32)
        o = flag_gems.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=s)
        md = float((o.double() - r.double()).abs().max())
    o = flag_gems.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=s)
    assert torch.isfinite(o.float()).all()
    t = timeit(lambda: flag_gems.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=s))
    print(json.dumps({"case": label, "spacemit_fa": bool(fast), "ms": round(t, 3),
                      "maxdiff": None if md is None else "%.2e" % md}), flush=True)


def main():
    sec = os.environ.get("W25_SEC", "main")
    if sec == "main":
        # the real Qwen3-0.6B prefill geometry: 16 q heads over 8 kv heads
        run("qwen06 g2 q1024 kv1024 d128 causal", torch.float16, 1, 16, 8, 1024, 1024, 128, True, "f32")
        run("qwen06 g2 q512 kv512 d128 causal", torch.float16, 1, 16, 8, 512, 512, 128, True, "f64")
        run("qwen06 g2 q256 kv256 d128 causal", torch.float16, 1, 16, 8, 256, 256, 128, True, "f64")
        # article control: one head
        run("1x1 q1024 kv1024 d128 causal", torch.float16, 1, 1, 1, 1024, 1024, 128, True, None)
        run("1x1 q1024 kv1024 d64 causal", torch.float16, 1, 1, 1, 1024, 1024, 64, True, None)
        run("1x1 q1024 kv1024 d64 plain", torch.float16, 1, 1, 1, 1024, 1024, 64, False, None)
    else:
        # tile sweep on the main shape (BLOCK_M >= BLOCK_N is a kernel assert)
        for bm, bn in ((128, 128), (64, 64), (128, 64), (64, 32)):
            os.environ["FLAGGEMS_SPACEMIT_ATTN_BM"] = str(bm)
            os.environ["FLAGGEMS_SPACEMIT_ATTN_BN"] = str(bn)
            run("qwen06 causal bm%d bn%d" % (bm, bn), torch.float16, 1, 16, 8, 1024, 1024, 128, True, None)
    print(json.dumps({"load": [round(x, 2) for x in os.getloadavg()]}))


if __name__ == "__main__":
    main()
