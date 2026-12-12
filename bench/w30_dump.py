"""Wave 30: prefill logits dump + phase timing for one library build.
Loads Qwen3-0.6B once, prefills N=128/256/512/1024 twice each, saves logits.
Usage: QWEN_LIB=<lib> python3 w30_dump.py <tag>
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import qwen_prefill_cli as q

tag = sys.argv[1]
ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "128,256,512,1024").split(",")]
text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
all_ids = q.bpe.encode(text)
print("lib", q.lib._name, "load", os.getloadavg()[0])
for rep in range(2):
    for n in ns:
        f, t = q.prefill_new(all_ids[:n])
        if rep == 0:
            np.save(f"/work/mahiru/tl-campaign/work/w30_{tag}_logits_{n}.npy", q.logits[:q.VOCAB].copy())
        fb = q.LAST.get("fb"); qb = q.LAST.get("qb")
        print(f"{tag} rep{rep} N={n:4d} {t*1e3:8.1f} ms first {f} qkv {q.LAST['qkv_ms']:6.1f} "
              f"attn {q.LAST['attn_ms']:6.1f} ffn {q.LAST['ffn_ms']:6.1f}")
        if rep == 0 and qb: print("  qkv split " + " ".join(f"{x:.1f}" for x in qb))
        if rep == 0 and fb: print("  ffn split " + " ".join(f"{x:.1f}" for x in fb))
