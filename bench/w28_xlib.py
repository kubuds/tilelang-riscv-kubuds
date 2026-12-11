import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import qwen_prefill_cli as q
n = int(sys.argv[1])
out = sys.argv[2]
text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
ids = q.bpe.encode(text)[:n]
f, t = q.prefill_new(ids)
np.save(out, q.logits[:q.VOCAB].copy())
np.save(out + ".xb.npy", q.xb[n - 1].copy())
print("lib", q.lib._name, "first", f, "ms", round(t * 1e3, 1))
