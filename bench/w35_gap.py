import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_prefill_cli as q
n = int(sys.argv[1]); steps = int(sys.argv[2])
text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
ids = q.bpe.encode(text)[:n]
q.set_attn(1)
first, t = q.prefill_new(ids)
cur = first
print("lib", os.path.basename(q.lib._name), "N", n, "first", first, "prefill_ms", round(t*1e3, 1))
for i in range(steps):
    lg = q.logits[:q.VOCAB]
    w = np.argpartition(lg, -2)[-2:]
    w = w[np.argsort(lg[w])[::-1]]
    gap = float(lg[w[0]] - lg[w[1]])
    nxt = int(w[0])
    print("step", i, "pos", n + i, "id", cur, "top", int(w[0]), int(w[1]), "gap", round(gap, 4))
    q.xv[:] = q.embed(cur)
    assert q.lib.qwen_graph_fwd(q.arr, n + i, q.MAXT) == 0
    cur = int(np.argmax(q.logits[:q.VOCAB]))
