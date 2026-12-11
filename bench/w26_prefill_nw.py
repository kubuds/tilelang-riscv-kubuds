"""Wave 26: prefill block-mode worker-count A/B (8 vs 4 workers).

Loads Qwen3-0.6B once through qwen_prefill_cli, then prefills a 1024-token
prompt with qwen_prefill_set_nw(8), (4), (8) and compares the logits. The
library knob TL_PREFILL_NW=4 (set_nw(4)) forces block mode onto one 4-core
stream: 16-token blocks round-robin over 4 workers; 8 keeps the two-stream
default from wave 19. Measured warm, same process, tlrun, load 3.3: TTFT
963.7/1604.1/950.3 ms, qkv 248.6/431.4/246.9, FFN 507.8/976.9/507.3; maxdiff
0.0 both across schedules and against the repeated 8-worker run.
"""
import ctypes, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import qwen_prefill_cli as q

text = ("The history of computing is a long story of ideas that became machines. "
        "Early calculators gave way to programmable computers, then to networks, "
        "then to the small devices we carry today. ") * 60
ids = q.bpe.encode(text)[:1024]
q.lib.qwen_prefill_set_nw.argtypes = [ctypes.c_int]
runs = []
for nw in (8, 4, 8):
    q.lib.qwen_prefill_set_nw(nw)
    f, t = q.prefill_new(ids)
    runs.append((nw, f, t, q.logits[:q.VOCAB].copy(), dict(q.LAST)))
    print("nw", nw, "first", f, "ms", round(t * 1e3, 1),
          "qkv", round(q.LAST["qkv_ms"], 1), "ffn", round(q.LAST["ffn_ms"], 1))
print("maxdiff nw8_vs_nw4", np.abs(runs[0][3] - runs[1][3]).max())
print("maxdiff nw8_repeat", np.abs(runs[0][3] - runs[2][3]).max())
