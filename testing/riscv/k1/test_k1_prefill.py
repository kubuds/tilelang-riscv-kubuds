"""K1 prefill path comparison: batched MR=8 vs per-token (nobatch).

    OMP_NUM_THREADS=8 python testing/riscv/k1/test_k1_prefill.py \
        ~/models/qwen3-0.6b-q8.bin ~/models/tokenizer.json 3 16,32,69,128

The engine picks the prefill path at construction time from
targets.RISCV_PREFILL_POLICY (K1 is ``nobatch``: measured 1.5-1.6x faster
than the batched path there), and TL_PREFILL=batch|nobatch overrides it.
TL_NO_BATCH=1 still forces the per-token path and is kept because older
scripts set it.

Both are timed on prefixes of the same 69-token prompt, and the first token
each run produces is printed so the two paths can be checked for agreement
(``first_ids`` should be a single value).

Runs one configuration per process (set TL_PREFILL in the environment before
starting the interpreter) to keep the two Engine instances from sharing RAM.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from tilelang.riscv.llm.engine import Engine, load_tokenizer

PROMPT = (
    "Explain how a RISC-V vector processor executes a matrix multiply, "
    "covering register blocking, cache behaviour, vector length and why "
    "the number of lanes changes performance on an embedded board. "
    "Then describe how a quantised language model reads its weights "
    "during decoding and why memory bandwidth, not compute, limits "
    "the tokens per second. Finally, list two risks."
)


def main() -> int:
    blob = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/models/qwen3-0.6b-q8.bin")
    tok_path = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        "~/models/tokenizer.json")
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    lens = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else []

    tok = load_tokenizer(tok_path)
    # two copies so the length sweep can go past one prompt (the 69-token case
    # is a prefix of the same id list, keeping the numbers comparable)
    ids = tok.encode(PROMPT + " " + PROMPT).ids
    lens = [n for n in lens if n <= len(ids)] or [69]
    t0 = time.time()
    eng = Engine(blob, maxseq=512)
    build_s = time.time() - t0
    cfg = "batch" if eng.pref_plans else "nobatch"
    print(f"[{cfg}] prompt={len(ids)} tok, plans={sorted(eng.pref_plans)}, "
          f"MR={eng.MR}, build={build_s:.1f}s", flush=True)

    for n in lens:
        rows = []
        for r in range(repeats):
            t1 = time.time()
            out, _ = eng.generate(ids[:n], 1, eos=())
            total = time.time() - t1
            pre_ms = eng.last_prefill_s * 1e3
            rows.append((pre_ms, out[0], total * 1e3))
            print(f"[{cfg}] n={n} run {r + 1}: prefill {pre_ms:.0f} ms "
                  f"({pre_ms / n:.0f} ms/prompt-token) "
                  f"first_id={out[0]} total={total * 1e3:.0f} ms", flush=True)
        pre = np.array([x[0] for x in rows])
        print(f"[{cfg}] SUMMARY n={n} prefill_ms min={pre.min():.0f} "
              f"median={np.median(pre):.0f} max={pre.max():.0f} "
              f"ms_per_token={np.median(pre) / n:.1f} "
              f"tok_per_s={1e3 * n / np.median(pre):.2f} "
              f"first_ids={sorted({x[1] for x in rows})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
