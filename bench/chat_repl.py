"""Interactive Qwen3-0.6B chat on K3 (TileLang RISC-V / IME2 bridge).

ChatML template, streaming output, multi-turn history (re-prefill each turn).
Commands: /reset, /quit, /stats
"""
import sys
import time
import re

sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
import qwen_cli as q  # loads model + bridge once

MAXT = q.MAXT
EOS = {151645, 151643}
SPECIAL = {"<|im_start|>": 151644, "<|im_end|>": 151645}


def enc(text):
    ids = []
    pos = 0
    pat = re.compile("|".join(re.escape(k) for k in SPECIAL))
    for m in pat.finditer(text):
        if m.start() > pos:
            ids += q.bpe.encode(text[pos:m.start()])
        ids.append(SPECIAL[m.group(0)])
        pos = m.end()
    if pos < len(text):
        ids += q.bpe.encode(text[pos:])
    return ids


def build(messages):
    s = ""
    for role, msg in messages:
        s += f"<|im_start|>{role}\n{msg}<|im_end|>\n"
    s += "<|im_start|>assistant\n"
    return s


def generate(ids, ngen, temp, topk, topp):
    q.KC[:] = 0
    q.VC[:] = 0
    for pos, t in enumerate(ids):
        q.xv[:] = q.embed(t)
        if q.lib.qwen_graph_fwd(q.arr, pos, MAXT) != 0:
            raise RuntimeError("prefill failed")
    out = []
    text = ""
    t0 = time.perf_counter()
    for i in range(ngen):
        cur = q.sample(q.logits[:q.VOCAB], temp, topk, topp)
        if cur in EOS:
            break
        out.append(cur)
        full = q.bpe.decode(out)
        delta = full[len(text):] if full.startswith(text) else full
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            text = full
        q.xv[:] = q.embed(cur)
        if q.lib.qwen_graph_fwd(q.arr, len(ids) + i, MAXT) != 0:
            break
    dt = time.perf_counter() - t0
    n = max(1, len(out))
    print(f"\n[ {n} tok, {dt/n*1e3:.1f} ms/tok, {n/dt:.1f} tok/s ]")
    return text


def main():
    sysmsg = "You are a helpful assistant. /no_think"
    messages = [("system", sysmsg)]
    max_ctx = MAXT - 220
    print("Qwen3-0.6B on K3 / TileLang RISC-V (IME2). /reset /quit /stats")
    while True:
        try:
            user = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit", "exit", "quit"):
            break
        if user == "/reset":
            messages = [("system", sysmsg)]
            print("(已重置)")
            continue
        if user == "/stats":
            print(f"history turns={len(messages)-1}, MAXT={MAXT}")
            continue
        messages.append(("user", user))
        ids = enc(build(messages))
        while len(ids) > max_ctx and len(messages) > 2:
            # drop oldest user/assistant pair
            messages = [messages[0]] + messages[3:]
            ids = enc(build(messages))
        print("助手> ", end="", flush=True)
        try:
            reply = generate(ids, 256, 0.7, 40, 0.9)
        except Exception as e:
            print(f"\n[错误] {type(e).__name__}: {e}")
            messages.pop()
            continue
        messages.append(("assistant", reply.strip()))


if __name__ == "__main__":
    main()
