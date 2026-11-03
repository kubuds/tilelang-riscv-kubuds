"""Interactive DeepSeek-R1-Distill-Qwen-7B chat on the TileLang/IME2 single-launch graph.

Raw 用户/助手 format, streaming, greedy or top-k sampling.
Commands: /reset /quit /stats
"""
import sys
import time

sys.path.insert(0, "/work/mahiru/src/tl/tilelang-0.1.15/bench")
import numpy as np
import ds7b_cli as d  # loads 4.29 GB Q4_0 model + repack (~1-2 min)

EOS = {151645, 151643, 151646}


def sample(lg, temp, topk):
    if temp <= 1e-6:
        return int(np.argmax(lg))
    l = lg / np.float32(temp)
    k = min(max(topk, 1), l.size)
    order = np.argpartition(l, -k)[-k:]
    p = np.exp(l[order] - l[order].max())
    p /= p.sum()
    return int(np.random.choice(order, p=p))


def generate(ids, ngen=256, temp=0.0, topk=1):
    d.KC[:] = 0
    d.VC[:] = 0
    for pos, t in enumerate(ids):
        d.xv[:] = d.embed(t)
        if d.lib7.ds7b_graph_fwd(d.arr, pos, d.MAXT) != 0:
            raise RuntimeError("prefill failed")
    out = []
    text = ""
    t0 = time.perf_counter()
    for i in range(ngen):
        cur = sample(d.logits[:d.VOCAB], temp, topk)
        if cur in EOS:
            break
        out.append(cur)
        full = d.bpe.decode(out)
        cut = full.find("\n用户")
        if cut < 0:
            cut = full.find("\n助手")
        stopped = cut >= 0
        if stopped:
            full = full[:cut]
        delta = full[len(text):] if full.startswith(text) else full
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            text = full
        if stopped:
            break
        d.xv[:] = d.embed(cur)
        if d.lib7.ds7b_graph_fwd(d.arr, len(ids) + i, d.MAXT) != 0:
            break
    dt = time.perf_counter() - t0
    n = max(1, len(out))
    print(f"\n[ {n} tok, {dt/n*1e3:.1f} ms/tok, {n/dt:.1f} tok/s ]")
    return text


def main():
    history = ""
    print("DeepSeek-R1-Distill-Qwen-7B on K3 / TileLang IME2 (Q4_0). /reset /quit /stats")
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
            history = ""
            print("(已重置)")
            continue
        if user == "/stats":
            print(f"history chars={len(history)}, MAXT={d.MAXT}")
            continue
        prompt = history + f"用户：{user}\n助手："
        ids = d.bpe.encode(prompt)
        if len(ids) > d.MAXT - 200:
            history = ""
            prompt = f"用户：{user}\n助手："
            ids = d.bpe.encode(prompt)
        print("助手> ", end="", flush=True)
        try:
            reply = generate(ids, 256, 0.0, 1)
        except Exception as e:
            print(f"\n[错误] {type(e).__name__}: {e}")
            continue
        history += f"用户：{user}\n助手：{reply.strip()}\n"
        if len(history) > 1200:
            history = history[-1200:]


if __name__ == "__main__":
    main()
