#!/usr/bin/env python3
"""Self-test for the pure-python Qwen3 tokenizer used on torch/rust-less boards.

The expected ids were produced by ``tokenizers.Tokenizer.from_file`` (Rust
0.23.1) on the same tokenizer.json; see the K1 porting report for the
cross-check transcript.  No third-party imports, so this runs on the board.

    python3 testing/riscv/k1/test_mini_tokenizer.py [path/to/tokenizer.json]
"""

from __future__ import annotations

import sys

from tilelang.riscv.llm.mini_tokenizer import MiniTokenizer

CASES = {
    "The capital of France is": [785, 6722, 315, 9625, 374],
    "Hello, world!": [9707, 11, 1879, 0],
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n": [
        151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198,
    ],
}


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/home/huawei/models/tokenizer.json"
    tok = MiniTokenizer(path)
    ok = True
    for text, want in CASES.items():
        got = tok.encode(text)
        dec = tok.decode(want)
        want_text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
        enc_ok = got == want
        dec_ok = dec == want_text
        ok &= enc_ok and dec_ok
        print(f"{'PASS' if enc_ok and dec_ok else 'FAIL'} encode/{len(want)}tok decode  {text[:40]!r}")
        if not enc_ok:
            print("   got ", got)
            print("   want", want)
        if not dec_ok:
            print("   got text ", repr(dec))
            print("   want text", repr(want_text))
    print("== RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
