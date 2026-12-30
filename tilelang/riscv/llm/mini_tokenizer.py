"""Dependency-free BPE encode/decode for Qwen3 tokenizer.json.

Why this exists
---------------
``tilelang/riscv/llm/engine.py`` takes token ids; the convenience wrapper
``tools/riscv_llm/run_model.py`` turns text into ids with the Rust
``tokenizers`` library.  That library has no wheel for riscv64, and the K1
board has neither Rust nor a Python wheel for it, so the end-to-end LLM check
on K1 would otherwise need a manual tokenizer step.

This module reads the same ``tokenizer.json`` with nothing but the standard
library and implements the two parts the harness needs:

* ``decode`` -- exact for any id list (vocab lookup + GPT-2 byte-level table);
* ``encode`` -- exact for ASCII prompts (Qwen3's pre-tokenizer regex is
  reproduced with ASCII character classes; non-ASCII text may split
  differently, so use a real tokenizer for production prompts).

Verified against ``tokenizers.Tokenizer.from_file`` on the prompts used by
the K1 harness (see testing/riscv/k1/test_mini_tokenizer.py).
"""

from __future__ import annotations

import json
import re


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-to-char table (id -> printable unicode char)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Encoding:
    """Minimal stand-in for ``tokenizers.Encoding`` (only ``ids`` is used)."""

    __slots__ = ("ids",)

    def __init__(self, ids: list[int]):
        self.ids = ids

    def __eq__(self, other) -> bool:
        if isinstance(other, Encoding):
            return self.ids == other.ids
        return self.ids == other

    def __iter__(self):
        return iter(self.ids)

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"Encoding(ids={self.ids!r})"


class MiniTokenizer:
    """Just enough of the ``tokenizers`` API for this repository's harness."""

    # ASCII-only approximation of the Qwen2/Qwen3 pre-tokenizer regex
    # (\p{L} -> A-Za-z, \p{N} -> 0-9).
    _SPLIT = re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\nA-Za-z0-9]?[A-Za-z]+"
        r"|[0-9]"
        r"| ?[^\sA-Za-z0-9]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        model = data["model"]
        self.vocab: dict[str, int] = model["vocab"]
        self.id_to_token: dict[int, str] = {i: t for t, i in self.vocab.items()}
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(model["merges"]):
            if isinstance(pair, str):
                a, b = pair.split(" ")
            else:
                a, b = pair
            self.ranks[(a, b)] = rank
        self.added: dict[str, int] = {t["content"]: t["id"] for t in data.get("added_tokens", [])}
        for tok, tid in self.added.items():
            self.id_to_token.setdefault(tid, tok)
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {c: b for b, c in self.byte_encoder.items()}
        # Longest special token first so "<|im_start|>" wins over "<|";
        special = sorted(self.added, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in special) + ")") if special else None

    # -- helpers ---------------------------------------------------------
    def _bpe(self, piece: str) -> list[str]:
        word = list(piece)
        if len(word) == 1:
            return word
        while True:
            best = None
            best_rank = None
            for i in range(len(word) - 1):
                rank = self.ranks.get((word[i], word[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = i, rank
            if best is None:
                return word
            word[best : best + 2] = [word[best] + word[best + 1]]

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._SPLIT.findall(text):
            encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self.vocab.get(tok)
                if tid is None:
                    # Byte-level token not in vocab: fall back to per-byte ids.
                    for ch in tok:
                        b = self.byte_decoder.get(ch)
                        if b is not None:
                            tid_b = self.vocab.get(self.byte_encoder[b])
                            if tid_b is not None:
                                ids.append(tid_b)
                    continue
                ids.append(tid)
        return ids

    # -- public API ------------------------------------------------------
    def encode(self, text: str) -> "Encoding":
        """Return an ``Encoding``-like object with ``.ids``.

        Mirrors ``tokenizers.Tokenizer.encode`` so callers (``run_model.py``)
        need no branch between the Rust tokenizer and this fallback.
        """
        if self._special_re is None:
            return Encoding(self._encode_plain(text))
        ids: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
            else:
                ids.extend(self._encode_plain(part))
        return Encoding(ids)

    def decode(self, ids: list[int], keep_special: bool = False) -> str:
        """Decode ids to text; special tokens are dropped by default, matching
        ``tokenizers.Tokenizer.decode(skip_special_tokens=True)``."""
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            tok = self.id_to_token.get(tid, "")
            if tok in self.added:
                flush()
                if keep_special:
                    out.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is None:
                    flush()
                    out.append(ch)
                else:
                    buf.append(b)
        flush()
        return "".join(out)
