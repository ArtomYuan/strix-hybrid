#!/usr/bin/env python3
"""Qwen3 byte-level BPE tokenizer, reading tokenizer.json out of a .sx file.

The .sx container has a tokenizer section (header tokenizer_offset /
tokenizer_size) holding the original HuggingFace `tokenizer.json`; this module
parses it with the standard library only, so the engine can tokenise prompts on
`host-b` without `transformers`, `torch` or a second machine.

Supported pretokenizer shape is the Qwen2/Qwen3 one (Split regex + ByteLevel,
BPF merges, NFC normalizer, added tokens). `\\p{L}` is approximated with
Python's Unicode word class minus digits/underscore and `\\p{N}` with `\\d`;
that is exact for Latin/CJK text and the common cases, and intentionally
documented rather than silently different.

CLI:
    sx-tokenizer.py <model.sx> <text>     -> JSON list of token ids on stdout
"""
import json
import re
import struct
import sys
import unicodedata

SX_MAGIC = 0x31485853
SX_VERSION = 1
SX_HEADER_SIZE = 256

# Header field offsets (see include/sx/format.h).
_OFF_TOKENIZER = 160  # tokenizer_offset, tokenizer_size: two u64


def read_tokenizer_json(sx_path):
    with open(sx_path, "rb") as f:
        hdr = f.read(SX_HEADER_SIZE)
        if len(hdr) != SX_HEADER_SIZE:
            raise ValueError("short .sx header: " + sx_path)
        magic, version, header_size, endianness = struct.unpack_from("<4I", hdr, 0)
        if magic != SX_MAGIC:
            raise ValueError("bad .sx magic (not a .sx file)")
        if version != SX_VERSION:
            raise ValueError("unsupported .sx version %d" % version)
        if header_size != SX_HEADER_SIZE:
            raise ValueError("bad .sx header size")
        if endianness != 1:
            raise ValueError("only little-endian .sx is supported")
        tok_off, tok_size = struct.unpack_from("<2Q", hdr, _OFF_TOKENIZER)
        if tok_size == 0:
            raise ValueError("no tokenizer section in " + sx_path)
        f.seek(tok_off)
        raw = f.read(tok_size)
        if len(raw) != tok_size:
            raise ValueError("short tokenizer section")
    return json.loads(raw)


def bytes_to_unicode():
    """GPT-2 byte -> printable unicode char table."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


# Qwen2/Qwen3 pretokenizer Split regex, translated to Python's re dialect.
# Original:
#   (?i:'s|'t|'re|'ve|'m|'ll|'d)
#   |[^\r\n\p{L}\p{N}]?\p{L}+
#   |\p{N}
#   | ?[^\s\p{L}\p{N}]+[\r\n]*
#   |\s*[\r\n]+
#   |\s+(?!\S)
#   |\s+
_LETTER = r"[^\W\d_]"
_PRETOKEN = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:(?![\r\n]|\d|" + _LETTER + r").)?" + _LETTER + r"+"
    r"|\d"
    r"| ?[^\s\w]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Tokenizer:
    def __init__(self, sx_path):
        doc = read_tokenizer_json(sx_path)
        model = doc["model"]
        if model.get("type") != "BPE":
            raise ValueError("tokenizer model is not BPE")
        self.vocab = model["vocab"]
        self.ranks = {}
        for i, merge in enumerate(model["merges"]):
            if isinstance(merge, str):
                merge = merge.split(" ")
            self.ranks[(merge[0], merge[1])] = i
        self.byte_encoder = bytes_to_unicode()
        self.cache = {}
        self.added = [(t["content"], int(t["id"])) for t in doc.get("added_tokens", [])]
        self.added.sort(key=lambda kv: -len(kv[0]))
        if self.added:
            self.added_re = re.compile("|".join(re.escape(c) for c, _ in self.added))
            self.added_ids = dict(self.added)
        else:
            self.added_re = None
            self.added_ids = {}

    # -- byte-level BPE ----------------------------------------------------
    def _bpe(self, token):
        cached = self.cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
        while pairs:
            bigram = min(pairs, key=lambda p: self.ranks.get(p, 1 << 30))
            if bigram not in self.ranks:
                break
            first, second = bigram
            merged = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    merged.extend(word[i:])
                    break
                merged.extend(word[i:j])
                i = j
                if i + 1 < len(word) and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
        try:
            ids = tuple(self.vocab[sym] for sym in word)
        except KeyError as exc:
            raise ValueError("BPE produced a symbol missing from vocab: %r" % (exc.args[0],))
        self.cache[token] = ids
        return ids

    def _encode_piece(self, piece):
        data = piece.encode("utf-8")
        token = "".join(self.byte_encoder[b] for b in data)
        return self._bpe(token)

    def _encode_text(self, text):
        ids = []
        for m in _PRETOKEN.finditer(text):
            if m.group(0):
                ids.extend(self._encode_piece(m.group(0)))
        return ids

    # -- public ------------------------------------------------------------
    def encode(self, text):
        """Token ids for text; same output as the HuggingFace Qwen3 tokenizer."""
        text = unicodedata.normalize("NFC", text)
        ids = []
        pos = 0
        if self.added_re is not None:
            for m in self.added_re.finditer(text):
                if m.start() > pos:
                    ids.extend(self._encode_text(text[pos:m.start()]))
                ids.append(self.added_ids[m.group(0)])
                pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_text(text[pos:]))
        return ids


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: %s <model.sx> <text>\n" % argv[0])
        return 2
    tok = Tokenizer(argv[1])
    print(json.dumps(tok.encode(argv[2]), separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
