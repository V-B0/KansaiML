"""The tokenizer, on small hand-built vocabularies where the right answer
can be worked out by hand: merge priority, byte-level round trips of any
text, special-token parsing, SentencePiece-style space handling and
byte fallback, the \\p{L}/\\p{N} regex translation, and streaming
detokenization across multi-byte characters."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.llm.tokenizer import Tokenizer, TokenStream, _B2U, apply_chat_template, translate_regex

import re

# ---------------------------------------------------------------- byte-level BPE

byte_chars = [_B2U[b] for b in range(256)]
vocab = {c: i for i, c in enumerate(byte_chars)}
SP = _B2U[ord(" ")]    # "Ġ"
merges = ["l l", "e l", "h e", "he ll", "hell o", f"{SP} w", f"{SP}w o"]   # ranks 0..6
for m in merges:
    a, b = m.split(" ")
    vocab.setdefault(a + b, len(vocab))
spec = {
    "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    "added_tokens": [{"id": len(vocab), "content": "<|im_start|>", "special": True},
                     {"id": len(vocab) + 1, "content": "<|im_end|>", "special": True}],
    "normalizer": None,
    "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
    "decoder": {"type": "ByteLevel"},
    "post_processor": None,
}
tok = Tokenizer(spec)
toks = lambda ids: [tok.id_to_token[i] for i in ids]

# "hello": (l,l) has rank 0 so it merges before (e,l); then h+e, he+ll, hell+o
assert toks(tok.encode("hello")) == ["hello"], toks(tok.encode("hello"))
# merge PRIORITY, not left-to-right greed: "hell" -> l+l first (rank 0), then he, then he+ll
assert toks(tok.encode("hell")) == ["hell"]
# "ell": e+l (rank 1) would be possible, but l+l (rank 0) wins -> e, ll
assert toks(tok.encode("ell")) == ["e", "ll"], toks(tok.encode("ell"))
assert toks(tok.encode(" wo")) == [f"{SP}wo"]
print("BPE merges apply in rank order: OK")

texts = ["Hello, world!", "  leading and   multiple   spaces ", "line1\nline2\r\n\n\ttabbed", "日本語のテキスト",
         "emoji 😀🎉 and accents: café ñ ü", "numbers 12345 and 3.14", "It's we'll they'd I'm", "", " ", "\n", "mixed 한국어 العربية"]
for t in texts:
    assert tok.decode(tok.encode(t)) == t, repr(t)
print("byte-level encode/decode round-trips arbitrary text (CJK, emoji, accents, control chars, empty): OK")

ids = tok.encode("<|im_start|>hello<|im_end|>")
assert toks(ids) == ["<|im_start|>", "hello", "<|im_end|>"]
plain = tok.encode("<|im_start|>", parse_special=False)
assert len(plain) == len("<|im_start|>") and all(tok.id_to_token[i] in vocab for i in plain)
assert tok.decode(ids) == "<|im_start|>hello<|im_end|>" and tok.decode(ids, skip_special_tokens=True) == "hello"
print("special tokens: parsed atomically, optional, skippable on decode: OK")

# pre-tokenization splits exactly where the declared regex says
pre = tok._pre
assert pre("Hello, world! It's 2024") == [
    "".join(_B2U[b] for b in p.encode()) for p in ["Hello", ",", " world", "!", " It", "'s", " ", "2", "0", "2", "4"]]
rx = re.compile(translate_regex(r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"))
assert rx.findall("ab12345 ünï 日本") == ["ab", "123", "45", " ünï", " 日本"]
assert re.compile(translate_regex(r"[\p{L}\p{N}]+")).findall("a1 ½ é_") == ["a1", "½", "é"]
print("\\p{L} / \\p{N} translation (incl. negated and positive classes, non-ASCII): OK")

# ---------------------------------------------------------------- SentencePiece-style (Llama-2 / TinyLlama)

sp_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
for b in range(256):
    sp_vocab[f"<0x{b:02X}>"] = 3 + b
for ch in "▁helo wrd":
    sp_vocab.setdefault(ch, len(sp_vocab))
sp_merges = ["▁ h", "e l", "l l", "▁h el", "▁hel l", "▁hell o", "▁ w", "o r", "▁w or", "l d"]
for m in sp_merges:
    a, b = m.split(" ")
    sp_vocab.setdefault(a + b, len(sp_vocab))
sp_spec = {
    "model": {"type": "BPE", "vocab": sp_vocab, "merges": sp_merges, "byte_fallback": True, "unk_token": "<unk>"},
    "added_tokens": [{"id": 0, "content": "<unk>", "special": True}, {"id": 1, "content": "<s>", "special": True},
                     {"id": 2, "content": "</s>", "special": True}],
    "normalizer": {"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"},
                                                        {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
    "pre_tokenizer": None,
    "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                                                 {"type": "ByteFallback"}, {"type": "Fuse"},
                                                 {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
    "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                                                                {"Sequence": {"id": "A", "type_id": 0}}],
                       "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}},
}
sp = Tokenizer(sp_spec, {"bos_token": "<s>", "eos_token": "</s>"})
sptoks = lambda ids: [sp.id_to_token[i] for i in ids]
assert sptoks(sp.encode("hello")) == ["<s>", "▁hello"], sptoks(sp.encode("hello"))
# worked by hand: ▁ h e l l o ▁ w o r l d -> ▁h, el (ranks 0,1) ... -> ▁hello | ▁w, or -> ▁wor | l d -> ld
assert sptoks(sp.encode("hello world", add_special_tokens=False)) == ["▁hello", "▁wor", "ld"]
assert sp.bos_id == 1 and sp.eos_id == 2
for t in ["hello world", "hello  world", "héllo 日本 😀", "a\nb", "x", "  lead", "trail  "]:
    assert sp.decode(sp.encode(t, add_special_tokens=False)) == t, repr(t)
# characters outside the vocabulary become byte-fallback tokens, one per UTF-8 byte
assert sptoks(sp.encode("é", add_special_tokens=False)) == ["▁", "<0xC3>", "<0xA9>"]
print("SentencePiece-style: space handling, BOS from the post-processor, byte fallback, round trip: OK")

# ---------------------------------------------------------------- streaming across a split character

stream = TokenStream(tok)
emoji = tok.encode("a😀b")
pieces = [stream.push(i) for i in emoji]
assert "".join(pieces) + stream.flush() == "a😀b"
assert "�" not in "".join(pieces)
assert any(p == "" for p in pieces), "a 4-byte character spans several byte tokens, so some pushes must emit nothing"
print("streaming detokenizer holds back partial UTF-8 and never emits a replacement char mid-character: OK")

# ---------------------------------------------------------------- chat templates

msgs = [{"role": "user", "content": "Hi"}]
assert apply_chat_template(msgs, "chatml") == (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
assert apply_chat_template([{"role": "system", "content": "S"}] + msgs, "zephyr") == "<|system|>\nS</s>\n<|user|>\nHi</s>\n<|assistant|>\n"
print("chat templates: OK")
print("\nTokenizer test passed.")
