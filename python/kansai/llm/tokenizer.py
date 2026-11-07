"""A BPE tokenizer that reads Hugging Face `tokenizer.json` -- no
`tokenizers`, `sentencepiece` or `regex` packages needed.

Two families, both driven entirely by what the JSON declares:

  * byte-level BPE (GPT-2 / Qwen / Llama-3): the text is split by the
    declared pre-tokenizer regex, each piece's UTF-8 bytes are mapped to
    printable characters, then merged by learned rank;
  * SentencePiece-style BPE (Llama-2 / TinyLlama / Mistral): spaces
    become "▁", the whole string is merged by rank, and characters
    outside the vocabulary fall back to the `<0xNN>` byte tokens.

Special / added tokens ("<|im_start|>", "</s>", ...) are matched in the
text first and never split.
"""

import heapq
import json
import os
import re
import sys
import unicodedata


# ---------------------------------------------------------------- unicode classes

_CLASS_CACHE = {}

# Code points of the Han script (Unicode's Scripts.txt), for \p{Han}: unicodedata has categories, not scripts.
_HAN = [(0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029),
        (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x16FE2, 0x16FE3),
        (0x16FF0, 0x16FF1), (0x20000, 0x2A6DF), (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1),
        (0x2CEB0, 0x2EBE0), (0x2EBF0, 0x2EE5D), (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF)]


def _unicode_class(prefix):
    """A regex character-class body (ranges) of every code point whose
    Unicode general category starts with `prefix` ("L", "N", ...). Built
    from the interpreter's own unicodedata tables, once per process --
    Python's `re` has no \\p{..} support."""
    if prefix in _CLASS_CACHE:
        return _CLASS_CACHE[prefix]
    if prefix == "Han":
        body = "".join(("\\U%08x" % a) if a == b else ("\\U%08x-\\U%08x" % (a, b)) for a, b in _HAN)
        _CLASS_CACHE[prefix] = body
        return body
    cat = unicodedata.category
    ranges, start = [], None
    for cp in range(0x110000):
        hit = cat(chr(cp)).startswith(prefix)
        if hit and start is None:
            start = cp
        elif not hit and start is not None:
            ranges.append((start, cp - 1))
            start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))

    def esc(cp):
        return "\\U%08x" % cp

    body = "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in ranges)
    _CLASS_CACHE[prefix] = body
    return body


_P_ESCAPE = re.compile(r"\\p\{([A-Za-z]+)\}")


def translate_regex(pattern):
    """Rewrite a Rust/PCRE-style pattern with \\p{L} / \\p{N} escapes into one Python's
    `re` understands. A bare \\p{X} becomes a class; inside a character class the
    class is rewritten as an alternation (positive: `[abc\\p{L}]` -> `(?:[abc]|\\p{L})`;
    negated: `[^abc\\p{L}]` -> `(?:(?!\\p{L})[^abc])`)."""
    out, i, n = [], 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "\\" and i + 1 < n:
            m = _P_ESCAPE.match(pattern, i)
            if m:
                out.append("[" + _unicode_class(m.group(1)) + "]")
                i = m.end()
            else:
                out.append(pattern[i:i + 2])
                i += 2
            continue
        if c == "[":
            j = i + 1
            negated = j < n and pattern[j] == "^"
            if negated:
                j += 1
            plain, props = [], []
            first = True
            while j < n and (pattern[j] != "]" or first):
                first = False
                if pattern[j] == "\\" and j + 1 < n:
                    m = _P_ESCAPE.match(pattern, j)
                    if m:
                        props.append(m.group(1))
                        j = m.end()
                        continue
                    plain.append(pattern[j:j + 2])
                    j += 2
                else:
                    plain.append(pattern[j])
                    j += 1
            body = "".join(plain)
            pclasses = ["[" + _unicode_class(p) + "]" for p in props]
            if not props:
                out.append(("[^" if negated else "[") + body + "]")
            elif negated:
                lookaheads = "".join(f"(?!{pc})" for pc in pclasses)
                out.append("(?:" + lookaheads + ("[^" + body + "]" if body else "[\\s\\S]") + ")")
            else:
                alts = ([("[" + body + "]")] if body else []) + pclasses
                out.append("(?:" + "|".join(alts) + ")")
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


# ---------------------------------------------------------------- byte-level alphabet

def _bytes_to_unicode():
    """GPT-2's reversible byte -> printable-character map."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


# ---------------------------------------------------------------- tokenizer

_QWEN2_RE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_LLAMA3_RE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_GPT2_RE = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
# Kimi K2 (tiktoken): Han runs alone; letters split at case changes, never inside a Han run.
_K2_UP = r"(?:(?!\p{Han})[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}])"
_K2_LO = r"(?:(?!\p{Han})[\p{Ll}\p{Lm}\p{Lo}\p{M}])"
_KIMI_K2_RE = (r"\p{Han}+|[^\r\n\p{L}\p{N}]?" + _K2_UP + "*" + _K2_LO + r"+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?"
               + _K2_UP + "+" + _K2_LO + r"*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# tokenizer.ggml.pre values -> the split pattern llama.cpp uses for them
_GGUF_PRE_REGEX = {"qwen2": _QWEN2_RE, "qwen35": _QWEN2_RE, "llama-bpe": _LLAMA3_RE, "llama3": _LLAMA3_RE,
                   "gpt-2": _GPT2_RE, "default": _GPT2_RE, "kimi-k2": _KIMI_K2_RE}


class Tokenizer:
    def __init__(self, spec, config=None):
        model = spec["model"]
        if model["type"] != "BPE":
            raise NotImplementedError(f"tokenizer model type {model['type']!r}: only BPE is supported")
        self.vocab = dict(model["vocab"])
        merges = model["merges"]
        self.ranks = {}
        for r, m in enumerate(merges):
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            self.ranks[(a, b)] = r
        self.byte_fallback = bool(model.get("byte_fallback", False))
        self.ignore_merges = bool(model.get("ignore_merges", False))
        self.unk_token = model.get("unk_token")
        self.added = {}
        self.special_ids = set()
        for t in spec.get("added_tokens", []):
            self.vocab[t["content"]] = t["id"]
            self.added[t["content"]] = t["id"]
            if t.get("special"):
                self.special_ids.add(t["id"])
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.vocab_size = max(self.id_to_token) + 1

        self._normalizer = self._build_normalizer(spec.get("normalizer"))
        self._pre = self._build_pre(spec.get("pre_tokenizer"))
        self._decoder = spec.get("decoder")
        self._byte_level = self._uses_byte_level(spec.get("pre_tokenizer")) or self._uses_byte_level(spec.get("decoder"))
        self._add_bos = None
        pp = spec.get("post_processor")
        self._bos_template = self._bos_from_post(pp)

        self._cache = {}
        if self.added:
            alts = sorted(self.added, key=len, reverse=True)
            self._added_re = re.compile("(" + "|".join(re.escape(a) for a in alts) + ")")
        else:
            self._added_re = None

        cfg = config or {}
        self.bos_token = self._tok_name(cfg.get("bos_token"))
        self.eos_token = self._tok_name(cfg.get("eos_token"))
        self.chat_template = cfg.get("chat_template")
        self.bos_id = self.vocab.get(self.bos_token) if self.bos_token else None
        self.eos_id = self.vocab.get(self.eos_token) if self.eos_token else None

    @staticmethod
    def _tok_name(t):
        if isinstance(t, dict):
            return t.get("content")
        return t

    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, "tokenizer.json"), encoding="utf-8") as f:
            spec = json.load(f)
        cfg = {}
        p = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                cfg = json.load(f)
        ct = os.path.join(path, "chat_template.jinja")
        if "chat_template" not in cfg and os.path.exists(ct):
            with open(ct, encoding="utf-8") as f:
                cfg["chat_template"] = f.read()
        return cls(spec, cfg)

    @classmethod
    def from_gguf(cls, gguf):
        """The tokenizer embedded in a GGUF file (byte-level BPE models: Qwen, Llama-3, GPT-2 family)."""
        md = gguf.metadata if hasattr(gguf, "metadata") else gguf
        kind = md.get("tokenizer.ggml.model")
        if kind != "gpt2":
            raise NotImplementedError(f"GGUF tokenizer model {kind!r} is not supported (only byte-level BPE, 'gpt2')")
        pre = md.get("tokenizer.ggml.pre", "default")
        regex = _GGUF_PRE_REGEX.get(pre)
        if regex is None:
            raise NotImplementedError(f"GGUF pre-tokenizer {pre!r} is not supported")
        tokens = md["tokenizer.ggml.tokens"]
        types = md.get("tokenizer.ggml.token_type", [1] * len(tokens))
        added = [{"id": i, "content": t, "special": ty == 3} for i, (t, ty) in enumerate(zip(tokens, types)) if ty in (3, 4)]
        spec = {
            "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(tokens)}, "merges": md["tokenizer.ggml.merges"]},
            "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
            "decoder": {"type": "ByteLevel"}, "post_processor": None}
        def name(key):
            i = md.get(key)
            return tokens[i] if i is not None and i < len(tokens) else None
        cfg = {"bos_token": name("tokenizer.ggml.bos_token_id"), "eos_token": name("tokenizer.ggml.eos_token_id"),
               "chat_template": md.get("tokenizer.chat_template")}
        return cls(spec, cfg)

    # -- construction helpers ---------------------------------------------

    @staticmethod
    def _uses_byte_level(node):
        if not node:
            return False
        if node.get("type") == "ByteLevel":
            return True
        return any(Tokenizer._uses_byte_level(c) for c in node.get("pretokenizers", node.get("decoders", [])))

    def _bos_from_post(self, pp):
        """The tokens a post-processor adds before a single sequence (e.g. Llama-2's <s>)."""
        if not pp:
            return []
        nodes = pp.get("processors", [pp])
        for n in nodes:
            if n.get("type") == "TemplateProcessing":
                out = []
                for item in n["single"]:
                    if "SpecialToken" in item:
                        out.append(item["SpecialToken"]["id"])
                    else:
                        break
                return out
        return []

    def _build_normalizer(self, node):
        if not node:
            return lambda s: s
        t = node["type"]
        if t == "Sequence":
            fs = [self._build_normalizer(n) for n in node["normalizers"]]
            def run(s):
                for f in fs:
                    s = f(s)
                return s
            return run
        if t == "Prepend":
            pre = node["prepend"]
            return lambda s: pre + s if s else s
        if t == "Replace":
            pat = node["pattern"]
            content = node["content"]
            if "String" in pat:
                return lambda s: s.replace(pat["String"], content)
            rx = re.compile(translate_regex(pat["Regex"]))
            return lambda s: rx.sub(content, s)
        if t in ("NFC", "NFD", "NFKC", "NFKD"):
            return lambda s: unicodedata.normalize(t, s)
        if t == "Lowercase":
            return lambda s: s.lower()
        if t == "Strip":
            left, right = node.get("strip_left", True), node.get("strip_right", True)
            return lambda s: (s.lstrip() if left else s) if not right else (s.strip() if left else s.rstrip())
        raise NotImplementedError(f"normalizer {t!r} is not supported")

    def _build_pre(self, node):
        """Returns a function text -> list of pieces."""
        if not node:
            return lambda s: [s]
        t = node["type"]
        if t == "Sequence":
            fs = [self._build_pre(n) for n in node["pretokenizers"]]
            def run(s):
                pieces = [s]
                for f in fs:
                    pieces = [q for p in pieces for q in f(p)]
                return pieces
            return run
        if t == "ByteLevel":
            add_prefix = node.get("add_prefix_space", False)
            use_regex = node.get("use_regex", True)
            gpt2 = re.compile(translate_regex(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"))
            def run(s):
                if add_prefix and not s.startswith(" "):
                    s = " " + s
                pieces = gpt2.findall(s) if use_regex else [s]
                return ["".join(_B2U[b] for b in p.encode("utf-8")) for p in pieces]
            return run
        if t == "Split":
            pat = node["pattern"]
            rx = re.compile(translate_regex(pat["Regex"]) if "Regex" in pat else re.escape(pat["String"]))
            behavior = node.get("behavior", "Isolated")
            invert = node.get("invert", False)
            if behavior != "Isolated" or invert:
                raise NotImplementedError(f"Split behavior {behavior!r} (invert={invert}) is not supported")
            def run(s):
                out, last = [], 0
                for m in rx.finditer(s):
                    if m.start() > last:
                        out.append(s[last:m.start()])
                    if m.end() > m.start():
                        out.append(m.group(0))
                    last = m.end()
                if last < len(s):
                    out.append(s[last:])
                return out
            return run
        if t == "Metaspace":
            rep = node.get("replacement", "▁")
            return lambda s: [s.replace(" ", rep)]
        raise NotImplementedError(f"pre_tokenizer {t!r} is not supported")

    # -- encoding ------------------------------------------------------------

    def _bpe(self, piece):
        """Merge the characters of `piece` by learned rank -> list of token strings."""
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        if self.ignore_merges and piece in self.vocab:
            out = [piece]
        else:
            out = self._merge(list(piece))
        if len(self._cache) < 200000:
            self._cache[piece] = out
        return out

    def _merge(self, syms):
        n = len(syms)
        if n < 2:
            return syms
        ranks = self.ranks
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None:
                heap.append((r, i, syms[i], syms[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, a, b = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j == -1 or not alive[j] or syms[i] != a or syms[j] != b:
                continue                       # stale entry
            syms[i] = a + b
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prev[nxt[j]] = i
            p = prev[i]
            if p != -1:
                rr = ranks.get((syms[p], syms[i]))
                if rr is not None:
                    heapq.heappush(heap, (rr, p, syms[p], syms[i]))
            k = nxt[i]
            if k != -1:
                rr = ranks.get((syms[i], syms[k]))
                if rr is not None:
                    heapq.heappush(heap, (rr, i, syms[i], syms[k]))
        return [syms[i] for i in range(n) if alive[i]]

    def _encode_plain(self, text):
        ids = []
        text = self._normalizer(text)
        if text == "":
            return ids
        for piece in self._pre(text):
            for tok in self._bpe(piece):
                tid = self.vocab.get(tok)
                if tid is not None:
                    ids.append(tid)
                elif self.byte_fallback:
                    for b in tok.encode("utf-8"):
                        ids.append(self.vocab[f"<0x{b:02X}>"])
                elif self.unk_token is not None and self.unk_token in self.vocab:
                    ids.append(self.vocab[self.unk_token])
                else:
                    raise ValueError(f"token {tok!r} is not in the vocabulary and there is no fallback")
        return ids

    def encode(self, text, add_special_tokens=True, parse_special=True):
        """Text -> token ids. `parse_special`: recognise added/special tokens
        like "<|im_start|>" in the text (otherwise they're tokenized as plain text)."""
        ids = []
        if add_special_tokens:
            ids.extend(self.vocab[t] for t in self._bos_template)
        if parse_special and self._added_re is not None:
            for k, seg in enumerate(self._added_re.split(text)):
                if k % 2 == 1:
                    ids.append(self.added[seg])
                elif seg:
                    ids.extend(self._encode_plain(seg))
        else:
            ids.extend(self._encode_plain(text))
        return ids

    # -- decoding ------------------------------------------------------------

    def decode(self, ids, skip_special_tokens=False):
        toks = []
        for i in ids:
            if skip_special_tokens and i in self.special_ids:
                continue
            toks.append(self.id_to_token[i])
        return self._decode_tokens(toks)

    def _decode_tokens(self, toks):
        if self._byte_level:
            out = bytearray()
            for t in toks:
                if t in self.added:
                    out.extend(t.encode("utf-8"))
                else:
                    out.extend(_U2B[ch] for ch in t if ch in _U2B)
            return out.decode("utf-8", errors="replace")
        # SentencePiece-style: <0xNN> byte tokens, "▁" is a space, strip one leading space
        out = bytearray()
        for t in toks:
            if t in self.added:
                out.extend(t.encode("utf-8"))
            elif len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                out.append(int(t[3:5], 16))
            else:
                out.extend(t.replace("▁", " ").encode("utf-8"))
        s = out.decode("utf-8", errors="replace")
        return s[1:] if s.startswith(" ") else s


class TokenStream:
    """Incremental detokenizer for streaming output. Decoding token by token
    can split a multi-byte character across tokens; this decodes the
    whole pending run and releases text only once it is complete."""

    def __init__(self, tok, skip_special_tokens=True):
        self.tok = tok
        self.skip = skip_special_tokens
        self.ids = []
        self.emitted = 0

    def push(self, token_id):
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, self.skip)
        if text.endswith("\ufffd"):
            return ""                      # an incomplete UTF-8 sequence: wait for more bytes
        new = text[self.emitted:]
        self.emitted = len(text)
        return new

    def flush(self):
        text = self.tok.decode(self.ids, self.skip)
        new = text[self.emitted:]
        self.emitted = len(text)
        return new


# ---------------------------------------------------------------- chat templates

def detect_chat_format(tok):
    t = tok.chat_template or ""
    if "<|im_start|>" in t:
        return "chatml"
    if "<|start_header_id|>" in t:
        return "llama3"
    if "<|user|>" in t:
        return "zephyr"
    if "[INST]" in t:
        return "llama2"
    return None


def apply_chat_template(messages, fmt, add_generation_prompt=True, bos=""):
    """Format [{"role": ..., "content": ...}] for the model family `fmt`
    ("chatml" -- Qwen, "zephyr" -- TinyLlama-Chat, "llama3", "llama2")."""
    out = []
    if fmt == "chatml":
        if not messages or messages[0]["role"] != "system":
            out.append("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n")
        for m in messages:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
    elif fmt == "zephyr":
        for m in messages:
            out.append(f"<|{m['role']}|>\n{m['content']}</s>\n")
        if add_generation_prompt:
            out.append("<|assistant|>\n")
    elif fmt == "llama3":
        out.append(bos)
        for m in messages:
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>")
        if add_generation_prompt:
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif fmt == "llama2":
        system = ""
        msgs = list(messages)
        if msgs and msgs[0]["role"] == "system":
            system = f"<<SYS>>\n{msgs[0]['content']}\n<</SYS>>\n\n"
            msgs = msgs[1:]
        for i in range(0, len(msgs), 2):
            u = msgs[i]["content"]
            if i == 0:
                u = system + u
            out.append(f"{bos}[INST] {u.strip()} [/INST]")
            if i + 1 < len(msgs):
                out.append(f" {msgs[i + 1]['content'].strip()} </s>")
    else:
        raise ValueError(f"unknown chat format {fmt!r}")
    return "".join(out)
