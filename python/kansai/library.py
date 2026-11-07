"""A library: text kept in a `.hzip` so that a model can look things up instead of having to know them.

A `.hzip` holds the text, cut into short passages and compressed in small independent blocks, plus an inverted index
compressed the same way. `search` ranks passages by BM25 and decodes only the blocks it needs, through the budgeted
reader, so a lookup costs a few chunks whatever the library's size. Joining a document's passages gives back its exact
text. What a model gets from this is facts it was never trained on, at the cost of a lookup and of reading the passage;
nothing here changes its weights.

File layout (hyperzip kind "bytes"). Chunks, in order:
    passage blocks    u32 n | n x u32 byte lengths | UTF-8 text; `per_block` passages each (xz)
    index groups      a pair per group, in term order (zlib):
                      terms: u32 n | n x u32 document frequency | terms joined by newlines
                      postings: for each term, passage-id deltas (u32) as four byte planes, then tf (u8, capped at 255)
    documents         u32 n | n x u32 first passage | titles joined by newlines (zlib)
    lengths           u32 per passage: its indexed word count (zlib)
    manifest          JSON, always the last chunk

Building holds the whole index in RAM, so a corpus of many GB needs a merge step that isn't written yet.
"""

import bisect
import collections
import json
import math
import re
import struct

import numpy as np

from .hzip import HzipError, HzipReader, HzipWriter

FORMAT = "kansai-library-1"
_WORD = re.compile(r"[^\W_]+")
_PIECE = re.compile(r"\S+\s*|\s+")
K1, B = 1.2, 0.75

Hit = collections.namedtuple("Hit", "score passage document title text")


def terms_of(text):
    return _WORD.findall(text.lower())


def split_passages(text, words=120):
    """Cut text into runs of `words` whitespace-separated pieces. Joining the result gives back `text` exactly."""
    pieces = _PIECE.findall(text)
    return ["".join(pieces[i:i + words]) for i in range(0, len(pieces), words)]


def _pack_postings(pids, tfs):
    deltas = np.diff(pids, prepend=0).astype("<u4")
    planes = np.frombuffer(deltas.tobytes(), np.uint8).reshape(-1, 4).T.tobytes()
    return planes + np.minimum(tfs, 255).astype(np.uint8).tobytes()


def build(path, documents, words=120, per_block=256, group_postings=1 << 20, group_terms=8192):
    """Write a library from an iterable of (title, text). Returns the manifest."""
    w = HzipWriter(path, kind="bytes", codec="xz", max_ratio=2000, max_chunk=256 << 20)
    vocab, tids, pids, tfs = {}, [], [], []
    tid_buf, pid_buf, tf_buf = np.zeros(0, np.uint32), np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    firsts, titles, lengths, block, raw = [], [], [], [], 0

    def flush_block():
        if block:
            encoded = [p.encode("utf8") for p in block]
            w.add_chunk(struct.pack(f"<I{len(encoded)}I", len(encoded), *map(len, encoded)) + b"".join(encoded))
            block.clear()

    n = 0
    for title, text in documents:
        if "\n" in title:
            raise ValueError("a title can't contain a newline")
        firsts.append(n)
        titles.append(title)
        raw += len(text.encode("utf8"))
        title_terms = terms_of(title)
        for passage in split_passages(text, words):
            counts = collections.Counter(terms_of(passage))
            counts.update(title_terms)
            for term, tf in counts.items():
                tids.append(vocab.setdefault(term, len(vocab)))
                pids.append(n)
                tfs.append(tf)
            lengths.append(sum(counts.values()))
            block.append(passage)
            n += 1
            if len(block) == per_block:
                flush_block()
            if len(tids) > 1 << 24:
                tid_buf = np.concatenate([tid_buf, np.array(tids, np.uint32)])
                pid_buf = np.concatenate([pid_buf, np.array(pids, np.uint32)])
                tf_buf = np.concatenate([tf_buf, np.array(tfs, np.uint32)])
                tids, pids, tfs = [], [], []
    flush_block()
    n_blocks = len(w._entries)
    tid_buf = np.concatenate([tid_buf, np.array(tids, np.uint32)])
    pid_buf = np.concatenate([pid_buf, np.array(pids, np.uint32)])
    tf_buf = np.concatenate([tf_buf, np.array(tfs, np.uint32)])
    del tids, pids, tfs
    order = np.argsort(tid_buf, kind="stable")          # within a term, passages stay ascending
    pid_buf, tf_buf = pid_buf[order], tf_buf[order]
    df = np.bincount(tid_buf, minlength=len(vocab)).astype(np.int64)
    del tid_buf, order
    start = np.concatenate([[0], np.cumsum(df)])
    words_sorted = sorted(vocab)
    heads, group, size = [], [], 0

    def flush_group():
        if group:
            ids = [vocab[t] for t in group]
            w.add_chunk(struct.pack(f"<I{len(ids)}I", len(ids), *(int(df[i]) for i in ids)) + "\n".join(group).encode("utf8"), codec="zlib")
            w.add_chunk(b"".join(_pack_postings(pid_buf[start[i]:start[i + 1]], tf_buf[start[i]:start[i + 1]]) for i in ids), codec="zlib")
            heads.append(group[0])
            group.clear()

    for term in words_sorted:
        group.append(term)
        size += int(df[vocab[term]])
        if size >= group_postings or len(group) >= group_terms:
            flush_group()
            size = 0
    flush_group()
    w.add_chunk(struct.pack(f"<I{len(firsts)}I", len(firsts), *firsts) + "\n".join(titles).encode("utf8"), codec="zlib")
    w.add_chunk(np.array(lengths, "<u4").tobytes(), codec="zlib")
    manifest = dict(format=FORMAT, passages=n, documents=len(firsts), per_block=per_block, words=words, blocks=n_blocks, heads=heads,
                    terms=len(vocab), postings=int(pid_buf.size), raw_bytes=raw, mean_length=float(np.mean(lengths)) if lengths else 0.0)
    w.add_chunk(json.dumps(manifest).encode("utf8"), codec="zlib")
    w.close()
    return manifest


class Library:
    """Read a library through the budgeted reader; only the documents table and passage lengths stay in RAM."""

    def __init__(self, path, limits=None, cache_chunks=64):
        self.reader = HzipReader(path, limits=limits, cache_chunks=cache_chunks)
        chunks = len(self.reader)
        m = json.loads(self.reader.read_chunk(chunks - 1).decode("utf8"))
        if m.get("format") != FORMAT:
            raise HzipError("not a library file")
        self.manifest = m
        self.n, self.per_block, self.blocks, self.heads = m["passages"], m["per_block"], m["blocks"], m["heads"]
        self.mean_length = m["mean_length"]
        table = self.reader.read_chunk(chunks - 3)
        count = struct.unpack_from("<I", table)[0]
        self.firsts = list(struct.unpack_from(f"<{count}I", table, 4))
        self.titles = table[4 + 4 * count:].decode("utf8").split("\n")
        self.lengths = np.frombuffer(self.reader.read_chunk(chunks - 2), "<u4").astype(np.float32)
        if len(self.lengths) != self.n or len(self.titles) != count:
            raise HzipError("library tables don't match its manifest")

    def close(self):
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def passage(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        raw = self.reader.read_chunk(i // self.per_block)
        count = struct.unpack_from("<I", raw)[0]
        sizes = struct.unpack_from(f"<{count}I", raw, 4)
        at = 4 + 4 * count + sum(sizes[:i % self.per_block])
        return bytes(raw[at:at + sizes[i % self.per_block]]).decode("utf8")

    def document(self, d):
        """A document's exact text."""
        end = self.firsts[d + 1] if d + 1 < len(self.firsts) else self.n
        return "".join(self.passage(i) for i in range(self.firsts[d], end))

    def _postings(self, term):
        """(passage ids, tf) of a term, or None."""
        g = bisect.bisect_right(self.heads, term) - 1
        if g < 0:
            return None
        lex = self.reader.read_chunk(self.blocks + 2 * g)
        count = struct.unpack_from("<I", lex)[0]
        df = struct.unpack_from(f"<{count}I", lex, 4)
        terms = bytes(lex[4 + 4 * count:]).decode("utf8").split("\n")
        k = bisect.bisect_left(terms, term)
        if k == len(terms) or terms[k] != term:
            return None
        at = 5 * sum(df[:k])
        n = df[k]
        raw = self.reader.read_chunk(self.blocks + 2 * g + 1)
        deltas = np.frombuffer(raw, np.uint8, 4 * n, at).reshape(4, n).T.copy()
        pids = np.cumsum(np.frombuffer(deltas.tobytes(), "<u4"), dtype=np.int64)
        return pids, np.frombuffer(raw, np.uint8, n, at + 4 * n).astype(np.float32)

    def search(self, query, k=5):
        """The top `k` passages by BM25, best first, ties by passage id."""
        scores = np.zeros(self.n, np.float32)
        for term in sorted(set(terms_of(query))):
            found = self._postings(term)
            if found is None:
                continue
            pids, tf = found
            idf = math.log(1 + (self.n - len(pids) + 0.5) / (len(pids) + 0.5))
            scores[pids] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.lengths[pids] / self.mean_length))
        best = np.flatnonzero(scores)
        if len(best) > k:
            best = best[scores[best] >= np.partition(scores[best], len(best) - k)[len(best) - k]]     # keeps ties at the cut
        best = sorted(best.tolist(), key=lambda i: (-float(scores[i]), i))[:k]
        return [self._hit(i, float(scores[i])) for i in best]

    def _hit(self, i, score):
        d = bisect.bisect_right(self.firsts, i) - 1
        return Hit(score, i, d, self.titles[d], self.passage(i))
