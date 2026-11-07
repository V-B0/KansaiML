"""Knowledge files: hyperzip's purpose (KANSAI_PROTOCOL.md, protocol HZ).

A corpus's text compresses only to about its entropy. The knowledge a language model needs from it -- which next tokens
follow which contexts, and how often -- can be stored much more compactly and then used without the corpus. A
*knowledge file* is a `.hzip` holding, for context lengths 1..4, every context seen at least `m` times, its total count,
and its `K` most frequent next tokens with their counts, all counted **exactly** (64-bit sorting; no hash table, nothing
evicted). The framework can

* query it as a memory (`features`, `score_windows`, the same interface as `kansai.countmemory.CountMemory`), and
* **expand** it into synthetic training text (`generate`): a bounded, seeded stream sampled with back-off. This is the
  safe form of the "zip bomb" idea -- the expansion is unlimited in length but never in information, and it only
  happens on request, inside an explicit token budget.

File layout (hyperzip kind "bytes", read with the budgeted reader): chunk 0 is a JSON manifest; chunk 1 holds the
unigram counts (order 0); then, per order k (the chunk's `cluster` field), chunks of
    u32 n, u32 rows | n x u64 key deltas | n x u32 totals | n x u8 lengths | rows x u16 tokens | rows x u32 counts
where the keys are 51-bit context hashes, sorted, stored as deltas. Lengths give how many continuations are kept for
each context (at most K); a context's total minus its kept counts is its "other" mass.

About 0.5 pairs of contexts are expected to share a 51-bit key among 5e7 contexts; this is the only inexactness and is
not corrected.
"""

import json
import struct

import numpy as np

from .hzip import HzipError, HzipReader, HzipWriter, require_tokenizer

V_BITS = 13                      # vocabulary up to 8,192 tokens
FORMAT = "kansai-knowledge"
VERSION = 1
_U64 = np.uint64
_GOLD = _U64(0x9E3779B97F4A7C15)
_HEAD = struct.Struct("<II")


def _mix(x):
    with np.errstate(over="ignore"):
        x = x ^ (x >> _U64(30))
        x = x * _U64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> _U64(27))
        x = x * _U64(0x94D049BB133111EB)
        return x ^ (x >> _U64(31))


def context_hash(windows, k, seed):
    """51-bit hash of the last k columns of each row of `windows` (an (n, >=k) integer array)."""
    h = _mix(np.full(len(windows), (int(seed) * 7919 + k) & 0xFFFFFFFFFFFFFFFF, dtype=_U64) + _GOLD)
    for m in range(windows.shape[1] - k, windows.shape[1]):
        h = _mix(h ^ (windows[:, m].astype(_U64) + _U64(1)))
    return h >> _U64(V_BITS)


def _doc_keys(doc, k, seed, block=8_000_000):
    """Packed keys (51-bit context hash << 13 | next token) of one document for order k. Contexts never leave the document."""
    t = np.asarray(doc)
    n_pos = len(t) - k                               # positions i in [k-1, len-1): context ends at i, target at i+1
    if n_pos <= 0:
        return np.zeros(0, dtype=_U64)
    keys = np.empty(n_pos, dtype=_U64)
    for s in range(0, n_pos, block):
        e = min(s + block, n_pos)
        pos = np.arange(s + k - 1, e + k - 1)
        win = np.stack([t[pos - k + 1 + m] for m in range(k)], axis=1)
        keys[s:e] = (context_hash(win, k, seed) << _U64(V_BITS)) | t[pos + 1].astype(_U64)
    return keys


def _group(keys):
    """Sorted packed keys -> context keys (unique, ascending), totals, and a CSR of continuations (group starts with a final
    end marker, tokens, counts)."""
    n = len(keys)
    if n == 0:
        z = np.zeros(0, dtype=_U64)
        return z, np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.uint16), np.zeros(0, np.int64)
    starts = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    counts = np.diff(np.append(starts, n)).astype(np.int64)
    uk = keys[starts]
    ctx = uk >> _U64(V_BITS)
    tok = (uk & _U64((1 << V_BITS) - 1)).astype(np.uint16)
    gs = np.flatnonzero(np.concatenate(([True], ctx[1:] != ctx[:-1])))
    totals = np.add.reduceat(counts, gs)
    return ctx[gs], totals, np.append(gs, len(ctx)), tok, counts


def _count_order(tokens, k, seed, block=8_000_000):
    """Exact (context, next token) counts for order k over one stream."""
    keys = _doc_keys(tokens, k, seed, block)
    keys.sort()
    return _group(keys)


def _prune(ctx, totals, gstart, tok, counts, m, K):
    """Keep contexts with total >= m and, per context, its K most frequent continuations (ties: lower token id)."""
    sizes = np.diff(gstart)
    keep_ctx = totals >= m
    g = np.repeat(np.arange(len(ctx)), sizes)
    rows = keep_ctx[g]                                # drop the rows of rare contexts before the expensive sort
    g, tok, counts = g[rows], tok[rows], counts[rows]
    order = np.lexsort((tok, -counts, g))             # by context, then count descending, then token
    g, tok, counts = g[order], tok[order], counts[order]
    first = np.concatenate(([True], g[1:] != g[:-1]))
    start_of_group = np.maximum.accumulate(np.where(first, np.arange(len(g)), 0))
    keep = (np.arange(len(g)) - start_of_group) < K
    lens = np.bincount(g[keep], minlength=len(ctx))[keep_ctx].astype(np.uint8)
    return ctx[keep_ctx], totals[keep_ctx], lens, tok[keep], counts[keep]


def _chunk_bounds(offsets, n, contexts_per_chunk, rows_per_chunk):
    """Greedy chunk boundaries over n contexts: at most contexts_per_chunk contexts and at most rows_per_chunk continuations
    per chunk (always at least one context). Used by both writers, so they produce the same chunks."""
    out, s0 = [], 0
    while s0 < n:
        e0 = min(s0 + contexts_per_chunk, n)
        e_rows = int(np.searchsorted(offsets, offsets[s0] + rows_per_chunk, side="right")) - 1
        e0 = min(e0, max(e_rows, s0 + 1))
        out.append((s0, e0)); s0 = e0
    return out


class KnowledgeMemory:
    """An exact, pruned n-gram knowledge table. Build with `from_tokens`, save with `save`, load with `load`."""

    def __init__(self, orders, K, m, seed, tables, unigram, tokenizer_hash=b"\0" * 32):
        self.orders = tuple(orders)
        self.K, self.m, self.seed = int(K), int(m), int(seed)
        self.tables = tables                           # k -> dict(keys, totals, lens, offsets, tok, cnt)
        self.unigram = np.asarray(unigram, dtype=np.int64)
        self.tokenizer_hash = bytes(tokenizer_hash)

    # -- building --------------------------------------------------------------------------------------

    @classmethod
    def from_tokens(cls, tokens, orders=(1, 2, 3, 4), K=8, m=2, seed=0, tokenizer_hash=b"\0" * 32, vocab=1 << V_BITS):
        t = np.asarray(tokens)
        if len(t) and int(t.max()) >= (1 << V_BITS):
            raise ValueError(f"token ids must be below {1 << V_BITS}")
        if not 1 <= K <= 255:
            raise ValueError("K must be between 1 and 255")
        tables = {}
        for k in orders:
            ctx, totals, gstart, tok, counts = _count_order(t, k, seed)
            keys, tot, lens, ktok, kcnt = _prune(ctx, totals, gstart, tok, counts, m, K)
            del ctx, totals, gstart, tok, counts
            tables[k] = cls._table(keys, tot, lens, ktok, kcnt)
        uni = np.bincount(t.astype(np.int64), minlength=vocab) if len(t) else np.zeros(vocab, np.int64)
        return cls(orders, K, m, seed, tables, uni, tokenizer_hash)

    @classmethod
    def from_documents(cls, docs, orders=(1, 2, 3, 4), K=8, m=2, seed=0, tokenizer_hash=b"\0" * 32, vocab=1 << V_BITS):
        """Like from_tokens, for a list of documents: no context crosses a document boundary (the semantics of a pack)."""
        if not 1 <= K <= 255:
            raise ValueError("K must be between 1 and 255")
        tables = {}
        for k in orders:
            keys = np.concatenate([_doc_keys(d, k, seed) for d in docs]) if docs else np.zeros(0, _U64)
            keys.sort()
            tables[k] = cls._table(*_prune(*_group(keys), m, K))
            del keys
        uni = np.zeros(vocab, np.int64)
        for d in docs:
            uni += np.bincount(np.asarray(d, np.int64), minlength=vocab)[:vocab]
        return cls(orders, K, m, seed, tables, uni, tokenizer_hash)

    @classmethod
    def build_external(cls, documents, tmpdir, orders=(1, 2, 3, 4), K=8, m=2, seed=0, tokenizer_hash=b"\0" * 32,
                       vocab=1 << V_BITS, buckets=64, buffer_keys=1 << 24):
        """Exact build with bounded memory: for each order, stream the documents once, write each packed key to one of
        `buckets` files on disk chosen by the top bits of its context hash, then sort, count and prune one bucket at a time.
        Buckets are disjoint in context and ascending in key, so the result equals `from_documents` exactly. Peak memory is
        about one bucket's keys plus the buffer; temporary disk is 8 bytes per corpus token, for one order at a time.
        `documents` is a function returning a fresh iterator over the documents (it is called once per order, plus once
        for the unigram counts)."""
        import os
        if buckets < 1 or buckets & (buckets - 1):
            raise ValueError("buckets must be a power of two")
        if not 1 <= K <= 255:
            raise ValueError("K must be between 1 and 255")
        bits = buckets.bit_length() - 1
        os.makedirs(tmpdir, exist_ok=True)
        tables = {}
        stats = dict(temp_bytes_max=0)
        for k in orders:
            paths = [os.path.join(tmpdir, f"o{k}_b{b}.u64") for b in range(buckets)]
            files = [open(p, "wb") for p in paths]
            buf, nbuf = [], 0

            def flush():
                if not buf:
                    return
                allk = np.concatenate(buf)
                bid = (allk >> _U64(64 - bits)).astype(np.int64) if bits else np.zeros(len(allk), np.int64)
                order = np.argsort(bid, kind="stable")
                allk, bid = allk[order], bid[order]
                cuts = np.searchsorted(bid, np.arange(buckets + 1))
                for b in range(buckets):
                    if cuts[b + 1] > cuts[b]:
                        files[b].write(allk[cuts[b]:cuts[b + 1]].tobytes())
                buf.clear()
            try:
                for d in documents():
                    kk = _doc_keys(d, k, seed)
                    buf.append(kk); nbuf += len(kk)
                    if nbuf >= buffer_keys:
                        flush(); nbuf = 0
                flush()
            finally:
                for f in files:
                    f.close()
            stats["temp_bytes_max"] = max(stats["temp_bytes_max"], sum(os.path.getsize(p) for p in paths))
            parts = []
            for p in paths:
                keys = np.fromfile(p, dtype=_U64)
                os.remove(p)
                keys.sort()
                parts.append(_prune(*_group(keys), m, K))
                del keys
            tables[k] = cls._table(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]),
                                   np.concatenate([q[2] for q in parts]), np.concatenate([q[3] for q in parts]),
                                   np.concatenate([q[4] for q in parts]))
        uni = np.zeros(vocab, np.int64)
        for d in documents():
            uni += np.bincount(np.asarray(d, np.int64), minlength=vocab)[:vocab]
        km = cls(orders, K, m, seed, tables, uni, tokenizer_hash)
        km.build_stats = stats
        return km

    @staticmethod
    def write_external(documents, tmpdir, out_path, orders=(1, 2, 3, 4), K=8, m=2, seed=0, tokenizer_hash=b"\0" * 32,
                       vocab=1 << V_BITS, buckets=64, buffer_keys=1 << 21, codec="xz", contexts_per_chunk=1 << 20,
                       rows_per_chunk=1 << 23):
        """Like build_external, but the kept contexts are written straight into the knowledge file at `out_path`, so nothing
        grows with the corpus except disk: peak memory is the buffer, one bucket and at most one chunk of output. Chunks have
        the same boundaries as `save`; only the manifest differs (counts are not known when it is written), so the loaded
        tables are identical. Returns build statistics."""
        import os
        if buckets < 1 or buckets & (buckets - 1):
            raise ValueError("buckets must be a power of two")
        if not 1 <= K <= 255:
            raise ValueError("K must be between 1 and 255")
        bits = buckets.bit_length() - 1
        os.makedirs(tmpdir, exist_ok=True)
        uni = np.zeros(vocab, np.int64)
        for d in documents():
            uni += np.bincount(np.asarray(d, np.int64), minlength=vocab)[:vocab]
        stats = dict(temp_bytes_max=0, contexts={}, continuations={})
        manifest = dict(format=FORMAT, version=VERSION, orders=list(orders), K=int(K), m=int(m), seed=int(seed), vocab_bits=V_BITS,
                        contexts=None, continuations=None, built_by="write_external")
        with HzipWriter(out_path, "bytes", tokenizer_hash, codec, max_chunk=256 << 20) as w:
            w.add_chunk(json.dumps(manifest).encode(), cluster=0)
            w.add_chunk(uni.astype("<u4").tobytes(), cluster=0, quality=1.0)
            for k in orders:
                paths = [os.path.join(tmpdir, f"o{k}_b{b}.u64") for b in range(buckets)]
                files = [open(p, "wb") for p in paths]
                buf = []
                nbuf = 0
                try:
                    for d in documents():
                        kk = _doc_keys(d, k, seed)
                        buf.append(kk); nbuf += len(kk)
                        if nbuf >= buffer_keys:
                            KnowledgeMemory._spill(buf, files, buckets, bits); nbuf = 0
                    KnowledgeMemory._spill(buf, files, buckets, bits)
                finally:
                    for f in files:
                        f.close()
                stats["temp_bytes_max"] = max(stats["temp_bytes_max"], sum(os.path.getsize(p) for p in paths))
                nctx = nrows = 0
                pend = None                                # kept contexts not yet written (at most one chunk plus one bucket)

                def cat(a_, b_):
                    return b_ if a_ is None else tuple(np.concatenate([x, y]) for x, y in zip(a_, b_))

                def emit(part, final):
                    """Write every chunk of `part` that can no longer grow; return the rest."""
                    ck, tot, lens, tok, cnt = part
                    off = np.zeros(len(ck) + 1, np.int64); np.cumsum(lens, out=off[1:])
                    bounds = _chunk_bounds(off, len(ck), contexts_per_chunk, rows_per_chunk)
                    done = 0
                    for s0, e0 in bounds:
                        if e0 == len(ck) and not final:      # this chunk could still grow with the next bucket
                            break
                        r0, r1 = off[s0], off[e0]
                        kk = ck[s0:e0]
                        w.add_chunk(_HEAD.pack(e0 - s0, int(r1 - r0)) + np.diff(kk, prepend=_U64(0)).astype("<u8").tobytes()
                                    + tot[s0:e0].astype("<u4").tobytes() + lens[s0:e0].tobytes() + tok[r0:r1].astype("<u2").tobytes()
                                    + cnt[r0:r1].astype("<u4").tobytes(), cluster=k)
                        done = e0
                    if done == len(ck):
                        return None
                    rd = off[done]
                    return (ck[done:], tot[done:], lens[done:], tok[rd:], cnt[rd:])
                for p in paths:
                    keys = np.fromfile(p, dtype=_U64)
                    os.remove(p)
                    keys.sort()
                    part = _prune(*_group(keys), m, K)
                    del keys
                    nctx += len(part[0]); nrows += len(part[3])
                    pend = emit(cat(pend, part), final=False)
                if pend is not None:
                    emit(pend, final=True)
                stats["contexts"][k], stats["continuations"][k] = nctx, nrows
        return stats

    @staticmethod
    def _spill(buf, files, buckets, bits):
        if not buf:
            return
        allk = np.concatenate(buf)
        buf.clear()
        bid = (allk >> _U64(64 - bits)).astype(np.int64) if bits else np.zeros(len(allk), np.int64)
        order = np.argsort(bid, kind="stable")
        allk, bid = allk[order], bid[order]
        cuts = np.searchsorted(bid, np.arange(buckets + 1))
        for b in range(buckets):
            if cuts[b + 1] > cuts[b]:
                files[b].write(allk[cuts[b]:cuts[b + 1]].tobytes())

    @classmethod
    def from_hzip_pack(cls, pack_path, tmpdir, chunks=None, expected_tokenizer=None, out_path=None, **kw):
        """Build exactly, with bounded memory, from a knowledge pack (a token .hzip whose chunks are documents). With
        `out_path` the result is streamed into that knowledge file (memory independent of the corpus) and the build
        statistics are returned; otherwise the tables are returned in memory."""
        with HzipReader(pack_path, cache_chunks=1) as r:
            if expected_tokenizer is not None:
                require_tokenizer(r, expected_tokenizer)
            th = r.tokenizer_hash
            idx = list(range(r.n_chunks)) if chunks is None else list(chunks)

        def docs():
            with HzipReader(pack_path, cache_chunks=1) as rr:
                for i in idx:
                    yield np.asarray(rr.read_tokens(i))
        if out_path is not None:
            return cls.write_external(docs, tmpdir, out_path, tokenizer_hash=th, **kw)
        return cls.build_external(docs, tmpdir, tokenizer_hash=th, **kw)

    @staticmethod
    def _table(keys, totals, lens, tok, cnt):
        offsets = np.zeros(len(keys) + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        return dict(keys=np.asarray(keys, dtype=_U64), totals=np.asarray(totals, dtype=np.int64), lens=np.asarray(lens, dtype=np.uint8),
                    offsets=offsets, tok=np.asarray(tok, dtype=np.uint16), cnt=np.asarray(cnt, dtype=np.int64))

    # -- files -------------------------------------------------------------------------------------------

    def save(self, path, codec="xz", contexts_per_chunk=1 << 20, rows_per_chunk=1 << 23):
        manifest = dict(format=FORMAT, version=VERSION, orders=list(self.orders), K=self.K, m=self.m, seed=self.seed,
                        vocab_bits=V_BITS, contexts={str(k): int(len(t["keys"])) for k, t in self.tables.items()},
                        continuations={str(k): int(len(t["tok"])) for k, t in self.tables.items()})
        with HzipWriter(path, "bytes", self.tokenizer_hash, codec, max_chunk=256 << 20) as w:
            w.add_chunk(json.dumps(manifest).encode(), cluster=0)
            w.add_chunk(self.unigram.astype("<u4").tobytes(), cluster=0, quality=1.0)
            for k in self.orders:
                t = self.tables[k]
                n = len(t["keys"])
                for s, e in (_chunk_bounds(t["offsets"], n, contexts_per_chunk, rows_per_chunk) or [(0, 0)]):
                    keys = t["keys"][s:e]
                    deltas = np.diff(keys, prepend=_U64(0)) if len(keys) else keys
                    r0, r1 = t["offsets"][s], t["offsets"][e]
                    payload = (_HEAD.pack(e - s, int(r1 - r0)) + deltas.astype("<u8").tobytes() + t["totals"][s:e].astype("<u4").tobytes()
                               + t["lens"][s:e].tobytes() + t["tok"][r0:r1].astype("<u2").tobytes() + t["cnt"][r0:r1].astype("<u4").tobytes())
                    w.add_chunk(payload, cluster=k)

    @classmethod
    def load(cls, path, expected_tokenizer=None, limits=None):
        with HzipReader(path, limits=limits, cache_chunks=1) as r:
            if expected_tokenizer is not None:
                if bytes(r.tokenizer_hash) != bytes(expected_tokenizer):
                    raise HzipError("knowledge file was written for a different tokenizer")
            if r.n_chunks < 2:
                raise HzipError("not a knowledge file (too few chunks)")
            try:
                manifest = json.loads(r.read_chunk(0).decode())
            except (ValueError, UnicodeDecodeError):
                raise HzipError("not a knowledge file (bad manifest)") from None
            if manifest.get("format") != FORMAT or manifest.get("version") != VERSION or manifest.get("vocab_bits") != V_BITS:
                raise HzipError("unsupported knowledge file")
            unigram = np.frombuffer(r.read_chunk(1), dtype="<u4").astype(np.int64)
            parts = {k: [] for k in manifest["orders"]}
            for i in range(2, r.n_chunks):
                k = r.entries[i].cluster
                if k not in parts:
                    raise HzipError(f"chunk {i} has an unknown order {k}")
                b = r.read_chunk(i)
                if len(b) < _HEAD.size:
                    raise HzipError(f"chunk {i} is too short")
                n, rows = _HEAD.unpack_from(b)
                need = _HEAD.size + n * (8 + 4 + 1) + rows * (2 + 4)
                if len(b) != need:
                    raise HzipError(f"chunk {i} has {len(b)} bytes, its header implies {need}")
                o = _HEAD.size
                deltas = np.frombuffer(b, "<u8", n, o); o += 8 * n
                tot = np.frombuffer(b, "<u4", n, o); o += 4 * n
                lens = np.frombuffer(b, np.uint8, n, o); o += n
                tok = np.frombuffer(b, "<u2", rows, o); o += 2 * rows
                cnt = np.frombuffer(b, "<u4", rows, o)
                if int(lens.astype(np.int64).sum()) != rows:
                    raise HzipError(f"chunk {i}: continuation lengths do not add up")
                parts[k].append((deltas, tot, lens, tok, cnt))
        tables = {}
        for k, ps in parts.items():
            if not ps:
                tables[k] = cls._table(np.zeros(0, _U64), np.zeros(0, np.int64), np.zeros(0, np.uint8), np.zeros(0, np.uint16), np.zeros(0, np.int64))
                continue
            # each chunk stores its first key absolutely and the rest as deltas, so the running sum restarts per chunk
            # (summing across chunks corrupted every key after the first chunk of an order: found 2026-10-20, see KANSAI_PROTOCOL.md)
            keys = np.concatenate([np.cumsum(p[0].astype(_U64), dtype=_U64) for p in ps])
            if len(keys) > 1 and not np.all(keys[1:] > keys[:-1]):
                raise HzipError(f"order {k}: context keys are not strictly increasing")
            if len(keys) and int(keys[-1]) >= 1 << (64 - V_BITS):
                raise HzipError(f"order {k}: a context key is outside the 51-bit range")
            tables[k] = cls._table(keys, np.concatenate([p[1] for p in ps]), np.concatenate([p[2] for p in ps]),
                                   np.concatenate([p[3] for p in ps]), np.concatenate([p[4] for p in ps]))
        return cls(manifest["orders"], manifest["K"], manifest["m"], manifest["seed"], tables, unigram, r.tokenizer_hash)

    # -- reading -------------------------------------------------------------------------------------------

    def _lookup(self, windows, k):
        t = self.tables[k]
        h = context_hash(windows, k, self.seed)
        n = len(t["keys"])
        if n == 0:
            return np.zeros(len(h), bool), np.zeros(len(h), np.int64)
        j = np.minimum(np.searchsorted(t["keys"], h), n - 1)
        return t["keys"][j] == h, j

    def _continuation_count(self, k, j, targets):
        t = self.tables[k]
        idx = t["offsets"][j][:, None] + np.arange(self.K)[None, :]
        valid = np.arange(self.K)[None, :] < t["lens"][j][:, None]
        idx = np.minimum(idx, max(len(t["tok"]) - 1, 0))
        if len(t["tok"]) == 0:
            return np.zeros(len(j), np.int64), np.zeros(len(j), np.int64)
        match = valid & (t["tok"][idx] == targets[:, None])
        kept = (t["cnt"][idx] * valid).sum(1)
        return (t["cnt"][idx] * match).sum(1), kept

    def features(self, windows, targets, backoff=False):
        """Same contract as CountMemory.features: -> order_used, total, p(target | context). Without back-off p is the
        count of the target among the longest stored context's kept continuations over that context's total (0 if not
        kept). With back-off a target that is not kept gets the context's "other" mass times the next shorter order's p.
        Both are valid sub-distributions over the vocabulary."""
        n, W = windows.shape
        targets = np.asarray(targets, dtype=np.int64)
        order_used = np.zeros(n, np.int64); total = np.zeros(n, np.int64); p = np.zeros(n, np.float64)
        p_lower = np.zeros(n, np.float64)
        if backoff:
            uni = self.unigram / max(int(self.unigram.sum()), 1)
            p_lower = uni[targets]
        for k in self.orders:                           # ascending: longer contexts override
            if W < k or len(self.tables[k]["keys"]) == 0:
                continue
            found, j = self._lookup(windows, k)
            tot = np.where(found, self.tables[k]["totals"][j], 0)
            c, kept = self._continuation_count(k, j, targets)
            pk = np.where(c > 0, c / np.maximum(tot, 1), 0.0)
            if backoff:
                pk = np.where(c > 0, pk, (tot - kept) / np.maximum(tot, 1) * p_lower)
                p_lower = np.where(found, pk, p_lower)
            order_used = np.where(found, k, order_used)
            total = np.where(found, tot, total)
            p = np.where(found, pk, p)
        return order_used, total, (p_lower if backoff else p)

    def score_windows(self, X, Y, backoff=False):
        n, S = X.shape
        Kmax = max(self.orders)
        O = np.zeros((n, S), np.int64); T = np.zeros((n, S), np.int64); P = np.zeros((n, S), np.float64)
        for j in range(S):
            lo = max(0, j - Kmax + 1)
            O[:, j], T[:, j], P[:, j] = self.features(X[:, lo:j + 1], Y[:, j], backoff=backoff)
        return O, T, P

    def audit_normalization(self, contexts, vocab, backoff=False):
        y = np.arange(vocab, dtype=np.int64)
        return np.array([self.features(np.tile(np.asarray(c, np.int64), (vocab, 1)), y, backoff=backoff)[2].sum() for c in contexts])

    # -- expanding ---------------------------------------------------------------------------------------------

    def generate(self, n_tokens, streams=4096, seed=0, max_tokens=1 << 30):
        """Sample `n_tokens` tokens of synthetic text: `streams` independent streams of n_tokens // streams tokens each
        (returned as an (streams, length) uint16 array). At each step the longest stored context proposes its kept
        continuations; its "other" mass backs off to the next shorter context, and finally to the unigram counts.
        Deterministic for a given seed. Refuses requests above `max_tokens` (the budget: expansion is on demand only)."""
        if n_tokens > max_tokens:
            raise ValueError(f"requested {n_tokens:,} tokens, above the budget of {max_tokens:,}; raise max_tokens explicitly")
        L = n_tokens // streams
        if L < 1:
            raise ValueError("fewer tokens than streams")
        rng = np.random.default_rng(seed)
        uni_cum = np.cumsum(self.unigram)
        out = np.zeros((streams, L), dtype=np.uint16)
        Kmax = max(self.orders)
        hist = np.zeros((streams, Kmax), dtype=np.int64)
        have = 0
        for step in range(L):
            u = rng.random(streams)
            decided = np.zeros(streams, bool)
            nxt = np.zeros(streams, np.int64)
            for k in sorted(self.orders, reverse=True):
                if have < k or len(self.tables[k]["keys"]) == 0:
                    continue
                todo = np.flatnonzero(~decided)
                if len(todo) == 0:
                    break
                found, j = self._lookup(hist[todo], k)
                t = self.tables[k]
                tot = np.where(found, t["totals"][j], 0)
                idx = np.minimum(t["offsets"][j][:, None] + np.arange(self.K)[None, :], max(len(t["tok"]) - 1, 0))
                valid = (np.arange(self.K)[None, :] < t["lens"][j][:, None]) & found[:, None]
                cnt = np.where(valid, t["cnt"][idx], 0)
                cum = np.cumsum(cnt, 1)
                x = u[todo] * np.maximum(tot, 1)
                pick = x < cum[:, -1]                         # inside the kept mass: choose one continuation
                sel = (x[:, None] < cum).argmax(1)
                ok = found & pick
                nxt[todo[ok]] = t["tok"][idx[ok, sel[ok]]]
                decided[todo[ok]] = True
                # renormalise the uniform draw for the next (shorter) context
                rest = found & ~pick
                u[todo[rest]] = (x[rest] - cum[rest, -1]) / np.maximum(tot[rest] - cum[rest, -1], 1)
            todo = np.flatnonzero(~decided)
            if len(todo):
                nxt[todo] = np.minimum(np.searchsorted(uni_cum, u[todo] * uni_cum[-1], side="right"), len(uni_cum) - 1)
            out[:, step] = nxt
            hist = np.roll(hist, -1, axis=1)
            hist[:, -1] = nxt
            have = min(have + 1, Kmax)
        return out

    # -- bookkeeping -------------------------------------------------------------------------------------------

    def stats(self):
        return {k: dict(contexts=int(len(t["keys"])), continuations=int(len(t["tok"]))) for k, t in self.tables.items()}

    def nbytes(self):
        return sum(sum(a.nbytes for a in t.values()) for t in self.tables.values()) + self.unigram.nbytes
