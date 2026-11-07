"""The Protocol's fast engine, reference version (KANSAI_PROTOCOL.md sections 3 and 7, P3-lite): a hashed n-gram
count memory that is *written*, not trained.

For every context of 1..K tokens the memory keeps how often each next token followed it. Nothing is learned by
gradient: ingesting text is counting, so it runs at data-reading speed, and removing text is subtracting exactly what
it added. Addresses are seeded splitmix64 hashes of the token tuple, so they depend only on the tokens
(deterministic, prefetchable, bit-reproducible), never on hidden state.

Two tables per order, both in RAM here (the slot store holds the same thing on disk later):
    pairs   2**pair_bits  cells of (uint16 count, uint32 check tag), indexed by hash(context, next token)
    totals  2**total_bits cells of (uint32 count, uint16 check tag), indexed by hash(context)
Every cell carries a **check tag** taken from hash bits independent of the index. A lookup counts only if the tag
matches, so an unseen key is not mistaken for a seen one (the first version had no tags and returned phantom counts:
the "probabilities" of a context's 8,192 possible next tokens summed to over a thousand, see KANSAI_PROTOCOL.md; 16-bit
pair tags were still not enough, since the audit's sweep over the vocabulary multiplies their 2**-16 false-positive rate). When
two keys want the same cell the one with the higher count keeps it; the other's counts are dropped and added to
`evicted_mass`. So the tables are lossy for rare keys, never wrong for kept ones.

`p_mem(y | context) = pairs / totals` for the longest context seen at least once (a kept entry whose tag matches).
`audit_normalization` measures, for sample contexts, the sum of p_mem over the whole vocabulary, which must be <= 1.
(An earlier tagged version let totals under-count when a cell was contested; the audit caught 3 % of contexts above 1.)

Exact forgetting (ingest with sign=-1) restores the tables bit for bit as long as `evicted_mass` and `saturated`
are both zero; otherwise it raises or is inexact, and those counters say so.

NumPy only. `ingest` works on blocks, so memory use is the tables plus a few arrays of one block.
"""

import numpy as np

_U64 = np.uint64
_GOLD = _U64(0x9E3779B97F4A7C15)


def _mix(x):
    with np.errstate(over="ignore"):
        x = x ^ (x >> _U64(30))
        x = x * _U64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> _U64(27))
        x = x * _U64(0x94D049BB133111EB)
        return x ^ (x >> _U64(31))


class _Table:
    """A tagged count table of 2**bits cells."""

    def __init__(self, bits, count_dtype, sum_all=False, tag_bits=16):
        self.bits = bits
        self.tag_bits = tag_bits
        self.sum_all = sum_all       # True: a cell keeps every increment that hashed to it (counts only ever too high)
        self.cnt = np.zeros(1 << bits, dtype=count_dtype)
        self.tag = np.zeros(1 << bits, dtype=np.uint16 if tag_bits <= 16 else np.uint32)
        self.ceiling = int(np.iinfo(count_dtype).max)

    def index_tag(self, h):
        m = _mix(h)
        tg = (m >> _U64(64 - self.tag_bits)) & _U64((1 << self.tag_bits) - 1)
        return (m & _U64((1 << self.bits) - 1)).astype(np.int64), tg.astype(self.tag.dtype)

    def lookup(self, idx, tg):
        return np.where(self.tag[idx] == tg, self.cnt[idx], 0).astype(np.int64)

    def nbytes(self):
        return self.cnt.nbytes + self.tag.nbytes


class CountMemory:
    def __init__(self, orders=(1, 2, 3, 4), pair_bits=26, total_bits=25, seed=0, block=1 << 22):
        """`pair_bits` and `total_bits` are table sizes (log2 of cells), either one int for every order or a dict
        {order: bits}: the high orders hold far more distinct keys and need the room."""
        self.orders = tuple(sorted(orders))
        self.seed, self.block = int(seed), block
        pb = pair_bits if isinstance(pair_bits, dict) else {k: pair_bits for k in self.orders}
        tb = total_bits if isinstance(total_bits, dict) else {k: total_bits for k in self.orders}
        self.pair_bits, self.total_bits = pb, tb
        self.pairs = {k: _Table(pb[k], np.uint16, tag_bits=32) for k in self.orders}   # 32-bit tags: the vocabulary sweep of the audit
        # multiplies a 16-bit tag's 2**-16 false-positive rate by thousands of lookups per context
        self.totals = {k: _Table(tb[k], np.uint32, sum_all=True) for k in self.orders}
        self.tokens_ingested = 0
        self.saturated = 0          # cells pushed past their ceiling
        self.evicted_mass = 0       # counts dropped because another key won the cell
        self.missing_mass = 0       # counts a non-strict removal asked for but did not find

    # -- hashing -------------------------------------------------------------------------------------

    def _context_hash(self, windows, k):
        """windows: (n, >=k) array whose last k columns are the context. -> uint64 hash per row."""
        h = _mix(np.full(len(windows), (self.seed * 1000003 + k) & 0xFFFFFFFFFFFFFFFF, dtype=_U64) + _GOLD)
        for m in range(windows.shape[1] - k, windows.shape[1]):
            h = _mix(h ^ (windows[:, m].astype(_U64) + _U64(1)))
        return h

    @staticmethod
    def _pair_key(h, y):
        return h ^ ((y.astype(_U64) + _U64(1)) * _GOLD)

    @staticmethod
    def _total_key(h):
        return h ^ _U64(0xD6E8FEB86659FD93)

    # -- writing -------------------------------------------------------------------------------------

    def ingest(self, tokens, sign=+1, strict=True):
        """Add (sign=+1) or remove (sign=-1) the counts of a token stream. Removing exactly the stream that was
        added restores the previous tables bit for bit, provided nothing was evicted or saturated meanwhile;
        removing counts that are not (or no longer) present raises ValueError, or, with strict=False, removes what
        is there and adds the rest to `missing_mass`."""
        t = np.asarray(tokens, dtype=np.int64)
        K = self.orders[-1]
        for start in range(0, max(len(t) - 1, 0), self.block):
            end = min(start + self.block, len(t) - 1)
            lo = max(0, start - K + 1)
            seg = t[lo:end + 1]                     # contexts end at positions [start, end); targets are one later
            for k in self.orders:
                first = max(start, k - 1)
                if first >= end:
                    continue
                idx = np.arange(first, end) - lo
                win = np.stack([seg[idx - k + 1 + m] for m in range(k)], axis=1)
                y = seg[idx + 1]
                h = self._context_hash(win, k)
                pi, pt = self.pairs[k].index_tag(self._pair_key(h, y))
                ti, tt = self.totals[k].index_tag(self._total_key(h))
                self._update(self.pairs[k], pi, pt, sign, strict)
                self._update(self.totals[k], ti, tt, sign, strict)
        self.tokens_ingested += sign * max(len(t) - 1, 0)

    def _update(self, table, idx, tg, sign, strict=True):
        tb = _U64(table.tag_bits); tmask = _U64((1 << table.tag_bits) - 1)
        key = (idx.astype(_U64) << tb) | tg.astype(_U64)
        uk, uc = np.unique(key, return_counts=True)
        u_idx = (uk >> tb).astype(np.int64)
        u_tag = (uk & tmask).astype(table.tag.dtype)
        if sign < 0:
            here = table.cnt[u_idx].astype(np.int64)
            tag_ok = np.ones(len(u_idx), dtype=bool) if table.sum_all else (table.tag[u_idx] == u_tag)
            if not (tag_ok & (here >= uc)).all():
                if strict:
                    raise ValueError("removing counts that are not present (never added, or evicted since)")
                take = np.where(tag_ok, np.minimum(here, uc), 0)
                self.missing_mass += int((uc - take).sum())
                uc = take
            left = here - uc
            table.cnt[u_idx] = left.astype(table.cnt.dtype)
            table.tag[u_idx[left == 0]] = 0          # an emptied cell is exactly a never-written cell
            return
        t_idx = np.unique(u_idx)
        e_cnt = table.cnt[t_idx].astype(np.int64)
        e_tag = table.tag[t_idx]
        occ = e_cnt > 0
        c_idx = np.concatenate([u_idx, t_idx[occ]])
        c_tag = np.concatenate([u_tag, e_tag[occ]])
        c_cnt = np.concatenate([uc.astype(np.int64), e_cnt[occ]])
        ck = (c_idx.astype(_U64) << tb) | c_tag.astype(_U64)
        ukk, inv = np.unique(ck, return_inverse=True)
        agg = np.bincount(inv, weights=c_cnt).astype(np.int64)             # same (cell, tag) -> summed
        a_idx = (ukk >> tb).astype(np.int64)
        a_tag = (ukk & tmask).astype(table.tag.dtype)
        incumbent = (table.tag[a_idx] == a_tag) & (table.cnt[a_idx] > 0)
        order = np.lexsort((~incumbent, -agg, a_idx))                       # per cell: highest count, incumbent wins ties
        a_idx, a_tag, agg = a_idx[order], a_tag[order], agg[order]
        first = np.ones(len(a_idx), dtype=bool)
        first[1:] = a_idx[1:] != a_idx[:-1]
        w_idx, w_tag, w_cnt = a_idx[first], a_tag[first], agg[first]
        if table.sum_all:                          # keep every increment of the cell; only the tag follows the winner
            w_cnt = np.add.reduceat(agg, np.flatnonzero(first))
        else:
            self.evicted_mass += int(agg[~first].sum())
        over = w_cnt > table.ceiling
        self.saturated += int(over.sum())
        table.cnt[w_idx] = np.minimum(w_cnt, table.ceiling).astype(table.cnt.dtype)
        table.tag[w_idx] = w_tag

    def ingest_hzip(self, reader, chunks=None, sign=+1, strict=True, expected_tokenizer=None):
        """Ingest (or remove) the chunks of an open `kansai.hzip.HzipReader` token file, one chunk at a time, so contexts
        never straddle two documents. `chunks` is a list of chunk indices (default: all). Returns the number of chunks."""
        if expected_tokenizer is not None:
            from .hzip import require_tokenizer
            require_tokenizer(reader, expected_tokenizer)
        idx = range(reader.n_chunks) if chunks is None else chunks
        n = 0
        for i in idx:
            self.ingest(np.asarray(reader.read_tokens(i), dtype=np.int64), sign=sign, strict=strict)
            n += 1
        return n

    # -- reading -------------------------------------------------------------------------------------

    def features(self, windows, targets):
        """For each row of `windows` (n, W) of token ids and its next-token `targets` (n,): the longest order with a
        seen context, the context total, and p_mem(target | context). Contexts shorter than an order are unavailable.
        -> order_used (n,) int (0 = none), total (n,), p (n,) float64."""
        n, W = windows.shape
        order_used = np.zeros(n, dtype=np.int64)
        total = np.zeros(n, dtype=np.int64)
        p = np.zeros(n, dtype=np.float64)
        for k in self.orders:                     # ascending: longer orders overwrite where they have data
            if W < k:
                continue
            h = self._context_hash(windows, k)
            ti, tt = self.totals[k].index_tag(self._total_key(h))
            tot = self.totals[k].lookup(ti, tt)
            pi, pt = self.pairs[k].index_tag(self._pair_key(h, targets))
            pair = self.pairs[k].lookup(pi, pt)
            seen = tot > 0
            order_used = np.where(seen, k, order_used)
            total = np.where(seen, tot, total)
            p = np.where(seen, np.minimum(pair, tot) / np.maximum(tot, 1), p)
        return order_used, total, p

    def score_windows(self, X, Y):
        """Features for every position of every window: X (n, S) tokens, Y (n, S) the token that follows each position.
        Position j sees only the tokens of its own window up to j, like a transformer with a fresh context.
        -> order_used, total, p, each (n, S)."""
        n, S = X.shape
        K = self.orders[-1]
        O = np.zeros((n, S), dtype=np.int64); T = np.zeros((n, S), dtype=np.int64); P = np.zeros((n, S), dtype=np.float64)
        for j in range(S):
            lo = max(0, j - K + 1)
            O[:, j], T[:, j], P[:, j] = self.features(X[:, lo:j + 1], Y[:, j])
        return O, T, P

    def audit_normalization(self, contexts, vocab):
        """For each context (a row of the last <= K tokens), the sum of p_mem(y | context) over all `vocab` next tokens.
        A valid distribution sums to <= 1. -> array of sums, one per context."""
        out = np.empty(len(contexts))
        y = np.arange(vocab, dtype=np.int64)
        for i, ctx in enumerate(contexts):
            rows = np.tile(np.asarray(ctx, dtype=np.int64), (vocab, 1))
            out[i] = self.features(rows, y)[2].sum()
        return out

    def occupancy(self):
        """Fraction of occupied cells per order: {'pairs': {k: f}, 'totals': {k: f}}."""
        return {"pairs": {k: float((self.pairs[k].cnt > 0).mean()) for k in self.orders},
                "totals": {k: float((self.totals[k].cnt > 0).mean()) for k in self.orders}}

    def nbytes(self):
        return sum(t.nbytes() for t in self.pairs.values()) + sum(t.nbytes() for t in self.totals.values())

    def snapshot_digest(self):
        """A 64-bit digest of all tables (for exactness tests)."""
        import hashlib
        h = hashlib.sha256()
        for k in self.orders:
            for t in (self.pairs[k], self.totals[k]):
                h.update(t.cnt.tobytes()); h.update(t.tag.tobytes())
        return h.hexdigest()[:16]
