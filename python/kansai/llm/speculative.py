"""Speculative decoding: generate several tokens per pass over the big model.

Decoding one token reads every weight of the model once, so it is limited
by memory bandwidth, not arithmetic. A cheap *draft* guesses the next few
tokens; the big model then scores the current token plus all guesses in ONE
pass (the multi-row kernels read each weight block once for all of them)
and keeps the longest prefix it agrees with, plus one token of its own. The
output is exactly what the big model alone would have produced:

  * greedy (temperature 0): a guess is kept iff it IS the big model's
    argmax at that position -- the token stream is bit-identical to plain
    greedy decoding;
  * sampling: the Leviathan et al. / Chen et al. rejection scheme -- a
    guess `d` drawn from the draft's distribution q is accepted with
    probability min(1, p(d)/q(d)), otherwise a token is drawn from the
    normalized residual max(0, p - q) -- which provably samples from the
    big model's distribution p.

Drafts: `PromptLookup` (free: continues a repeat of the recent context,
very effective when the model is editing or quoting code or text already in
its context) and `ModelDraft` (a small model with the same vocabulary).
"""

import time

from .. import _core as core
from .generate import Generation, Session


class PromptLookup:
    """Draft by n-gram lookup: find the most recent earlier occurrence of the
    context's last n tokens (n from `max_ngram` down to `min_ngram`) and propose
    the tokens that followed it."""

    needs_distribution = False

    def __init__(self, max_ngram=3, min_ngram=1):
        self.max_ngram, self.min_ngram = max_ngram, min_ngram

    def propose(self, tokens, k, sampling=None):
        n_tok = len(tokens)
        for n in range(min(self.max_ngram, n_tok - 1), self.min_ngram - 1, -1):
            tail = tokens[n_tok - n:]
            # the latest earlier occurrence (search backwards, excluding the tail itself)
            for i in range(n_tok - n - 1, -1, -1):
                if tokens[i:i + n] == tail:
                    follow = tokens[i + n:i + n + k]
                    if follow:
                        return follow, None
        return [], None


class ModelDraft:
    """Draft with a small model sharing the target's vocabulary."""

    needs_distribution = True

    def __init__(self, model, max_len=4096, seed=1):
        self.model = model
        self.cache = model.new_cache(max_len)
        self.tokens = []
        self.sampler = core.Sampler(seed)

    def _sync(self, tokens):
        n = 0
        limit = min(len(self.tokens), len(tokens) - 1)
        while n < limit and self.tokens[n] == tokens[n]:
            n += 1
        self.cache.truncate(n)
        self.tokens = self.tokens[:n]
        return tokens[n:]

    def propose(self, tokens, k, sampling=None):
        """`sampling`: None for greedy, else the (temperature, top_k, top_p, min_p) tuple; returns the
        proposed tokens and (when sampling) the distribution each was drawn from."""
        V = self.model.cfg.vocab_size
        todo = self._sync(tokens)
        logits = None
        for i in range(0, len(todo), 256):
            chunk = todo[i:i + 256]
            logits = self.model.forward(chunk, self.cache)
            self.tokens.extend(chunk)
        out, dists = [], []
        for j in range(k):
            if sampling is None:
                tok = core.Tensor.argmax_rows(logits)[0]
            else:
                t, tk, tp, mp = sampling
                ids, probs = self.sampler.distribution(logits, V, t, tk, tp, mp, 1.0, [])
                tok = self.sampler.draw(ids, probs)
                dists.append(dict(zip(ids, probs)))
            out.append(tok)
            if j + 1 < k and self.cache.length < self.cache.max_len:
                logits = self.model.forward([tok], self.cache)
                self.tokens.append(tok)
        return out, (dists if sampling is not None else None)


class SpeculativeSession(Session):
    """A `Session` whose `generate` uses a draft to emit several tokens per pass.
    `draft_k` is the number of tokens guessed per pass."""

    def __init__(self, model, draft, draft_k=4, adaptive=True, **kw):
        super().__init__(model, **kw)
        self.draft = draft
        self.draft_k = min(draft_k, 7)   # the multi-row kernels handle up to 8 rows per pass
        self.adaptive = adaptive
        self.stats = {"rounds": 0, "drafted": 0, "accepted": 0, "plain_rounds": 0}
        # adaptive controller state: P(a guess is accepted) as a Beta-like running estimate, the measured
        # cost of an S-token pass relative to a 1-token pass, and the cost of drafting one token
        self._acc_hits, self._acc_trials = 3.0, 5.0       # prior: 0.6, worth five observations
        self._cost = None
        self._draft_unit = 0.0
        self._since_probe = 0

    # -- the adaptive controller -------------------------------------------------

    def calibrate(self):
        """Time passes of 1..draft_k+1 tokens on the real model at the current context, so the controller
        knows what verifying a few extra tokens actually costs on THIS machine and model."""
        import time as _t
        cached = getattr(self.model, "_spec_calibration", {}).get(self.draft_k)
        if cached is not None:
            self._t1, self._cost = cached
            return
        c, base = self.cache, self.cache.length
        times = {}
        for S in range(1, self.draft_k + 2):
            if base + S > c.max_len:
                break
            best = float("inf")
            for _ in range(2):
                t = _t.perf_counter()
                self.model.forward([0] * S, c, last_only=False)
                best = min(best, _t.perf_counter() - t)
                c.truncate(base)
            times[S] = best
        self._t1 = times[1]
        self._cost = {S: t / times[1] for S, t in times.items()}
        # the cost curve belongs to the model + machine: later sessions reuse it
        if not hasattr(self.model, "_spec_calibration"):
            self.model._spec_calibration = {}
        self.model._spec_calibration[self.draft_k] = (self._t1, self._cost)

    @property
    def accept_estimate(self):
        return self._acc_hits / self._acc_trials

    def _choose_k(self, available):
        """The number of guesses (0..available) maximizing expected tokens per unit cost:
        (1 + a + ... + a^k) / (T_{k+1}/T_1 + k * draft_cost). k = 0 is plain decoding."""
        if not self.adaptive or self._cost is None:
            return available
        a = min(0.999, max(0.0, self.accept_estimate))
        best_k, best = 0, 1.0
        for k in range(1, min(available, max(self._cost) - 1) + 1):
            gain = ((1 - a ** (k + 1)) / (1 - a)) / (self._cost[k + 1] + k * self._draft_unit)
            if gain > best * 1.02:
                best_k, best = k, gain
        # when plain decoding looks best, still probe now and then so a change of text can be noticed
        self._since_probe += 1
        if best_k == 0 and available > 0 and self._since_probe >= 12:
            self._since_probe = 0
            return min(2, available)
        return best_k

    def generate(self, ids, max_new_tokens=256, temperature=0.7, top_k=40, top_p=0.95, min_p=0.0,
                 repetition_penalty=1.0, stop_ids=(), on_token=None):
        ids = list(ids)
        if len(ids) + max_new_tokens > self.cache.max_len:
            max_new_tokens = self.cache.max_len - len(ids)
            if max_new_tokens <= 0:
                raise ValueError(f"prompt of {len(ids)} tokens doesn't fit the {self.cache.max_len}-token context")
        greedy = temperature <= 0
        V = self.model.cfg.vocab_size
        sampler = self.sampler
        samp = None if greedy else (temperature, top_k, top_p, min_p)

        def dist(logits_row, history):
            ids_, probs = sampler.distribution(logits_row, V, temperature, top_k, top_p, min_p, repetition_penalty, history)
            return dict(zip(ids_, probs))

        suffix = self._sync(ids)
        t0 = time.perf_counter()
        logits = self.prefill(suffix)
        t1 = time.perf_counter()
        full = list(ids)                  # prompt + everything emitted so far
        out, reason = [], "length"
        use_hist = repetition_penalty != 1.0
        if greedy:
            pending = core.Tensor.argmax_rows(logits)[0] if not use_hist else \
                sampler.sample(logits, V, 0.0, 0, 1.0, 0.0, repetition_penalty, full)
        else:
            pending = sampler.sample(logits, V, temperature, top_k, top_p, min_p, repetition_penalty, full if use_hist else [])
        td = time.perf_counter()
        stopped = False
        while True:
            tok0 = pending
            if tok0 in stop_ids:
                reason = "eos"
                break
            out.append(tok0)
            full.append(tok0)
            if on_token is not None and on_token(tok0):
                reason = "callback"
                break
            if len(out) >= max_new_tokens:
                break
            if self.adaptive and self._cost is None:
                self.calibrate()
            room = max_new_tokens - len(out)
            k_cap = min(self.draft_k, room, self.cache.max_len - self.cache.length - 1)
            k_eff = self._choose_k(k_cap) if k_cap > 0 else 0
            drafts, qs = ([], None)
            if k_eff > 0:
                td0 = time.perf_counter()
                drafts, qs = self.draft.propose(full, k_eff, samp)
                if drafts and self.adaptive and getattr(self, "_t1", 0) > 0:
                    unit = (time.perf_counter() - td0) / len(drafts) / self._t1
                    self._draft_unit = unit if self._draft_unit == 0 else 0.7 * self._draft_unit + 0.3 * unit
            L = self.cache.length
            feed = [tok0] + drafts
            lg = self.model.forward(feed, self.cache, last_only=False)           # (1, len(feed), V)
            self.tokens.extend(feed)
            self.stats["rounds"] += 1
            self.stats["drafted"] += len(drafts)

            a = 0
            if greedy and not use_hist:
                preds = core.Tensor.argmax_rows(lg)
                while a < len(drafts) and preds[a] == drafts[a]:
                    a += 1
                pending = preds[a]
            else:
                pending = None
                for i, d in enumerate(drafts):
                    hist = (full + drafts[:i]) if use_hist else []
                    row = lg.slice(1, i, i + 1)
                    if greedy:   # greedy with a repetition penalty: argmax of the penalized logits
                        want = sampler.sample(row, V, 0.0, 0, 1.0, 0.0, repetition_penalty, hist)
                        if want == d:
                            a += 1
                            continue
                        pending = want
                        break
                    p = dist(row, hist)
                    q = qs[i] if qs is not None else {d: 1.0}
                    if sampler.uniform() * q.get(d, 1e-30) < p.get(d, 0.0):      # accept w.p. min(1, p/q)
                        a += 1
                        continue
                    resid = {t: max(0.0, pv - q.get(t, 0.0)) for t, pv in p.items()}
                    z = sum(resid.values())
                    if z <= 0:
                        resid, z = p, 1.0
                    keys = list(resid)
                    pending = sampler.draw(keys, [resid[t] / z for t in keys])
                    break
                if pending is None:   # every guess accepted: the bonus token comes from the last row
                    hist = (full + drafts) if use_hist else []
                    row = lg.slice(1, len(drafts), len(drafts) + 1)
                    pending = sampler.sample(row, V, 0.0 if greedy else temperature, 0 if greedy else top_k,
                                             1.0 if greedy else top_p, 0.0 if greedy else min_p, repetition_penalty, hist)
            self.stats["accepted"] += a
            if drafts:
                # exponentially forget old evidence (window of about 40 guesses)
                self._acc_hits = self._acc_hits * 0.97 ** len(drafts) + a
                self._acc_trials = self._acc_trials * 0.97 ** len(drafts) + len(drafts)
            else:
                self.stats["plain_rounds"] += 1

            # emit the accepted guesses (honouring stop ids and the length limit), then drop the rejected rows
            kept = 0
            for d in drafts[:a]:
                if d in stop_ids:
                    reason, stopped = "eos", True
                    break
                out.append(d)
                full.append(d)
                kept += 1
                if on_token is not None and on_token(d):
                    reason, stopped = "callback", True
                    break
                if len(out) >= max_new_tokens:
                    stopped = True
                    break
            self.cache.truncate(L + 1 + kept)
            del self.tokens[L + 1 + kept:]
            if stopped:
                break
        t2 = time.perf_counter()
        return Generation(out, len(suffix), t1 - t0, len(out), t2 - td, reason)

    def acceptance(self):
        s = self.stats
        return s["accepted"] / s["drafted"] if s["drafted"] else 0.0
