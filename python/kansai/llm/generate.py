"""Text generation: prefill, decode loop, sampling, and a chat session
that reuses the KV cache across turns."""

import time

from .. import _core as core


class Generation:
    """What `Session.generate` returns."""

    def __init__(self, ids, prefill_tokens, prefill_seconds, decode_tokens, decode_seconds, stop_reason):
        self.ids = ids
        self.prefill_tokens = prefill_tokens
        self.prefill_seconds = prefill_seconds
        self.decode_tokens = decode_tokens
        self.decode_seconds = decode_seconds
        self.stop_reason = stop_reason       # "eos" | "length" | "stop" | "callback"

    @property
    def prefill_tps(self):
        return self.prefill_tokens / self.prefill_seconds if self.prefill_seconds > 0 else float("inf")

    @property
    def decode_tps(self):
        return self.decode_tokens / self.decode_seconds if self.decode_seconds > 0 else float("inf")


class Session:
    """A model + KV cache + the token history that cache holds.

    `generate(ids)` takes the FULL token sequence of the conversation so
    far; whatever prefix the cache already holds is reused (only the new
    suffix is run through the model), which is what makes multi-turn chat
    cheap: a turn pays for its new tokens, not for the whole transcript."""

    def __init__(self, model, max_len=4096, prefill_chunk=512, cache_dtype="float32", seed=0):
        self.model = model
        self.cache = model.new_cache(max_len, dtype=cache_dtype)
        self.tokens = []                 # ids the cache currently holds
        self.prefill_chunk = prefill_chunk
        self.sampler = core.Sampler(seed)

    def reset(self):
        self.cache.length = 0
        self.tokens = []

    def _sync(self, ids):
        """Make the cache hold exactly ids[:-1]'s prefix reusable; return the suffix still to feed."""
        n = 0
        limit = min(len(self.tokens), len(ids) - 1)   # always leave >= 1 token to run for fresh logits
        while n < limit and self.tokens[n] == ids[n]:
            n += 1
        self.cache.truncate(n)
        self.tokens = self.tokens[:n]
        return ids[n:]

    def prefill(self, ids):
        """Run `ids` (the suffix not yet cached) in chunks; returns the logits of the last one."""
        logits = None
        for i in range(0, len(ids), self.prefill_chunk):
            chunk = ids[i:i + self.prefill_chunk]
            logits = self.model.forward(chunk, self.cache)
            self.tokens.extend(chunk)
        return logits

    def generate(self, ids, max_new_tokens=256, temperature=0.7, top_k=40, top_p=0.95, min_p=0.0,
                 repetition_penalty=1.0, stop_ids=(), on_token=None):
        """Continue `ids`. `on_token(id)` is called for each generated token
        (return True to stop). Generation also stops on any id in `stop_ids`
        (which is not included in the result)."""
        ids = list(ids)
        if len(ids) + max_new_tokens > self.cache.max_len:
            max_new_tokens = self.cache.max_len - len(ids)
            if max_new_tokens <= 0:
                raise ValueError(f"prompt of {len(ids)} tokens doesn't fit the {self.cache.max_len}-token context")
        suffix = self._sync(ids)
        V = self.model.cfg.vocab_size
        t0 = time.perf_counter()
        logits = self.prefill(suffix)
        t1 = time.perf_counter()
        out, reason = [], "length"
        history = list(ids) if repetition_penalty != 1.0 else []
        td = time.perf_counter()
        for _ in range(max_new_tokens):
            tok = self.sampler.sample(logits, V, temperature, top_k, top_p, min_p, repetition_penalty, history)
            if tok in stop_ids:
                reason = "eos"
                break
            out.append(tok)
            if repetition_penalty != 1.0:
                history.append(tok)
            if on_token is not None and on_token(tok):
                reason = "callback"
                break
            if len(out) == max_new_tokens:
                break
            logits = self.model.forward([tok], self.cache)
            self.tokens.append(tok)
        t2 = time.perf_counter()
        return Generation(out, len(suffix), t1 - t0, len(out), t2 - td, reason)


def perplexity(model, ids, window=512):
    """Perplexity of the token sequence `ids` under the model: exp of the
    mean negative log-likelihood of each token given its left context,
    evaluated in non-overlapping windows of `window` tokens (each window
    starts with a fresh cache, so its first token is unconditioned and not
    scored). Lower is better; this is the standard measure of how much
    quantization hurt. Returns (perplexity, number of scored tokens)."""
    import math
    V = model.cfg.vocab_size
    total, count = 0.0, 0
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start:start + window]
        if len(chunk) < 2:
            break
        cache = model.new_cache(len(chunk))
        logits = model.forward(chunk, cache, last_only=False).reshape([len(chunk), V])
        nll = core.Tensor.token_nll(logits.slice(0, 0, len(chunk) - 1), chunk[1:])
        total += sum(nll.tolist())
        count += len(chunk) - 1
    return math.exp(total / count), count
