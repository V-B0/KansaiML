"""A Llama-family decoder that runs on compressed weights.

Every big matrix lives as a `PackedWeight` (4-8 bits per weight) and the
matmuls consume it directly -- there is never a float32 copy of a weight
matrix, so a model whose float32 weights would need 12 GB runs in ~1 GB.
Only the small tensors (norm scales, biases, rotary tables) are float32.

Attention is grouped-query: with n_heads query heads sharing n_kv key/value
heads, the queries of one KV group are folded into the sequence axis,

    q: (B, n_heads, S, hd) -> (B, n_kv, group*S, hd)

so one batched matmul against that group's (B, n_kv, T, hd) key cache
scores every query head at once, and the KV cache is never replicated.
"""

from .. import _core as core
from .config import LlamaConfig, rope_tables


FUSED_MAX_S = 8


class KVCache:
    """Pre-allocated key/value cache: per layer a (B, n_kv, max_len, hd)
    tensor pair, written in place with `slice_assign_`. `length` is the
    number of positions filled so far."""

    def __init__(self, cfg, max_len, batch=1, dtype="float32"):
        self.k = [core.zeros([batch, cfg.num_key_value_heads, max_len, cfg.head_dim], dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.v = [core.zeros([batch, cfg.num_key_value_heads, max_len, cfg.value_dim], dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.max_len = max_len
        self.batch = batch
        self.length = 0

    def nbytes(self):
        return sum(t.nbytes for t in self.k) + sum(t.nbytes for t in self.v)

    def truncate(self, length):
        """Roll back to `length` positions (e.g. to re-run from a shared prefix)."""
        if not 0 <= length <= self.length:
            raise ValueError("truncate length out of range")
        self.length = length


class KeyRows:
    """A per-head key matrix given by its transpose: older deepseek2 files store the rows that expand a latent into
    a key, and the absorbed form multiplies a query by those rows from the left."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = [rows.shape[1], rows.shape[0]]
        self.nbytes = rows.nbytes

    def matmul(self, x):
        return x.matmul(self.rows)


class LatentAttention:
    """Multi-head latent attention in its absorbed form, as Kimi K2's files store it. Each position caches one
    shared key, a latent part plus a rotary part, and the latent part again as its value. Each query's non-rotary
    part goes through its head's own k_b, so scoring needs only the latent keys; each head's result goes through
    its own v_b. The cache therefore costs (kv_lora + rope + kv_lora) floats per position, not per head. With q_a None,
    q_b is a full query matrix from the hidden state, as in DeepSeek-V2-Lite's files."""

    def __init__(self, q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, cfg):
        self.q_a, self.q_a_norm, self.q_b, self.kv_a, self.kv_a_norm = q_a, q_a_norm, q_b, kv_a, kv_a_norm
        self.k_b, self.v_b = k_b, v_b            # one PackedWeight per head
        self.cfg = cfg
        # the file's rotary dimensions rotate in adjacent pairs; core.rope rotates i with i + R/2
        R = cfg.rope_dim
        self.pairs = list(range(0, R, 2)) + list(range(1, R, 2))

    def _per_head(self, x, weights, S):
        """x: (B, heads, S, n) -> (B*S, heads * m), each head through its own weight."""
        B, n = x.shape[0], x.shape[3]
        return core.cat([w.matmul(x.slice(1, h, h + 1).reshape([B * S, n])) for h, w in enumerate(weights)], 1)

    def forward(self, h, cache, li, pos, S, cos, sin):
        """h: (B, S, hidden) -> the attention context (B, S, heads * value_dim_mla)."""
        cfg = self.cfg
        B, nh, K, R, L = h.shape[0], cfg.num_attention_heads, cfg.head_dim_mla, cfg.rope_dim, cfg.kv_lora_rank
        low = h if self.q_a is None else self.q_a.matmul(h).rms_norm(self.q_a_norm, cfg.rms_norm_eps)
        q = self.q_b.matmul(low).reshape([B, S, nh, K]).transpose(1, 2)
        kv = self.kv_a.matmul(h)
        latent = kv.slice(2, 0, L).rms_norm(self.kv_a_norm, cfg.rms_norm_eps).reshape([B, 1, S, L])
        key_rope = kv.slice(2, L, L + R).reshape([B, 1, S, R]).index_select(3, self.pairs).rope(cos, sin, pos)
        query_rope = q.slice(3, K - R, K).index_select(3, self.pairs).rope(cos, sin, pos)
        absorbed = self._per_head(q.slice(3, 0, K - R), self.k_b, S).reshape([B, S, nh, L]).transpose(1, 2)
        cache.k[li].slice_assign_(2, pos, core.cat([latent, key_rope], 3))
        cache.v[li].slice_assign_(2, pos, latent)
        T = pos + S
        query = core.cat([absorbed, query_rope], 3).reshape([B, 1, nh * S, L + R]).mul(core.from_flat([cfg.attn_scale], [1]))
        scores = query.matmul(cache.k[li].slice(2, 0, T).transpose(2, 3))     # (B, 1, heads * S, T)
        ctx = scores.causal_softmax(S, pos).matmul(cache.v[li].slice(2, 0, T)).reshape([B, nh, S, L])
        return self._per_head(ctx, self.v_b, S).reshape([B, S, nh * cfg.value_dim_mla])


class MoEFeedForward:
    """A router over experts in place of the MLP: for each position, the softmax (or sigmoid) of a linear gate picks
    the top experts, optionally after adding a per-expert bias that affects only the choice. Their unbiased weights
    are renormalized to sum to 1 (unless normalize is off) and then scaled, and each picked expert's SwiGLU block runs
    only on the positions that picked it. Only the picked experts' weights are ever read, so the rest stay on disk. A shared expert, if
    there is one, runs on every position and is added unweighted."""

    def __init__(self, router, gate_up, down, gating="softmax", bias=None, scale=1.0, shared=None, normalize=True):
        self.router = router.transpose(0, 1)    # (hidden, experts): positions x this = (positions, experts)
        self.gate_up, self.down = gate_up, down  # one PackedWeight per expert
        self.gating, self.scale, self.normalize = gating, scale, normalize
        self.bias = bias.tolist() if bias is not None else None
        self.shared = shared                     # (gate_up, down) or None
        self.on_experts = None                   # called with the experts a chunk needs, before any is read (see stream.py)
        self.remote = None                       # sends some experts to other processes, returns {expert: wait} (see pool.py)
        self.on_outputs = None                   # called with (h, by_expert, outputs, shared) once every expert has run (receipt.py)

    def picks(self, h, top):
        """h: (n, hidden) -> per position its [(expert, weight)], heaviest choice first."""
        n, E = h.shape[0], self.router.shape[1]
        logits = h.matmul(self.router)
        p = (logits.sigmoid() if self.gating == "sigmoid" else logits.softmax(1)).tolist()
        out = []
        for i in range(n):
            row = p[i * E:(i + 1) * E]
            chosen = row if self.bias is None else [a + b for a, b in zip(row, self.bias)]
            best = sorted(range(E), key=lambda e: (-chosen[e], e))[:top]
            total = max(sum(row[e] for e in best), 6.103515625e-5) if self.normalize else 1.0    # llama.cpp's clamp: the smallest float16
            out.append([(e, self.scale * row[e] / total) for e in best])
        return out

    def forward(self, h, top, I):
        """h: (n, hidden) -> (n, hidden)."""
        n, D = h.shape
        by_expert = {}
        chosen_all = self.picks(h, top)
        for i, chosen in enumerate(chosen_all):
            for e, w in chosen:
                by_expert.setdefault(e, ([], []))
                by_expert[e][0].append(i)
                by_expert[e][1].append(w)
        # remote experts are computed elsewhere while this process works; on_experts may return {expert: wait} for reads
        # still landing: the shared expert and the resident experts run first, the rest as their reads finish.
        # Outputs are summed in the router's order either way, so bits don't change.
        remote = (self.remote(by_expert, h) if self.remote is not None else None) or {}
        local = {e: v for e, v in by_expert.items() if e not in remote} if remote else by_expert
        pending = (self.on_experts(local, h) if self.on_experts is not None else None) or {}
        shared = self._shared(h) if self.shared is not None and (pending or remote) else None
        ys = {}
        for e in sorted(local, key=lambda e: e in pending):
            if e in pending:
                pending[e]()
            gu = self.gate_up[e].matmul(h.index_select(0, by_expert[e][0]))
            ys[e] = self.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I)))
        for e, wait in remote.items():
            ys[e] = wait()
        out = core.zeros([n, D])
        if n > 1 and core.batch_invariant():
            # each row adds its experts in its own router order, as it does alone (where that is by_expert's order)
            at = {e: {r: j for j, r in enumerate(rows)} for e, (rows, _) in by_expert.items()}
            for k in range(max(len(c) for c in chosen_all)):
                groups = {}
                for i, chosen in enumerate(chosen_all):
                    if k < len(chosen):
                        e, w = chosen[k]
                        g = groups.setdefault(e, ([], [], []))
                        g[0].append(i); g[1].append(at[e][i]); g[2].append(w)
                for e, (rows, src, weights) in groups.items():
                    core.rows_add_weighted(out, ys[e].index_select(0, src), rows, weights)
        else:
            for e, (rows, weights) in by_expert.items():
                core.rows_add_weighted(out, ys[e], rows, weights)
        if self.shared is not None:
            shared = shared if shared is not None else self._shared(h)
            out = out.add(shared)
        if self.on_outputs is not None:
            self.on_outputs(h, by_expert, ys, shared)
        return out

    def _shared(self, h):
        gu = self.shared[0].matmul(h)
        Is = gu.shape[1] // 2
        return self.shared[1].matmul(gu.slice(1, 0, Is).swiglu(gu.slice(1, Is, 2 * Is)))


class LlamaLayer:
    def __init__(self, attn_norm, qkv, qkv_bias, o, mlp_norm, gate_up=None, down=None, q_norm=None, k_norm=None, moe=None, mla=None):
        self.attn_norm, self.qkv, self.qkv_bias, self.o = attn_norm, qkv, qkv_bias, o
        self.mlp_norm, self.gate_up, self.down = mlp_norm, gate_up, down
        self.q_norm, self.k_norm = q_norm, k_norm
        self.moe = moe
        self.mla = mla


class LlamaModel:
    def __init__(self, cfg, embed, layers, final_norm, lm_head):
        self.cfg = cfg
        self.embed = embed            # (vocab, hidden) float tensor, typically a bf16 memory map
        self.layers = layers
        self.final_norm = final_norm  # (hidden,) float32
        self.lm_head = lm_head        # PackedWeight (vocab, hidden)
        self._rope_n = 0
        self._rope = None
        # Optional experiment hook: act_filter(kind, layer, tensor) -> tensor is applied to the INPUT of every
        # projection (kind in "qkv", "o", "gate_up", "down"). Used by the activation-sparsity experiments
        # (see KANSAI_PROTOCOL.md, Gate 1); None (the default) leaves the forward pass untouched.
        self.act_filter = None
        # Optional hook: on_layer(li, x, cache, pos, S) after each layer, with its output and the cache it wrote
        # (receipt.py). None leaves the forward pass untouched.
        self.on_layer = None

    # -- bookkeeping -------------------------------------------------------

    def packed_weights(self):
        for i, l in enumerate(self.layers):
            if l.mla is not None:
                m = l.mla
                for name, w in (("q_a", m.q_a), ("q_b", m.q_b), ("kv_a", m.kv_a)):
                    if w is not None:
                        yield f"layers.{i}.{name}", w
                for h, (kb, vb) in enumerate(zip(m.k_b, m.v_b)):
                    yield f"layers.{i}.heads.{h}.k_b", kb
                    yield f"layers.{i}.heads.{h}.v_b", vb
            else:
                yield f"layers.{i}.qkv", l.qkv
            yield f"layers.{i}.o", l.o
            if l.moe is not None:
                for e, (gu, d) in enumerate(zip(l.moe.gate_up, l.moe.down)):
                    yield f"layers.{i}.experts.{e}.gate_up", gu
                    yield f"layers.{i}.experts.{e}.down", d
                if l.moe.shared is not None:
                    yield f"layers.{i}.shared.gate_up", l.moe.shared[0]
                    yield f"layers.{i}.shared.down", l.moe.shared[1]
            else:
                yield f"layers.{i}.gate_up", l.gate_up
                yield f"layers.{i}.down", l.down
        yield "lm_head", self.lm_head

    def nbytes(self):
        """Resident bytes of everything but the (memory-mapped) embedding table."""
        total = sum(w.nbytes for _, w in self.packed_weights())
        for l in self.layers:
            for t in (l.attn_norm, l.mlp_norm, l.qkv_bias, l.q_norm, l.k_norm):
                if t is not None:
                    total += t.nbytes
        return total + self.final_norm.nbytes

    def num_parameters(self):
        n = self.cfg.vocab_size * self.cfg.hidden_size  # embedding
        for _, w in self.packed_weights():
            r, c = w.shape
            n += r * c
        if self.cfg.tie_word_embeddings:
            n -= self.cfg.vocab_size * self.cfg.hidden_size  # lm_head counted once
        return n

    def new_cache(self, max_len=None, batch=1, dtype="float32"):
        return KVCache(self.cfg, max_len or min(self.cfg.max_position_embeddings, 4096), batch, dtype)

    def _tables(self, n):
        if n > self._rope_n:
            size = max(n, 2 * self._rope_n, 256)
            if self.cfg.head_dim_mla:                  # only the rotary part rotates, so 1/sqrt(hd) is applied to the whole query
                both = rope_tables(self.cfg, size, self.cfg.rope_attn_factor)
                self._rope = (both, both)
            else:
                scale = self.cfg.head_dim ** -0.5
                self._rope = (rope_tables(self.cfg, size, scale), rope_tables(self.cfg, size, 1.0))
            self._rope_n = size
        return self._rope

    # -- forward -----------------------------------------------------------

    def _layer(self, li, L, x, cache, pos, S, B, T, fused, flt, qcos, qsin, kcos, ksin):
        """One layer on x (B, S, hidden) at positions pos..pos+S, writing its rows of `cache`; returns the new x."""
        cfg = self.cfg
        D, nh, nkv, hd, g = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.group
        h = x.rms_norm(L.attn_norm, cfg.rms_norm_eps)
        if flt:
            h = flt("qkv", li, h)
        if L.mla is not None:
            ctx = L.mla.forward(h, cache, li, pos, S, kcos, ksin)
            if flt:
                ctx = flt("o", li, ctx)
            x = x.add(L.o.matmul(ctx))
            h = x.rms_norm(L.mlp_norm, cfg.rms_norm_eps)
            if L.moe is not None:
                x = x.add(L.moe.forward(h.reshape([B * S, D]), cfg.num_experts_per_tok, cfg.intermediate_size).reshape([B, S, D]))
            else:
                gu = L.gate_up.matmul(h)
                I = cfg.dense_intermediate_size
                x = x.add(L.down.matmul(gu.slice(2, 0, I).swiglu(gu.slice(2, I, 2 * I))))
            return x
        qkv = L.qkv.matmul(h)
        if L.qkv_bias is not None:
            qkv = qkv.add(L.qkv_bias)
        if fused:
            # decode / short chunks: one kernel from the qkv projection to the attention context
            ctx = core.decode_attention(qkv, cache.k[li], cache.v[li], qcos, qsin, kcos, ksin, nh, nkv, hd,
                                        pos, L.q_norm, L.k_norm, cfg.rms_norm_eps)
        else:
            q = qkv.slice(2, 0, nh * hd).reshape([B, S, nh, hd])
            k = qkv.slice(2, nh * hd, (nh + nkv) * hd).reshape([B, S, nkv, hd])
            v = qkv.slice(2, (nh + nkv) * hd, (nh + 2 * nkv) * hd).reshape([B, S, nkv, hd])
            if L.q_norm is not None:
                q = q.rms_norm(L.q_norm, cfg.rms_norm_eps)
                k = k.rms_norm(L.k_norm, cfg.rms_norm_eps)
            q = q.transpose(1, 2).rope(qcos, qsin, pos)        # (B, nh, S, hd), pre-scaled by 1/sqrt(hd)
            k = k.transpose(1, 2).rope(kcos, ksin, pos)        # (B, nkv, S, hd)
            v = v.transpose(1, 2)
            cache.k[li].slice_assign_(2, pos, k)
            cache.v[li].slice_assign_(2, pos, v)
            K = cache.k[li].slice(2, 0, T)
            V = cache.v[li].slice(2, 0, T)
            scores = q.reshape([B, nkv, g * S, hd]).matmul(K.transpose(2, 3))   # (B, nkv, g*S, T)
            ctx = scores.causal_softmax(S, pos).matmul(V)                       # (B, nkv, g*S, hd)
            ctx = ctx.reshape([B, nh, S, hd]).transpose(1, 2).reshape([B, S, nh * hd])
        if flt:
            ctx = flt("o", li, ctx)
        x = x.add(L.o.matmul(ctx))
        h = x.rms_norm(L.mlp_norm, cfg.rms_norm_eps)
        if L.moe is not None:
            x = x.add(L.moe.forward(h.reshape([B * S, D]), cfg.num_experts_per_tok, cfg.intermediate_size).reshape([B, S, D]))
            return x
        if flt:
            h = flt("gate_up", li, h)
        gu = L.gate_up.matmul(h)
        I = cfg.intermediate_size
        act = gu.slice(2, 0, I).swiglu(gu.slice(2, I, 2 * I))
        if flt:
            act = flt("down", li, act)
        x = x.add(L.down.matmul(act))
        return x

    def forward_layer(self, li, x, cache, pos):
        """Layer li alone on x (B, S, hidden) at positions pos..pos+S, with `cache` holding that layer's rows before
        pos: the same arithmetic as inside forward. For checking one step of a receipt (receipt.py)."""
        B, S = x.shape[0], x.shape[1]
        T = pos + S
        (qcos, qsin), (kcos, ksin) = self._tables(T)
        fused = S <= FUSED_MAX_S and cache.k[0].dtype == core.DType.float32 and not core.batch_invariant()
        with _no_grad():
            return self._layer(li, self.layers[li], x, cache, pos, S, B, T, fused, self.act_filter, qcos, qsin, kcos, ksin)

    def forward(self, ids, cache, last_only=True):
        """Run `ids` (a list of token ids, or a list of such lists for a
        batch) through the model, appending to `cache`. Returns float32
        logits of shape (B, 1, vocab) -- the last position only, which is
        all that generation needs and saves the (S x vocab) head matmul --
        or (B, S, vocab) with last_only=False."""
        cfg = self.cfg
        if ids and not isinstance(ids[0], (list, tuple)):
            ids = [ids]
        B, S = len(ids), len(ids[0])
        if B != cache.batch:
            raise ValueError(f"batch {B} doesn't match the cache's batch {cache.batch}")
        if any(len(r) != S for r in ids):
            raise ValueError("all sequences in a batch must have the same length")
        pos = cache.length
        T = pos + S
        if T > cache.max_len:
            raise ValueError(f"sequence of {T} tokens exceeds the cache's max_len {cache.max_len}")
        (qcos, qsin), (kcos, ksin) = self._tables(T)
        flat = [t for row in ids for t in row]
        if any(t < 0 or t >= cfg.vocab_size for t in flat):
            raise ValueError("token id outside the vocabulary")

        D, nh, nkv, hd, g = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.group
        if isinstance(self.embed, core.PackedWeight):
            x = self.embed.gather_rows(flat).reshape([B, S, D])
        else:
            x = self.embed.index_select(0, flat).to("float32").reshape([B, S, D])

        # Short chunks (decode, speculative) take the fused kernel; long prefill chunks use batched
        # matmuls (AMX sgemm), which beat a hand-written loop once S is large.
        fused = S <= FUSED_MAX_S and cache.k[0].dtype == core.DType.float32 and not core.batch_invariant()
        flt = self.act_filter
        with _no_grad():
            for li, L in enumerate(self.layers):
                x = self._layer(li, L, x, cache, pos, S, B, T, fused, flt, qcos, qsin, kcos, ksin)
                if self.on_layer is not None:
                    self.on_layer(li, x, cache, pos, S)

            cache.length = T
            if last_only:
                x = x.slice(1, S - 1, S)
            x = x.rms_norm(self.final_norm, cfg.rms_norm_eps)
            return self.lm_head.matmul(x)


class _no_grad:
    def __enter__(self):
        self._prev = core.grad_enabled()
        core.set_grad_enabled(False)

    def __exit__(self, *a):
        core.set_grad_enabled(self._prev)
