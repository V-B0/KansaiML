"""A tiny random model in Kimi K2's GGUF layout (split into two shards), and an independent float64 numpy model of it.
With lite=True, DeepSeek-V2-Lite's older layout instead: one attn_q, one unsplit attn_kv_b, a softmax router with
unnormalized weights, no selection bias.

The numpy model is written from llama.cpp's deepseek2 graph and ggml's rotary code, not from Kansai: rotary dimensions
rotate in adjacent pairs, as in the file. It shares nothing with Kansai beyond the element-wise block definitions."""

import math
import os

import numpy as np

from _gguf_writer import I32, U16, write_gguf
from _kquant_ref import ref_dequant

F32, Q2, Q3, Q4, Q6, Q80 = 0, 10, 11, 12, 14, 8
FMT = {Q2: "gguf_q2_k", Q3: "gguf_q3_k", Q4: "gguf_q4_k", Q6: "gguf_q6_k"}
BYTES = {Q2: 84, Q3: 110, Q4: 144, Q6: 210}
SIZE = dict(H=256, I=256, DENSE=512, L=3, NH=8, K=64, R=32, VM=32, KV=256, QL=256, E=12, TOP=3, V=300, FACTOR=64.0, ORIG=4096, BASE=50000.0, LOGMUL=0.1, SCALE=2.827, EPS=1e-5)


def q80_value(raw):
    """(rows, blocks, 34) -> (rows, blocks * 32): each block a float16 scale, then 32 int8 codes."""
    d = raw[..., 0:2].copy().view(np.float16).astype(np.float64)
    q = raw[..., 2:34].copy().view(np.int8).astype(np.float64)
    return (d * q).reshape(raw.shape[0], -1)


def q80_blocks(rng, rows, cols, lo=4e-4, hi=2e-3):
    nb = cols // 32
    raw = rng.integers(0, 256, size=(rows, nb, 34), dtype=np.uint8)
    raw[:, :, 0:2] = rng.uniform(lo, hi, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    return raw


def kq_blocks(rng, ty, rows, cols):
    nb = cols // 256
    raw = rng.integers(0, 256, size=(rows, nb, BYTES[ty]), dtype=np.uint8)
    f = lambda lo, hi: rng.uniform(lo, hi, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    if ty == Q2:
        raw[:, :, 80:82], raw[:, :, 82:84] = f(1e-3, 4e-3), f(1e-3, 4e-3)
    elif ty == Q3:
        raw[:, :, 108:110] = f(1e-3, 4e-3)
    elif ty == Q4:
        raw[:, :, 0:2], raw[:, :, 2:4] = f(1e-4, 4e-4), f(1e-4, 4e-4)
    else:
        raw[:, :, 208:210] = f(4e-5, 1.2e-4)
    return raw


def build_k2(dirpath, seed=7, c=SIZE, plain=False, lite=False):
    """Write NAME-0000i-of-00002.gguf; returns (first shard's path, the weights as float64 by GGUF name). With plain=True
    the same weights are stored as float32, so an engine reading the file has no activation rounding to do."""
    rng = np.random.default_rng(seed)
    H, I, L, NH, K, R, VM, KV, QL, E, TOP, V = (c[x] for x in ("H", "I", "L", "NH", "K", "R", "VM", "KV", "QL", "E", "TOP", "V"))
    arch = "deepseek2"
    meta = {"general.architecture": arch, "general.type": "model", f"{arch}.block_count": L, f"{arch}.context_length": 1024, f"{arch}.embedding_length": H,
            f"{arch}.feed_forward_length": c["DENSE"], f"{arch}.attention.head_count": NH, f"{arch}.attention.head_count_kv": 1,
            f"{arch}.rope.scaling.type": "yarn", f"{arch}.rope.scaling.factor": c["FACTOR"], f"{arch}.rope.scaling.original_context_length": c["ORIG"],
            f"{arch}.rope.scaling.yarn_beta_fast": 32.0, f"{arch}.rope.scaling.yarn_beta_slow": 1.0, f"{arch}.rope.freq_base": c["BASE"],
            f"{arch}.attention.layer_norm_rms_epsilon": c["EPS"], f"{arch}.expert_used_count": TOP, f"{arch}.expert_group_count": 1, f"{arch}.expert_group_used_count": 1,
            f"{arch}.expert_gating_func": 2, f"{arch}.leading_dense_block_count": 1, f"{arch}.vocab_size": V, f"{arch}.attention.q_lora_rank": QL,
            f"{arch}.attention.kv_lora_rank": KV, f"{arch}.attention.key_length": KV + R, f"{arch}.attention.value_length": KV, f"{arch}.attention.key_length_mla": K,
            f"{arch}.attention.value_length_mla": VM, f"{arch}.expert_feed_forward_length": I, f"{arch}.expert_count": E, f"{arch}.expert_shared_count": 1,
            f"{arch}.expert_weights_scale": c["SCALE"], f"{arch}.expert_weights_norm": True, f"{arch}.rope.dimension_count": R,
            f"{arch}.rope.scaling.yarn_log_multiplier": c["LOGMUL"], "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "default",
            "tokenizer.ggml.tokens": [f"tok{i}" for i in range(V)], "tokenizer.ggml.token_type": [1] * V, "tokenizer.ggml.merges": ["t o"],
            "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2, "tokenizer.ggml.padding_token_id": 3}
    if lite:
        for k in ("attention.q_lora_rank", "attention.key_length_mla", "attention.value_length_mla", "expert_gating_func", "expert_weights_norm"):
            del meta[f"{arch}.{k}"]
        meta.update({f"{arch}.attention.key_length": K, f"{arch}.attention.value_length": VM, f"{arch}.attention.head_count_kv": NH, f"{arch}.expert_shared_count": 2})
    W, tensors = {}, []

    def mat(name, ty, r, cols):
        raw = q80_blocks(rng, r, cols) if ty == Q80 else kq_blocks(rng, ty, r, cols)
        tensors.append((name, [r, cols], ty, raw.tobytes()))
        W[name] = q80_value(raw) if ty == Q80 else ref_dequant(FMT[ty], raw).reshape(r, -1)

    def cube(name, ty, n, r, cols):                            # n matrices one after another, as GGUF stores experts and per-head weights
        raw = q80_blocks(rng, n * r, cols) if ty == Q80 else kq_blocks(rng, ty, n * r, cols)
        tensors.append((name, [n, r, cols], ty, raw.tobytes()))
        val = q80_value(raw) if ty == Q80 else ref_dequant(FMT[ty], raw).reshape(n * r, -1)
        W[name] = val.reshape(n, r, cols)

    def vec(name, n, base=1.0, sd=0.2):
        v = (base + sd * rng.normal(size=n)).astype(np.float32)
        tensors.append((name, [n], F32, v.tobytes()))
        W[name] = v.astype(np.float64)

    mat("token_embd.weight", Q2, V, H)
    for i in range(L):
        b = f"blk.{i}."
        vec(b + "attn_norm.weight", H)
        if lite:
            mat(b + "attn_q.weight", Q4, NH * K, H)
        else:
            mat(b + "attn_q_a.weight", Q4, QL, H)
            vec(b + "attn_q_a_norm.weight", QL)
            mat(b + "attn_q_b.weight", Q4, NH * K, QL)
        mat(b + "attn_kv_a_mqa.weight", Q80, KV + R, H)
        vec(b + "attn_kv_a_norm.weight", KV)
        if lite:
            mat(b + "attn_kv_b.weight", Q6, NH * (K - R + VM), KV)
        else:
            cube(b + "attn_k_b.weight", Q80, NH, KV, K - R)
            cube(b + "attn_v_b.weight", Q80, NH, VM, KV)
        mat(b + "attn_output.weight", Q4, H, NH * VM)
        vec(b + "ffn_norm.weight", H)
        if i < meta[f"{arch}.leading_dense_block_count"]:
            mat(b + "ffn_gate.weight", Q2, c["DENSE"], H)
            mat(b + "ffn_up.weight", Q2, c["DENSE"], H)
            mat(b + "ffn_down.weight", Q3, H, c["DENSE"])
        else:
            router = rng.normal(0, 0.12, size=(E, H)).astype(np.float32)
            tensors.append((b + "ffn_gate_inp.weight", [E, H], F32, router.tobytes()))
            W[b + "ffn_gate_inp.weight"] = router.astype(np.float64)
            if not lite:
                vec(b + "exp_probs_b.bias", E, 0.0, c.get("BIAS", 0.3))
            cube(b + "ffn_gate_exps.weight", Q2, E, I, H)
            cube(b + "ffn_up_exps.weight", Q2, E, I, H)
            cube(b + "ffn_down_exps.weight", Q3, E, H, I)
            mat(b + "ffn_gate_shexp.weight", Q4, 2 * I if lite else I, H)
            mat(b + "ffn_up_shexp.weight", Q4, 2 * I if lite else I, H)
            mat(b + "ffn_down_shexp.weight", Q6, H, 2 * I if lite else I)
    vec("output_norm.weight", H)
    mat("output.weight", Q6, V, H)
    if plain:
        tensors = [(n, sh, F32, W[n].astype(np.float32).tobytes()) for n, sh, _, _ in tensors]
    half = len(tensors) // 2
    first = os.path.join(dirpath, "k2tiny-00001-of-00002.gguf")
    split = {"split.no": U16(0), "split.count": U16(2), "split.tensors.count": I32(len(tensors))}
    write_gguf(first, {**meta, **split}, tensors[:half])
    write_gguf(os.path.join(dirpath, "k2tiny-00002-of-00002.gguf"), {"split.no": U16(1), "split.count": U16(2), "split.tensors.count": I32(len(tensors))}, tensors[half:])
    return first, W


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu_product(gate, up):
    return (gate / (1 + np.exp(-gate))) * up


def router_picks(p, bias, top, scale, norm=True):
    """p: the router's probabilities for one position. The bias only affects the choice; llama.cpp's clamp is kept."""
    chosen = p + bias
    best = sorted(range(len(p)), key=lambda e: (-chosen[e], e))[:top]
    tot = max(sum(p[e] for e in best), 6.103515625e-5) if norm else 1.0
    return [(e, scale * p[e] / tot) for e in best]


def expert_mlp(W, b, e, hs, act=None):
    """One routed expert's output for the rows `hs` of layer prefix `b`, in float64."""
    act = act or (lambda x, name: x)
    mm = lambda x, name: act(x, name) @ W[name][e].T
    return mm(silu_product(mm(hs, b + "ffn_gate_exps.weight"), mm(hs, b + "ffn_up_exps.weight")), b + "ffn_down_exps.weight")


def k2_forward(W, seq, c=SIZE, act=None, progress=None, experts=None):
    """Logits (len(seq), vocab) in float64. `act(x, name)`, if given, replaces the activations of each product with a
    packed weight (llama.cpp rounds them to int8; see r2b_diag.py). The older layout is recognized by its attn_q, and
    runs the plain, non-absorbed graph. `progress(layer)` is called after each layer. `experts(jobs)`, if given, returns
    `expert_mlp(W, b, e, hs)` for each (b, e, hs) in `jobs`, in order, e.g. on several processes; the sums are taken
    in the same order either way, so the result is the same."""
    if experts is not None and act is not None:
        raise ValueError("k2_forward: `experts` computes plain products only")
    experts = experts or (lambda jobs: [expert_mlp(W, b, e, hs, act) for b, e, hs in jobs])
    act = act or (lambda x, name: x)
    mm = lambda x, name, i=None: act(x, name) @ (W[name] if i is None else W[name][i]).T
    H, L, NH, K, R, VM, KV, E, TOP, eps = (c[x] for x in ("H", "L", "NH", "K", "R", "VM", "KV", "E", "TOP", "EPS"))
    S = len(seq)
    fs = 1 / c["FACTOR"]
    N = K - R
    grow = math.log(c["FACTOR"])
    kq = (1 + c["LOGMUL"] * grow) ** 2 / math.sqrt(K)
    corr = lambda beta: R * math.log(c["ORIG"] / (beta * 2 * math.pi)) / (2 * math.log(c["BASE"]))
    lo, hi = max(0, math.floor(corr(32.0))), min(R - 1, math.ceil(corr(1.0)))
    theta_scale = c["BASE"] ** (-2.0 / R)

    def rope(t):
        out = t.copy()
        for p in range(S):
            theta = float(p)
            for i0 in range(0, R, 2):
                mix = 1 - min(1.0, max(0.0, (i0 // 2 - lo) / max(0.001, hi - lo)))
                th = fs * theta * (1 - mix) + theta * mix
                cs, sn = math.cos(th), math.sin(th)
                out[p, i0] = t[p, i0] * cs - t[p, i0 + 1] * sn
                out[p, i0 + 1] = t[p, i0] * sn + t[p, i0 + 1] * cs
                theta *= theta_scale
        return out

    x = W["token_embd.weight"][seq]
    lite = "blk.0.attn_q.weight" in W
    causal = np.tril(np.ones((S, S))) > 0

    def attend(query, keys, values):
        sc = np.where(causal, query @ keys.T * kq, -np.inf)
        sc = np.exp(sc - sc.max(-1, keepdims=True))
        return (sc / sc.sum(-1, keepdims=True)) @ values

    for i in range(L):
        b = f"blk.{i}."
        cur = rms(x, W[b + "attn_norm.weight"], eps)
        q = mm(cur, b + "attn_q.weight") if lite else mm(rms(mm(cur, b + "attn_q_a.weight"), W[b + "attn_q_a_norm.weight"], eps), b + "attn_q_b.weight")
        kv = mm(cur, b + "attn_kv_a_mqa.weight")
        latent = rms(kv[:, :KV], W[b + "attn_kv_a_norm.weight"], eps)
        rotated = rope(kv[:, KV:])
        expanded = mm(latent, b + "attn_kv_b.weight") if lite else None
        ctx = np.zeros((S, NH * VM))
        for h in range(NH):
            qh = q[:, h * K:(h + 1) * K]
            if lite:
                at = h * (N + VM)
                query = np.concatenate([qh[:, :N], rope(qh[:, N:])], 1)
                ctx[:, h * VM:(h + 1) * VM] = attend(query, np.concatenate([expanded[:, at:at + N], rotated], 1), expanded[:, at + N:at + N + VM])
            else:
                query = np.concatenate([mm(qh[:, :N], b + "attn_k_b.weight", h), rope(qh[:, N:])], 1)
                ctx[:, h * VM:(h + 1) * VM] = mm(attend(query, np.concatenate([latent, rotated], 1), latent), b + "attn_v_b.weight", h)
        x = x + mm(ctx, b + "attn_output.weight")
        cur = rms(x, W[b + "ffn_norm.weight"], eps)
        if (b + "ffn_gate.weight") in W:
            x = x + mm(silu_product(mm(cur, b + "ffn_gate.weight"), mm(cur, b + "ffn_up.weight")), b + "ffn_down.weight")
        else:
            lg = cur @ W[b + "ffn_gate_inp.weight"].T
            if lite:
                p = np.exp(lg - lg.max(-1, keepdims=True))
                p /= p.sum(-1, keepdims=True)
            else:
                p = 1 / (1 + np.exp(-lg))
            bias = np.zeros(E) if lite else W[b + "exp_probs_b.bias"]
            by_expert = {}
            for s in range(S):
                for e, w in router_picks(p[s], bias, TOP, c["SCALE"], norm=not lite):
                    by_expert.setdefault(e, []).append((s, w))
            y = np.zeros_like(x)
            order = list(by_expert.items())
            outs = experts([(b, e, cur[[s for s, _ in rows]]) for e, rows in order])
            for (e, rows), out in zip(order, outs):
                at = [s for s, _ in rows]
                y[at] += np.array([w for _, w in rows])[:, None] * out
            y += mm(silu_product(mm(cur, b + "ffn_gate_shexp.weight"), mm(cur, b + "ffn_up_shexp.weight")), b + "ffn_down_shexp.weight")
            x = x + y
        if progress:
            progress(i)
    return mm(rms(x, W["output_norm.weight"], eps), "output.weight")
