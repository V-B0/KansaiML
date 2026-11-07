"""Shared helper for the language-model tests: write a random, tiny, real-format
(bf16 safetensors + config.json) Llama-family checkpoint."""

import json
import os
import sys

import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core
from kansai.llm import save_file


def bf16_round(a):
    t = core.from_flat([float(v) for v in a.ravel()], list(a.shape)).to("bfloat16")
    return t


def make_checkpoint(dirpath, cfgd, seed, qkv_bias=False, qk_norm=False, tied=False):
    rng = np.random.default_rng(seed)
    D, I, L = cfgd["hidden_size"], cfgd["intermediate_size"], cfgd["num_hidden_layers"]
    nh, nkv = cfgd["num_attention_heads"], cfgd["num_key_value_heads"]
    hd = cfgd.get("head_dim", D // nh)
    V = cfgd["vocab_size"]
    w = {}
    mat = lambda r, c: rng.normal(0, 0.12, (r, c))
    vec = lambda n, base=1.0: base + 0.1 * rng.normal(size=n)
    w["model.embed_tokens.weight"] = rng.normal(0, 0.6, (V, D))
    for i in range(L):
        p = f"model.layers.{i}."
        w[p + "self_attn.q_proj.weight"] = mat(nh * hd, D)
        w[p + "self_attn.k_proj.weight"] = mat(nkv * hd, D)
        w[p + "self_attn.v_proj.weight"] = mat(nkv * hd, D)
        w[p + "self_attn.o_proj.weight"] = mat(D, nh * hd)
        if qkv_bias:
            w[p + "self_attn.q_proj.bias"] = 0.3 * rng.normal(size=nh * hd)
            w[p + "self_attn.k_proj.bias"] = 0.3 * rng.normal(size=nkv * hd)
            w[p + "self_attn.v_proj.bias"] = 0.3 * rng.normal(size=nkv * hd)
        if qk_norm:
            w[p + "self_attn.q_norm.weight"] = vec(hd)
            w[p + "self_attn.k_norm.weight"] = vec(hd)
        w[p + "mlp.gate_proj.weight"] = mat(I, D)
        w[p + "mlp.up_proj.weight"] = mat(I, D)
        w[p + "mlp.down_proj.weight"] = mat(D, I)
        w[p + "input_layernorm.weight"] = vec(D)
        w[p + "post_attention_layernorm.weight"] = vec(D)
    w["model.norm.weight"] = vec(D)
    if not tied:
        w["lm_head.weight"] = mat(V, D)
    tensors = {k: bf16_round(v) for k, v in w.items()}
    save_file(tensors, os.path.join(dirpath, "model.safetensors"))
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(cfgd, f)
    # the reference sees exactly what is on disk
    return {k: np.array(t.to("float32").tolist(), dtype=np.float64).reshape(list(t.shape)) for k, t in tensors.items()}




# independent float64 numpy implementation of the architecture (shares no code with Kansai)

def ref_inv_freq(cfgd):
    hd = cfgd.get("head_dim", cfgd["hidden_size"] // cfgd["num_attention_heads"])
    inv = cfgd.get("rope_theta", 10000.0) ** (-np.arange(0, hd, 2) / hd)
    rs = cfgd.get("rope_scaling")
    if rs and rs.get("rope_type") == "llama3":
        old, lo, hi, fac = rs["original_max_position_embeddings"], rs["low_freq_factor"], rs["high_freq_factor"], rs["factor"]
        wl = 2 * np.pi / inv
        out = np.where(wl > old / lo, inv / fac, inv)
        smooth = (old / wl - lo) / (hi - lo)
        mid = (wl <= old / lo) & (wl >= old / hi)
        out = np.where(mid, (1 - smooth) * inv / fac + smooth * inv, out)
        return out
    return inv


def ref_rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def ref_forward(W, cfgd, seq):
    D, nh, nkv = cfgd["hidden_size"], cfgd["num_attention_heads"], cfgd["num_key_value_heads"]
    hd = cfgd.get("head_dim", D // nh)
    eps = cfgd["rms_norm_eps"]
    g = nh // nkv
    S = len(seq)
    x = W["model.embed_tokens.weight"][seq]
    inv = ref_inv_freq(cfgd)
    ang = np.arange(S)[:, None] * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(t):   # t: (S, hd)
        a, b = t[:, : hd // 2], t[:, hd // 2:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    for i in range(cfgd["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = ref_rms(x, W[p + "input_layernorm.weight"], eps)
        def proj(name):
            y = h @ W[p + f"self_attn.{name}_proj.weight"].T
            b = W.get(p + f"self_attn.{name}_proj.bias")
            return y + b if b is not None else y
        q, k, v = proj("q"), proj("k"), proj("v")
        out = np.zeros((S, nh * hd))
        for head in range(nh):
            kv = head // g
            qh = q[:, head * hd:(head + 1) * hd]
            kh = k[:, kv * hd:(kv + 1) * hd]
            vh = v[:, kv * hd:(kv + 1) * hd]
            if (p + "self_attn.q_norm.weight") in W:
                qh = ref_rms(qh, W[p + "self_attn.q_norm.weight"], eps)
                kh = ref_rms(kh, W[p + "self_attn.k_norm.weight"], eps)
            sc = rope(qh) @ rope(kh).T / math.sqrt(hd)
            sc = np.where(np.tril(np.ones((S, S))) > 0, sc, -np.inf)
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            out[:, head * hd:(head + 1) * hd] = sc @ vh
        x = x + out @ W[p + "self_attn.o_proj.weight"].T
        h = ref_rms(x, W[p + "post_attention_layernorm.weight"], eps)
        if (p + "mlp.router.weight") in W:          # mixture of experts: top experts by softmax, renormalized
            lg = h @ W[p + "mlp.router.weight"].T
            pr = np.exp(lg - lg.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            y = np.zeros_like(x)
            for s in range(S):
                best = sorted(range(pr.shape[1]), key=lambda e: (-pr[s, e], e))[:cfgd["num_experts_per_tok"]]
                tot = sum(pr[s, e] for e in best)
                for e in best:
                    gate = h[s] @ W[p + f"mlp.experts.{e}.gate_proj.weight"].T
                    up = h[s] @ W[p + f"mlp.experts.{e}.up_proj.weight"].T
                    y[s] += pr[s, e] / tot * (((gate / (1 + np.exp(-gate))) * up) @ W[p + f"mlp.experts.{e}.down_proj.weight"].T)
            x = x + y
            continue
        gate = h @ W[p + "mlp.gate_proj.weight"].T
        up = h @ W[p + "mlp.up_proj.weight"].T
        x = x + ((gate / (1 + np.exp(-gate))) * up) @ W[p + "mlp.down_proj.weight"].T
    x = ref_rms(x, W["model.norm.weight"], eps)
    head = W.get("lm_head.weight", W["model.embed_tokens.weight"])
    return x @ head.T




def relerr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
