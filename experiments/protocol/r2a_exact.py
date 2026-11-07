"""R2a's second diagnostic (reported, not judged): the real model computed exactly, in float64 numpy from the file's own blocks, element-wise
dequantized, independent of Kansai's kernels and of llama.cpp. At R2a's first disagreement (prompt 0, generated position 15): whose
distribution is the exact one closest to?   python r2a_exact.py --gguf F --ref results/r2a/reference.json"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(R, "python")); sys.path.insert(0, os.path.join(R, "tests"))
from _kquant_ref import ref_dequant
from kansai import _core as core
from kansai import llm
from kansai.llm.config import rope_tables
from kansai.llm.gguf import GGUFFile

ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--prompt", type=int, default=0); ap.add_argument("--pos", type=int, default=15)
a = ap.parse_args()
g = GGUFFile(a.gguf); r = json.load(open(a.ref))["prompts"][a.prompt]
seq = r["prompt_ids"] + r["tokens"][:a.pos]; S = len(seq)
D, NH, NKV, HD, I, EPS, TOP = 2048, 32, 4, 128, 768, g.arch_key("attention.layer_norm_rms_epsilon"), 8
GRP = NH // NKV


def blocks(name, start=0, count=None, each=None):
    """Dequantized rows [start, start + count) of a (.., rows, cols) tensor; `each` selects a slice of a 3-D tensor."""
    t = g.tensors[name]; rows, cols = t.shape[-2:]
    nb = cols // 256; rb = nb * t.block_bytes
    base = t.offset + (each or 0) * rows * rb + start * rb
    count = rows if count is None else count
    raw = np.frombuffer(g._file.read(base, count * rb), np.uint8).reshape(count, nb, t.block_bytes)
    return ref_dequant("gguf_" + t.type_name.lower(), raw).reshape(count, cols)


def vec(name):
    return np.frombuffer(g.tensor(name).tobytes(), np.float32).astype(np.float64)


rms = lambda x, w: x * w / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
inv = 1.0 / (g.arch_key("rope.freq_base") ** (np.arange(0, HD, 2) / HD))
ang = np.arange(S)[:, None] * inv[None]
cos, sin = np.cos(ang), np.sin(ang)


def rope(t):
    x, y = t[:, :HD // 2], t[:, HD // 2:]
    return np.concatenate([x * cos - y * sin, y * cos + x * sin], -1)


t0 = time.time()
x = np.concatenate([blocks("token_embd.weight", t, 1) for t in seq])
picks = []
for L in range(48):
    p = f"blk.{L}."
    h = rms(x, vec(p + "attn_norm.weight"))
    q, k, v = h @ blocks(p + "attn_q.weight").T, h @ blocks(p + "attn_k.weight").T, h @ blocks(p + "attn_v.weight").T
    qn, kn = vec(p + "attn_q_norm.weight"), vec(p + "attn_k_norm.weight")
    out = np.zeros((S, NH * HD))
    mask = np.tril(np.ones((S, S))) > 0
    for head in range(NH):
        kv = head // GRP
        qh = rope(rms(q[:, head * HD:(head + 1) * HD], qn)); kh = rope(rms(k[:, kv * HD:(kv + 1) * HD], kn))
        sc = np.where(mask, qh @ kh.T / math.sqrt(HD), -np.inf)
        sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
        out[:, head * HD:(head + 1) * HD] = sc @ v[:, kv * HD:(kv + 1) * HD]
    x = x + out @ blocks(p + "attn_output.weight").T
    h = rms(x, vec(p + "ffn_norm.weight"))
    Rt = np.frombuffer(g.tensor(p + "ffn_gate_inp.weight").tobytes(), np.float32).reshape(128, D).astype(np.float64)
    lg = h @ Rt.T
    pr = np.exp(lg - lg.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    by = {}
    for s in range(S):
        best = sorted(range(128), key=lambda e: (-pr[s, e], e))[:TOP]
        tot = pr[s, best].sum()
        for e in best:
            by.setdefault(e, []).append((s, pr[s, e] / tot))
    picks.append(sorted(sorted(range(128), key=lambda e: (-pr[-1, e], e))[:TOP]))
    y = np.zeros_like(x)
    for e, rows in by.items():
        idx = [s for s, _ in rows]; w = np.array([z for _, z in rows])[:, None]
        hs = h[idx]
        gate, up = hs @ blocks(p + "ffn_gate_exps.weight", each=e).T, hs @ blocks(p + "ffn_up_exps.weight", each=e).T
        y[idx] += w * (((gate / (1 + np.exp(-gate))) * up) @ blocks(p + "ffn_down_exps.weight", each=e).T)
    x = x + y
    print(f"layer {L + 1}/48, {len(by)} experts; {time.time() - t0:.0f}s", flush=True)
xl = rms(x[-1:], vec("output_norm.weight"))
V = g.tensors["output.weight"].shape[0]
exact = np.concatenate([(xl @ blocks("output.weight", s, min(4096, V - s)).T).ravel() for s in range(0, V, 4096)])
np.save(os.path.join(HERE, "results", "r2a", "exact_logits.npy"), exact)


def dist(lg):
    e = np.exp(lg - lg.max()); return e / e.sum()


def kl_top(p_top, q):
    """KL from a {token: p} top list (plus the rest as one bucket) to the full distribution q."""
    s_p = sum(p_top.values()); s_q = sum(q[t] for t in p_top)
    kl = sum(v * math.log(v / max(q[t], 1e-30)) for t, v in p_top.items() if v > 0)
    return kl + (1 - s_p) * math.log(max(1 - s_p, 1e-30) / max(1 - s_q, 1e-30)) if 1 - s_p > 1e-9 else kl


P = dist(exact); top = dict(sorted(((t, float(P[t])) for t in np.argsort(-P)[:50]), key=lambda kv: -kv[1]))
llama = {k: math.exp(v) for k, v in r["top"][a.pos]}
model = llm.load(a.gguf)
out = dict(position=a.pos, tokens=S, llama_top={str(k): v for k, v in list(llama.items())[:5]}, exact_top={str(k): v for k, v in list(top.items())[:5]})
kansai = {}
for mode, on in (("exact", False), ("int8", True)):
    core.set_packed_int8_activations(on)
    q = np.array(model.forward(seq, model.new_cache(S + 1)).tolist(), np.float64)
    core.set_packed_int8_activations(True)
    kansai[mode] = q
    out[f"kansai_{mode}_relative_error"] = float(np.abs(q - exact).max() / np.abs(exact).max())
    out[f"kl_exact_to_kansai_{mode}"] = kl_top(top, dist(q))
    print(f"Kansai {mode} activations: largest relative logit error against the exact model {out[f'kansai_{mode}_relative_error']:.2e}; KL from the exact model {out[f'kl_exact_to_kansai_{mode}']:.6f}", flush=True)
s_l = sum(llama.values()); q_l = {t: v for t, v in llama.items()}
out["kl_llama_to_exact"] = kl_top(llama, P)
out["kl_llama_to_kansai_int8"] = kl_top(llama, dist(kansai["int8"]))
out["kl_llama_to_kansai_exact"] = kl_top(llama, dist(kansai["exact"]))
print(f"KL from llama.cpp to the exact model {out['kl_llama_to_exact']:.6f}; to Kansai exact {out['kl_llama_to_kansai_exact']:.6f}; to Kansai int8 {out['kl_llama_to_kansai_int8']:.6f}", flush=True)
for name, d in (("exact", P), ("Kansai int8", dist(kansai["int8"])), ("Kansai exact", dist(kansai["exact"]))):
    b = np.argsort(-d)[:3]; print(f"{name}: top " + ", ".join(f"{model.gguf and t}:{d[t]:.4f}" for t in b), flush=True)
print("llama.cpp: top " + ", ".join(f"{t}:{v:.4f}" for t, v in sorted(llama.items(), key=lambda kv: -kv[1])[:3]), flush=True)
json.dump(out, open(os.path.join(HERE, "results", "r2a", "exact.json"), "w"), indent=1)
