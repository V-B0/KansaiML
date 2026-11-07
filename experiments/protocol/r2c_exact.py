"""R2c's second reference and verdict (KANSAI_PROTOCOL.md 12.2, frozen): the real file computed exactly in float64 numpy from its own blocks,
element-wise, with the plain non-absorbed graph, sharing neither Kansai's kernels nor its absorbed path.
    python r2c_exact.py --gguf F --ref results/r2c/reference.json --kansai results/r2c/kansai.json --logits DIR --out results/r2c/r2c.json"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(R, "python")); sys.path.insert(0, os.path.join(R, "tests"))
import numpy as np
from _k2_fixture import k2_forward, q80_value
from _kquant_ref import ref_dequant
from kansai.llm.gguf import GGUFFile


def decode(t, offset, rows, cols):
    raw = np.frombuffer(t.file.read(offset, rows * (cols // t.block) * t.block_bytes), np.uint8).reshape(rows, cols // t.block, t.block_bytes)
    if t.type_name == "F16":
        return raw.reshape(-1).view(np.float16).reshape(rows, cols).astype(np.float64)
    if t.type_name == "Q8_0":
        return q80_value(raw)
    return ref_dequant("gguf_" + t.type_name.lower(), raw).reshape(rows, cols)


class Cube:
    """A 3-D tensor decoded one slice at a time: experts are read only when picked."""
    def __init__(self, t):
        self.t = t

    def __getitem__(self, i):
        n, rows, cols = self.t.shape
        return decode(self.t, self.t.offset + i * (self.t.nbytes // n), rows, cols)


class Rows:
    """A vocabulary-sized matrix decoded a slice of rows at a time, so the embedding and output head never sit whole in
    float64 (2.5 GB each for GLM). Rows are independent, so the numbers are the same as decoding it whole."""
    __array_ufunc__ = None  # makes `x @ Rows.T` reach __rmatmul__
    CHUNK = 8192

    def __init__(self, t, transposed=False):
        self.t, self.transposed = t, transposed
        self.row_bytes = (t.shape[1] // t.block) * t.block_bytes

    @property
    def T(self):
        return Rows(self.t, not self.transposed)

    def rows(self, r0, n):
        return decode(self.t, self.t.offset + r0 * self.row_bytes, n, self.t.shape[1])

    def __getitem__(self, idx):
        return np.stack([self.rows(int(r), 1)[0] for r in np.asarray(idx).reshape(-1)])

    def __rmatmul__(self, x):
        assert self.transposed
        n = self.t.shape[0]
        return np.concatenate([x @ self.rows(r0, min(self.CHUNK, n - r0)).T for r0 in range(0, n, self.CHUNK)], axis=-1)


class Weights:
    """GGUF tensors by name as float64, decoded on each read so that a 13 GB file costs only what one step uses."""
    def __init__(self, g):
        self.g = g

    def __contains__(self, name):
        return name in self.g.tensors

    def __getitem__(self, name):
        t = self.g.tensors[name]
        if t.type_name == "F32":
            return np.frombuffer(t.file.read(t.offset, t.nbytes), np.float32).reshape(t.shape).astype(np.float64)
        if len(t.shape) == 3:
            return Cube(t)
        if name in ("token_embd.weight", "output.weight"):
            return Rows(t)
        return decode(t, t.offset, *t.shape)


ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--kansai", required=True)
ap.add_argument("--logits", required=True); ap.add_argument("--out", required=True); ap.add_argument("--greedy-reported", action="store_true", help="R2g: agreement with llama.cpp is reported, its KL judged")
a = ap.parse_args()
np.seterr(all="ignore")
g = GGUFFile(a.gguf)
k = g.arch_key
c = dict(H=k("embedding_length"), L=k("block_count"), NH=k("attention.head_count"), K=k("attention.key_length_mla") or k("attention.key_length"), R=k("rope.dimension_count"), VM=k("attention.value_length_mla") or k("attention.value_length"),
         KV=k("attention.kv_lora_rank"), E=k("expert_count"), TOP=k("expert_used_count"), FACTOR=float(k("rope.scaling.factor") or 1.0), ORIG=k("rope.scaling.original_context_length") or k("context_length"),
         BASE=float(k("rope.freq_base")), LOGMUL=float(k("rope.scaling.yarn_log_multiplier") or 0.0), SCALE=float(k("expert_weights_scale")), EPS=float(k("attention.layer_norm_rms_epsilon")))
W = Weights(g)
ref = json.load(open(a.ref))["prompts"]
kan = json.load(open(a.kansai))


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl_full(lp, lq):
    return (np.exp(lp) * (lp - lq)).sum(-1)


def kl_top(top, lq):
    """KL from llama.cpp's top list, plus the rest as one bucket, to a full distribution."""
    p_top = {t: math.exp(v) for t, v in top}
    s_p, s_q = sum(p_top.values()), sum(math.exp(lq[t]) for t in p_top)
    kl = sum(p * (math.log(p) - lq[t]) for t, p in p_top.items() if p > 0)
    return kl + (1 - s_p) * math.log(max(1 - s_p, 1e-30) / max(1 - s_q, 1e-30)) if 1 - s_p > 1e-9 else kl


per_prompt = []
for pi, r in enumerate(ref):
    ids, toks = r["prompt_ids"], r["tokens"]
    seq = ids + toks[:-1]
    t0 = time.time()
    lg = k2_forward(W, seq, c, progress=lambda L: print(f"prompt {pi}: layer {L + 1}/{c['L']}, {time.time() - t0:.0f}s", flush=True))
    lp = log_softmax(lg[len(ids) - 1:])
    res = dict(seconds=time.time() - t0, positions=len(lp), float64_tokens=lp.argmax(1).tolist(), float64_same_as_llama=float((lp.argmax(1) == np.array(toks)).mean()),
               llama_kl_to_float64=float(np.mean([kl_top(t, lp[i]) for i, t in enumerate(r["top"])])))
    for mode in ("int8", "exact"):
        lq = log_softmax(np.load(os.path.join(a.logits, f"kansai_{mode}_{pi}.npy")).astype(np.float64))
        d = kl_full(lp, lq)
        res[mode] = dict(kl_from_float64=float(d.mean()), max_kl_from_float64=float(d.max()), same_top_as_float64=float((lq.argmax(1) == lp.argmax(1)).mean()))
        print(f"prompt {pi}, Kansai {mode}: KL from float64 {d.mean():.2e} (max {d.max():.2e}); same top {res[mode]['same_top_as_float64']:.3f}", flush=True)
    print(f"prompt {pi}: llama.cpp's KL to float64 {res['llama_kl_to_float64']:.5f}; float64 picks llama.cpp's token at {res['float64_same_as_llama']:.3f} of positions; {res['seconds']:.0f}s", flush=True)
    per_prompt.append(res)
    json.dump(per_prompt, open(a.out + ".partial", "w"), indent=1)

n = sum(p["positions"] for p in per_prompt)
mean = lambda mode, key: sum(p[mode][key] * p["positions"] for p in per_prompt) / n
m = kan["modes"]["int8"]
parts = dict(a_identical=m["identical"], a_mean_kl=m["mean_kl"], b_mean_kl=mean("int8", "kl_from_float64"), b_same_top=mean("int8", "same_top_as_float64"),
             c_mean_kl=mean("exact", "kl_from_float64"), d_peak_footprint=kan["peak_footprint"])
met = dict(a=(a.greedy_reported or parts["a_identical"] >= 2) and parts["a_mean_kl"] < 0.01, b=parts["b_mean_kl"] < 0.01 and parts["b_same_top"] >= 0.95, c=parts["c_mean_kl"] < 0.001, d=parts["d_peak_footprint"] <= 6 * 10**9)
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, parts=parts, per_prompt=per_prompt, kansai=kan, text=[r["content"] for r in ref])
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(dict(verdict=out["verdict"], met=met, parts=parts), indent=1))
