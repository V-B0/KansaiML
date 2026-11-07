"""A mixture-of-experts model from a GGUF file, and the Q2_K format its experts are stored in, on a synthetic file.

The reference is the float64 numpy model run on the element-wise-dequantized weights. This covers the Q2_K kernels (exact
and int8 activations, every multi-row width), 3-D expert tensors read as slices, the router's top experts and their
renormalized weights, positions that share or do not share experts, batches, and decoding through the KV cache.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_moe.py")
    sys.exit(0)

from _gguf_writer import write_gguf
from _kquant_ref import ref_dequant
from _llm_fixtures import ref_forward, relerr
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
rng = np.random.default_rng(31)
F32, Q2, Q3, Q4, Q6 = 0, 10, 11, 12, 14
FMT = {Q2: "gguf_q2_k", Q3: "gguf_q3_k", Q4: "gguf_q4_k", Q6: "gguf_q6_k"}
BYTES = {Q2: 84, Q3: 110, Q4: 144, Q6: 210}


def q2_blocks(rows, cols):
    """Random Q2_K blocks with positive d and dmin, as llama.cpp writes them (checked against a real file)."""
    nb = cols // 256
    raw = rng.integers(0, 256, size=(rows, nb, 84), dtype=np.uint8)
    raw[:, :, 80:82] = rng.uniform(1e-3, 4e-3, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    raw[:, :, 82:84] = rng.uniform(1e-3, 4e-3, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    return raw


def blocks(ty, rows, cols):
    if ty == Q2:
        return q2_blocks(rows, cols)
    nb = cols // 256
    raw = rng.integers(0, 256, size=(rows, nb, BYTES[ty]), dtype=np.uint8)
    lo, hi = {Q3: (1e-3, 4e-3), Q4: (1e-4, 4e-4), Q6: (4e-5, 1.2e-4)}[ty]
    for off in {Q3: [108], Q4: [0, 2], Q6: [208]}[ty]:
        raw[:, :, off:off + 2] = rng.uniform(lo, hi, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    return raw


def value(ty, raw):
    return ref_dequant(FMT[ty], raw).reshape(raw.shape[0], -1)


# -- the kernels against the element-wise definition
rows, cols = 37, 512
raw = q2_blocks(rows, cols)
W = value(Q2, raw)
w = core.PackedWeight.from_tensors("gguf_q2_k", rows, cols, 0, core.from_bytes(raw.tobytes(), "uint8", [raw.size]), None)
assert w.nbytes == raw.size
for S in (1, 2, 3, 5, 8, 12):
    X = rng.normal(size=(S, cols)).astype(np.float32)
    ref = X.astype(np.float64) @ W.T
    x = core.from_bytes(X.tobytes(), "float32", [S, cols])
    core.set_packed_int8_activations(False)
    exact = np.array(w.matmul(x).tolist()).reshape(S, rows)
    core.set_packed_int8_activations(True)
    int8 = np.array(w.matmul(x).tolist()).reshape(S, rows)
    assert relerr(exact, ref) < 1e-5, relerr(exact, ref)
    assert relerr(int8, ref) < 0.02, relerr(int8, ref)
print("Q2_K kernels: exact activations == element-wise reference, int8 activations within 2 %, 1-12 rows: OK")

# int8 kernels of every width give the same bits row by row
X = rng.normal(size=(8, cols)).astype(np.float32)
all8 = np.array(w.matmul(core.from_bytes(X.tobytes(), "float32", [8, cols])).tolist()).reshape(8, rows)
for s in range(8):
    one = np.array(w.matmul(core.from_bytes(X[s:s + 1].tobytes(), "float32", [1, cols])).tolist())
    assert (one == all8[s]).all()
print("Q2_K: the multi-row kernel is bit-identical to the single-row kernel: OK")


def build(tmp):
    H, I, L, NH, NKV, HD, V, E, TOP = 256, 256, 2, 4, 2, 64, 101, 7, 3
    arch = "qwen3moe"
    meta = {"general.architecture": arch, f"{arch}.embedding_length": H, f"{arch}.feed_forward_length": 999, f"{arch}.expert_feed_forward_length": I,
            f"{arch}.block_count": L, f"{arch}.attention.head_count": NH, f"{arch}.attention.head_count_kv": NKV,
            f"{arch}.attention.layer_norm_rms_epsilon": 1e-5, f"{arch}.rope.freq_base": 10000.0, f"{arch}.context_length": 128,
            f"{arch}.attention.key_length": HD, f"{arch}.expert_count": E, f"{arch}.expert_used_count": TOP}
    tensors, Wt = [], {}

    def mat(name, hf, ty, r, c):
        raw = blocks(ty, r, c)
        tensors.append((name, [r, c], ty, raw.tobytes()))
        Wt[hf] = value(ty, raw)

    def vec(name, hf, n, base=1.0):
        v = (base + 0.2 * rng.normal(size=n)).astype(np.float32)
        tensors.append((name, [n], F32, v.tobytes()))
        Wt[hf] = v.astype(np.float64)

    mat("token_embd.weight", "model.embed_tokens.weight", Q4, V, H)
    for i in range(L):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        vec(b + "attn_norm.weight", p + "input_layernorm.weight", H)
        mat(b + "attn_q.weight", p + "self_attn.q_proj.weight", Q4, NH * HD, H)
        mat(b + "attn_k.weight", p + "self_attn.k_proj.weight", Q3, NKV * HD, H)
        mat(b + "attn_v.weight", p + "self_attn.v_proj.weight", Q4, NKV * HD, H)
        vec(b + "attn_q_norm.weight", p + "self_attn.q_norm.weight", HD)
        vec(b + "attn_k_norm.weight", p + "self_attn.k_norm.weight", HD)
        mat(b + "attn_output.weight", p + "self_attn.o_proj.weight", Q6, H, NH * HD)
        vec(b + "ffn_norm.weight", p + "post_attention_layernorm.weight", H)
        router = rng.normal(0, 1.5, size=(E, H)).astype(np.float32)
        tensors.append((b + "ffn_gate_inp.weight", [E, H], F32, router.tobytes()))
        Wt[p + "mlp.router.weight"] = router.astype(np.float64)
        for name, hf, ty, r, c in (("ffn_gate_exps", "gate_proj", Q2, I, H), ("ffn_up_exps", "up_proj", Q2, I, H), ("ffn_down_exps", "down_proj", Q3, H, I)):
            raw = blocks(ty, E * r, c)                         # consecutive experts in one tensor
            tensors.append((b + name + ".weight", [E, r, c], ty, raw.tobytes()))
            val = value(ty, raw).reshape(E, r, c)
            for e in range(E):
                Wt[p + f"mlp.experts.{e}.{hf}.weight"] = val[e]
    vec("output_norm.weight", "model.norm.weight", H)
    mat("output.weight", "lm_head.weight", Q4, V, H)
    path = os.path.join(tmp, "moe.gguf")
    write_gguf(path, meta, tensors)
    cfgd = dict(model_type="qwen3moe", hidden_size=H, intermediate_size=I, num_hidden_layers=L, num_attention_heads=NH, num_key_value_heads=NKV,
                head_dim=HD, vocab_size=V, rms_norm_eps=1e-5, rope_theta=10000.0, hidden_act="silu", num_experts_per_tok=TOP)
    return path, Wt, cfgd


def logits(model, seq, exact=True):
    core.set_packed_int8_activations(not exact)
    try:
        c = model.new_cache(64)
        return np.array(model.forward(seq, c, last_only=False).tolist()).reshape(len(seq), -1)
    finally:
        core.set_packed_int8_activations(True)


SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90]
with tempfile.TemporaryDirectory() as tmp:
    path, Wt, cfgd = build(tmp)
    model = llm.load(path)
    cfg = model.cfg
    assert cfg.num_experts == 7 and cfg.num_experts_per_tok == 3 and cfg.intermediate_size == 256
    assert len(model.layers[0].moe.gate_up) == 7 and model.layers[0].gate_up is None
    n = 101 * 256 * 2 + 2 * ((4 + 2 + 2) * 64 * 256 + 256 * 256 + 7 * (2 * 256 * 256 + 256 * 256))
    assert model.num_parameters() == n, (model.num_parameters(), n)
    print("qwen3moe GGUF: config, expert slices, parameter count: OK")

    ref = ref_forward(Wt, cfgd, SEQ)
    e = relerr(logits(model, SEQ), ref)
    assert e < 2e-5, e
    short = SEQ[:6]                                            # at most 8 rows per call: the int8 kernels really run
    ref6 = ref_forward(Wt, cfgd, short)
    e8 = relerr(logits(model, short, exact=False), ref6)
    assert 1e-5 < e8 < 0.05, e8
    print(f"logits == float64 reference (relative error {e:.1e}; int8 activations {e8:.1e}): OK")

    # the router: top experts, weights that sum to 1, positions that differ
    h = core.from_bytes(rng.normal(size=(20, 256)).astype(np.float32).tobytes(), "float32", [20, 256])
    picks = model.layers[0].moe.picks(h, 3)
    assert all(len(p) == 3 and abs(sum(w for _, w in p) - 1) < 1e-6 and p[0][1] >= p[1][1] >= p[2][1] for p in picks)
    assert len({tuple(e for e, _ in p) for p in picks}) > 1
    print("router: three experts per position, heaviest first, weights sum to 1, positions differ: OK")

    # decoding token by token goes through the fused attention path and the KV cache
    core.set_packed_int8_activations(False)
    c = model.new_cache(64)
    steps = [np.array(model.forward([t], c, last_only=True).tolist()) for t in SEQ]
    core.set_packed_int8_activations(True)
    e = relerr(np.array(steps).reshape(len(SEQ), -1), ref)
    assert e < 2e-4, e
    print(f"token-by-token decoding == one-shot reference (relative error {e:.1e}): OK")

    # a batch gives each sequence its own answer
    core.set_packed_int8_activations(False)
    c = model.new_cache(64, batch=2)
    both = np.array(model.forward([SEQ, SEQ[::-1]], c, last_only=False).tolist()).reshape(2, len(SEQ), -1)
    core.set_packed_int8_activations(True)
    assert relerr(both[0], ref) < 2e-5
    assert relerr(both[1], ref_forward(Wt, cfgd, SEQ[::-1])) < 2e-5
    print("a batch of two sequences matches each one's reference: OK")
