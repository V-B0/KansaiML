"""Kimi K2's architecture from a GGUF file split into shards, on a tiny synthetic file: latent attention with per-head
k_b and v_b, YaRN rotary embeddings, the sigmoid router with its selection bias and scaled weights, shared experts, a
leading dense layer, and the Q8_0 format. The reference is a float64 numpy model written from llama.cpp's graph; see
r2b_run.py for the same file in llama.cpp itself."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_mla.py")
    sys.exit(0)

from _k2_fixture import SIZE, build_k2, k2_forward, q80_blocks, q80_value, router_picks
from _llm_fixtures import relerr
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
rng = np.random.default_rng(5)

# -- the Q8_0 kernels against the element-wise definition
rows, cols = 37, 160
raw = q80_blocks(rng, rows, cols)
W8 = q80_value(raw)
w = core.PackedWeight.from_tensors("gguf_q8_0", rows, cols, 0, core.from_bytes(raw.tobytes(), "uint8", [raw.size]), None)
assert w.nbytes == raw.size and raw.size == rows * cols // 32 * 34
for S in (1, 2, 3, 8, 12):
    X = rng.normal(size=(S, cols)).astype(np.float32)
    ref = X.astype(np.float64) @ W8.T
    x = core.from_bytes(X.tobytes(), "float32", [S, cols])
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        got = np.array(w.matmul(x).tolist()).reshape(S, rows)
        assert relerr(got, ref) < 1e-5, relerr(got, ref)
core.set_packed_int8_activations(True)
assert np.allclose(np.array(w.dequantize().tolist()).reshape(rows, cols), W8, atol=1e-6)
print("Q8_0: products and dequantization == element-wise definition, 1-12 rows: OK")


def logits(model, seq, exact=True):
    core.set_packed_int8_activations(not exact)
    try:
        c = model.new_cache(64)
        return np.array(model.forward(seq, c, last_only=False).tolist()).reshape(len(seq), -1)
    finally:
        core.set_packed_int8_activations(True)


SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90]
with tempfile.TemporaryDirectory() as tmp:
    path, W = build_k2(tmp)
    model = llm.load(path)
    cfg = model.cfg
    assert cfg.head_dim == 288 and cfg.value_dim == 256 and cfg.head_dim_mla == 64 and cfg.rope_dim == 32
    assert cfg.num_dense_layers == 1 and cfg.num_shared_experts == 1 and cfg.expert_gating == "sigmoid"
    assert model.layers[0].moe is None and model.layers[0].gate_up is not None and model.layers[1].moe is not None
    assert len(model.layers[0].mla.k_b) == 8 and model.layers[1].moe.shared is not None
    want = 0
    for name, a in W.items():
        routers = name.endswith("ffn_gate_inp.weight")          # as before, the count covers packed weights only
        if a.ndim >= 2 and not routers:
            want += a.size
    assert model.num_parameters() == want, (model.num_parameters(), want)
    print("deepseek2 GGUF in two shards: config, dense lead, shared experts, per-head weights, parameter count: OK")

    cache = model.new_cache(10)
    per_position = (cache.k[0].shape[3] + cache.v[0].shape[3]) * 4 * cfg.num_hidden_layers
    assert cache.nbytes() == 10 * per_position and per_position == (288 + 256) * 4 * 3
    print(f"the cache holds one shared key and value per position, not per head: {per_position} bytes: OK")

    other = os.path.join(tmp, "k2tiny-00002-of-00002.gguf")
    os.rename(other, other + ".moved")
    try:
        llm.load(path)
        raise AssertionError("a missing shard must be an error")
    except FileNotFoundError:
        pass
    os.rename(other + ".moved", other)
    print("a missing shard is an error: OK")

    # float32 rounding alone reaches 3e-5 on this file (a float32 numpy model of it does), so 1e-4 is the regression
    # limit here. R2b's frozen bar was 2e-5; see KANSAI_PROTOCOL.md for that result.
    ref = k2_forward(W, SEQ)
    e = relerr(logits(model, SEQ), ref)
    assert e < 1e-4, e
    short = SEQ[:6]
    ref6 = k2_forward(W, short)
    e8 = relerr(logits(model, short, exact=False), ref6)
    assert 1e-5 < e8 < 0.1, e8
    print(f"logits == float64 reference (relative error {e:.1e}; int8 activations {e8:.1e}): OK")

    # the router: the bias changes the choice but not the weights, and the weights sum to the scale
    m = model.layers[1].moe
    h = core.from_bytes(rng.normal(size=(40, 256)).astype(np.float32).tobytes(), "float32", [40, 256])
    bias = W["blk.1.exp_probs_b.bias"]
    pr = np.array(h.matmul(m.router).sigmoid().tolist()).reshape(40, -1)
    picks = m.picks(h, 3)
    changed = 0
    for i, row in enumerate(picks):
        assert abs(sum(w for _, w in row) - SIZE["SCALE"]) < 1e-5
        want = router_picks(pr[i], bias, 3, SIZE["SCALE"])
        assert [e for e, _ in row] == [e for e, _ in want]
        assert max(abs(a[1] - b[1]) for a, b in zip(row, want)) < 1e-5
        changed += {e for e, _ in row} != set(np.argsort(-pr[i])[:3].tolist())
    assert changed > 0
    print(f"router: top experts chosen with the bias ({changed} of 40 positions differ without it), weights unbiased and summing to {SIZE['SCALE']}: OK")

    # the shared expert really contributes
    saved = m.shared
    m.shared = None
    assert relerr(logits(model, SEQ), ref) > 1e-3
    m.shared = saved
    print("removing the shared expert changes the output: OK")

    # decoding token by token: the cache at work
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
    assert relerr(both[0], ref) < 1e-4
    assert relerr(both[1], k2_forward(W, SEQ[::-1])) < 1e-4
    print("a batch of two sequences matches each one's reference: OK")


# -- DeepSeek-V2-Lite's older layout: the same absorbed path, against a reference running the plain graph
with tempfile.TemporaryDirectory() as tmp:
    path, W = build_k2(tmp, lite=True)
    model = llm.load(path)
    cfg = model.cfg
    assert cfg.head_dim == 288 and cfg.value_dim == 256 and cfg.head_dim_mla == 64 and cfg.value_dim_mla == 32 and cfg.num_key_value_heads == 1
    assert cfg.expert_gating == "softmax" and not cfg.expert_weights_norm and model.layers[1].mla.q_a is None
    want = sum(a.size for name, a in W.items() if a.ndim >= 2 and not name.endswith("ffn_gate_inp.weight"))
    assert model.num_parameters() == want, (model.num_parameters(), want)
    ref = k2_forward(W, SEQ)
    e = relerr(logits(model, SEQ), ref)
    assert e < 1e-4, e
    m = model.layers[1].moe
    h = core.from_bytes(rng.normal(size=(40, 256)).astype(np.float32).tobytes(), "float32", [40, 256])
    pr = np.array(h.matmul(m.router).softmax(1).tolist()).reshape(40, -1)
    for i, row in enumerate(m.picks(h, 3)):
        best = np.argsort(-pr[i])[:3]
        assert [e_ for e_, _ in row] == best.tolist() and np.allclose([w_ for _, w_ in row], SIZE["SCALE"] * pr[i][best], atol=1e-5)
    saved = m.shared
    m.shared = None
    assert relerr(logits(model, SEQ), ref) > 1e-3
    m.shared = saved
    core.set_packed_int8_activations(False)
    c = model.new_cache(64)
    steps = [np.array(model.forward([t], c, last_only=True).tolist()) for t in SEQ]
    core.set_packed_int8_activations(True)
    e2 = relerr(np.array(steps).reshape(len(SEQ), -1), ref)
    assert e2 < 2e-4, e2
    print(f"the older deepseek2 layout (attn_q, unsplit attn_kv_b, unnormalized softmax router, wider shared expert) == plain-graph reference (relative error {e:.1e}; token by token {e2:.1e}): OK")
