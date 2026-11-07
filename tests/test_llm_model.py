"""End-to-end check of the compressed Llama runtime against an
independent float64 numpy implementation of the architecture.

A tiny random model is written as a real safetensors checkpoint (bf16,
exactly what Hugging Face ships), loaded through `load_model` -- memory
map, fusion of q/k/v and gate/up, quantization -- and run. The reference
reads the SAME (bf16-rounded) weights back out of the file and shares no
code with Kansai: its own softmax, its own rotate-half RoPE, its own
grouped-query attention with an explicit per-head loop.

Checked: full-sequence logits for every format (bf16 must agree to float32
rounding; quantized ones within an error that must shrink as bits grow),
incremental decoding with a KV cache == one-shot forward, chunked
prefill == one-shot, batching, and the architecture variants (GQA,
Qwen2 qkv biases + tied embeddings, Qwen3 per-head q/k norm, Llama-3
rope scaling).
"""

import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_llm_model.py")
    sys.exit(0)

from kansai import _core as core
from kansai.llm import load_model, save_file
from kansai.llm.config import LlamaConfig

np.seterr(all="ignore")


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


from _llm_fixtures import ref_inv_freq, ref_rms, ref_forward, relerr

def dequantized_reference_weights(W, model, cfgd):
    """The reference weights with every projection replaced by what the
    packed matrix actually represents (dequantized), so the float64
    reference computes exactly the function the compressed model should."""
    D, nh, nkv = cfgd["hidden_size"], cfgd["num_attention_heads"], cfgd["num_key_value_heads"]
    hd = cfgd.get("head_dim", D // nh)
    I = cfgd["intermediate_size"]
    mat = lambda pw: np.array(pw.dequantize().tolist(), dtype=np.float64).reshape(pw.shape)
    W2 = dict(W)
    for i, L in enumerate(model.layers):
        p = f"model.layers.{i}."
        qkv = mat(L.qkv)
        W2[p + "self_attn.q_proj.weight"] = qkv[: nh * hd]
        W2[p + "self_attn.k_proj.weight"] = qkv[nh * hd: (nh + nkv) * hd]
        W2[p + "self_attn.v_proj.weight"] = qkv[(nh + nkv) * hd:]
        W2[p + "self_attn.o_proj.weight"] = mat(L.o)
        gu = mat(L.gate_up)
        W2[p + "mlp.gate_proj.weight"] = gu[:I]
        W2[p + "mlp.up_proj.weight"] = gu[I:]
        W2[p + "mlp.down_proj.weight"] = mat(L.down)
    W2["lm_head.weight"] = mat(model.lm_head)
    return W2



def kansai_logits(model, seq, last_only=False):
    cache = model.new_cache(64)
    return np.array(model.forward(seq, cache, last_only=last_only).tolist()).reshape(len(seq) if not last_only else 1, -1)


BASE = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
            num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0,
            max_position_embeddings=64, tie_word_embeddings=False, hidden_act="silu")

VARIANTS = {
    "llama (GQA 8q/2kv, separate head)": (dict(BASE), {}),
    "qwen2-style (qkv bias, tied head, theta=1e6, head_dim=16)":
        (dict(BASE, model_type="qwen2", num_attention_heads=4, num_key_value_heads=4, head_dim=16, rope_theta=1e6,
              tie_word_embeddings=True), dict(qkv_bias=True, tied=True)),
    "qwen3-style (q/k head norm, MQA 1 kv head) + llama3 rope scaling":
        (dict(BASE, model_type="qwen3", num_key_value_heads=1, head_dim=8,
              rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                original_max_position_embeddings=16)), dict(qk_norm=True)),
}

SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90]

for name, (cfgd, kw) in VARIANTS.items():
    print(f"== {name}")
    with tempfile.TemporaryDirectory() as d:
        W = make_checkpoint(d, cfgd, seed=hash(name) % 1000, **kw)
        ref = ref_forward(W, cfgd, SEQ)
        errs = {}
        for fmt in ["bf16", "q8", "q4nl", "q4"]:
            m = load_model(d, fmt=fmt, group=32, head_fmt="bf16" if fmt == "bf16" else "q8", clip_search=True)
            got = kansai_logits(m, SEQ)
            errs[fmt] = relerr(got, ref)
            print(f"   {fmt:5s} full-sequence logits vs the unquantized model: max rel err {errs[fmt]:.2e}")
            if fmt != "bf16":
                # the strong check: a float64 model built from the DEQUANTIZED weights is the function
                # the compressed model must compute, up to float32 rounding
                ref_q = ref_forward(dequantized_reference_weights(W, m, cfgd), cfgd, SEQ)
                core.set_packed_int8_activations(False)       # exact float32 activations: the function the packed weights define
                got_exact = kansai_logits(m, SEQ)
                core.set_packed_int8_activations(True)
                e = relerr(got_exact, ref_q)
                print(f"   {fmt:5s} vs float64 model on the dequantized weights: max rel err {e:.2e}")
                assert e < 2e-4, f"{fmt}: compressed model doesn't compute what its packed weights represent ({e})"
            if fmt == "bf16":
                assert errs[fmt] < 3e-5, f"bf16 path should match float64 to float32 rounding, got {errs[fmt]}"
                # the same numbers the autoregressive way: one token at a time through the KV cache
                cache = m.new_cache(64)
                steps = [np.array(m.forward([t], cache).tolist()).reshape(-1) for t in SEQ]
                assert relerr(np.array(steps), ref) < 3e-5, "incremental decode diverges from the reference"
                # prefill in uneven chunks, then decode, must equal one-shot
                cache = m.new_cache(64)
                m.forward(SEQ[:5], cache); m.forward(SEQ[5:6], cache)
                last = np.array(m.forward(SEQ[6:], cache).tolist()).reshape(-1)
                assert relerr(last, ref[-1]) < 3e-5, "chunked prefill diverges"
                assert cache.length == len(SEQ)
                # a batch of two different sequences
                seq2 = [(t * 7 + 3) % cfgd["vocab_size"] for t in SEQ]
                out = np.array(m.forward([SEQ, seq2], m.new_cache(64, batch=2), last_only=False).tolist()).reshape(2, len(SEQ), -1)
                assert relerr(out[0], ref) < 3e-5 and relerr(out[1], ref_forward(W, cfgd, seq2)) < 3e-5, "batched forward"
                print("   incremental decode, chunked prefill and batching all match the reference")
        assert errs["q8"] < 0.06 and errs["q8"] < errs["q4nl"] and errs["q8"] < errs["q4"], errs
        assert errs["q4nl"] < 0.5 and errs["q4"] < 0.5, errs

# the last-token-only path and its argmax agree with the full path
with tempfile.TemporaryDirectory() as d:
    cfgd = dict(BASE)
    W = make_checkpoint(d, cfgd, seed=3)
    m = load_model(d, fmt="q4nl", group=32)
    full = kansai_logits(m, SEQ)
    last = kansai_logits(m, SEQ, last_only=True)
    assert relerr(last[0], full[-1]) < 5e-3   # the single-row head uses the int8-activation kernel
    # errors are reported, not silently clamped
    for bad, frag in [(lambda: m.forward([200], m.new_cache(8)), "vocabulary"),
                      (lambda: m.forward(list(range(9)), m.new_cache(8)), "max_len"),
                      (lambda: m.forward([[1, 2], [3]], m.new_cache(8, batch=2)), "same length")]:
        try:
            bad()
        except ValueError as e:
            assert frag in str(e), e
        else:
            raise AssertionError("bad input accepted")
# generation: a Session's greedy output equals an argmax loop over the full-forward reference,
# and a second turn reuses the cache prefix instead of recomputing it
from kansai.llm.generate import Session, perplexity
with tempfile.TemporaryDirectory() as d:
    cfgd = dict(BASE)
    W = make_checkpoint(d, cfgd, seed=11)
    m = load_model(d, fmt="bf16", group=32, head_fmt="bf16")
    prompt = SEQ[:6]
    seqs = list(prompt)
    for _ in range(7):
        seqs.append(int(ref_forward(W, cfgd, seqs)[-1].argmax()))
    sess = Session(m, max_len=64)
    g = sess.generate(prompt, max_new_tokens=7, temperature=0.0)
    assert g.ids == seqs[6:], (g.ids, seqs[6:])
    assert g.prefill_tokens == 6 and g.decode_tokens == 7
    # second turn: same conversation + 3 new tokens -> only the not-yet-cached suffix is prefilled
    turn2 = seqs + [4, 9, 2]
    g2 = sess.generate(turn2, max_new_tokens=3, temperature=0.0)
    # the cache held prompt(6) + the 6 generated tokens that were fed back (the 7th was sampled, never fed)
    assert g2.prefill_tokens == len(turn2) - 12, g2.prefill_tokens
    fresh = Session(m, max_len=64).generate(turn2, max_new_tokens=3, temperature=0.0)
    assert g2.ids == fresh.ids, "prefix-reuse changed the output"
    # stop ids end generation without being emitted
    stop = Session(m, max_len=64).generate(prompt, max_new_tokens=7, temperature=0.0, stop_ids=(seqs[8],))
    assert stop.ids == seqs[6:8] and stop.stop_reason == "eos"
    # sampling is seeded
    a = Session(m, max_len=64, seed=5).generate(prompt, max_new_tokens=8, temperature=1.0, top_k=0, top_p=1.0).ids
    b = Session(m, max_len=64, seed=5).generate(prompt, max_new_tokens=8, temperature=1.0, top_k=0, top_p=1.0).ids
    assert a == b
    # perplexity: matches the same quantity computed from the float64 reference
    text = [(i * 13 + 5) % cfgd["vocab_size"] for i in range(40)]
    ppl, n = perplexity(m, text, window=16)
    tot = cnt = 0
    for st in range(0, len(text) - 1, 16):
        ch = text[st:st + 16]
        if len(ch) < 2:
            break
        lg = ref_forward(W, cfgd, ch)
        for i in range(len(ch) - 1):
            row = lg[i]
            tot += math.log(np.exp(row - row.max()).sum()) + row.max() - row[ch[i + 1]]
            cnt += 1
    assert n == cnt and abs(math.log(ppl) - tot / cnt) < 1e-4, (ppl, math.exp(tot / cnt))
print("Session: greedy generation == argmax over the reference, cache-prefix reuse, stop ids, seeded sampling, perplexity: OK")

# compressed checkpoint: save once, then "load" is a memory map and the logits are bit-identical
from kansai.llm import save_compressed, load_compressed, load as load_any, is_compressed
import time
for variant in ["llama (GQA 8q/2kv, separate head)", "qwen2-style (qkv bias, tied head, theta=1e6, head_dim=16)",
                "qwen3-style (q/k head norm, MQA 1 kv head) + llama3 rope scaling"]:
    cfgd, kw = VARIANTS[variant]
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
        make_checkpoint(d, cfgd, seed=21, **kw)
        for fmt in ("q4nl", "q8"):
            m = load_model(d, fmt=fmt, group=32)
            before = kansai_logits(m, SEQ)
            save_compressed(m, out)
            assert is_compressed(out) and not is_compressed(d)
            t0 = time.time()
            m2 = load_any(out)
            elapsed = time.time() - t0
            after = kansai_logits(m2, SEQ)
            assert (before == after).all(), f"{variant}/{fmt}: reloaded model differs from the one saved"
            assert m2.cfg.to_dict() == m.cfg.to_dict()
            assert m2.nbytes() == m.nbytes()
    print(f"compressed checkpoint round trip is bit-exact ({variant}); load took {elapsed * 1000:.1f} ms")

print("\nLlama runtime end-to-end test passed.")
