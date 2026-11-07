"""Batch invariance (kansai.use_batch_invariant): a prompt run in one call, in chunks, and one token at a time gives
the same logits and cache rows, bit for bit, on the tiny K2 fixture (latent attention, mixture of experts, K-quant
and Q8_0 weights) and on a small Llama-style model (grouped-query attention, Kansai's own 4- and 8-bit formats),
in both activation modes. Default mode, which isn't batch-invariant, is left as it was."""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import numpy as np
from _k2_fixture import build_k2
import kansai
from kansai import _core as core
from kansai import llm
from kansai.llm import load_model, save_file

np.seterr(all="ignore")


def llama_dir(d, seed=3):
    cfg = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
               num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0,
               max_position_embeddings=64, tie_word_embeddings=False, hidden_act="silu")
    rng = np.random.default_rng(seed)
    D, I, nh, nkv, V = 64, 96, 8, 2, 101
    hd = D // nh
    w = {"model.embed_tokens.weight": rng.normal(0, 0.6, (V, D)), "model.norm.weight": 1 + 0.1 * rng.normal(size=D),
         "lm_head.weight": rng.normal(0, 0.12, (V, D))}
    for i in range(3):
        p = f"model.layers.{i}."
        for name, shape in (("self_attn.q_proj", (nh * hd, D)), ("self_attn.k_proj", (nkv * hd, D)), ("self_attn.v_proj", (nkv * hd, D)),
                            ("self_attn.o_proj", (D, nh * hd)), ("mlp.gate_proj", (I, D)), ("mlp.up_proj", (I, D)), ("mlp.down_proj", (D, I))):
            w[p + name + ".weight"] = rng.normal(0, 0.12, shape)
        w[p + "input_layernorm.weight"] = 1 + 0.1 * rng.normal(size=D)
        w[p + "post_attention_layernorm.weight"] = 1 + 0.1 * rng.normal(size=D)
    t = {k: core.from_flat([float(x) for x in v.ravel()], list(v.shape)).to("bfloat16") for k, v in w.items()}
    save_file(t, os.path.join(d, "model.safetensors"))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return d


def rows(t, n):
    return np.frombuffer(t.slice(2, 0, n).tobytes(), np.float32)


def run(model, ids, split):
    """Logits per position (bytes) and every layer's cache rows, running ids in the chunks given by split."""
    cache, V, out, at = model.new_cache(len(ids) + 1), model.cfg.vocab_size, [], 0
    for n in split:
        lg = model.forward(ids[at:at + n], cache, last_only=False)
        out.extend(np.frombuffer(lg.tobytes(), np.float32).reshape(n, V))
        at += n
    return np.array(out), [(rows(k, len(ids)), rows(v, len(ids))) for k, v in zip(cache.k, cache.v)]


def same(a, b):
    return a[0].tobytes() == b[0].tobytes() and all(x[0].tobytes() == y[0].tobytes() and x[1].tobytes() == y[1].tobytes()
                                                     for x, y in zip(a[1], b[1]))


with tempfile.TemporaryDirectory() as tmp:
    k2_path, _ = build_k2(tmp)
    os.makedirs(os.path.join(tmp, "llama"))
    llama_path = llama_dir(os.path.join(tmp, "llama"))
    models = {"K2 fixture": (llm.load(k2_path), [7, 3, 9, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]),
              "Llama q4nl": (load_model(llama_path, fmt="q4nl", group=32), [5, 17, 2, 99, 40, 3, 3, 61, 8, 12, 77, 1, 30, 4]),
              "Llama q8": (load_model(llama_path, fmt="q8", group=32), [5, 17, 2, 99, 40, 3, 3, 61, 8, 12, 77, 1, 30, 4])}
    for name, (model, ids) in models.items():
        n = len(ids)
        for flag in (True, False):
            core.set_packed_int8_activations(flag)
            kansai.use_batch_invariant(False)
            kansai.use_fixed_order(False)
            d_one, d_tok = run(model, ids, [n]), run(model, ids, [1] * n)
            default_same = int(sum(a.tobytes() == b.tobytes() for a, b in zip(d_one[0], d_tok[0])))
            kansai.use_batch_invariant(True)
            one, tok, mix = run(model, ids, [n]), run(model, ids, [1] * n), run(model, ids, [5, 1, 8])
            assert same(one, tok), f"{name}, int8 {flag}: one call and one token at a time differ"
            assert same(one, mix), f"{name}, int8 {flag}: chunks differ"
            assert same(one, run(model, ids, [n])), f"{name}, int8 {flag}: not repeatable"
            kansai.use_batch_invariant(False)
            kansai.use_fixed_order(False)            # turning batch invariance off leaves fixed order as it is
            assert same(d_tok, run(model, ids, [1] * n)), f"{name}, int8 {flag}: default mode changed after the switch"
            print(f"{name}, int8 {flag}: one call = chunks 5+1+8 = one token at a time, logits and cache rows: OK "
                  f"(default mode: {default_same} of {n} positions agree)")
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(False)
    kansai.use_fixed_order(False)
