"""GGUF files: the container, the model loader and the tokenizer, on synthetic files.

A small GGUF writer (written from the format description) produces real
files -- header, typed key/value metadata, tensor table, aligned data -- in
the shapes Ollama / llama.cpp use: Qwen2-style (rotate-half RoPE, qkv
biases) and Llama-style (q/k rows permuted for interleaved RoPE, tied or
separate head), with mixed Q3_K / Q4_K / Q5_K / Q6_K tensors made of random
valid blocks. The reference is the float64 numpy model run on the
element-wise-dequantized weights, so this covers the reader, the metadata
-> config mapping, tensor naming, composite q/k/v and gate/up fusion, the
q/k un-permutation, quantized embeddings, rope frequency factors, the
tokenizer embedded in the file -- everything between the bytes and the logits.
"""

import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_gguf.py")
    sys.exit(0)

from _gguf_writer import w_str, w_val, write_gguf
from _llm_fixtures import ref_forward, relerr
from _kquant_ref import BLOCK, F16_FIELDS, ref_dequant
from kansai import _core as core
from kansai import llm
from kansai.llm.gguf import GGUFFile
from kansai.llm.gguf_model import _unpermute_ids

np.seterr(all="ignore")
rng = np.random.default_rng(23)

GGML = {"F32": 0, "F16": 1, "gguf_q3_k": 11, "gguf_q4_k": 12, "gguf_q5_k": 13, "gguf_q6_k": 14}
D_RANGE = {"gguf_q3_k": (1e-3, 4e-3), "gguf_q4_k": (1e-4, 4e-4), "gguf_q5_k": (1e-4, 3e-4), "gguf_q6_k": (4e-5, 1.2e-4)}


def random_q_blocks(fmt, rows, cols):
    nb, b = cols // 256, BLOCK[fmt]
    raw = rng.integers(0, 256, size=(rows, nb, b), dtype=np.uint8)
    lo, hi = D_RANGE[fmt]
    for off in F16_FIELDS[fmt]:
        raw[:, :, off:off + 2] = (rng.uniform(lo, hi, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2))
    return raw


class Mat:
    """A quantized matrix: the raw blocks (what goes in the file) and its dequantized float64 value."""
    def __init__(self, fmt, rows, cols):
        self.fmt, self.rows, self.cols = fmt, rows, cols
        self.raw = random_q_blocks(fmt, rows, cols)
        self.value = ref_dequant(fmt, self.raw)


def build(arch, tmp, tied=False, permuted=False, freq_factors=None):
    H, I, L, NH, NKV, HD, V = 256, 512, 2, 4, 2, 64, 101
    meta = {"general.architecture": arch, f"{arch}.embedding_length": H, f"{arch}.feed_forward_length": I,
            f"{arch}.block_count": L, f"{arch}.attention.head_count": NH, f"{arch}.attention.head_count_kv": NKV,
            f"{arch}.attention.layer_norm_rms_epsilon": 1e-5, f"{arch}.rope.freq_base": 10000.0,
            f"{arch}.context_length": 128, f"{arch}.attention.key_length": HD}
    tensors, W = [], {}

    def add_mat(name, hf_name, m, hf_value=None):
        tensors.append((name, [m.rows, m.cols], GGML[m.fmt], m.raw.tobytes()))
        W[hf_name] = m.value if hf_value is None else hf_value

    def add_vec(name, hf_name, n, scale=0.2, base=1.0):
        v = (base + scale * rng.standard_normal(n)).astype(np.float32)
        tensors.append((name, [n], GGML["F32"], v.tobytes()))
        W[hf_name] = v.astype(np.float64)

    add_mat("token_embd.weight", "model.embed_tokens.weight", Mat("gguf_q4_k", V, H))
    for i in range(L):
        p, hp = f"blk.{i}.", f"model.layers.{i}."
        for gname, hfname, fmt, rows, cols in [("attn_q", "self_attn.q_proj", "gguf_q4_k", NH * HD, H),
                                               ("attn_k", "self_attn.k_proj", "gguf_q3_k" if i == 0 else "gguf_q4_k", NKV * HD, H),
                                               ("attn_v", "self_attn.v_proj", "gguf_q6_k", NKV * HD, H),
                                               ("attn_output", "self_attn.o_proj", "gguf_q4_k", H, NH * HD),
                                               ("ffn_gate", "mlp.gate_proj", "gguf_q3_k", I, H),
                                               ("ffn_up", "mlp.up_proj", "gguf_q5_k", I, H),
                                               ("ffn_down", "mlp.down_proj", "gguf_q6_k", H, I)]:
            m = Mat(fmt, rows, cols)
            hf_value = None
            if permuted and gname in ("attn_q", "attn_k"):
                # the file holds llama.cpp's row order; the reference model wants the rotate-half order
                nheads = NH if gname == "attn_q" else NKV
                hf_value = np.zeros_like(m.value)
                for h in range(nheads):
                    for j in range(HD // 2):
                        hf_value[h * HD + j] = m.value[h * HD + 2 * j]
                        hf_value[h * HD + HD // 2 + j] = m.value[h * HD + 2 * j + 1]
            add_mat(p + gname + ".weight", hp + hfname + ".weight", m, hf_value)
        add_vec(p + "attn_norm.weight", hp + "input_layernorm.weight", H)
        add_vec(p + "ffn_norm.weight", hp + "post_attention_layernorm.weight", H)
        if arch == "qwen2":
            for gname, hfname, n in [("attn_q", "q_proj", NH * HD), ("attn_k", "k_proj", NKV * HD), ("attn_v", "v_proj", NKV * HD)]:
                add_vec(p + gname + ".bias", hp + f"self_attn.{hfname}.bias", n, scale=0.3, base=0.0)
    add_vec("output_norm.weight", "model.norm.weight", H)
    if not tied:
        add_mat("output.weight", "lm_head.weight", Mat("gguf_q6_k", V, H))
    if freq_factors is not None:
        tensors.append(("rope_freqs.weight", [HD // 2], GGML["F32"], np.array(freq_factors, np.float32).tobytes()))
    path = os.path.join(tmp, f"{arch}.gguf")
    write_gguf(path, meta, tensors)
    cfgd = dict(model_type="qwen2" if arch == "qwen2" else "llama", hidden_size=H, intermediate_size=I, num_hidden_layers=L,
                num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD, vocab_size=V, rms_norm_eps=1e-5,
                rope_theta=10000.0)
    return path, W, cfgd


def logits(model, seq, exact=True):
    core.set_packed_int8_activations(not exact)
    try:
        c = model.new_cache(64)
        return np.array(model.forward(seq, c, last_only=False).tolist()).reshape(len(seq), -1)
    finally:
        core.set_packed_int8_activations(True)


SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90]

with tempfile.TemporaryDirectory() as tmp:
    # -- the container
    path, W, cfgd = build("qwen2", tmp)
    g = GGUFFile(path)
    assert g.architecture == "qwen2" and g.arch_key("block_count") == 2 and g.arch_key("rope.freq_base") == 10000.0
    assert g.tensors["blk.0.attn_q.weight"].shape == [256, 256] and g.tensors["token_embd.weight"].type_name == "Q4_K"
    assert g.tensors["blk.0.attn_k.weight"].type_name == "Q3_K" and g.tensors["blk.1.attn_k.weight"].type_name == "Q4_K"
    assert g.data_start % 32 == 0 and all(t.offset % 32 == 0 for t in g.tensors.values())
    assert (np.frombuffer(g.tensor("blk.1.attn_norm.weight").tobytes(), np.float32).astype(np.float64) == W["model.layers.1.input_layernorm.weight"]).all()
    print("GGUF container: metadata, shapes (row-major), types, 32-byte alignment, float tensors read back exactly: OK")

    # -- Qwen2-style: rotate-half RoPE as stored, qkv biases, separate head
    ref = ref_forward(W, dict(cfgd, hidden_act="silu"), SEQ)
    model = llm.load(path)
    assert model.cfg.num_attention_heads == 4 and model.cfg.head_dim == 64 and not model.cfg.tie_word_embeddings
    assert model.layers[0].qkv.is_composite and model.layers[0].qkv_bias is not None
    e = relerr(logits(model, SEQ), ref)
    assert e < 2e-5, e
    e8 = relerr(logits(model, SEQ, exact=False), ref)
    assert e8 < 0.05, e8
    print(f"qwen2 GGUF (mixed Q3_K/Q4_K/Q5_K/Q6_K, quantized embedding, biases): logits == float64 reference on the dequantized weights "
          f"({e:.1e}; {e8:.1e} with int8 activations): OK")

    # -- Llama-style: q/k rows stored permuted for interleaved RoPE, tied head, Llama-3-style frequency factors
    hd = 64
    factors = [1.0] * 8 + [2.0] * 8 + [4.0] * 8 + [8.0] * 8
    path, W, cfgd = build("llama", tmp, tied=True, permuted=True, freq_factors=factors)
    cfg_ref = dict(cfgd, hidden_act="silu")
    # the reference applies the per-frequency divisors through its own rope: emulate with a custom theta table
    import _llm_fixtures as fx
    base_inv = fx.ref_inv_freq
    fx.ref_inv_freq = lambda c: base_inv(c) / np.array(factors)
    ref = fx.ref_forward(W, cfg_ref, SEQ)
    fx.ref_inv_freq = base_inv
    model = llm.load(path)
    assert model.cfg.tie_word_embeddings and model.cfg.rope_freq_factors == factors
    e = relerr(logits(model, SEQ), ref)
    assert e < 2e-5, e
    print(f"llama GGUF (q/k un-permuted, tied quantized head, rope frequency factors): logits == float64 reference ({e:.1e}): OK")
    assert _unpermute_ids(1, 4) == [0, 2, 1, 3]
    # incremental decoding through the composite weights and the fused attention path
    cache = model.new_cache(64)
    steps = np.array([model.forward([t], cache).tolist() for t in SEQ]).reshape(len(SEQ), -1)
    core.set_packed_int8_activations(False)
    cache = model.new_cache(64)
    steps_exact = np.array([model.forward([t], cache).tolist() for t in SEQ]).reshape(len(SEQ), -1)
    core.set_packed_int8_activations(True)
    assert relerr(steps_exact, ref) < 2e-5
    print("token-by-token decoding through the KV cache == one-shot reference: OK")

    # -- take_rows / gather_rows on K-quants
    m = g.packed("blk.0.attn_q.weight")
    t = m.take_rows([3, 0, 3])
    D = np.array(m.dequantize().tolist(), np.float32).reshape(m.shape)
    assert (np.array(t.dequantize().tolist(), np.float32).reshape(3, -1) == D[[3, 0, 3]]).all()
    print("PackedWeight.take_rows on K-quant blocks: OK")

    # -- error handling
    bad = os.path.join(tmp, "bad.gguf")
    open(bad, "wb").write(b"NOTG" + bytes(40))
    for fn, frag in [(lambda: GGUFFile(bad), "not a GGUF"),
                     (lambda: GGUFFile(os.path.join(tmp, "nope.gguf")), "")]:
        try:
            fn()
        except (ValueError, RuntimeError, OSError) as ex:
            assert frag in str(ex), ex
        else:
            raise AssertionError("bad file accepted")
    trunc = os.path.join(tmp, "trunc.gguf")
    open(trunc, "wb").write(open(path, "rb").read()[:3000])
    try:
        GGUFFile(trunc)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated GGUF accepted")
    print("non-GGUF, missing and truncated files are rejected: OK")

    # -- Ollama manifest resolution
    root = os.path.join(tmp, "ollama")
    os.makedirs(os.path.join(root, "manifests/registry.ollama.ai/library/mymodel"))
    os.makedirs(os.path.join(root, "blobs"))
    import json
    json.dump({"layers": [{"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:aaa"},
                          {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:bbb"}]},
              open(os.path.join(root, "manifests/registry.ollama.ai/library/mymodel/7b"), "w"))
    os.environ["OLLAMA_MODELS"] = root
    assert llm.ollama_model_path("mymodel:7b") == os.path.join(root, "blobs", "sha256-bbb")
    try:
        llm.ollama_model_path("mymodel:missing")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing manifest accepted")
    del os.environ["OLLAMA_MODELS"]
    print("Ollama references resolve to the model blob; unknown ones are reported: OK")

    # -- the tokenizer stored in the file
    from kansai.llm.tokenizer import _B2U, Tokenizer
    chars = [_B2U[b] for b in range(256)]
    merges = ["l l", "e l", "h e", "he ll", "hell o", f"{_B2U[32]} w", f"{_B2U[32]}w o"]
    toks = chars + [m.replace(" ", "") for m in merges] + ["<|im_start|>", "<|im_end|>"]
    types = [1] * (len(toks) - 2) + [3, 3]
    meta = {"general.architecture": "qwen2", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
            "tokenizer.ggml.tokens": toks, "tokenizer.ggml.merges": merges, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.eos_token_id": len(toks) - 1, "tokenizer.ggml.bos_token_id": len(toks) - 2,
            "tokenizer.chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}"}
    tpath = os.path.join(tmp, "tok.gguf")
    write_gguf(tpath, meta, [("dummy", [4], 0, np.zeros(4, np.float32).tobytes())])
    tk = llm.load_tokenizer(tpath)
    assert tk.eos_token == "<|im_end|>" and tk.bos_token == "<|im_start|>" and llm.detect_chat_format(tk) == "chatml"
    ids = tk.encode("<|im_start|>hello world<|im_end|>")
    assert [tk.id_to_token[i] for i in ids][0] == "<|im_start|>" and tk.id_to_token[ids[1]] == "hello"
    assert tk.decode(tk.encode("héllo wörld 日本 😀\n  x")) == "héllo wörld 日本 😀\n  x"
    print("tokenizer read from the GGUF: merges, special tokens, chat template detection, byte-level round trip: OK")

print("\nGGUF test passed.")
