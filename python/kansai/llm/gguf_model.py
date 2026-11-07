"""Loading a model straight from a GGUF file (llama.cpp / Ollama).

Nothing is converted: the K-quant blocks on disk ARE the weights the
kernels read, memory-mapped, so a 20 GB model "loads" in a fraction of a
second and costs RAM only for the pages the OS keeps hot. The q/k/v and
gate/up projections are stacked into composite weights (their GGUF
formats may differ), and the output head is the file's own.

Supported: `qwen2`, `qwen3`, `qwen3moe`, `llama`/`mistral` and `deepseek2`
(Kimi K2 and DeepSeek-V2-Lite, with latent attention) architectures whose matrices are stored as
Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 (or F16 / BF16), in one file or split
into shards.
"""

import json
import math
import os

from .. import _core as core
from .config import LlamaConfig
from .gguf import GGUFFile
from .model import KeyRows, LatentAttention, LlamaLayer, LlamaModel, MoEFeedForward

_ARCHS = ("qwen2", "qwen3", "qwen3moe", "llama", "mistral", "deepseek2")
_GATING = {None: "softmax", 1: "softmax", 2: "sigmoid"}    # llama.cpp's expert_gating_func values


def ollama_model_path(name):
    """Resolve an Ollama model reference ("qwen2.5-coder:7b") to its GGUF blob on disk."""
    root = os.path.expanduser(os.environ.get("OLLAMA_MODELS", "~/.ollama/models"))
    ref, _, tag = name.partition(":")
    tag = tag or "latest"
    parts = ref.split("/")
    host, ns, model = "registry.ollama.ai", "library", parts[-1]
    if len(parts) == 2:
        ns = parts[0]
    elif len(parts) == 3:
        host, ns = parts[0], parts[1]
    manifest = os.path.join(root, "manifests", host, ns, model, tag)
    if not os.path.exists(manifest):
        raise FileNotFoundError(f"no Ollama manifest for {name!r} (looked for {manifest})")
    with open(manifest) as f:
        layers = json.load(f)["layers"]
    for layer in layers:
        if layer["mediaType"].endswith(".model"):
            return os.path.join(root, "blobs", layer["digest"].replace(":", "-"))
    raise ValueError(f"{name}: manifest has no model layer")


def _config(g):
    arch = g.architecture
    if arch not in _ARCHS:
        raise NotImplementedError(f"GGUF architecture {arch!r} is not supported (supported: {', '.join(_ARCHS)})")
    heads = g.arch_key("attention.head_count")
    hidden = g.arch_key("embedding_length")
    head_dim = g.arch_key("attention.key_length", hidden // heads)
    rot = g.arch_key("rope.dimension_count", head_dim)
    mla = g.arch_key("attention.key_length_mla", 0)
    value_mla = g.arch_key("attention.value_length_mla", 0)
    value_dim = g.arch_key("attention.value_length")
    kv_heads = g.arch_key("attention.head_count_kv", heads)
    if arch == "deepseek2" and "blk.0.attn_kv_b.weight" in g:
        # the older layout gives one head's expanded widths as key_length and value_length; the cache holds the latent form all the same
        mla, value_mla = head_dim, value_dim
        head_dim, value_dim, kv_heads = g.arch_key("attention.kv_lora_rank") + rot, g.arch_key("attention.kv_lora_rank"), 1
    if rot != head_dim and not mla:
        raise NotImplementedError(f"partial rotary embeddings (rope.dimension_count={rot} != head_dim={head_dim})")
    if arch == "deepseek2" and not (mla and (g.arch_key("attention.q_lora_rank", 0) or "blk.0.attn_q.weight" in g)):
        raise NotImplementedError("deepseek2: only files with latent attention are supported")
    scaling = None
    st = g.arch_key("rope.scaling.type")
    if st == "linear":
        scaling = {"type": "linear", "factor": g.arch_key("rope.scaling.factor")}
    elif st == "yarn":
        scaling = {"type": "yarn", "factor": g.arch_key("rope.scaling.factor"),
                   "original_context_length": g.arch_key("rope.scaling.original_context_length"),
                   "beta_fast": g.arch_key("rope.scaling.yarn_beta_fast", 32.0), "beta_slow": g.arch_key("rope.scaling.yarn_beta_slow", 1.0)}
    elif st not in (None, "none"):
        raise NotImplementedError(f"rope scaling type {st!r} is not supported")
    attn_scale, rope_attn_factor = 1.0, 1.0
    if mla:
        # llama.cpp's deepseek2 graph: the rotary part keeps its size and the score gains mscale^2 / sqrt(head)
        grow = math.log(g.arch_key("rope.scaling.factor", 1.0)) if st == "yarn" else 0.0
        mscale = 1.0 + (g.arch_key("rope.scaling.yarn_log_multiplier", 0.0) * grow)
        attn_scale = mscale * mscale / math.sqrt(mla)
        if not g.arch_key("rope.scaling.yarn_log_multiplier", 0.0) and grow:
            raise NotImplementedError("YaRN without yarn_log_multiplier is not supported")
    factors = None
    if "rope_freqs.weight" in g.tensors:
        factors = g.tensor("rope_freqs.weight").to("float32").tolist()
    tied = "output.weight" not in g.tensors
    experts = g.arch_key("expert_count", 0)
    gating = g.arch_key("expert_gating_func")
    if gating not in _GATING:
        raise NotImplementedError(f"expert_gating_func {gating} is not supported")
    if experts and g.arch_key("expert_group_count", 1) > 1:
        raise NotImplementedError("expert groups are not supported")
    return LlamaConfig(
        value_dim=value_dim if mla else None, rope_dim=rot if mla else None,
        head_dim_mla=mla, value_dim_mla=value_mla,
        q_lora_rank=g.arch_key("attention.q_lora_rank", 0), kv_lora_rank=g.arch_key("attention.kv_lora_rank", 0),
        attn_scale=attn_scale, rope_attn_factor=rope_attn_factor, expert_gating=_GATING[gating],
        expert_weights_scale=float(g.arch_key("expert_weights_scale", 0.0)) or 1.0,
        expert_weights_norm=g.arch_key("expert_weights_norm", False) if arch == "deepseek2" else True,    # llama.cpp's default for the architecture
        num_shared_experts=g.arch_key("expert_shared_count", 0), num_dense_layers=g.arch_key("leading_dense_block_count", 0),
        dense_intermediate_size=g.arch_key("feed_forward_length"),
        hidden_size=hidden, intermediate_size=g.arch_key("expert_feed_forward_length") if experts else g.arch_key("feed_forward_length"), num_hidden_layers=g.arch_key("block_count"),
        num_attention_heads=heads, num_key_value_heads=kv_heads,
        vocab_size=g.tensors["token_embd.weight"].shape[0], head_dim=head_dim,
        rms_norm_eps=float(g.arch_key("attention.layer_norm_rms_epsilon", 1e-6)),
        rope_theta=float(g.arch_key("rope.freq_base", 10000.0)), rope_scaling=scaling,
        max_position_embeddings=g.arch_key("context_length", 4096), tie_word_embeddings=tied,
        model_type=arch, bos_token_id=g.metadata.get("tokenizer.ggml.bos_token_id"),
        eos_token_id=g.metadata.get("tokenizer.ggml.eos_token_id"), rope_freq_factors=factors,
        num_experts=experts, num_experts_per_tok=g.arch_key("expert_used_count", 0))


def _unpermute_ids(n_heads, head_dim):
    """Row order that turns llama.cpp's interleaved-RoPE q/k layout (pairs 2i, 2i+1) back into
    the rotate-half layout (pairs i, i + hd/2) this runtime uses: old[i] = new[2i], old[hd/2+i] = new[2i+1]."""
    ids = []
    half = head_dim // 2
    for h in range(n_heads):
        base = h * head_dim
        ids.extend(base + 2 * i for i in range(half))
        ids.extend(base + 2 * i + 1 for i in range(half))
    return ids


def load_gguf(path, verbose=False):
    """Build a LlamaModel on the weights of the GGUF file at `path` (zero-copy)."""
    import time
    t0 = time.time()
    g = GGUFFile(path)
    cfg = _config(g)
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    interleaved = g.architecture in ("llama", "mistral")   # llama.cpp stores these q/k permuted for interleaved RoPE

    def matrix(name):
        t = g.tensors[name]
        if g.is_quantized(name):
            return g.packed(name)
        if t.type_name in ("F16", "BF16"):
            data = g.raw(name)
            return core.PackedWeight.from_tensors(t.type_name.lower(), t.shape[0], t.shape[1], 0, data, None)
        if t.type_name == "F32":
            return core.PackedWeight.quantize(g.tensor(name), "bf16")
        raise NotImplementedError(f"{name}: GGUF tensor type {t.type_name} is not supported")

    def vector(name):
        t = g.tensor(name)
        return t if t.dtype == core.DType.float32 else t.to("float32")

    def experts(p):
        """A layer's router and experts, with its shared expert and selection bias if the file has them."""
        shared = None
        if cfg.num_shared_experts:
            shared = (core.PackedWeight.concat([matrix(p + "ffn_gate_shexp.weight"), matrix(p + "ffn_up_shexp.weight")]), matrix(p + "ffn_down_shexp.weight"))
        return MoEFeedForward(vector(p + "ffn_gate_inp.weight"),
                              [core.PackedWeight.concat([a, b]) for a, b in zip(g.packed_slices(p + "ffn_gate_exps.weight"), g.packed_slices(p + "ffn_up_exps.weight"))],
                              g.packed_slices(p + "ffn_down_exps.weight"), gating=cfg.expert_gating,
                              bias=vector(p + "exp_probs_b.bias") if (p + "exp_probs_b.bias") in g else None,
                              scale=cfg.expert_weights_scale, shared=shared, normalize=cfg.expert_weights_norm)

    def latent_attention(p):
        """A layer's latent attention, from K2's split tensors or the older layout's attn_q and unsplit attn_kv_b."""
        q_a, q_a_norm, q_b = None, None, None
        if (p + "attn_q.weight") in g:
            q_b = matrix(p + "attn_q.weight")
        else:
            q_a, q_a_norm, q_b = matrix(p + "attn_q_a.weight"), vector(p + "attn_q_a_norm.weight"), matrix(p + "attn_q_b.weight")
        if (p + "attn_kv_b.weight") in g:
            kv_b = matrix(p + "attn_kv_b.weight")
            nope, vm = cfg.head_dim_mla - cfg.rope_dim, cfg.value_dim_mla
            starts = [h * (nope + vm) for h in range(nh)]
            k_b = [KeyRows(kv_b.take_rows(list(range(s, s + nope))).dequantize()) for s in starts]
            v_b = [kv_b.take_rows(list(range(s + nope, s + nope + vm))) for s in starts]
        else:
            k_b, v_b = g.packed_slices(p + "attn_k_b.weight"), g.packed_slices(p + "attn_v_b.weight")
        return LatentAttention(q_a, q_a_norm, q_b, matrix(p + "attn_kv_a_mqa.weight"), vector(p + "attn_kv_a_norm.weight"), k_b, v_b, cfg)

    layers = []
    for i in range(cfg.num_hidden_layers):
        p = f"blk.{i}."
        if cfg.head_dim_mla:
            gate_up, down, moe = None, None, None
            if i < cfg.num_dense_layers:
                gate_up = core.PackedWeight.concat([matrix(p + "ffn_gate.weight"), matrix(p + "ffn_up.weight")])
                down = matrix(p + "ffn_down.weight")
            else:
                moe = experts(p)
            layers.append(LlamaLayer(
                attn_norm=vector(p + "attn_norm.weight"), qkv=None, qkv_bias=None, o=matrix(p + "attn_output.weight"),
                mlp_norm=vector(p + "ffn_norm.weight"), gate_up=gate_up, down=down, moe=moe,
                mla=latent_attention(p)))
            if verbose and (i % 8 == 7 or i == cfg.num_hidden_layers - 1):
                print(f"  layer {i + 1}/{cfg.num_hidden_layers} mapped ({time.time() - t0:.2f}s)", flush=True)
            continue
        q, k = matrix(p + "attn_q.weight"), matrix(p + "attn_k.weight")
        if interleaved:
            q, k = q.take_rows(_unpermute_ids(nh, hd)), k.take_rows(_unpermute_ids(nkv, hd))
        v = matrix(p + "attn_v.weight")
        bias = None
        if (p + "attn_q.bias") in g:
            bias = core.cat([vector(p + "attn_q.bias"), vector(p + "attn_k.bias"), vector(p + "attn_v.bias")], 0)
        gate_up, down, moe = None, None, None
        if cfg.num_experts:
            moe = experts(p)
        else:
            gate_up = core.PackedWeight.concat([matrix(p + "ffn_gate.weight"), matrix(p + "ffn_up.weight")])
            down = matrix(p + "ffn_down.weight")
        layers.append(LlamaLayer(
            attn_norm=vector(p + "attn_norm.weight"),
            qkv=core.PackedWeight.concat([q, k, v]), qkv_bias=bias,
            o=matrix(p + "attn_output.weight"),
            mlp_norm=vector(p + "ffn_norm.weight"),
            gate_up=gate_up, down=down, moe=moe,
            q_norm=vector(p + "attn_q_norm.weight") if (p + "attn_q_norm.weight") in g else None,
            k_norm=vector(p + "attn_k_norm.weight") if (p + "attn_k_norm.weight") in g else None))
        if verbose and (i % 8 == 7 or i == cfg.num_hidden_layers - 1):
            print(f"  layer {i + 1}/{cfg.num_hidden_layers} mapped ({time.time() - t0:.2f}s)", flush=True)

    embed = matrix("token_embd.weight")
    head = embed if cfg.tie_word_embeddings else matrix("output.weight")
    model = LlamaModel(cfg, embed, layers, vector("output_norm.weight"), head)
    model._checkpoint = g
    model.gguf = g
    if verbose:
        print(f"mapped {model.num_parameters() / 1e9:.2f}B parameters from {os.path.basename(path)} in {time.time() - t0:.2f}s "
              f"({model.nbytes() / 2**30:.2f} GiB of weights, memory-mapped)", flush=True)
    return model
