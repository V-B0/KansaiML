"""Hugging Face Llama-family checkpoints as trainable Kansai modules: Qwen2 / Qwen2.5, Llama 2 / 3 and Mistral (SwiGLU
MLPs, RMSNorm, rotary positions, grouped-query attention, optional q/k/v biases, tied or separate output layer).

    from kansai import hf
    model = hf.load("path/to/Qwen2.5-0.5B", lora=dict(rank=8, alpha=16))   # bfloat16 weights, LoRA adapters
    logits = model(token_ids)                                              # (batch, seq, vocab)

The weights load from the checkpoint's safetensors files in their own dtype (bfloat16 for these models) into owned
buffers, transposed once to Kansai's (in, out) layout. With GPU compute on, every block runs on the GPU in bfloat16
through the fused kernels: products with their epilogues (core.linear), RMSNorm, rotary positions and SwiGLU read and
write bfloat16, and attention is the fused kernel on the projections' own layout, grouped-query (core.attention with
heads and kv_heads), causal.

`lora=dict(rank, alpha, targets=..., seed=...)` freezes every base weight and adds low-rank adapters y += (alpha /
rank) * (x @ A) @ B to the target projections (by default all seven: q, k, v, o, gate, up, down), A drawn uniformly
in +-1/sqrt(in) from numpy with the seed, B zero, so the model starts exactly as the checkpoint. Without `lora`,
every weight trains (full fine-tuning)."""

import math
import os

import numpy as np

from . import _core as core
from . import nn
from .llm.config import LlamaConfig, rope_tables
from .llm.safetensors import SafeTensors

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _owned(t, transpose=False, dtype=None, grad=False):
    """t (possibly a view of the mapped file) copied into its own buffer; transposed (2-D) first if asked"""
    if transpose:
        t = t.transpose(0, 1)
    out = core.from_bytes(t.tobytes(), str(t.dtype).split(".")[-1], list(t.shape))
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    out._set_requires_grad(grad)
    return out


class LoRA(nn.Module):
    def __init__(self, d_in, d_out, rank, alpha, rng, dtype):
        bound = 1.0 / math.sqrt(d_in)
        a = rng.uniform(-bound, bound, (d_in, rank)).astype(np.float32)
        self.A = core.from_bytes(a, "float32", [d_in, rank])
        self.B = core.zeros([rank, d_out])
        if dtype != core.DType.float32:
            self.A, self.B = self.A.to(dtype), self.B.to(dtype)
        self.A._set_requires_grad(True)
        self.B._set_requires_grad(True)
        self.scale = core.from_flat([alpha / rank], [1])
        if dtype != core.DType.float32:
            self.scale = self.scale.to(dtype)   # in the activations' dtype: a float32 scale would promote the block's output
        self.rank, self.alpha = rank, alpha

    def forward(self, x):
        return x.matmul(self.A).matmul(self.B).mul(self.scale)


class Projection(nn.Module):
    """x @ weight [+ bias] [+ the adapter's term] [+ residual]: a checkpoint's Linear, weight stored (in, out)"""

    def __init__(self, weight, bias=None, lora=None):
        self.weight = weight
        self.bias = bias
        self.lora = lora

    def forward(self, x, residual=None):
        if self.lora is None:
            return nn._linear(x, self.weight, self.bias, False, residual)
        if isinstance(x, core.Tensor):   # one fused op: three products, the same bits as the ops below
            return core.lora_linear(x, self.weight, self.bias, self.lora.A, self.lora.B, self.lora.scale, residual)
        y = nn._linear(x, self.weight, self.bias, False, None)
        y = y.add(self.lora(x))
        return y if residual is None else residual.add(y)


class RMSNorm(nn.Module):
    def __init__(self, weight, eps):
        self.weight = weight
        self.eps = eps

    def forward(self, x):
        return x.rms_norm(self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, cfg, q, k, v, o):
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = q, k, v, o
        self.heads, self.kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    def forward(self, x, cos, sin, residual):
        q = self.q_proj(x).rope(cos, sin, 0, self.heads)
        k = self.k_proj(x).rope(cos, sin, 0, self.kv_heads)
        v = self.v_proj(x)
        a = core.attention(q, k, v, 1.0 / math.sqrt(self.head_dim), None, True, self.heads, self.kv_heads)
        return self.o_proj(a, residual)


class MLP(nn.Module):
    def __init__(self, gate, up, down):
        self.gate_proj, self.up_proj, self.down_proj = gate, up, down

    def forward(self, x, residual):
        return self.down_proj(self.gate_proj(x).swiglu(self.up_proj(x)), residual)


class DecoderLayer(nn.Module):
    def __init__(self, input_norm, attn, post_norm, mlp):
        self.input_layernorm, self.self_attn, self.post_attention_layernorm, self.mlp = input_norm, attn, post_norm, mlp

    def forward(self, x, cos, sin):
        h = self.self_attn(self.input_layernorm(x), cos, sin, x)
        return self.mlp(self.post_attention_layernorm(h), h)


class CausalLM(nn.Module):
    def __init__(self, cfg, embed, layers, norm, lm_head, max_positions):
        self.config = cfg
        self.embed_tokens = embed
        self.layers = layers
        self.norm = norm
        self.lm_head = lm_head          # (hidden, vocab): the tied embedding transposed, or the checkpoint's own
        self.cos, self.sin = rope_tables(cfg, max_positions)

    def forward(self, ids):
        b, s = len(ids), len(ids[0])
        flat = [t for row in ids for t in row]
        x = self.embed_tokens.index_select(0, flat).reshape([b, s, self.config.hidden_size])
        for layer in self.layers:
            x = layer(x, self.cos, self.sin)
        return self.norm(x).matmul(self.lm_head)


def load(path, dtype=None, lora=None, max_positions=4096):
    """A Llama-family checkpoint directory (config.json + *.safetensors) as a CausalLM. dtype: the weights' dtype
    (default: as stored); lora: dict(rank, alpha, targets=LORA_TARGETS, seed=0) or None for full fine-tuning."""
    cfg = LlamaConfig.from_pretrained(path)
    if cfg.model_type not in ("llama", "mistral", "qwen2"):
        raise NotImplementedError(f"{cfg.model_type}: hf.load trains llama, mistral and qwen2 checkpoints")
    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"{path}: no .safetensors files")
    st = SafeTensors(path if len(files) > 1 else os.path.join(path, files[0]))
    full = lora is None
    rng = np.random.default_rng(lora.get("seed", 0) if lora else 0)
    targets = set(lora.get("targets", LORA_TARGETS)) if lora else set()

    def w(name, transpose=False):
        return _owned(st.tensor(name), transpose, dtype, grad=full)

    def proj(prefix, kind):
        weight = w(f"{prefix}.{kind}.weight", transpose=True)
        bias = w(f"{prefix}.{kind}.bias") if f"{prefix}.{kind}.bias" in st else None
        adapter = None
        if kind in targets:
            d_in, d_out = weight.shape
            adapter = LoRA(d_in, d_out, lora["rank"], lora["alpha"], rng, weight.dtype)
        return Projection(weight, bias, adapter)

    layers = []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        attn = Attention(cfg, proj(f"{p}.self_attn", "q_proj"), proj(f"{p}.self_attn", "k_proj"),
                         proj(f"{p}.self_attn", "v_proj"), proj(f"{p}.self_attn", "o_proj"))
        mlp = MLP(proj(f"{p}.mlp", "gate_proj"), proj(f"{p}.mlp", "up_proj"), proj(f"{p}.mlp", "down_proj"))
        layers.append(DecoderLayer(RMSNorm(w(f"{p}.input_layernorm.weight"), cfg.rms_norm_eps), attn,
                                   RMSNorm(w(f"{p}.post_attention_layernorm.weight"), cfg.rms_norm_eps), mlp))
    embed = w("model.embed_tokens.weight")
    if cfg.tie_word_embeddings or "lm_head.weight" not in st:
        if full:
            raise NotImplementedError("full fine-tuning of a tied output layer: not yet (train with lora=...)")
        lm_head = _owned(st.tensor("model.embed_tokens.weight"), True, dtype)   # frozen: transposed once
    else:
        lm_head = w("lm_head.weight", transpose=True)
    return CausalLM(cfg, embed, layers, RMSNorm(w("model.norm.weight"), cfg.rms_norm_eps), lm_head, max_positions)
