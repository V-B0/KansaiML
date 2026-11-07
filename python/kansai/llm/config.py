"""Model hyper-parameters, read from a Hugging Face `config.json`."""

import json
import math
import os


class LlamaConfig:
    """The architecture knobs shared by the Llama-family decoders Kansai
    runs: Llama 2/3, TinyLlama, Mistral, Qwen2/2.5 (qkv biases), Qwen3
    (per-head q/k RMSNorm), Qwen3-MoE (a router over experts in place of
    the MLP; num_experts > 0) and, from GGUF only, DeepSeek-V2-style models
    such as Kimi K2 (latent attention, shared experts; head_dim_mla > 0).
    Attribute names follow Hugging Face.

    For latent attention, head_dim and value_dim are the widths the cache
    holds per position, while head_dim_mla and value_dim_mla are one head's
    widths once expanded by the per-head k_b and v_b matrices."""

    SUPPORTED = ("llama", "mistral", "qwen2", "qwen3", "qwen3moe")

    def __init__(self, hidden_size, intermediate_size, num_hidden_layers, num_attention_heads,
                 num_key_value_heads=None, vocab_size=32000, head_dim=None, rms_norm_eps=1e-6,
                 rope_theta=10000.0, rope_scaling=None, max_position_embeddings=2048,
                 tie_word_embeddings=False, model_type="llama", bos_token_id=None, eos_token_id=None,
                 hidden_act="silu", rope_freq_factors=None, num_experts=0, num_experts_per_tok=0,
                 value_dim=None, rope_dim=None, head_dim_mla=0, value_dim_mla=0, q_lora_rank=0, kv_lora_rank=0,
                 attn_scale=1.0, rope_attn_factor=1.0, expert_gating="softmax", expert_weights_scale=1.0,
                 num_shared_experts=0, num_dense_layers=0, dense_intermediate_size=None, expert_weights_norm=True):
        if hidden_act != "silu":
            raise NotImplementedError(f"hidden_act={hidden_act!r}: only SwiGLU (silu) models are supported")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.vocab_size = vocab_size
        self.head_dim = head_dim or hidden_size // num_attention_heads
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        self.tie_word_embeddings = tie_word_embeddings
        self.model_type = model_type
        self.hidden_act = hidden_act
        self.rope_freq_factors = rope_freq_factors   # per-frequency divisors (GGUF stores Llama-3 scaling this way)
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.value_dim = value_dim or self.head_dim
        self.rope_dim = rope_dim or self.head_dim
        self.head_dim_mla, self.value_dim_mla = head_dim_mla, value_dim_mla
        self.q_lora_rank, self.kv_lora_rank = q_lora_rank, kv_lora_rank
        self.attn_scale, self.rope_attn_factor = attn_scale, rope_attn_factor
        self.expert_gating, self.expert_weights_scale, self.expert_weights_norm = expert_gating, expert_weights_scale, expert_weights_norm
        self.num_shared_experts = num_shared_experts
        self.num_dense_layers = num_dense_layers                # leading layers with a plain MLP instead of experts
        self.dense_intermediate_size = dense_intermediate_size or intermediate_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even (rotary embeddings rotate pairs)")

    @property
    def group(self):
        """Query heads sharing each key/value head (grouped-query attention)."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, d):
        mt = d.get("model_type", "llama")
        if mt not in cls.SUPPORTED:
            raise NotImplementedError(f"model_type {mt!r} is not supported (supported: {', '.join(cls.SUPPORTED)})")
        eos = d.get("eos_token_id")
        return cls(
            hidden_size=d["hidden_size"], intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"], num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d.get("num_key_value_heads"), vocab_size=d["vocab_size"],
            head_dim=d.get("head_dim"), rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(d.get("rope_theta", 10000.0)), rope_scaling=d.get("rope_scaling"),
            max_position_embeddings=d.get("max_position_embeddings", 2048),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)), model_type=mt,
            bos_token_id=d.get("bos_token_id"), eos_token_id=eos, hidden_act=d.get("hidden_act", "silu"))

    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, "config.json")) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return dict(self.__dict__)


def rope_inv_freq(cfg):
    """Inverse rotary frequencies theta^(-2j/hd), with the context-extension
    scaling the config asks for (Llama-3.x "llama3", plain "linear", or YaRN
    as llama.cpp computes it: below one correction dimension a frequency
    keeps its value, above the other it divides by the factor, and it ramps
    linearly in between)."""
    hd = cfg.rope_dim
    inv = [cfg.rope_theta ** (-2.0 * j / hd) for j in range(hd // 2)]
    if cfg.rope_freq_factors:
        return [f / c for f, c in zip(inv, cfg.rope_freq_factors)]
    rs = cfg.rope_scaling
    if not rs:
        return inv
    kind = rs.get("rope_type", rs.get("type", "default"))
    if kind == "default":
        return inv
    if kind == "linear":
        return [f / rs["factor"] for f in inv]
    if kind == "yarn":
        corr = lambda beta: hd * math.log(rs["original_context_length"] / (beta * 2 * math.pi)) / (2 * math.log(cfg.rope_theta))
        low = max(0, math.floor(corr(rs["beta_fast"])))
        high = min(hd - 1, math.ceil(corr(rs["beta_slow"])))
        out = []
        for j, f in enumerate(inv):
            mix = 1 - min(1.0, max(0.0, (j - low) / max(0.001, high - low)))
            out.append(f * ((1 - mix) / rs["factor"] + mix))
        return out
    if kind == "llama3":
        factor, low, high = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
        old = rs["original_max_position_embeddings"]
        low_wavelen, high_wavelen = old / low, old / high
        out = []
        for f in inv:
            wavelen = 2 * math.pi / f
            if wavelen < high_wavelen:
                out.append(f)
            elif wavelen > low_wavelen:
                out.append(f / factor)
            else:
                smooth = (old / wavelen - low) / (high - low)
                out.append((1 - smooth) * f / factor + smooth * f)
        return out
    raise NotImplementedError(f"rope_scaling type {kind!r} is not supported")


def rope_tables(cfg, n_positions, scale=1.0):
    """(cos, sin) as [n_positions, head_dim/2] float32 tensors; `scale`
    multiplies both (rotating a vector by cos/sin that carry a factor s
    yields s * rotation, which is how attention's 1/sqrt(head_dim) is
    folded into the query for free)."""
    from .. import _core as core
    inv = rope_inv_freq(cfg)
    cos, sin = [], []
    for p in range(n_positions):
        for f in inv:
            a = p * f
            cos.append(math.cos(a) * scale)
            sin.append(math.sin(a) * scale)
    shape = [n_positions, len(inv)]
    return core.from_flat(cos, shape), core.from_flat(sin, shape)
