"""Building a compressed `LlamaModel` from a Hugging Face checkpoint.

The checkpoint (bf16/f16/f32 safetensors, possibly sharded) is memory
mapped and every projection matrix is quantized straight out of the
mapping, one at a time, so peak memory is the compressed model plus one
matrix -- never a float32 copy of the network. q/k/v are fused into one
matrix, and so are gate/up: the quantizer works per row, so a fused
matrix is bit-identical to its parts stacked, and it halves the number of
kernel launches per layer.
"""

import time

from .. import _core as core
from .config import LlamaConfig
from .model import LlamaLayer, LlamaModel
from .safetensors import SafeTensors


def _pick_group(cols, group, fmt):
    if fmt in ("f16", "bf16", "float16", "bfloat16"):
        return group
    for g in (group, 128, 64, 32):
        if cols % g == 0:
            return g
    raise ValueError(f"no supported group size divides {cols} columns")


def _f32(t):
    return t if t.dtype == core.DType.float32 else t.to("float32")


def _quantize(tensors, fmt, group, clip_search):
    """Quantize one or several row-stacked source matrices into ONE PackedWeight."""
    w = tensors[0] if len(tensors) == 1 else core.cat(tensors, 0)
    if w.dtype not in (core.DType.float32, core.DType.float16, core.DType.bfloat16):
        w = w.to("bfloat16")
    return core.PackedWeight.quantize(w, fmt, _pick_group(w.shape[1], group, fmt), clip_search)


def load_model(path, fmt="q4nl", group=64, head_fmt="q8", clip_search=True, verbose=False, edge_layers=0,
               edge_fmt="q8"):
    """Load the checkpoint in directory `path`, compressing every projection
    to `fmt` ("q4nl", "q4", "q8", "bf16", "f16") with `group`-sized scale
    groups. The output head -- which, tied to the embedding, sees the most
    quality-sensitive 4-bit error of all -- uses `head_fmt`.

    `fmt` may also be a function `(kind, layer, n_layers) -> format name`
    for mixed precision, with kind one of "qkv", "o", "gate_up", "down" --
    e.g. keep the first and last layers or the value/down projections at
    8 bits and the rest at 4. `edge_layers=k` is the common special case:
    the first k and last k layers use `edge_fmt` (the layers closest to the
    embedding and the head are the most sensitive to quantization error,
    and they are a small fraction of the weights)."""
    base_fmt = fmt if callable(fmt) else (lambda kind, layer, n: fmt)
    fmt_for = (lambda kind, layer, n: edge_fmt if (layer < edge_layers or layer >= n - edge_layers) else base_fmt(kind, layer, n)) \
        if edge_layers else base_fmt
    t0 = time.time()
    cfg = LlamaConfig.from_pretrained(path)
    ck = SafeTensors(path)
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    def quant(names, f):
        ts = [ck.tensor(n) for n in names]
        w = _quantize(ts, f, group, clip_search)
        for n in names:
            ck.release(n)      # the quantized copy is all we keep; let the OS drop the source pages
        return w

    embed = ck.tensor("model.embed_tokens.weight")
    if list(embed.shape) != [cfg.vocab_size, cfg.hidden_size]:
        raise ValueError(f"embedding shape {embed.shape} doesn't match config ({cfg.vocab_size}, {cfg.hidden_size})")

    layers = []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        bias_names = [a + f"{n}_proj.bias" for n in "qkv"]
        has_bias = all(b in ck for b in bias_names)
        qkv_bias = _f32(core.cat([ck.tensor(b) for b in bias_names], 0)) if has_bias else None
        q_norm = _f32(ck.tensor(a + "q_norm.weight")) if (a + "q_norm.weight") in ck else None
        k_norm = _f32(ck.tensor(a + "k_norm.weight")) if (a + "k_norm.weight") in ck else None
        layers.append(LlamaLayer(
            attn_norm=_f32(ck.tensor(p + "input_layernorm.weight")),
            qkv=quant([a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"], fmt_for("qkv", i, cfg.num_hidden_layers)),
            qkv_bias=qkv_bias,
            o=quant([a + "o_proj.weight"], fmt_for("o", i, cfg.num_hidden_layers)),
            mlp_norm=_f32(ck.tensor(p + "post_attention_layernorm.weight")),
            gate_up=quant([p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], fmt_for("gate_up", i, cfg.num_hidden_layers)),
            down=quant([p + "mlp.down_proj.weight"], fmt_for("down", i, cfg.num_hidden_layers)),
            q_norm=q_norm, k_norm=k_norm))
        log(f"  layer {i + 1}/{cfg.num_hidden_layers} quantized  ({time.time() - t0:.1f}s)")

    head_name = "model.embed_tokens.weight" if (cfg.tie_word_embeddings or "lm_head.weight" not in ck) else "lm_head.weight"
    if head_name == "model.embed_tokens.weight" and not cfg.tie_word_embeddings:
        cfg.tie_word_embeddings = True   # checkpoint omits lm_head: the embedding doubles as the head
    lm_head = quant([head_name], head_fmt)
    model = LlamaModel(cfg, embed, layers, _f32(ck.tensor("model.norm.weight")), lm_head)
    model._checkpoint = ck   # keeps the mappings alive
    log(f"loaded {model.num_parameters() / 1e9:.2f}B parameters in {time.time() - t0:.1f}s "
        f"({model.nbytes() / 2**20:.0f} MiB resident + mmap'd embedding)")
    return model
