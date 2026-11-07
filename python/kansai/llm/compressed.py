"""Saving and loading a model that is ALREADY compressed.

Quantizing a billion-parameter checkpoint takes tens of seconds (and
needs the original weights on disk). Saving the packed result once makes
every later start a memory map: the packed tensors are used straight out
of the file with no copy and no work, so "loading" takes a fraction of a
second, and -- because the pages are clean and file-backed -- the OS can
drop and re-read them under memory pressure instead of swapping.

Layout of a compressed model directory:
    config.json            the original Hugging Face config
    kansai.json            {"format": 1, per-weight format/shape/group}
    model.kansai.safetensors   packed weights + small float tensors
    tokenizer.json, tokenizer_config.json, ...   copied alongside
"""

import json
import os
import shutil

from .. import _core as core
from .config import LlamaConfig
from .model import LlamaLayer, LlamaModel
from .safetensors import SafeTensors, save_file

WEIGHTS_FILE = "model.kansai.safetensors"
META_FILE = "kansai.json"
_SIDE_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
               "chat_template.jinja"]


def is_compressed(path):
    return os.path.exists(os.path.join(path, META_FILE))


def save_compressed(model, outdir, source_dir=None):
    """Write `model` to `outdir` (created). `source_dir` (the original
    checkpoint directory) supplies the tokenizer files to copy alongside."""
    os.makedirs(outdir, exist_ok=True)
    small, big, meta = {}, {}, {}

    def put_packed(name, w):
        big[f"c.{name}.data"] = w.data_tensor()
        sc = w.scales_tensor()
        if sc.numel() > 0:
            big[f"c.{name}.scales"] = sc
        meta[name] = {"format": w.format, "rows": w.shape[0], "cols": w.shape[1], "group": w.group}

    for name, w in model.packed_weights():
        put_packed(name, w)
    for i, L in enumerate(model.layers):
        small[f"a.layers.{i}.attn_norm"] = L.attn_norm
        small[f"a.layers.{i}.mlp_norm"] = L.mlp_norm
        for nm in ("qkv_bias", "q_norm", "k_norm"):
            t = getattr(L, nm)
            if t is not None:
                small[f"a.layers.{i}.{nm}"] = t
    small["a.final_norm"] = model.final_norm
    embed = model.embed
    # f32 first (4-byte aligned), then the bf16/f16 embedding and packed bytes
    tensors = dict(small)
    tensors["b.embed"] = embed
    tensors.update(big)
    order = sorted(small) + ["b.embed"] + sorted(big)
    save_file(tensors, os.path.join(outdir, WEIGHTS_FILE), metadata={"format": "kansai-compressed-1"}, order=order)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(model.cfg.to_dict(), f, indent=1)
    with open(os.path.join(outdir, META_FILE), "w") as f:
        json.dump({"format": 1, "weights": meta}, f, indent=1)
    if source_dir:
        for fn in _SIDE_FILES:
            src = os.path.join(source_dir, fn)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(outdir, fn))


def load_compressed(path):
    with open(os.path.join(path, META_FILE)) as f:
        meta = json.load(f)
    if meta.get("format") != 1:
        raise ValueError(f"{path}: unsupported compressed-model format {meta.get('format')!r}")
    with open(os.path.join(path, "config.json")) as f:
        cfgd = json.load(f)
    cfg = LlamaConfig(**cfgd)
    ck = SafeTensors(os.path.join(path, WEIGHTS_FILE))

    def packed(name):
        m = meta["weights"][name]
        scales = ck.tensor(f"c.{name}.scales") if f"c.{name}.scales" in ck else None
        return core.PackedWeight.from_tensors(m["format"], m["rows"], m["cols"], m["group"],
                                              ck.tensor(f"c.{name}.data"), scales)

    opt = lambda n: ck.tensor(n) if n in ck else None
    layers = []
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        layers.append(LlamaLayer(
            attn_norm=ck.tensor(f"a.{p}attn_norm"), qkv=packed(p + "qkv"), qkv_bias=opt(f"a.{p}qkv_bias"),
            o=packed(p + "o"), mlp_norm=ck.tensor(f"a.{p}mlp_norm"), gate_up=packed(p + "gate_up"),
            down=packed(p + "down"), q_norm=opt(f"a.{p}q_norm"), k_norm=opt(f"a.{p}k_norm")))
    model = LlamaModel(cfg, ck.tensor("b.embed"), layers, ck.tensor("a.final_norm"), packed("lm_head"))
    model._checkpoint = ck
    return model
