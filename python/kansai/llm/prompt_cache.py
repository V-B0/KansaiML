"""Shared prompt caches: a document's cache rows, addressed by what made them.

Kansai gives the same bits whenever it runs the same arithmetic, so the cache rows a model writes for a document,
prefilled in one call, depend only on the model file, the token ids and the activation mode. `export` writes those rows
with the prompt call's receipt (receipt.py). The receipt's hash is the cache's address: machines that computed the same
cache agree on it, so a cache from one publisher is checked against another's for the price of comparing two hashes.
Someone with the model file checks a cache further by recomputing whole layers of the prompt call (`check`): layer 0
catches any token that differs from the ids the cache claims; a later layer catches rows changed in that layer and no
other. `load` checks every row against the receipt and puts them in a fresh cache; decoding on from it gives the same
bits as prefilling the document oneself.

Kansai's kernels don't give the same bits for a row computed alone and in a batch (a prefill and one-token decoding
differ), so a cache has its address only when prefilled in one call, and can't be checked one position at a time.
"""

import hashlib
import json

import numpy as np

from kansai import _core as core
from . import receipt as R


def model_id(model):
    """SHA-256 over each GGUF file's size and first 16 MiB (its header: metadata and tensor index): which model a cache
    is for. It names the file; it doesn't prove the weights past those first bytes."""
    h = hashlib.sha256()
    for f in sorted({t.file.path for t in model.gguf.tensors.values()}):
        with open(f, "rb") as fh:
            fh.seek(0, 2)
            h.update(str(fh.tell()).encode())
            fh.seek(0)
            h.update(fh.read(1 << 24))
    return h.hexdigest()


def address(meta):
    """The cache's address: the model, the ids, the activation mode and the prompt call's receipt."""
    what = json.loads(json.dumps(dict(model=meta["model"], ids=meta["ids"], int8=meta["int8_activations"], call=meta["call"])))
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()      # through JSON first: keys become strings


def export(model, ids, path):
    """Prefill `ids` in one call, recording it, and write path.json (address, ids, receipt), path.kv.npz (each layer's
    cache rows) and path.witness.npz (each layer's output and expert input, for `check`). Returns the address."""
    rec = R.Recorder(model)
    cache = model.new_cache(len(ids) + 1)
    try:
        rec.forward(list(ids), cache)
    finally:
        rec.detach()
    call, wit = rec.receipt["calls"][0], rec.witness[0]
    meta = dict(model=model_id(model), ids=[int(t) for t in ids], int8_activations=rec.receipt["int8_activations"], call=call)
    meta["address"] = address(meta)
    np.savez(path + ".kv.npz", **{f"k{li}": w["k"][0] for li, w in enumerate(wit["steps"])}, **{f"v{li}": w["v"][0] for li, w in enumerate(wit["steps"])})
    shapes = [dict(out=w["shape"], k=w["k"][1], v=w["v"][1], moe=w.get("moe_shape"),
                   by_expert={str(e): v for e, v in w.get("by_expert", {}).items()}) for w in wit["steps"]]
    np.savez(path + ".witness.npz", **{f"out{li}": w["out"] for li, w in enumerate(wit["steps"])},
             **{f"moe{li}": w["moe_in"] for li, w in enumerate(wit["steps"]) if "moe_in" in w})
    meta["shapes"] = shapes
    json.dump(meta, open(path + ".json", "w"))
    return meta["address"]


def read_meta(path):
    meta = json.load(open(path + ".json"))
    if address(meta) != meta["address"]:
        raise ValueError("prompt cache: its address doesn't match its contents")
    return meta


def load(model, path, extra=1):
    """A fresh cache holding the document's rows, each checked against the receipt, with room for `extra` more
    positions; returns (cache, meta). Refuses a cache made for another model or activation mode."""
    meta = read_meta(path)
    if meta["model"] != model_id(model):
        raise ValueError("prompt cache: made for another model file")
    if meta["int8_activations"] != core.packed_int8_activations():
        raise ValueError("prompt cache: made in another activation mode")
    kv, S = np.load(path + ".kv.npz"), len(meta["ids"])
    cache = model.new_cache(S + extra)
    for li, step in enumerate(meta["call"]["steps"]):
        for part, store in (("k", cache.k), ("v", cache.v)):
            store[li].slice_assign_(2, 0, R._verified(kv[f"{part}{li}"], meta["shapes"][li][part], step[part], f"layer {li}'s {part} rows"))
    cache.length = S
    return cache, meta


def _witness(path, meta):
    kv, w = np.load(path + ".kv.npz"), np.load(path + ".witness.npz")
    steps = []
    for li, sh in enumerate(meta["shapes"]):
        s = dict(out=w[f"out{li}"], shape=sh["out"], k=(kv[f"k{li}"], sh["k"]), v=(kv[f"v{li}"], sh["v"]))
        if sh["moe"] is not None:
            s.update(moe_in=w[f"moe{li}"], moe_shape=sh["moe"], by_expert={int(e): v for e, v in sh["by_expert"].items()})
        steps.append(s)
    return [dict(steps=steps)]


def check(model, path, layers):
    """Recompute the prompt call's given layers from the cache's witness and return {layer: True if every part's hash
    matches}. Layer 0 starts from the claimed ids themselves."""
    meta = read_meta(path)
    receipt = dict(int8_activations=meta["int8_activations"], calls=[dict(meta["call"], ids=meta["ids"], pos=0)])
    witness = _witness(path, meta)
    return {li: all(R.check_layer(model, receipt, witness, 0, li).values()) for li in layers}
