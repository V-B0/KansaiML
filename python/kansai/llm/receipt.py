"""Receipts for a model's answer: hashes that anyone with the model file can check one step at a time.

While a model runs, `Recorder` commits, for every forward call (the prompt, then each decoded token) and every layer,
to the SHA-256 of the layer's output and of the key and value rows it adds to the cache; in a mixture-of-experts layer
also to the experts' input, the router's picks, each picked expert's output and the shared expert's; and, per call, to
the logits. It keeps the witness as well: the hidden states and cache rows those hashes cover. Kansai gives the same
bits whenever it runs the same arithmetic, so one step can be recomputed from its committed inputs and its hashes
compared, without running anything else:

    check_layer(model, receipt, witness, call, layer)            one layer of one call: attention and all its experts
    check_expert(model, receipt, witness, call, layer, expert)   one expert: its three matrices (16 MB of Kimi K2)

Two receipts for the same prompt and tokens differ first at one step (`first_difference`, a binary search over a hash
chain, as in kansai.verify), and within it at one part. A referee recomputes that part alone from the inputs both agree
on and sees whose hash it reproduces (`settle`).

Across machines, the bits, and so the receipts, agree only where the kernels give the same bits (KANSAI_PROTOCOL.md,
VC1). A receipt shows what was computed, not that the inputs were honest: the prompt and tokens are part of it.
"""

import hashlib
import json

import numpy as np

from kansai import _core as core
from kansai.verify import first_disagreement

MOE_PARTS = ("moe_in", "picks", "shared")


def _h(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()


def _rows(t, pos, S):
    return t.slice(2, pos, pos + S)


def _picks_bytes(by_expert):
    return json.dumps([[int(e), [int(r) for r in rows], np.asarray(w, np.float64).tobytes().hex()] for e, (rows, w) in by_expert.items()]).encode()


class Recorder:
    """Attach to a model from `llm.load`; `forward(ids, cache)` runs the model and records one call. `receipt` and
    `witness` grow with each call; `detach()` removes the hooks."""

    def __init__(self, model):
        self.model = model
        self.receipt = dict(int8_activations=core.packed_int8_activations(), calls=[])
        self.witness = []
        self._moe = {}
        model.on_layer = self._on_layer
        for li, L in enumerate(model.layers):
            if L.moe is not None:
                L.moe.on_outputs = self._on_moe(li)

    def detach(self):
        self.model.on_layer = None
        for L in self.model.layers:
            if L.moe is not None:
                L.moe.on_outputs = None

    def forward(self, ids, cache):
        if core.packed_int8_activations() != self.receipt["int8_activations"]:
            raise ValueError("Recorder: the activation mode changed since the receipt began")
        self._call = dict(ids=list(ids), pos=cache.length, steps=[])
        self._wit = dict(steps=[])
        logits = self.model.forward(ids, cache)
        self._call["logits"] = _h(logits.tobytes())
        self.receipt["calls"].append(self._call)
        self.witness.append(self._wit)
        return logits

    def _on_moe(self, li):
        def hook(h, by_expert, ys, shared):
            self._moe[li] = (dict(moe_in=_h(h.tobytes()), picks=_h(_picks_bytes(by_expert)),
                                  experts={int(e): _h(ys[e].tobytes()) for e in by_expert},
                                  shared=_h(shared.tobytes()) if shared is not None else None),
                             dict(moe_in=np.frombuffer(h.tobytes(), np.float32).copy(), moe_shape=list(h.shape),
                                  by_expert={int(e): (list(r), list(w)) for e, (r, w) in by_expert.items()}))
        return hook

    def _on_layer(self, li, x, cache, pos, S):
        k, v = _rows(cache.k[li], pos, S), _rows(cache.v[li], pos, S)
        step = dict(out=_h(x.tobytes()), k=_h(k.tobytes()), v=_h(v.tobytes()))
        wit = dict(out=np.frombuffer(x.tobytes(), np.float32).copy(), shape=list(x.shape),
                   k=(np.frombuffer(k.tobytes(), np.float32).copy(), list(k.shape)), v=(np.frombuffer(v.tobytes(), np.float32).copy(), list(v.shape)))
        if li in self._moe:
            hashes, w = self._moe.pop(li)
            step.update(hashes)
            wit.update(w)
        self._call["steps"].append(step)
        self._wit["steps"].append(wit)


def _tensor(a, shape):
    return core.from_bytes(np.ascontiguousarray(a, np.float32), core.DType.float32, shape)


def _verified(arr, shape, want, what):
    if _h(np.ascontiguousarray(arr, np.float32).tobytes()) != want:
        raise ValueError(f"witness doesn't match the receipt at {what}")
    return _tensor(arr, shape)


def _layer_input(model, receipt, witness, c, li):
    call = receipt["calls"][c]
    if li == 0:
        x = model.embed.gather_rows(call["ids"]) if isinstance(model.embed, core.PackedWeight) else model.embed.index_select(0, call["ids"]).to("float32")
        return x.reshape([1, len(call["ids"]), model.cfg.hidden_size])
    w = witness[c]["steps"][li - 1]
    return _verified(w["out"], w["shape"], call["steps"][li - 1]["out"], f"call {c} layer {li - 1}'s output")


def check_layer(model, receipt, witness, c, li):
    """Recompute layer li of call c from the witness (each input checked against the receipt first) and return
    {part: True if its hash matches the receipt}, for out, k, v and, in an MoE layer, moe_in, picks, shared and
    every expert."""
    call = receipt["calls"][c]
    pos, S = call["pos"], len(call["ids"])
    x = _layer_input(model, receipt, witness, c, li)
    cache = model.new_cache(pos + S)
    for c2 in range(c):                                       # this layer's rows from every earlier call
        w2, s2 = witness[c2]["steps"][li], receipt["calls"][c2]["steps"][li]
        p2 = receipt["calls"][c2]["pos"]
        cache.k[li].slice_assign_(2, p2, _verified(*w2["k"], s2["k"], f"call {c2} layer {li}'s keys"))
        cache.v[li].slice_assign_(2, p2, _verified(*w2["v"], s2["v"], f"call {c2} layer {li}'s values"))
    flag = core.packed_int8_activations()
    core.set_packed_int8_activations(receipt["int8_activations"])
    rec = Recorder.__new__(Recorder)                          # capture this one layer's parts as Recorder would
    rec._moe, L = {}, model.layers[li]
    if L.moe is not None:
        L.moe.on_outputs = rec._on_moe(li)
    try:
        out = model.forward_layer(li, x, cache, pos)
    finally:
        if L.moe is not None:
            L.moe.on_outputs = None
        core.set_packed_int8_activations(flag)
    want = call["steps"][li]
    got = dict(out=_h(out.tobytes()), k=_h(_rows(cache.k[li], pos, S).tobytes()), v=_h(_rows(cache.v[li], pos, S).tobytes()))
    if li in rec._moe:
        got.update(rec._moe[li][0])
    res = {p: got[p] == want.get(p) for p in ("out", "k", "v") + MOE_PARTS if p in got}
    for e, hx in got.get("experts", {}).items():
        res[f"expert {e}"] = want.get("experts", {}).get(str(e), want.get("experts", {}).get(e)) == hx
    return res


def check_expert(model, receipt, witness, c, li, e):
    """Recompute expert e of layer li in call c from the experts' input in the witness; True if its hash matches."""
    want = receipt["calls"][c]["steps"][li]
    w = witness[c]["steps"][li]
    h = _verified(w["moe_in"], w["moe_shape"], want["moe_in"], f"call {c} layer {li}'s expert input")
    rows = w["by_expert"][e][0]
    moe, I = model.layers[li].moe, model.cfg.intermediate_size
    flag = core.packed_int8_activations()
    core.set_packed_int8_activations(receipt["int8_activations"])
    try:
        gu = moe.gate_up[e].matmul(h.index_select(0, rows))
        y = moe.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I)))
    finally:
        core.set_packed_int8_activations(flag)
    experts = want["experts"]
    return experts.get(str(e), experts.get(e)) == _h(y.tobytes())


def _plain(x):
    """x as it reads back from JSON (expert numbers as strings), so a receipt in memory and one loaded from a file
    hash alike: sorting int keys and string keys orders 9 and 10 differently."""
    return json.loads(json.dumps(x))


def steps(receipt):
    """Every (call, layer) in order."""
    return [(c, li) for c, call in enumerate(receipt["calls"]) for li in range(len(call["steps"]))]


def chain(receipt):
    """Hash chain over the steps: entry k commits to every step up to k, so two receipts' chains agree up to their
    first differing step and disagree after it."""
    out, h, receipt = [], "", _plain(receipt)
    for c, li in steps(receipt):
        h = _h(h, json.dumps(receipt["calls"][c]["steps"][li], sort_keys=True))
        out.append(h)
    return out


class _Party:
    """kansai.verify's view of a receipt: state 0 is the agreed start, state k the chain after step k - 1."""

    def __init__(self, receipt):
        self.chain = chain(receipt)

    def hash_at(self, k):
        return "" if k == 0 else self.chain[k - 1]


def first_difference(a, b):
    """The first (call, layer) where receipts a and b differ, and the parts that differ there; None if they agree.
    Found by binary search over the hash chains, asking each side for ceil(log2 steps) hashes."""
    a, b = _plain(a), _plain(b)
    sa, n = steps(a), len(steps(a))
    if steps(b) != sa or [c["ids"] for c in a["calls"]] != [c["ids"] for c in b["calls"]]:
        raise ValueError("the receipts aren't for the same calls")
    k = first_disagreement(_Party(a), _Party(b), n)
    if k is None:
        return None
    c, li = sa[k - 1]
    x, y = a["calls"][c]["steps"][li], b["calls"][c]["steps"][li]
    parts = [p for p in ("k", "v") + MOE_PARTS if x.get(p) != y.get(p)]
    parts += [f"expert {e}" for e in sorted(set(x.get("experts", {})) | set(y.get("experts", {})), key=int)
              if x.get("experts", {}).get(e) != y.get("experts", {}).get(e)]
    if x["out"] != y["out"]:
        parts.append("out")
    return c, li, parts


def settle(model, a, wa, b, wb, where=None):
    """Referee two receipts: find where they first differ, recompute that part alone from the inputs both agree on, and
    return (call, layer, part, 'a' | 'b' | 'neither'), the side whose hash it reproduces."""
    where = where or first_difference(a, b)
    if where is None:
        return None
    c, li, parts = where
    part = parts[0]
    if part.startswith("expert "):
        e = int(part.split()[1])
        ok_a = e in wa[c]["steps"][li]["by_expert"] and check_expert(model, a, wa, c, li, e)
        ok_b = e in wb[c]["steps"][li]["by_expert"] and check_expert(model, b, wb, c, li, e)
    else:
        ok_a = check_layer(model, a, wa, c, li).get(part, False)
        ok_b = check_layer(model, b, wb, c, li).get(part, False)
    return c, li, part, "a" if ok_a and not ok_b else "b" if ok_b and not ok_a else "neither"
