"""Receipts: recording changes no bit; every step and expert of an honest run checks out; a witness that doesn't match
its receipt is refused; and a cheat in one expert, one router pick or one cache row is found at the exact step and
part, with the referee siding with the honest run."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm
from kansai.llm import receipt as R

np.seterr(all="ignore")
PROMPT, TOKENS = [5, 17, 3, 99], [42, 8, 8, 61, 0, 77]


def run(model, recorder=True, cheat=None):
    rec = R.Recorder(model) if recorder else None
    c = model.new_cache(len(PROMPT) + len(TOKENS) + 1)
    outs = []
    for i, ids in enumerate([PROMPT] + [[t] for t in TOKENS]):
        if cheat:
            cheat(i)
        outs.append((rec.forward(ids, c) if rec else model.forward(ids, c)).tobytes())
    if rec:
        rec.detach()
    return outs, rec


with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    moe_layers = [li for li, L in enumerate(model.layers) if L.moe is not None]
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        plain, _ = run(model, recorder=False)
        outs, rec = run(model)
        assert outs == plain, "recording changed the output"
        again, rec2 = run(model)
        assert R.chain(rec.receipt) == R.chain(rec2.receipt) and R.first_difference(rec.receipt, rec2.receipt) is None
        n_ok = n_exp = 0
        for c, li in R.steps(rec.receipt):
            res = R.check_layer(model, rec.receipt, rec.witness, c, li)
            assert all(res.values()), (c, li, res)
            n_ok += 1
            for e in rec.witness[c]["steps"][li].get("by_expert", {}):
                assert R.check_expert(model, rec.receipt, rec.witness, c, li, e)
                n_exp += 1
        print(f"int8 {flag}: recording leaves the output bit-identical; all {n_ok} steps and {n_exp} expert outputs recompute to their hashes: OK")

        w = rec.witness[2]["steps"][0]
        forged = dict(w, out=w["out"].copy())
        forged["out"][3] += 1e-3
        rec.witness[2]["steps"][0] = forged
        try:
            R.check_layer(model, rec.receipt, rec.witness, 2, 1)
            raise AssertionError("a forged witness must be refused")
        except ValueError:
            pass
        rec.witness[2]["steps"][0] = w
        print("a witness that doesn't match its receipt is refused: OK")

        # three kinds of cheat, each in one place
        target_call, target_layer = 3, moe_layers[-1]
        L = model.layers[target_layer]
        I = model.cfg.intermediate_size

        def expert_cheat(i):
            def remote(by_expert, h):
                if i != target_call:
                    return {}
                e = next(iter(by_expert))
                rows = by_expert[e][0]
                gu = L.moe.gate_up[e].matmul(h.index_select(0, rows))
                y = L.moe.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I)))
                y = y.mul(core.from_flat([1.0 + 2 ** -20], [1]))
                return {e: (lambda y=y: y)}
            L.moe.remote = remote

        orig_picks = L.moe.picks

        def router_cheat(i):
            def picks(h, top):
                r = orig_picks(h, top)
                if i == target_call:
                    used = {e for e, _ in r[0]}
                    swap = next(e for e in range(model.cfg.num_experts) if e not in used)
                    r[0][-1] = (swap, r[0][-1][1])
                return r
            L.moe.picks = picks

        mla = model.layers[target_layer].mla
        orig_kv = mla.kv_a

        class Nudged:
            def __init__(self, w): self.w, self.shape, self.nbytes = w, w.shape, w.nbytes
            def matmul(self, x): return self.w.matmul(x).mul(core.from_flat([1.0 + 2 ** -20], [1]))

        def cache_cheat(i):
            mla.kv_a = Nudged(orig_kv) if i == target_call else orig_kv

        for name, cheat, part in (("expert", expert_cheat, "expert"), ("router", router_cheat, "picks"), ("cache row", cache_cheat, "k")):
            _, bad = run(model, cheat=cheat)
            L.moe.remote, L.moe.picks, mla.kv_a = None, orig_picks, orig_kv
            where = R.first_difference(rec.receipt, bad.receipt)
            assert where is not None and where[:2] == (target_call, target_layer), (name, where)
            assert where[2][0].startswith(part), (name, where)
            c, li, got_part, side = R.settle(model, rec.receipt, rec.witness, bad.receipt, bad.witness)
            assert (c, li) == (target_call, target_layer) and side == "a", (name, c, li, got_part, side)
            print(f"int8 {flag}: {'an' if name[0] in 'aeiou' else 'a'} {name} cheat is found at call {c}, layer {li}, part {got_part!r}, and the referee sides with the honest run: OK")
    core.set_packed_int8_activations(True)
