"""WeightStream's overlap, read-ahead, pieces and pin change when weights are read, never the output: every combination
decodes bit-identically to the model with no stream, in both activation modes."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90, 5, 17, 3]


def decode(model, flag, prompt=False):
    core.set_packed_int8_activations(flag)
    c = model.new_cache(len(SEQ) + 1)
    out = [model.forward(SEQ[:4], c).tobytes()] if prompt else []
    out += [model.forward([t], c).tobytes() for t in (SEQ[4:] if prompt else SEQ)]
    core.set_packed_int8_activations(True)
    return out


with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    plain = {(flag, p): decode(model, flag, p) for flag in (True, False) for p in (False, True)}
    top, layers = model.cfg.num_experts_per_tok, sum(L.moe is not None for L in model.layers)
    for overlap in (False, True):
        for ahead in (False, True):
            for piece in (None, 4096):
                s = llm.WeightStream(model, top + 1, threads=3, piece=piece, overlap=overlap, ahead=ahead)
                s.clear(); s.warm()
                if overlap and ahead and piece:
                    assert s.pin() == sum(r[2] for r in s.always_ranges())
                for flag in (True, False):
                    for p in (False, True):
                        assert decode(model, flag, p) == plain[(flag, p)], (overlap, ahead, piece, flag, p)
                assert all(len(h) <= top + 1 for h in s.lru.values())
                if ahead:
                    assert s.ahead_used + s.ahead_wasted > 0 and s.ahead_used > 0, (s.ahead_used, s.ahead_wasted)
                else:
                    assert s.ahead_used == s.ahead_wasted == 0
                s.clear()
                assert not any(s.lru.values()) and not any(s.spec.values()) and not any(s.zombies.values())
                s.detach()
                print(f"overlap {overlap}, ahead {ahead}, piece {piece}{', pinned' if s.pinned else ''}: bit-identical, "
                      f"{s.hits} hits, {s.misses} misses, guesses used {s.ahead_used}, wasted {s.ahead_wasted}: OK")
    # lfu: bit-identical too, and its hits are what a plain least-used-first cache gives on the same picks
    calls = []
    for li, L in enumerate(model.layers):
        if L.moe is not None:
            def picks(h, top, orig=L.moe.picks, li=li):
                r = orig(h, top)
                calls.append((li, list(dict.fromkeys(e for row in r for e, _ in row))))
                return r
            L.moe.picks = picks
    s = llm.WeightStream(model, top + 1, policy="lfu")
    s.clear(); s.warm()
    for flag in (True, False):
        for p in (False, True):
            assert decode(model, flag, p) == plain[(flag, p)], ("lfu", flag, p)
    held, uses, hits = {}, {}, 0
    for li, needed in calls:
        h, u = held.setdefault(li, []), uses.setdefault(li, {})
        for e in needed:
            u[e] = u.get(e, 0) + 1
            hits += e in h
            if e in h:
                h.remove(e)
            h.append(e)
        drop = sorted((e for e in h if e not in needed), key=lambda e: (u[e], h.index(e)))[:max(0, len(h) - (top + 1))]
        held[li] = [e for e in h if e not in drop]
    assert s.hits == hits and all(len(x) <= top + 1 for x in s.lru.values()), (s.hits, hits)
    s.detach()
    print(f"lfu: bit-identical, {s.hits} hits, as a plain least-used-first cache gives on the same picks: OK")
    assert decode(model, True) == plain[(True, False)]
    print("detached: the model runs as before: OK")
