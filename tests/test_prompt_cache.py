"""Shared prompt caches: two publishers of the same document get the same address; decoding on from a loaded cache
gives the same bits as prefilling oneself; layer checks pass. A cache that claims other ids is caught by its address
and by layer 0 but not by later layers (the documented limit); rows changed after export are refused on load."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import json
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm
from kansai.llm import prompt_cache as PC

np.seterr(all="ignore")
DOC, NEXT = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12], [90, 5, 17, 3]

with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    L = len(model.layers)
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        c = model.new_cache(len(DOC) + len(NEXT) + 1)
        model.forward(DOC, c)
        mine = [model.forward([t], c).tobytes() for t in NEXT]

        a = PC.export(model, DOC, f"{tmp}/a")
        b = PC.export(model, DOC, f"{tmp}/b")
        assert a == b, "two publishers of the same document must agree on its address"
        cache, meta = PC.load(model, f"{tmp}/a", extra=len(NEXT) + 1)
        assert [model.forward([t], cache).tobytes() for t in NEXT] == mine, "decoding on from a loaded cache must match prefilling oneself"
        assert all(PC.check(model, f"{tmp}/a", range(L)).values())
        print(f"int8 {flag}: two publishers agree on the address; decoding on from the loaded cache is bit-identical; all {L} layers check out: OK")

        forged = list(DOC); forged[6] = 1                   # a different document, published under the original's ids
        PC.export(model, forged, f"{tmp}/f")
        meta = json.load(open(f"{tmp}/f.json"))
        meta["ids"] = DOC; meta["call"]["ids"] = DOC; meta["address"] = PC.address(meta)
        json.dump(meta, open(f"{tmp}/f.json", "w"))
        assert meta["address"] != a, "a forged cache must not share the honest address"
        res = PC.check(model, f"{tmp}/f", range(L))
        assert res[0] is False and all(res[li] for li in range(1, L)), res
        print(f"int8 {flag}: a cache of another document under these ids has another address, fails layer 0, passes the later layers (the documented limit): OK")

        kv = dict(np.load(f"{tmp}/a.kv.npz"))
        kv["k1"] = kv["k1"].copy(); kv["k1"][0] += 1e-3
        np.savez(f"{tmp}/a.kv.npz", **kv)
        try:
            PC.load(model, f"{tmp}/a")
            raise AssertionError("rows changed after export must be refused")
        except ValueError:
            pass
        print(f"int8 {flag}: rows changed after export are refused on load: OK")
    core.set_packed_int8_activations(True)
