"""WeightStream: keeping a mapped model's weights in the page cache changes what is resident, never the output.
Whether pages really leave the cache is checked on the real files by experiments/protocol/r2e_run.py."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_stream.py")
    sys.exit(0)

from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90, 5, 17, 3]


def decode(model, flag):
    core.set_packed_int8_activations(flag)
    c = model.new_cache(len(SEQ) + 1)
    out = [model.forward([t], c).tobytes() for t in SEQ]
    core.set_packed_int8_activations(True)
    return out


with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    # the two file operations work on real bytes and ignore what lies past the end
    f = core.map_file(path)
    before = f.read(4096, 200)
    f.prefetch(0, f.size); f.prefetch(f.size - 10, 1000); f.prefetch(f.size + 10, 10)
    f.evict(0, f.size); f.evict(f.size - 10, 1000); f.evict(f.size + 10, 10); f.evict(100, 200)
    assert f.read(4096, 200) == before
    print("MappedFile.prefetch and evict leave the file's bytes readable: OK")

    model = llm.load(path)
    plain = {flag: decode(model, flag) for flag in (True, False)}
    top = model.cfg.num_experts_per_tok
    try:
        llm.WeightStream(model, 0)
        raise AssertionError("no slots at all must be an error")
    except ValueError:
        pass

    for slots in (top, 2 * top, model.cfg.num_experts):
        s = llm.WeightStream(model, slots, threads=3)
        s.clear()
        assert s.warm() >= 0 and s.bytes_read == sum(r[2] for r in s.always_ranges())
        for flag in (True, False):
            assert decode(model, flag) == plain[flag]
        assert all(len(h) <= slots for h in s.lru.values())
        layers = sum(L.moe is not None for L in model.layers)
        assert s.hits + s.misses == 2 * len(SEQ) * layers * top, (s.hits, s.misses)
        if slots == model.cfg.num_experts:
            assert s.misses <= layers * slots and s.hits > 0       # a cache that holds everything misses each expert once at most
        s.clear()
        assert not any(s.lru.values())
        s.detach()
        print(f"{slots} slots: output bit-identical in both activation modes, cache bounded, {s.hits} hits and {s.misses} misses: OK")
    assert decode(model, True) == plain[True]
    print("detached: the model runs as before: OK")

    # a chunk that needs more experts than there are slots still gets them all, then shrinks back
    model = llm.load(path)
    s = llm.WeightStream(model, top)
    c = model.new_cache(len(SEQ) + 1)
    model.forward(SEQ, c)
    assert any(len(h) > top for h in s.lru.values())
    c = model.new_cache(2)
    model.forward([SEQ[0]], c)
    assert all(len(h) <= top for h in s.lru.values())
    s.detach()
    print("a long chunk holds what it needs, and the next token shrinks the cache back: OK")
