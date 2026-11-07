"""textzip: a model-coded round trip gives back the exact ids in both activation modes; an encoder whose probabilities
came from a one-call prefill instead of one token at a time can't be decoded (Kansai isn't batch-invariant)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import struct
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm
from kansai.llm import textzip as T

np.seterr(all="ignore")
with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    rng = np.random.default_rng(5)
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        # ids the model itself finds likely (sampled from it), so coding them takes few bits
        c, ids, prev = model.new_cache(40), [7], 7
        for _ in range(30):
            f, cum = T._freqs(model.forward([prev], c))
            prev = int(rng.choice(len(f), p=f / f.sum()))
            ids.append(prev)
        data = T.encode(model, ids)
        assert T.decode(model, data) == ids
        print(f"int8 {flag}: {len(ids)} ids in {len(data)} bytes, decoded exactly: OK")

        # the same coding with probabilities from one prefill call: the decoder (one token at a time) gets other bits
        cache = model.new_cache(len(ids) + 1)
        lg = model.forward(ids[:-1], cache, last_only=False)
        V = model.cfg.vocab_size
        rows = np.frombuffer(lg.tobytes(), np.float32).reshape(len(ids) - 1, V)
        enc = T._Encoder()
        for i, t in enumerate(ids[1:]):
            f, cum = T._freqs(rows[i].copy())
            enc.code(int(cum[t]), int(cum[t + 1]), int(cum[-1]))
        bad = struct.pack("<II", len(ids), 0xFFFFFFFF) + struct.pack("<I", ids[0]) + enc.finish()
        assert T.decode(model, bad) != ids, "a prefill-coded stream should not decode one token at a time"
        print(f"int8 {flag}: coded from a one-call prefill instead, it doesn't decode: OK")
    core.set_packed_int8_activations(True)
