"""HZ2 step 1: expand the primary knowledge file into synthetic training text (a bounded, seeded stream).
    python hz2_generate.py --data D --work W --tokens 32e6"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--work", required=True); ap.add_argument("--tokens", type=float, default=32e6)
a = ap.parse_args(); W = a.work
path = os.path.join(W, "knowledge_primary.hzip")
km = KnowledgeMemory.load(path, expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
t0 = time.time(); g = km.generate(int(a.tokens), streams=4096, seed=2026, max_tokens=int(a.tokens)); dt = time.time() - t0
np.save(os.path.join(W, "synth_B.npy"), g)
info = dict(tokens=int(g.size), streams=int(g.shape[0]), seconds=dt, tokens_per_s=g.size / dt, file_bytes=os.path.getsize(path), tokens_per_file_byte=g.size / os.path.getsize(path))
json.dump(info, open(os.path.join(HERE, "results", "hz", "hz2_generate.json"), "w"), indent=1)
print(json.dumps(info))
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(a.data, "tok8k.json"))
print("sample of the synthetic text:\n" + tok.decode(g[0, :200].tolist()))
