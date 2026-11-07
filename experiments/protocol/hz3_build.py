"""HZ3 one build (run as its own process so its peak memory is its own): build a knowledge file from the first `frac` of the
Wikipedia pack's documents, in RAM or with the on-disk builder, save it, report size, time, peak memory and temporary disk.
    python hz3_build.py --work W --data D --frac 1.0 --m 50 --builder external --out results/hz/hz3_....json"""
import argparse, json, os, resource, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import HzipReader, tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
ap = argparse.ArgumentParser()
for a_ in ("--work", "--data", "--out", "--builder"): ap.add_argument(a_, required=True)
ap.add_argument("--frac", type=float, required=True); ap.add_argument("--m", type=int, required=True); ap.add_argument("--K", type=int, default=255)
a = ap.parse_args(); W = a.work
pack = os.path.join(W, "wiki_pack.hzip"); TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
with HzipReader(pack) as r:
    n = int(round(r.n_chunks * a.frac)); tokens = sum(r.entries[i].raw_size // 2 for i in range(n))
t0 = time.time()
if a.builder == "external":
    km = KnowledgeMemory.from_hzip_pack(pack, os.path.join(W, "hz3_tmp"), chunks=range(n), expected_tokenizer=TH, K=a.K, m=a.m, buckets=64)
    temp = km.build_stats["temp_bytes_max"]
else:
    with HzipReader(pack) as r:
        docs = [np.asarray(r.read_tokens(i)) for i in range(n)]
    km = KnowledgeMemory.from_documents(docs, K=a.K, m=a.m, tokenizer_hash=TH); temp = 0; del docs
build = time.time() - t0
path = os.path.join(W, f"hz3_{a.builder}_m{a.m}_f{a.frac}.hzip"); km.save(path)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss            # bytes on macOS
res = dict(builder=a.builder, frac=a.frac, m=a.m, K=a.K, documents=n, tokens=tokens, text_bytes=tokens * 4.0, file=path, file_bytes=os.path.getsize(path),
           build_s=build, peak_rss_bytes=peak, temp_bytes=temp, stats=km.stats())
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "stats"}))
