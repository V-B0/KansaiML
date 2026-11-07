"""C6 measurement: pack real WikiText-103 tokens into .hzip with each codec, then read batches back.

Reports the compression ratio against the uint16 token bytes and against the original text, the pack speed, and
the sequential batch-reading speed in tokens/second (the trainer here consumes ~34,000 tokens/s).

    python3 experiments/protocol/hzip_bench.py <wikitext103 dir> [million-tokens]
"""

import os
import sys
import tempfile
import time
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from kansai.hzip import HzipReader, write_tokens

data_dir = sys.argv[1]
n_tok = int(float(sys.argv[2]) * 1e6) if len(sys.argv) > 2 else 20_000_000
raw = open(os.path.join(data_dir, "train.u16"), "rb").read(2 * n_tok)
n_tok = len(raw) // 2
print(f"{n_tok:,} tokens = {len(raw) / 1e6:.1f} MB as uint16")

text_bytes = None
tok_path = os.path.join(data_dir, "wikitext-103-raw")
for name in ("wiki.train.raw",):
    p = os.path.join(tok_path, name)
    if os.path.exists(p):
        total_tokens = os.path.getsize(os.path.join(data_dir, "train.u16")) // 2
        text_bytes = os.path.getsize(p) * n_tok / total_tokens
if text_bytes:
    print(f"matching slice of the original text: ~{text_bytes / 1e6:.1f} MB ({text_bytes / n_tok:.2f} bytes/token)")

tmp = tempfile.mkdtemp()
L, B = 512, 32
print(f"\n{'codec':6} {'stored MB':>10} {'vs uint16':>10} {'vs text':>9} {'pack s':>7} {'read tok/s':>12} {'bits/token':>11}")
for codec in ("raw", "zlib", "xz"):
    path = os.path.join(tmp, f"train_{codec}.hzip")
    t = time.time()
    write_tokens(path, raw, chunk_tokens=1 << 20, codec=codec)
    pack_s = time.time() - t
    stored = os.path.getsize(path)
    with HzipReader(path, cache_chunks=2) as r:
        steps = min(r.steps_per_epoch(L, B, {"order": "stored"}), 300)
        t = time.time()
        got = 0
        for s in range(steps):
            got += sum(len(x) for x in r.batch(s, L, B, {"order": "stored"}))
        rate = got / (time.time() - t)
    vs_text = f"{text_bytes / stored:8.2f}:1" if text_bytes else "n/a"
    print(f"{codec:6} {stored / 1e6:10.1f} {len(raw) / stored:9.2f}:1 {vs_text:>9} {pack_s:7.1f} {rate:12,.0f} {8 * stored / n_tok:11.2f}")
    os.remove(path)
os.rmdir(tmp)
