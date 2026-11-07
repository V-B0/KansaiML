"""HZ4 step 1 (protocol frozen in KANSAI_PROTOCOL.md): Wikipedia parquet -> remove every WikiText-103 article (by title) ->
WikiText-like format -> 8,192-token BPE -> token array + token pack (.hzip).
    python hz4_prepare.py --raw <dir of parquet> --data <wikitext103 dir> --out <work dir>"""
import argparse, glob, json, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from kansai.hzip import tokenizer_hash_of, write_pack

ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def norm(t):
    return re.sub(r"[^0-9a-z]", "", t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".").lower())

titles = set()
for split in ("train", "valid", "test"):
    for line in open(os.path.join(a.data, "wikitext-103-raw", f"wiki.{split}.raw"), encoding="utf-8"):
        m = re.match(r"^ = ([^=].*?) = $", line.rstrip("\n"))
        if m:
            titles.add(norm(m.group(1)))
print(f"WikiText-103 article titles (all splits): {len(titles):,}", flush=True)

HY, CO, DOT = "\x01", "\x02", "\x03"
def wikitext_format(title, text):
    t = re.sub(r"(?<=\w)-(?=\w)", HY, text)
    t = re.sub(r"(?<=\d),(?=\d)", CO, t)
    t = re.sub(r"(?<=\d)\.(?=\d)", DOT, t)
    t = re.sub(r"n't\b", " n't", t)
    t = re.sub(r"(?<=\w)'(s|re|ve|ll|d|m)\b", r" '\1", t)
    t = re.sub(r'([.,;:!?()\[\]"])', r" \1 ", t)
    t = t.replace(HY, " @-@ ").replace(CO, " @,@ ").replace(DOT, " @.@ ")
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in t.split("\n")]
    body = "\n".join(" " + p + " " for p in paras if p)
    return f" = {title} = \n \n{body}\n"

tok = Tokenizer.from_file(os.path.join(a.data, "tok8k.json"))
out_u16 = open(os.path.join(a.out, "corpus.u16"), "wb")
kept = removed = n_tok = n_bytes = 0
t0 = time.time()
for f in sorted(glob.glob(os.path.join(a.raw, "train-*.parquet"))):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
        d = batch.to_pydict()
        docs = []
        for title, text in zip(d["title"], d["text"]):
            if norm(title) in titles:
                removed += 1; continue
            s = wikitext_format(title, text); docs.append(s); n_bytes += len(s.encode("utf-8"))
        kept += len(docs)
        for enc in tok.encode_batch(docs):
            ids = np.array(enc.ids, dtype=np.uint16); ids.tofile(out_u16); n_tok += len(ids)
    print(f"{os.path.basename(f)}: kept {kept:,} articles, removed {removed:,}, {n_tok:,} tokens so far ({time.time() - t0:.0f}s)", flush=True)
out_u16.close()
corpus = np.memmap(os.path.join(a.out, "corpus.u16"), dtype=np.uint16, mode="r")
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
t1 = time.time()
write_pack(os.path.join(a.out, "wiki8_pack.hzip"), (corpus[i:i + 8192] for i in range(0, len(corpus), 8192)), TH)
info = dict(articles_kept=kept, articles_removed=removed, wikitext_titles=len(titles), tokens=int(len(corpus)), text_bytes=n_bytes,
            bytes_per_token=n_bytes / max(len(corpus), 1), pack_bytes=os.path.getsize(os.path.join(a.out, "wiki8_pack.hzip")),
            seconds_prepare=t1 - t0, seconds_pack=time.time() - t1)
json.dump(info, open(os.path.join(a.out, "prepare.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
sample = tok.decode(np.asarray(corpus[2000:2200]).tolist())
print("sample of the converted, tokenized text:\n" + sample)
