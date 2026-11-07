"""Gate 1(a) data preparation: train an 8,192-token byte-level BPE on WikiText-103 (train split, first ~100 MB)
and tokenize train / valid / test into flat uint16 arrays. Small vocabulary on purpose: with models of 2-30 M
parameters a 32k vocabulary would make the embedding table dominate the parameter count.

usage: python gate1a_prepare_data.py <dir containing wikitext-103-raw/>
"""
import os, sys, time
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

root = sys.argv[1]
raw = os.path.join(root, "wikitext-103-raw")
VOCAB = 8192

def lines(path, limit_bytes=None):
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line
            n += len(line)
            if limit_bytes and n > limit_bytes:
                return

t0 = time.time()
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(lines(os.path.join(raw, "wiki.train.raw"), 100_000_000), trainer)
tok.save(os.path.join(root, "tok8k.json"))
print(f"tokenizer trained in {time.time() - t0:.0f}s, vocab {tok.get_vocab_size()}", flush=True)

for split in ("valid", "test", "train"):
    path = os.path.join(raw, f"wiki.{split}.raw")
    out, buf, size = [], [], 0
    for line in lines(path):
        buf.append(line)
        if len(buf) == 20000:
            for e in tok.encode_batch(buf):
                out.append(np.array(e.ids, dtype=np.uint16))
            buf = []
    if buf:
        for e in tok.encode_batch(buf):
            out.append(np.array(e.ids, dtype=np.uint16))
    arr = np.concatenate(out)
    arr.tofile(os.path.join(root, f"{split}.u16"))
    print(f"{split}: {arr.size:,} tokens ({os.path.getsize(path) / arr.size:.2f} bytes of text per token)  [{time.time() - t0:.0f}s]", flush=True)
