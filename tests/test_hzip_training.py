"""Stage 2 of the Protocol MVP (KANSAI_PROTOCOL.md 8.5): training from a .hzip file gives the same losses, bit for
bit, as training from the raw token array -- and a run whose data reader is thrown away and reopened mid-way
continues exactly as an uninterrupted one. A small Kansai transformer is trained for real (forward, backward,
AdamW, gradient clipping)."""

import os
import sys
import tempfile
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import kansai
from kansai import nn, optim
from kansai import _core as core
from kansai.hzip import HzipReader, write_tokens

VOCAB, BLOCK, D, HEADS, FF = 48, 16, 32, 2, 64
BATCH, STEPS = 4, 24

# a learnable synthetic language: next = (5*prev + 3) mod 48, with an occasional pseudo-random slip
toks = array("H")
x, lcg = 7, 12345
for _ in range(12000):
    toks.append(x)
    lcg = (lcg * 1103515245 + 12345) & 0x7FFFFFFF
    x = (lcg >> 8) % VOCAB if (lcg >> 20) % 10 == 0 else (5 * x + 3) % VOCAB


class TinyLM(nn.Module):
    def __init__(self, seed=1):      # seed 0 means "random" in randn, so use non-zero seeds
        self.tok = nn.Embedding(VOCAB, D, seed=seed)
        self.pos = nn.Embedding(BLOCK, D, seed=seed + 1)
        self.block = nn.TransformerBlock(D, HEADS, FF, seed=seed + 10)
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, seed=seed + 99)
        self.mask = core.from_flat([0.0 if j <= i else -1e9 for i in range(BLOCK) for j in range(BLOCK)], [1, 1, BLOCK, BLOCK])

    def forward(self, ids):
        h = self.tok(ids).add(self.pos([list(range(BLOCK))] * len(ids)))
        return self.head(self.ln(self.block(h, mask=self.mask)))


def loss_of(model, seqs):
    xs = [s[:-1] for s in seqs]
    ys = [s[1:] for s in seqs]
    logits = model(xs).reshape([len(xs) * BLOCK, VOCAB])
    flat = []
    for row in ys:
        for t in row:
            flat.extend([1.0 if c == t else 0.0 for c in range(VOCAB)])
    return logits.cross_entropy(core.from_flat(flat, [len(xs) * BLOCK, VOCAB]))


def train(batch_at, start_step=0, steps=STEPS, state=None):
    """Train `steps` steps starting at global step `start_step`; `batch_at(step)` returns BATCH sequences of
    BLOCK + 1 token ids. Returns (losses, state) so a run can be continued."""
    if state is None:
        model = TinyLM(seed=1)
        opt = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    else:
        model, opt = state
    losses = []
    for step in range(start_step, start_step + steps):
        loss = loss_of(model, [list(s) for s in batch_at(step)])
        model.zero_grad()
        loss.backward()
        optim.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(loss.tolist()[0])
    return losses, (model, opt)


L = BLOCK + 1
tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "toy.hzip")
write_tokens(path, toks, chunk_tokens=1500, codec="xz", quality=[0.1 * k for k in range(8)])

raw_at = lambda step: [toks[(step * BATCH + b) * L:(step * BATCH + b + 1) * L] for b in range(BATCH)]

raw1, _ = train(raw_at)
raw2, _ = train(raw_at)
assert raw1 == raw2, "control failed: two identical raw runs differ, so the comparison below would not be exact"
assert raw1[-1] < raw1[0] - 0.3, f"the toy model did not learn: {raw1[0]:.3f} -> {raw1[-1]:.3f}"
print(f"control: two runs on the raw array give identical losses (training is bit-deterministic here); "
      f"loss {raw1[0]:.4f} -> {raw1[-1]:.4f} over {STEPS} steps: OK")

stored = {"order": "stored"}
with HzipReader(path, cache_chunks=2) as r:
    hz, _ = train(lambda s: r.batch(s, L, BATCH, stored))
assert hz == raw1, "training from the .hzip differs from training from the raw array"
print(f"training from the xz-compressed .hzip: all {STEPS} step losses bit-identical to the raw-array run: OK")

recipe = {"top_quality": 0.75, "order": "shuffle"}
with HzipReader(path) as r:
    full, _ = train(lambda s: r.batch(s, L, BATCH, recipe, seed=11))
with HzipReader(path) as r:
    again, _ = train(lambda s: r.batch(s, L, BATCH, recipe, seed=11))
assert full == again
assert full != raw1                       # the recipe really changes what the model sees
print("a selection recipe (top 75 % by quality, shuffled) gives identical losses on every run: OK")

half = STEPS // 2
with HzipReader(path) as r:
    first, state = train(lambda s: r.batch(s, L, BATCH, recipe, seed=11), 0, half)
with HzipReader(path, cache_chunks=1) as r2:                 # reader thrown away and reopened mid-run
    second, _ = train(lambda s: r2.batch(s, L, BATCH, recipe, seed=11), half, STEPS - half, state)
assert first + second == full, "resuming the reader at the half-way step changed the losses"
print(f"reader closed and reopened at step {half}: the continued run matches the uninterrupted one exactly: OK")

print("\nhyperzip training test passed.")
