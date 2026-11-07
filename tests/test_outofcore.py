"""OutOfCoreAdam against optim.Adam in RAM: the same loss, weights, m and v, bit for bit, after every step,
with reads and writes overlapped and in line, and with held memory bounded by a few layers."""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np
from kansai import _core as core
from kansai import nn, optim
from kansai.outofcore import OutOfCoreAdam

VOCAB, D, HEADS, FF, BLOCKS, BATCH, SEQ, STEPS = 97, 32, 4, 64, 4, 3, 16, 6


class First(nn.Module):
    def __init__(self):
        self.tok = nn.Embedding(VOCAB, D, seed=11)
        self.pos = nn.Embedding(SEQ, D, seed=12)

    def forward(self, ids):
        return self.tok(ids).add(self.pos([list(range(SEQ))] * BATCH))


class Last(nn.Module):
    def __init__(self):
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, seed=13)

    def forward(self, x):
        return self.head(self.norm(x))


def build():
    return [First()] + [nn.TransformerBlock(D, HEADS, FF, seed=20 + i) for i in range(BLOCKS)] + [Last()]


def batches():
    rng = np.random.default_rng(7)
    for _ in range(STEPS):
        ids = rng.integers(0, VOCAB, size=(BATCH, SEQ + 1))
        yield ids[:, :-1].tolist(), ids[:, 1:].reshape(-1).astype(np.int64)


def loss_for(targets):
    return lambda out: out.reshape([BATCH * SEQ, VOCAB]).cross_entropy_index(targets)


def in_ram():
    layers = build()
    params = [(i, name, p) for i, layer in enumerate(layers) for name, p in layer.named_parameters()]
    opt = optim.Adam([p for _, _, p in params], lr=3e-3)
    where = {id(p): k for k, (_, _, p) in enumerate(params)}
    out = []
    for ids, targets in batches():
        opt.zero_grad()
        x = ids
        for layer in layers:
            x = layer(x)
        loss = loss_for(targets)(x)
        value = struct.unpack("f", loss.to(core.DType.float32).tobytes())[0]
        loss.backward()
        opt.step()
        out.append((value, {(i, name): (p.tobytes(), opt.m[where[id(p)]].tobytes(), opt.v[where[id(p)]].tobytes()) for i, name, p in params}))
    return out


def streamed(path, overlap, reference):
    layers = build()
    t = OutOfCoreAdam(layers, path, lr=3e-3, overlap=overlap)
    assert all(p.shape == [1] or list(p.shape) == [1] for layer in layers for _, p in layer.named_parameters()), "parameters stayed in RAM"
    biggest = max(sum(n for _, _, n, _ in rows) for rows in t.index)
    core.reset_storage_peak()
    for step, (ids, targets) in enumerate(batches()):
        value = t.step(ids, loss_for(targets))
        ref_value, ref = reference[step]
        assert value == ref_value, f"step {step}: loss {value} against {ref_value}"
        for li in range(len(layers)):
            for name, trio in t.state(li).items():
                assert trio == ref[(li, name)], f"step {step}: layer {li} {name} differs"
    peak = core.storage_bytes()[1]
    assert peak < 7 * biggest + 2_000_000, f"held {peak} bytes with the largest layer at {biggest}"
    assert t.bytes_written >= STEPS * t.size - 1
    t.close()
    print(f"overlap={overlap}: {STEPS} steps bit-identical; {t.size / 1e6:.1f} MB of state, peak held {peak / 1e6:.2f} MB, largest layer's weights {biggest / 1e6:.2f} MB")


def main():
    reference = in_ram()
    assert reference[-1][0] < reference[0][0], "the loss should fall"
    with tempfile.TemporaryDirectory() as d:
        streamed(os.path.join(d, "a.bin"), True, reference)
        streamed(os.path.join(d, "b.bin"), False, reference)
        # one layer, and a layer whose input is a plain tensor
        rng = np.random.default_rng(3)
        data, targets = rng.standard_normal((8, 6)).astype(np.float32), rng.standard_normal((8, 2)).astype(np.float32)
        x, y = core.from_bytes(data, core.DType.float32, [8, 6]), core.from_bytes(targets, core.DType.float32, [8, 2])
        mse = lambda out: out.sub(y).mul(out.sub(y)).mean()
        ref = nn.Linear(6, 2, seed=5)
        opt = optim.Adam(ref.parameters(), lr=1e-2)
        one = nn.Linear(6, 2, seed=5)
        t = OutOfCoreAdam([one], os.path.join(d, "c.bin"), lr=1e-2)
        for _ in range(4):
            opt.zero_grad()
            mse(ref(x)).backward()
            opt.step()
            t.step(x, mse)
        assert t.state(0)["weight"][0] == ref.weight.tobytes(), "single layer differs"
        t.close()
    print("single layer: bit-identical")
    print("test_outofcore: OK")


if __name__ == "__main__":
    main()
