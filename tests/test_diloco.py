"""DiLoCo (python/kansai/diloco.py): weights to NumPy and back exactly, the outer Nesterov step against hand arithmetic,
weighted averaging, a one-worker run with lr 1 and no momentum matching plain training, and refusals."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core
from kansai import nn, optim
from kansai.diloco import Outer, get, put

rng = np.random.default_rng(3)
X = rng.standard_normal((32, 8)).astype(np.float32)
Y = (X @ rng.standard_normal((8, 2)) + 0.1).astype(np.float32)
x, y = core.from_bytes(X, core.DType.float32, [32, 8]), core.from_bytes(Y, core.DType.float32, [32, 2])


def model():
    return nn.Sequential(nn.Linear(8, 16, seed=11), nn.Tanh(), nn.Linear(16, 2, seed=12)) if hasattr(nn, "Tanh") else nn.Linear(8, 2, seed=11)


def loss_of(m):
    d = m(x).sub(y)
    return d.mul(d).mean()


def train(m, opt, steps):
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_of(m)
        loss.backward()
        opt.step()
    return loss.tolist()[0]


# get and put: exact round trip, in place, and shape checks.
m = model()
params = m.parameters()
before = get(params)
new = [rng.standard_normal(a.shape).astype(np.float32) for a in before]
put(params, new)
assert all(np.array_equal(a, b) for a, b in zip(get(params), new))
assert all(np.array_equal(a, b) for a, b in zip(get(m.parameters()), new)), "put must write the model's own parameters"
put(params, before)
for bad in ([before[0]], [np.zeros((3, 3), np.float32)] + before[1:]):
    try:
        put(params, bad)
        raise AssertionError("bad arrays were accepted")
    except ValueError:
        pass

# The outer step by hand.
o = Outer([np.array([1.0, 2.0], np.float32)], lr=0.7, momentum=0.9)
o.step([[np.array([0.5, 1.5], np.float32)], [np.array([1.5, 2.5], np.float32)]])  # the workers' mean is the start
assert np.array_equal(o.weights[0], [1.0, 2.0]) and np.array_equal(o.buf[0], [0.0, 0.0])
o.step([[np.array([0.0, 0.0], np.float32)]])  # g = w, buf = g, update g + 0.9 g
assert np.allclose(o.weights[0], np.array([1.0, 2.0]) * (1 - 0.7 * 1.9), atol=1e-6)
w0 = o.weights[0].copy()
o.step([[np.array([0.0, 0.0], np.float32)]])  # buf = 0.9 buf + g
g = w0
buf = 0.9 * np.array([1.0, 2.0]) + g
assert np.allclose(o.weights[0], w0 - 0.7 * (g + 0.9 * buf), atol=1e-5) and o.rounds == 3
p = Outer([np.zeros(1, np.float32)], lr=1.0, momentum=0.0)
p.step([[np.array([4.0], np.float32)], [np.array([0.0], np.float32)]], weights=[3, 1])
assert np.allclose(p.weights[0], [3.0])
try:
    p.step([])
    raise AssertionError("an empty round was accepted")
except ValueError:
    pass

# One worker, outer lr 1 and no momentum, is plain training: the worker keeps its AdamW state across rounds.
plain = model()
plain_opt = optim.AdamW(plain.parameters(), lr=0.01)
plain_loss = train(plain, plain_opt, 20)
w = model()
w_opt = optim.AdamW(w.parameters(), lr=0.01)
outer = Outer(get(w.parameters()), lr=1.0, momentum=0.0)
for _ in range(4):
    put(w.parameters(), outer.weights)
    last = train(w, w_opt, 5)
    outer.step([get(w.parameters())])
for a, b in zip(outer.weights, get(plain.parameters())):
    assert np.allclose(a, b, rtol=0, atol=1e-6), np.abs(a - b).max()
assert abs(last - plain_loss) < 1e-6

# Four workers on the same data move the shared weights and lower the loss.
ws = [model() for _ in range(4)]
opts = [optim.AdamW(m.parameters(), lr=0.01) for m in ws]
outer = Outer(get(ws[0].parameters()))
start = loss_of(ws[0]).tolist()[0]
for _ in range(5):
    got = []
    for m, opt in zip(ws, opts):
        put(m.parameters(), outer.weights)
        train(m, opt, 5)
        got.append(get(m.parameters()))
    outer.step(got)
put(ws[0].parameters(), outer.weights)
end = loss_of(ws[0]).tolist()[0]
assert end < 0.5 * start, (start, end)
print("diloco: all checks passed")
