"""MonarchLinear: the block-diagonal x transpose x block-diagonal structured layer.

The forward pass is checked against the matrix it is supposed to be, built independently element by
element from the two factors in numpy; the gradients against central differences; and the parameter
count against the closed form (2 * n^1.5 for a square layer)."""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core
from kansai import nn

rng = random.Random(5)

for (nin, nout, nb, mid) in [(16, 16, 4, 4), (12, 20, 3, 5), (24, 8, 6, 2), (16, 16, 2, 8)]:
    layer = nn.MonarchLinear(nin, nout, nb, mid, seed=3)
    layer.bias = core.from_flat([rng.uniform(-1, 1) for _ in range(nout)], [nout], requires_grad=True)
    A = layer.a.tolist(); B = layer.b.tolist()
    b2, o = nin // nb, nout // mid
    # the dense matrix by definition: input index (i, j) = i*b2 + j  ->  stage 1: h[i][k] = sum_j x[i][j] A[i][j][k]
    # -> stage 2: y[k][l] = sum_i h[i][k] B[k][i][l], output index k*o + l
    W = [[0.0] * nout for _ in range(nin)]
    for i in range(nb):
        for j in range(b2):
            for k in range(mid):
                a = A[(i * b2 + j) * mid + k]
                for l in range(o):
                    W[i * b2 + j][k * o + l] += a * B[(k * nb + i) * o + l]
    X = [[rng.gauss(0, 1) for _ in range(nin)] for _ in range(7)]
    got = layer(core.from_flat([v for r in X for v in r], [7, nin])).tolist()
    bias = layer.bias.tolist()
    want = [sum(X[n][r] * W[r][c] for r in range(nin)) + bias[c] for n in range(7) for c in range(nout)]
    assert max(abs(a - b) for a, b in zip(got, want)) < 1e-4, (nin, nout, nb, mid)
    dense = layer.to_dense().tolist()
    assert max(abs(dense[r * nout + c] - W[r][c]) for r in range(nin) for c in range(nout)) < 1e-5
    assert layer.num_parameters() == nb * b2 * mid + mid * nb * o + nout
print("MonarchLinear forward == the dense matrix built from its factors by definition (square, wide, narrow, uneven blocks): OK")

# batched leading dims
layer = nn.MonarchLinear(16, 16, 4, seed=1)
x3 = core.from_flat([rng.gauss(0, 1) for _ in range(2 * 3 * 16)], [2, 3, 16])
y3 = layer(x3)
assert list(y3.shape) == [2, 3, 16]
y2 = layer(x3.reshape([6, 16]))
assert y3.reshape([6, 16]).tolist() == y2.tolist()
print("(batch, seq, features) inputs keep their leading dims: OK")

# gradients vs central differences, for the input and both factors
layer = nn.MonarchLinear(12, 20, 3, 5, seed=2)
xv = [rng.gauss(0, 1) for _ in range(4 * 12)]
cv = [rng.gauss(0, 1) for _ in range(4 * 20)]
def loss_of(x_vals=None, a_vals=None, b_vals=None):
    l = nn.MonarchLinear(12, 20, 3, 5, seed=2)
    if a_vals is not None: l.a = core.from_flat(a_vals, list(l.a.shape))
    if b_vals is not None: l.b = core.from_flat(b_vals, list(l.b.shape))
    x = core.from_flat(x_vals or xv, [4, 12])
    return l(x).mul(core.from_flat(cv, [4, 20])).sum().tolist()[0]
x = core.from_flat(xv, [4, 12], requires_grad=True)
layer(x).mul(core.from_flat(cv, [4, 20])).sum().backward()
eps = 1e-2
def numgrad(vals, fn, idx):
    hi, lo = list(vals), list(vals)
    hi[idx] += eps; lo[idx] -= eps
    return (fn(hi) - fn(lo)) / (2 * eps)
for idx in range(0, len(xv), 7):
    assert abs(x.grad.tolist()[idx] - numgrad(xv, lambda v: loss_of(x_vals=v), idx)) < 5e-3
av, bv = layer.a.tolist(), layer.b.tolist()
for idx in range(0, len(av), 5):
    assert abs(layer.a.grad.tolist()[idx] - numgrad(av, lambda v: loss_of(a_vals=v), idx)) < 5e-3
for idx in range(0, len(bv), 5):
    assert abs(layer.b.grad.tolist()[idx] - numgrad(bv, lambda v: loss_of(b_vals=v), idx)) < 5e-3
print("gradients w.r.t. the input and both block-diagonal factors match central differences: OK")

# parameter economy
n = 4096
m = nn.MonarchLinear(n, n, 64)
dense = n * n
print(f"a {n}x{n} layer: dense {dense:,} parameters, Monarch {m.num_parameters():,} ({dense / m.num_parameters():.0f}x fewer)")
assert m.num_parameters() == 2 * 64 * 64 * 64 + n

for bad in (lambda: nn.MonarchLinear(10, 12, 3), lambda: nn.MonarchLinear(12, 10, 3, 4)):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("indivisible shapes accepted")
print("\nMonarchLinear test passed.")
