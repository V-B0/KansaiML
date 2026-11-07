"""quantize_model / PackedLinear on an ordinary nn model: the compressed
network must compute what its packed weights represent, shrink as
advertised, and pass gradients to its inputs."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core, compress, nn


def build():
    return nn.Sequential(nn.Linear(64, 128, seed=1), nn.ReLU(), nn.Linear(128, 96, seed=2), nn.Tanh(),
                         nn.Linear(96, 10, seed=3))

x = core.randn([6, 64], std=1.0, seed=9)
ref_model = build()
y_ref = ref_model(x).tolist()


def rel(a, b):
    return max(abs(p - q) for p, q in zip(a, b)) / max(abs(v) for v in b)

errors = {}
for fmt, bound, ratio in [("q8", 0.03, 3.8), ("q4nl", 0.30, 6.0), ("q4", 0.30, 6.0)]:
    m = build()
    for layer in (m.layers[0], m.layers[2], m.layers[4]):    # give the biases real values
        layer.bias = core.randn(list(layer.bias.shape), std=0.1, seed=4)
    y_before = m(x).tolist()
    report = compress.quantize_model(m, fmt)
    assert report["layers"] == ["layers.0", "layers.2", "layers.4"], report["layers"]
    assert all(isinstance(m.layers[i], nn.PackedLinear) for i in (0, 2, 4))
    assert report["compression"] > ratio, report
    errors[fmt] = rel(m(x).tolist(), y_before)
    assert errors[fmt] < bound, (fmt, errors[fmt])
    print(f"{fmt}: {report['compression']:.2f}x smaller, output error {errors[fmt]:.3f}")
assert errors["q8"] < errors["q4nl"] and errors["q8"] < errors["q4"]

# the packed layer computes exactly x @ dequant(W)^T + b
lin = nn.Linear(64, 32, seed=5)
lin.bias = core.randn([32], std=0.3, seed=6)
pl = nn.PackedLinear.from_linear(lin, "q4nl", 64)
Wd = pl.weight.dequantize()                     # (out, in)
want = x.matmul(Wd.transpose(0, 1)).add(lin.bias).tolist()
core.set_packed_int8_activations(False)
assert rel(pl(x).tolist(), want) < 1e-5
core.set_packed_int8_activations(True)
assert rel(pl(x).tolist(), want) < 0.02      # multi-row int8 path: activation rounding only
print("PackedLinear == x @ dequantize(W)^T + b: OK")

# skip keeps a layer in float32; the packed layers hold no trainable parameters
m = build()
report = compress.quantize_model(m, "q8", skip=lambda name, layer: name == "layers.4")
assert isinstance(m.layers[4], nn.Linear) and len(report["layers"]) == 2
assert [n for n, _ in m.named_parameters()] == ["layers.4.weight", "layers.4.bias"]
print("skip keeps chosen layers in float32; packed layers expose no parameters: OK")

# gradient w.r.t. the input flows through the frozen packed weight
xin = core.randn([3, 64], std=1.0, seed=7, requires_grad=True)
pl(xin).sum().backward()
want_g = core.ones([3, 32]).matmul(Wd).tolist()      # d(sum y)/dx = 1 @ W
assert rel(xin.grad.tolist(), want_g) < 1e-5
print("input gradient through a PackedLinear == grad @ dequantize(W): OK")

for bad in (lambda: nn.PackedLinear.from_linear(nn.Linear(50, 8), "q4"), lambda: compress.quantize_model(nn.Linear(64, 8))):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("bad input accepted")
print("\nCompression test passed.")
