"""Training on several machines that talk rarely: DiLoCo (Douillard et al., 2023, https://arxiv.org/abs/2311.08105).

Each worker starts a round from the shared weights, takes `inner_steps` steps of its own optimizer on its own data, and
sends back where it ended up. The shared weights then take one step of an outer optimizer, Nesterov momentum, along the
average move (the outer gradient: shared weights minus the workers' mean). Workers keep their inner optimizer's state
between rounds. A run syncs once per round instead of once per step, so it sends `inner_steps` times less than ordinary
data parallelism.

`Outer` keeps the shared weights as float32 NumPy arrays, so the same code serves a simulation in one process or a host
that receives workers' weights over a network (not written yet). Workers that processed different amounts of data can
be weighted by it, and a round can go ahead with whichever workers reported. `get` and `put` move weights between a
model's parameters and NumPy.
"""

import numpy as np

from . import _core as core
from . import no_grad


def get(params):
    """A float32 NumPy copy of each parameter."""
    out = []
    for p in params:
        if p.dtype != core.DType.float32:
            raise TypeError("diloco moves float32 parameters only")
        out.append(np.frombuffer(p.tobytes(), np.float32).reshape(list(p.shape)).copy())
    return out


def put(params, arrays):
    """Overwrite each parameter, in place, with an array of its shape."""
    if len(params) != len(arrays):
        raise ValueError(f"{len(arrays)} arrays for {len(params)} parameters")
    core.gpu_sync()  # no queued GPU work may still be reading the old values
    with no_grad():
        for p, a in zip(params, arrays):
            a = np.ascontiguousarray(a, np.float32)
            if list(a.shape) != list(p.shape):
                raise ValueError(f"shape {list(a.shape)} doesn't match the parameter's {list(p.shape)}")
            p.slice_assign_(0, 0, core.from_bytes(a, core.DType.float32, list(a.shape)))


class Outer:
    """The shared weights and the outer optimizer: SGD with Nesterov momentum, DiLoCo's lr 0.7 and momentum 0.9."""

    def __init__(self, weights, lr=0.7, momentum=0.9, nesterov=True):
        self.weights = [np.array(w, np.float32) for w in weights]
        self.buf = [np.zeros_like(w) for w in self.weights]
        self.lr, self.momentum, self.nesterov = lr, momentum, nesterov
        self.rounds = 0

    def step(self, workers, weights=None):
        """One outer step from the workers' weights (a list, per worker, of arrays), averaged with `weights`, for
        example the tokens each processed, or equally. Returns the new shared weights."""
        if not workers:
            raise ValueError("a round needs at least one worker")
        share = np.full(len(workers), 1 / len(workers)) if weights is None else np.asarray(weights, np.float64) / np.sum(weights)
        for i, w in enumerate(self.weights):
            mean = sum(float(s) * wk[i].astype(np.float64) for s, wk in zip(share, workers))
            g = (w - mean).astype(np.float32)
            self.buf[i] = self.momentum * self.buf[i] + g
            w -= self.lr * (g + self.momentum * self.buf[i] if self.nesterov else self.buf[i])
        self.rounds += 1
        return self.weights
