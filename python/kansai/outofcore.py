"""Adam training for a stack of layers whose weights and optimizer state don't fit in RAM.

Weights, m and v live in one file, and at most a few layers are in memory at once. A step
runs forward with no graph, keeping only each layer's output, then walks back from the last
layer: load its weights and state, recompute it with a graph, backpropagate from the next
layer's input gradient, update, write back. Reads and writes run on their own threads, one
layer ahead and one behind, so they overlap the compute. The result is meant to be the same
bits as `optim.Adam` on the whole stack in RAM; tests/test_outofcore.py checks that.

Layers run in order, each taking the previous one's output, so weights shared between layers
and layers that consume randomness are not supported. A crash during a step leaves the file
with some layers updated and some not; there is no journal to recover from.
"""

import fcntl
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from . import _core as core
from . import no_grad
from .serialize import _set_by_path

_F_NOCACHE = 48                # macOS: skip the page cache, so a read means the disk
_CHUNK = 1 << 26


class OutOfCoreAdam:
    """`layers` are Modules, the first taking the step's input, the last's output going to `loss_fn`. Their parameters
    move to `path` and are replaced by placeholders. `overlap=False` does every read and write in line. After each
    `step`, `last` holds its wall, read_wait and write_wait seconds, and `bytes_read`, `bytes_written` count everything."""

    def __init__(self, layers, path, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, overlap=True):
        self.layers, self.lr, self.eps, self.overlap = list(layers), lr, eps, overlap
        self.beta1, self.beta2 = betas
        self.t = 0
        self.bytes_read = self.bytes_written = 0
        self.last = {}
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        fcntl.fcntl(self.fd, _F_NOCACHE, 1)
        self.reader = ThreadPoolExecutor(1)
        self.writer = ThreadPoolExecutor(1)
        self.pending = None
        self.index = []                # per layer: (name, shape, bytes of one tensor, offset); p, m, v follow each other
        self.blank = core.zeros([1])
        end = 0
        for layer in self.layers:
            rows = []
            for name, p in layer.named_parameters():
                if p.dtype != core.DType.float32:
                    raise ValueError(f"OutOfCoreAdam: {name} is {p.dtype}, only float32 is supported")
                raw = p.tobytes()
                self._pwrite(raw, end)
                rows.append((name, list(p.shape), len(raw), end))
                _set_by_path(layer, name, self.blank)
                end += 3 * len(raw)
            self.index.append(rows)
        os.ftruncate(self.fd, end)     # m and v start as zeros
        self.size = end

    def close(self):
        self._flush()
        self.reader.shutdown()
        self.writer.shutdown()
        os.fsync(self.fd)
        os.close(self.fd)

    def state(self, li):
        """{name: (p, m, v)} of one layer as bytes, read from the file."""
        self._flush()
        return {name: tuple(bytes(self._pread(off + k * n, n)) for k in range(3)) for name, _, n, off in self.index[li]}

    def _pread(self, off, n):
        buf = bytearray(n)
        done = 0
        while done < n:
            got = os.pread(self.fd, min(n - done, _CHUNK), off + done)
            if not got:
                raise IOError(f"OutOfCoreAdam: file ended at {off + done}")
            buf[done:done + len(got)] = got
            done += len(got)
        return buf

    def _pwrite(self, raw, off):
        view = memoryview(raw)
        done = 0
        while done < len(raw):
            done += os.pwrite(self.fd, view[done:done + _CHUNK], off + done)
        self.bytes_written += len(raw)

    def _read_layer(self, li, state):
        out = [self._pread(off, 3 * n if state else n) for _, _, n, off in self.index[li]]
        self.bytes_read += sum(len(b) for b in out)
        return out

    def _ahead(self, li, state):
        return self.reader.submit(self._read_layer, li, state) if self.overlap and li is not None else None

    def _load(self, li, state, ahead):
        """Install a layer's weights; returns its [(p, m, v)] when `state`, else nothing."""
        t0 = time.perf_counter()
        bufs = ahead.result() if ahead is not None else self._read_layer(li, state)
        self.read_wait += time.perf_counter() - t0
        held = []
        for k, (name, shape, n, _) in enumerate(self.index[li]):
            view = memoryview(bufs[k])
            p = core.from_bytes(view[:n], core.DType.float32, shape)
            p._set_requires_grad(state)
            _set_by_path(self.layers[li], name, p)
            if state:
                held.append((p, core.from_bytes(view[n:2 * n], core.DType.float32, shape), core.from_bytes(view[2 * n:], core.DType.float32, shape)))
            view.release()
            bufs[k] = None
        return held

    def _unload(self, li):
        for name, _, _, _ in self.index[li]:
            _set_by_path(self.layers[li], name, self.blank)

    def _write_layer(self, jobs):
        for raw, off in jobs:
            self._pwrite(raw, off)

    def _flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def _save(self, li, held):
        jobs = [(t.tobytes(), off + k * n) for (_, _, n, off), trio in zip(self.index[li], held) for k, t in enumerate(trio)]
        t0 = time.perf_counter()
        self._flush()
        if self.overlap:
            self.pending = self.writer.submit(self._write_layer, jobs)
        else:
            self._write_layer(jobs)
        self.write_wait += time.perf_counter() - t0

    def step(self, x, loss_fn):
        """One forward, backward and Adam update. Returns the loss as a Python float, exact to float32."""
        t_start = time.perf_counter()
        self.read_wait = self.write_wait = 0.0
        self.t += 1
        lr_bc1 = self.lr / (1.0 - self.beta1 ** self.t)
        inv_bc2 = 1.0 / (1.0 - self.beta2 ** self.t)
        last = len(self.layers) - 1
        inputs = [x]
        ahead = self._ahead(0, last == 0)
        with no_grad():
            for li in range(last):
                self._load(li, False, ahead)
                ahead = self._ahead(li + 1, li + 1 == last)
                inputs.append(self.layers[li](inputs[li]))
                self._unload(li)
        seed, value = None, None
        for li in range(last, -1, -1):
            held = self._load(li, True, ahead)
            ahead = self._ahead(li - 1, True) if li else None
            if li:
                r = inputs[li].detach()
                r._set_requires_grad(True)
            else:
                r = inputs[0]
            out = self.layers[li](r)
            if li == last:
                loss = loss_fn(out)
                value = struct.unpack("f", loss.to(core.DType.float32).tobytes())[0]
                loss.backward()
                del loss
            else:
                out.backward(seed)
            del out
            seed = r.grad if li else None
            inputs[li] = None
            del r
            for p, m, v in held:
                g = p.grad
                if g is not None:
                    core.adam_step_(p, g, m, v, self.beta1, 1.0 - self.beta1, self.beta2, 1.0 - self.beta2, self.eps, lr_bc1, inv_bc2, False, 0.0)
            self._unload(li)
            self._save(li, held)
            del held
        t0 = time.perf_counter()
        self._flush()
        self.write_wait += time.perf_counter() - t0
        self.last = dict(wall=time.perf_counter() - t_start, read_wait=self.read_wait, write_wait=self.write_wait)
        return value
