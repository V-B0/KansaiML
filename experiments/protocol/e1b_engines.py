"""E1b (KANSAI_PROTOCOL.md 12.2, frozen): E1's two replicas, one on the CPU and one on the GPU in two threads at once,
on the asynchronous GPU path. The combination is e1_engines.py's math with the work moved off the CPU's critical
path: the GPU thread only *queues* its half (no wait), the gradient average, clipping and AdamW run on the GPU
(queued behind its backward pass), and the CPU replica's weights are refreshed by a GPU copy. A CPU access waits only
for the last GPU use of what it touches, so the CPU replica never waits for the GPU replica's work.

    python e1b_engines.py --config S --mode cpu|gpu|both [--gpu-windows 24] --steps 5 --out results/e1b/x.json
    python e1b_engines.py --config S --check --gpu-windows 24     # 20 steps of 'both' against CPU-only training
"""
import argparse, json, os, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai import _core as core
from kansai import optim
from t0_train_bench import CONFIGS, kansai_model
from e1_engines import batches


class Engines:
    """One training step at a time, on the CPU, the GPU, or both together."""

    def __init__(self, c, mode, gpu_windows=None):
        self.c, self.mode = c, mode
        self.ma = kansai_model(c)                                   # the CPU replica (or the only one)
        self.mb = kansai_model(c) if mode == "both" else None       # the GPU replica: same seed, same initial weights
        self.pa = self.ma.parameters()
        self.pb = self.mb.parameters() if self.mb else None
        # in 'both' the optimizer steps the GPU replica (on the GPU) and the CPU replica is copied from it
        self.opt = optim.AdamW(self.pb if mode == "both" else self.pa, lr=1e-3, weight_decay=0.1)
        self.gw = gpu_windows if gpu_windows is not None else c["batch"] // 2
        core.set_thread_gpu_compute(1 if mode == "gpu" else 0)     # this (main) thread
        if mode == "both":
            self.job, self.done = threading.Event(), threading.Event()
            self.worker = threading.Thread(target=self._gpu_worker, daemon=True)
            self.worker.start()

    def _loss(self, model, x, y):
        rows = x.shape[0] * x.shape[1]
        return model(x.tolist()).reshape([rows, self.c["vocab"]]).cross_entropy_index(y.reshape(-1).astype(np.int64))

    def _gpu_worker(self):
        core.set_thread_gpu_compute(1)
        while True:
            self.job.wait(); self.job.clear()
            if self.task is None:
                self.mb = None
                return
            x, y = self.task
            self.mb.zero_grad()
            self.loss_b = self._loss(self.mb, x, y)
            self.loss_b.backward()                                  # queued, not waited for
            self.done.set()

    def close(self):
        """Stops the GPU worker and drops every tensor, before the interpreter shuts down."""
        if self.mode == "both":
            self.task = None
            self.job.set()
            self.worker.join()
        core.gpu_sync()
        self.ma = self.mb = self.pa = self.pb = self.opt = self.loss_b = None

    def step(self, x, y):
        if self.mode != "both":
            self.ma.zero_grad()
            loss = self._loss(self.ma, x, y)
            loss.backward()
            optim.clip_grad_norm_(self.pa, 1.0)
            self.opt.step()
            return loss.tolist()[0]
        n = x.shape[0]; nb = self.gw; na = n - nb
        self.task = (x[na:], y[na:]); self.done.clear(); self.job.set()      # the GPU replica's share, queued by the worker
        self.ma.zero_grad()
        loss_a = self._loss(self.ma, x[:na], y[:na])                          # the CPU replica's share, meanwhile
        loss_a.backward()
        la = loss_a.tolist()[0]
        self.done.wait()                                                       # the GPU half is queued (not finished)
        wa, wb = na / n, nb / n                                                # every window has the same token count
        core.set_thread_gpu_compute(1)                                         # the rest is queued behind the GPU half
        for pa, pb in zip(self.pa, self.pb):
            ga, gb = pa.grad, pb.grad
            gb.add_(gb, wb - 1.0)
            gb.add_(ga, wa)                                                    # the token-weighted average, in pb.grad
        optim.clip_grad_norm_(self.pb, 1.0)
        self.opt.step()
        for pa, pb in zip(self.pa, self.pb):                                   # the CPU replica takes the new weights
            pa.add_(pa, -1.0)
            pa.add_(pb, 1.0)
        value = wa * la + wb * self.loss_b.tolist()[0]
        core.set_thread_gpu_compute(0)
        return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="S", choices=list(CONFIGS)); ap.add_argument("--mode", default="both", choices=["cpu", "gpu", "both"])
    ap.add_argument("--gpu-windows", type=int); ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    c = CONFIGS[a.config]
    if a.check:
        bs = batches(c, 20, seed=7)
        ref = Engines(c, "cpu"); lr_ = [ref.step(x, y) for x, y in bs]; ref.close()
        both = Engines(c, "both", a.gpu_windows); lb = [both.step(x, y) for x, y in bs]; both.close()
        d = max(abs(p - q) for p, q in zip(lr_, lb))
        print(f"20 steps on fresh batches: CPU-only {lr_[0]:.4f} -> {lr_[-1]:.4f}, CPU+GPU {lb[0]:.4f} -> {lb[-1]:.4f}; "
              f"largest absolute loss difference {d:.2e} (bar <= 1e-3); GPU dispatches {core.gpu_dispatches()}")
        if a.out:
            json.dump(dict(cpu=lr_, both=lb, max_abs_diff=d, passes=d <= 1e-3, gpu_windows=a.gpu_windows), open(a.out, "w"), indent=1)
        return
    eng = Engines(c, a.mode, a.gpu_windows)
    bs = batches(c, a.steps + 1)
    eng.step(*bs[0])                                                              # warm-up
    t = time.perf_counter()
    for x, y in bs[1:]:
        eng.step(x, y)
    core.gpu_sync()                     # a step's reads wait only for what they read: count its queued tail too
    dt = (time.perf_counter() - t) / a.steps
    eng.close()
    tok = c["batch"] * c["seq"]
    res = dict(config=a.config, mode=a.mode, gpu_windows=eng.gw if a.mode == "both" else None, s_per_step=dt, tokens_per_s=tok / dt,
               gpu_dispatches=core.gpu_dispatches())
    print(f"{a.mode} {a.config}" + (f" (GPU {eng.gw} of {c['batch']} windows)" if a.mode == "both" else "") +
          f": {dt:.3f} s/step, {tok / dt:,.0f} tok/s")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
