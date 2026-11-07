"""E1 (KANSAI_PROTOCOL.md 12.2, frozen): train with the CPU and the GPU at the same time. Each batch is split between two
replicas of the model, one computing on the CPU and one with GPU compute on, in two threads at once (Kansai's ops and
backward release the GIL); their gradients are averaged with token weights, one AdamW step is taken on the first
replica and copied into the second.

    python e1_engines.py --config S --mode cpu|gpu|both [--gpu-windows 17] --steps 5 --out results/e1/x.json
    python e1_engines.py --config S8 --check        # 20 steps of 'both' against single-engine training, same batches
"""
import argparse, json, os, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai import _core as core
from kansai import optim
from t0_train_bench import CONFIGS, kansai_model


class Engines:
    """One training step at a time, on the CPU, the GPU, or both together."""

    def __init__(self, c, mode, gpu_windows=None):
        self.c, self.mode = c, mode
        self.ma = kansai_model(c)                                   # the replica the optimizer owns
        self.mb = kansai_model(c) if mode == "both" else None       # same seed: same initial weights
        self.pa = self.ma.parameters()
        self.pb = self.mb.parameters() if self.mb else None
        self.opt = optim.AdamW(self.pa, lr=1e-3, weight_decay=0.1)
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
            loss = self._loss(self.mb, x, y)
            loss.backward()
            self.result = loss.tolist()[0]
            self.done.set()

    def close(self):
        """Stops the GPU worker and drops every tensor, before the interpreter shuts down."""
        if self.mode == "both":
            self.task = None
            self.job.set()
            self.worker.join()
        self.ma = self.mb = self.pa = self.pb = self.opt = None

    def step(self, x, y):
        if self.mode != "both":
            self.ma.zero_grad()
            loss = self._loss(self.ma, x, y)
            loss.backward()
            value = loss.tolist()[0]
        else:
            n = x.shape[0]; nb = self.gw; na = n - nb
            self.task = (x[na:], y[na:]); self.done.clear(); self.job.set()      # the GPU replica's share
            self.ma.zero_grad()
            loss_a = self._loss(self.ma, x[:na], y[:na])                          # the CPU replica's share, meanwhile
            loss_a.backward()
            self.done.wait()
            wa, wb = na / n, nb / n                                                # every window has the same token count
            for pa, pb in zip(self.pa, self.pb):
                ga, gb = pa.grad, pb.grad
                ga.add_(ga, wa - 1.0)
                ga.add_(gb, wb)
            value = wa * loss_a.tolist()[0] + wb * self.result
        optim.clip_grad_norm_(self.pa, 1.0)
        self.opt.step()
        if self.mode == "both":
            for pa, pb in zip(self.pa, self.pb):
                pb.add_(pb, -1.0)
                pb.add_(pa, 1.0)
        return value


def batches(c, n, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.integers(0, c["vocab"], (c["batch"], c["seq"])), rng.integers(0, c["vocab"], (c["batch"], c["seq"]))) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="S", choices=list(CONFIGS)); ap.add_argument("--mode", default="both", choices=["cpu", "gpu", "both"])
    ap.add_argument("--gpu-windows", type=int); ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    c = CONFIGS[a.config]
    if a.check:
        bs = batches(c, 20, seed=7)
        ref = Engines(c, "cpu"); lr_ = [ref.step(x, y) for x, y in bs]
        both = Engines(c, "both", a.gpu_windows); lb = [both.step(x, y) for x, y in bs]
        ref.close(); both.close()
        d = max(abs(p - q) for p, q in zip(lr_, lb))
        print(f"20 steps on fresh batches: CPU-only {lr_[0]:.4f} -> {lr_[-1]:.4f}, CPU+GPU {lb[0]:.4f} -> {lb[-1]:.4f}; "
              f"largest absolute loss difference {d:.2e} (bar <= 1e-3); GPU dispatches {core.gpu_dispatches()}")
        if a.out:
            json.dump(dict(cpu=lr_, both=lb, max_abs_diff=d, passes=d <= 1e-3), open(a.out, "w"), indent=1)
        return
    eng = Engines(c, a.mode, a.gpu_windows)
    bs = batches(c, a.steps + 1)
    eng.step(*bs[0])                                                              # warm-up
    t = time.perf_counter()
    for x, y in bs[1:]:
        eng.step(x, y)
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
