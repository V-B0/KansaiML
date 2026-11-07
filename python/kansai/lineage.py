"""Training runs as chains of addressed steps: shared, checked, bisected and undone exactly.

Kansai's training gives the same bits every time it runs the same steps, so a training state can be named by what made
it. The root's address is SHA-256 of the code's identity and the starting point; step k's is SHA-256 of step k - 1's
address and step k's inputs (its batch, learning rate, anything the step function reads). Two runs that start alike
share addresses for as long as their steps agree, and so share states.

    from kansai import lineage
    out = lineage.train(store, code, init_spec, init, step, specs, every=16)

`init()` makes a fresh (params, optimizer) from `init_spec`; `step(params, opt, spec, k)` runs step k; `specs` is the
list of each step's inputs (JSON). A store is a folder of checkpoints named by address, which several runs, or people,
can share. `train` computes every address first, starts from the furthest checkpoint the store has for this run, and
checks it before using it: it replays the segment that leads to it from the checkpoint before (or from the start) and
refuses it if the bits differ. It saves a checkpoint every `every` steps. So:

  * a sweep whose runs share their first steps computes those steps once;
  * a checkpoint someone else computed is used only after its last segment replays to the same bits;
  * `bisect` finds the first step after which a probe (a canary's loss, a NaN, a behaviour) turns, by binary search
    over the checkpoints and replay inside one segment;
  * undoing a step is training the same specs with that step changed: everything before it is reused, everything
    after is recomputed, and the result equals a run that never had that step.

A checkpoint checked this way is right if the one before it is; a forger who controls the whole store can still forge
a consistent chain from some point on, which only replaying further back (or a dispute with an honest party, as in
kansai.verify) finds. Bits repeat on the same kind of machine; across Macs, see KANSAI_PROTOCOL.md's VC1 bar B.
"""

import glob
import hashlib
import json
import os
import time

import numpy as np

from . import _core as core
from .verify import restore, snapshot, snapshot_hash

RULE = "kansai-lineage-1"


def _canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def code_identity(*files):
    """SHA-256 over Kansai's compiled core, its Python files and any `files` given (your training script): what a
    state's bits depend on besides its inputs."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = sorted(glob.glob(os.path.join(here, "_core*.so")) + glob.glob(os.path.join(here, "**", "*.py"), recursive=True))
    h = hashlib.sha256(RULE.encode())
    for p in paths + [os.path.abspath(f) for f in files]:
        h.update(os.path.relpath(p, here).encode() if p.startswith(here) else os.path.basename(p).encode())
        h.update(open(p, "rb").read())
    return h.hexdigest()


def addresses(code, init_spec, specs):
    """[root, a_1, ..., a_n]."""
    a = [hashlib.sha256(_canon([RULE, code, init_spec]).encode()).hexdigest()]
    for s in specs:
        a.append(hashlib.sha256((a[-1] + _canon(s)).encode()).hexdigest())
    return a


class Store:
    """A folder of checkpoints: ADDRESS.npz (the state) and ADDRESS.json (step, state hash, the address of the
    checkpoint its segment starts from)."""

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def has(self, addr):
        return os.path.exists(os.path.join(self.path, addr + ".json"))

    def meta(self, addr):
        return json.load(open(os.path.join(self.path, addr + ".json")))

    def load(self, addr):
        z = np.load(os.path.join(self.path, addr + ".npz"))
        n = int(z["n"])
        return dict(params=[z[f"p{i}"] for i in range(n)], m=[z[f"m{i}"] for i in range(n)], v=[z[f"v{i}"] for i in range(n)],
                    t=int(z["t"]))

    def save(self, addr, snap, meta):
        n = len(snap["params"])
        tmp = os.path.join(self.path, addr + ".tmp.npz")
        np.savez(tmp, n=n, t=snap["t"], **{f"p{i}": a for i, a in enumerate(snap["params"])},
                 **{f"m{i}": a for i, a in enumerate(snap["m"])}, **{f"v{i}": a for i, a in enumerate(snap["v"])})
        os.replace(tmp, os.path.join(self.path, addr + ".npz"))
        json.dump(meta, open(os.path.join(self.path, addr + ".json"), "w"))


def _marks(n, every):
    """Steps that get a checkpoint: every `every`-th, and the last."""
    return sorted(set(range(every, n + 1, every)) | {n}) if n else []


def train(store, code, init_spec, init, step, specs, every=16, log=None):
    """Run `specs` from the furthest checked checkpoint the store has; returns (params, opt, report). The report
    counts steps computed, reused and replayed to check, and lists refused checkpoints."""
    store = store if isinstance(store, Store) else Store(store)
    log = log or (lambda m: None)
    addr = addresses(code, init_spec, specs)
    n = len(specs)
    marks = _marks(n, every)
    rep = dict(steps=n, computed=0, reused=0, replayed_to_check=0, refused=[], started_from=0, seconds=0.0)
    t0 = time.perf_counter()
    params, opt = init()
    start = 0
    for k in reversed(marks):                           # the furthest checkpoint of this run that checks out
        if not store.has(addr[k]):
            continue
        prev = max([j for j in marks if j < k], default=0)
        if prev and not store.has(addr[prev]):
            prev = 0                                       # no earlier checkpoint here: replay from the start
        params, opt = init()
        if prev:
            restore(params, opt, store.load(addr[prev]))
        for j in range(prev + 1, k + 1):
            step(params, opt, specs[j - 1], j)
        rep["replayed_to_check"] += k - prev
        mine = snapshot(params, opt)
        if snapshot_hash(mine) == store.meta(addr[k])["state"] == snapshot_hash(store.load(addr[k])):
            start = k
            rep["reused"] = prev                           # steps before the replayed segment came from the store
            log(f"step {k}: checkpoint {addr[k][:12]} checks out (replayed steps {prev + 1}..{k})")
            break
        rep["refused"].append(dict(step=k, address=addr[k]))
        log(f"step {k}: checkpoint {addr[k][:12]} refused: replaying steps {prev + 1}..{k} gives other bits")
        params, opt = init()
    if start == 0:
        params, opt = init()
    rep["started_from"] = start
    refused = {r["address"] for r in rep["refused"]}
    for k in range(start + 1, n + 1):
        step(params, opt, specs[k - 1], k)
        rep["computed"] += 1
        if k in marks and (not store.has(addr[k]) or addr[k] in refused):   # a refused checkpoint is replaced
            snap = snapshot(params, opt)
            prev = max([j for j in marks if j < k], default=0)
            store.save(addr[k], snap, dict(rule=RULE, step=k, state=snapshot_hash(snap), segment_from=addr[prev] if prev else addr[0]))
    rep["seconds"] = time.perf_counter() - t0
    rep["address"] = addr[n]
    rep["state"] = snapshot_hash(snapshot(params, opt))
    return params, opt, rep


def bisect(store, code, init_spec, init, step, specs, probe, every=16, log=None):
    """The first step k after which probe(params, opt) is True, given it is False at the start and True at the end of
    `specs` (run them with `train` first, so the checkpoints exist). Binary search over the checkpoints, then replay
    inside the one segment where it turns; each checkpoint used is checked as in `train`. Returns (k, report)."""
    store = store if isinstance(store, Store) else Store(store)
    log = log or (lambda m: None)
    addr = addresses(code, init_spec, specs)
    marks = [0] + _marks(len(specs), every)
    rep = dict(probes=0, replayed=0)

    def state_at(k):
        params, opt = init()
        if k:
            if not store.has(addr[k]):
                raise ValueError(f"no checkpoint for step {k}; run train() first")
            snap = store.load(addr[k])
            if snapshot_hash(snap) != store.meta(addr[k])["state"]:
                raise ValueError(f"checkpoint for step {k} doesn't match its record")
            restore(params, opt, snap)
        return params, opt

    def bad(po):
        rep["probes"] += 1
        return bool(probe(*po))

    if bad(state_at(0)) or not bad(state_at(marks[-1])):
        raise ValueError("the probe must be False at the start and True at the end")
    lo, hi = 0, len(marks) - 1                           # probe False at marks[lo], True at marks[hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if bad(state_at(marks[mid])):
            hi = mid
        else:
            lo = mid
    params, opt = state_at(marks[lo])
    for k in range(marks[lo] + 1, marks[hi] + 1):
        step(params, opt, specs[k - 1], k)
        rep["replayed"] += 1
        if bad((params, opt)):
            log(f"probe turns at step {k}")
            return k, rep
    raise RuntimeError("probe didn't turn inside the segment (is it deterministic?)")
