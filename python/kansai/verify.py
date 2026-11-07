"""Checking a machine's training work by replaying one step: refereed delegation (as in Verde, Arun et al., 2025,
https://arxiv.org/abs/2502.19405), which bit-exact training makes possible.

Two machines do the same work, from the same starting state, and each commits to the SHA-256 of its state after every
step. If their final hashes agree, the work is accepted. If they don't, a binary search over their hashes finds the first
step they disagree on, at most ceil(log2 n) requests to each. A referee then takes the state both agreed on just before
it, checks that it matches the agreed hash, replays that one step and sees whose next hash it reproduces. Checking costs
one step, not the whole run. It needs at least one honest machine per pair: two machines cheating identically agree.

`snapshot` and `restore` move a model's weights and its Adam state in and out; `snapshot_hash` is the commitment. The
search and the referee (`first_disagreement`, `settle`) don't depend on Kansai, only on parties that answer `hash_at(k)`
and `state_at(k)`, and on a function that replays one step.
"""

import hashlib

import numpy as np

from . import _core as core
from .diloco import get, put


def snapshot(params, opt):
    """Everything a training step depends on and changes: the weights, Adam's moments and its step count."""
    core.gpu_sync()
    return dict(params=get(params), m=get(opt.m), v=get(opt.v), t=opt.t)


def restore(params, opt, snap):
    put(params, snap["params"])
    opt.m = [core.from_bytes(np.ascontiguousarray(a), core.DType.float32, list(a.shape)) for a in snap["m"]]
    opt.v = [core.from_bytes(np.ascontiguousarray(a), core.DType.float32, list(a.shape)) for a in snap["v"]]
    opt.t = snap["t"]


def snapshot_hash(snap):
    h = hashlib.sha256(b"kansai-state\0")
    for part in ("params", "m", "v"):
        for a in snap[part]:
            h.update(f"{part}{list(a.shape)}".encode())
            h.update(np.ascontiguousarray(a, "<f4").tobytes())
    h.update(f"t={snap['t']}".encode())
    return h.hexdigest()


class Run:
    """A party that took n steps with `step(snap, k)` (step k turns state k-1 into state k) from `start`. It keeps every
    hash and a state every `every` steps, and recomputes any other state when asked."""

    def __init__(self, start, step, n, every=8):
        self.step, self.saved, self.hashes = step, {0: start}, [snapshot_hash(start)]
        s = start
        for k in range(1, n + 1):
            s = step(s, k)
            self.hashes.append(snapshot_hash(s))
            if k % every == 0:
                self.saved[k] = s

    def hash_at(self, k):
        return self.hashes[k]

    def state_at(self, k):
        j = max(i for i in self.saved if i <= k)
        s = self.saved[j]
        for i in range(j + 1, k + 1):
            s = self.step(s, i)
        return s


class Counted:
    """A party's answers, cached, with how many distinct hashes were asked for."""

    def __init__(self, party):
        self.party, self.hashes = party, {}

    def hash_at(self, k):
        if k not in self.hashes:
            self.hashes[k] = self.party.hash_at(k)
        return self.hashes[k]

    def state_at(self, k):
        return self.party.state_at(k)

    @property
    def requests(self):
        return len(self.hashes)


def first_disagreement(a, b, n):
    """The first state, 1..n, whose hash `a` and `b` disagree on, given both started from the same state 0; None if
    they agree at n."""
    if a.hash_at(n) == b.hash_at(n):
        return None
    lo, hi = 0, n  # they agree at lo and disagree at hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a.hash_at(mid) == b.hash_at(mid):
            lo = mid
        else:
            hi = mid
    return hi


def settle(a, b, n, start_hash, replay):
    """Settle a disagreement between parties `a` and `b` over n steps that both began at a state hashing to
    `start_hash`. `replay(snap, k)` returns the state after step k from the state before it. Returns None if they agree,
    else dict(step, blamed: the parties whose claim the replay contradicts, requests: hashes asked of each)."""
    a, b = Counted(a), Counted(b)
    a.hashes[0] = b.hashes[0] = start_hash  # the published start, not asked of either
    k = first_disagreement(a, b, n)
    if k is None:
        return None
    agreed, blamed, before = a.hash_at(k - 1), [], None
    for p in (a, b):  # either may supply the agreed state; one that supplies another is caught by its hash
        s = p.state_at(k - 1)
        if snapshot_hash(s) == agreed:
            before = s
            break
        blamed.append(p.party)
    if before is None:
        return dict(step=k, blamed=blamed, requests=(a.requests - 1, b.requests - 1), replayed=0)
    truth = snapshot_hash(replay(before, k))
    blamed += [p.party for p in (a, b) if p.hash_at(k) != truth and p.party not in blamed]
    return dict(step=k, blamed=blamed, requests=(a.requests - 1, b.requests - 1), replayed=1)
