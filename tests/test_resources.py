"""Resource limits (python/kansai/resources.py): ceilings and floors from the user and the run's owner, adaptive shares,
pausing and resuming with a margin, the duty cycle's waits, memory pressure, the owner's settings in kansai.collab, real
readings of this Mac, and a real CPU loop held to a quarter of the machine."""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import numpy as np
from kansai.collab import Collab, CollabError
from kansai.resources import Contribution, Governor, Limits, Snapshot, SystemProbe

GB = 2 ** 30


class FakeProbe:
    """A machine whose readings the test sets. Kansai's busy time per step is set with `step_busy`."""
    ncpu = 10

    def __init__(self):
        self.reading = Snapshot(cpu_total=0.0, cpu_self=0.0, gpu_total=0.0, gpu_self=0.0, ram_available=16 * GB, ram_self=GB, ram_total=24 * GB)
        self.cpu = self.gpu = 0.0
        self.step_busy = (0.0, 0.0)
        self.snapshots = 0

    def snapshot(self):
        self.snapshots += 1
        return self.reading

    def counters(self):
        return self.cpu, self.gpu

    def run_step(self):
        self.cpu += self.step_busy[0]
        self.gpu += self.step_busy[1]


def others(probe, cpu=0.0, gpu=0.0, ram_free=16 * GB, pressure=1):
    probe.reading = Snapshot(cpu_total=cpu, cpu_self=0.0, gpu_total=gpu, gpu_self=0.0, ram_available=ram_free, ram_self=GB, ram_total=24 * GB, pressure=pressure)


now = [0.0]
slept = []


def fake_sleep(t):
    slept.append(t)
    now[0] += t


def governor(limits=None, contribution=None, uses_gpu=True, smoothing=1.0):
    p = FakeProbe()
    return p, Governor(limits, contribution, uses_gpu=uses_gpu, probe=p, interval=2.0, smoothing=smoothing, sleep=fake_sleep, clock=lambda: now[0])


def step(p, g, wall=1.0, busy=(0.0, 0.0)):
    g.before_step()
    p.step_busy = busy
    p.run_step()
    now[0] += wall
    return g.after_step()


# Validation.
for bad in (dict(cpu=0), dict(gpu=1.5), dict(pause_below=1.0)):
    try:
        Limits(**bad)
        raise AssertionError(bad)
    except ValueError:
        pass
for bad in (dict(minimum={"disk": 0.1}), dict(minimum={"gpu": 0.5}, maximum={"gpu": 0.4}), dict(maximum={"cpu": 2})):
    try:
        Contribution(**bad)
        raise AssertionError(bad)
    except ValueError:
        pass
try:
    governor(Limits(gpu=0.12, pause_below=0.1))
    raise AssertionError("a floor plus margin above the ceiling must be refused")
except ValueError as e:
    assert "never run" in str(e)

# Fixed shares: the duty cycle's wait. Kansai used 10 CPU-seconds over 1 s on 10 cores (all of them) and the GPU for 0.8 s.
p, g = governor(Limits(cpu=0.5, gpu=0.25, adaptive=False))
assert abs(step(p, g, 1.0, (10.0, 0.8)) - max(1.0 / 0.5 - 1, 0.8 / 0.25 - 1)) < 1e-9  # 2.2 s for the GPU
assert abs(step(p, g, 1.0, (2.0, 0.0)) - 0.0) < 1e-9  # 20 % of the CPU is inside 50 %
p, g = governor(Limits(), uses_gpu=False)
assert step(p, g, 1.0, (10.0, 5.0)) == 0.0  # a CPU-only run ignores the GPU, and is allowed all of the CPU

# Ceilings and floors combine: the owner's maximum caps, the higher floor wins.
p, g = governor(Limits(gpu=0.8, pause_below=0.1), Contribution(minimum={"gpu": 0.3}, maximum={"gpu": 0.5}))
assert g.ceiling("gpu") == 0.5 and g.floor("gpu") == 0.3 and g.floor("cpu") == 0.1

# Adaptive: other programs take 70 % of the GPU, so Kansai may use 30 %; at 95 % it pauses; resuming needs the margin.
p, g = governor(Limits(gpu=0.8, pause_below=0.1, margin=0.05))
others(p, gpu=0.7)
g.check()
assert abs(g.allowed["gpu"] - 0.3) < 1e-9 and not g.paused
others(p, gpu=0.95)
g.check()
assert g.paused and "gpu" in g.reason
others(p, gpu=0.88)  # 12 %: above the floor but not by the margin
g.check()
assert g.paused
others(p, gpu=0.8)
g.check()
assert not g.paused and g.reason is None
p, g = governor(Limits(gpu=0.8, adaptive=False))
others(p, gpu=0.95)
g.check()
assert not g.paused and g.allowed["gpu"] == 0.8  # not adaptive: others' GPU use doesn't matter

# Memory: short of free memory, or under critical pressure, it pauses, adaptive or not.
p, g = governor(Limits(adaptive=False, pause_below=0.1))
others(p, ram_free=int(0.5 * GB))  # (0.5 + Kansai's 1) / 24 GB = 6 %
g.check()
assert g.paused and "ram" in g.reason
others(p, ram_free=12 * GB)
g.check()
assert not g.paused
others(p, ram_free=12 * GB, pressure=4)
g.check()
assert g.paused and "critical" in g.reason

# before_step waits while paused, checking every interval, and goes on when the machine frees up.
p, g = governor(Limits(gpu=0.8, pause_below=0.1))
others(p, gpu=0.97)
polls = []
real_snapshot = p.snapshot


def snapshot_then_free():
    polls.append(now[0])
    if len(polls) == 4:
        others(p, gpu=0.2)
    return real_snapshot()


p.snapshot = snapshot_then_free
slept.clear()
g.before_step()
assert not g.paused and len(polls) == 4 and slept == [2.0, 2.0, 2.0], (polls, slept)  # paused at 1-3, free at 4

# Smoothing: one busy reading moves the estimate only partly.
p, g = governor(Limits(gpu=0.8), smoothing=0.3)
others(p, gpu=0.0)
g.check()
others(p, gpu=1.0)
g.check()
assert abs(g.allowed["gpu"] - 0.7) < 1e-9

# The owner's settings, kept in the collaboration: run-wide, per user, per machine; only with manage_run.
tmp = tempfile.TemporaryDirectory()
c = Collab.create(os.path.join(tmp.name, "run"), run="r", owner="O", machine="om", key="ko", kdf_rounds=1000)
w, wm = c.join(c.invite(c.owner, "admin"), "wm", "kw")
_, wm2 = c.join(c.invite(c.owner, for_user=w), "wm2", "kw2")
c.set_contribution(c.owner, None, minimum={"gpu": 0.2}, maximum={"gpu": 0.9, "ram": 0.5})
c.set_contribution(c.owner, w, maximum={"gpu": 0.6})
c.set_contribution(c.owner, wm2, minimum={"cpu": 0.1}, maximum={"ram": 0.25})
assert c.contribution(wm) == Contribution({"gpu": 0.2}, {"gpu": 0.6, "ram": 0.5})
assert c.contribution(wm2) == Contribution({"gpu": 0.2, "cpu": 0.1}, {"gpu": 0.6, "ram": 0.25})
try:
    c.set_contribution(w, None, maximum={"gpu": 0.1})
    raise AssertionError("an admin lacks manage_run")
except CollabError as e:
    assert "manage_run" in str(e)
try:
    c.set_contribution(c.owner, None, minimum={"gpu": 2})
    raise AssertionError("shares above 1 must be refused")
except ValueError:
    pass
assert Collab(c.path).contribution(wm2) == c.contribution(wm2) and c.verify_log()

# Real readings of this Mac.
probe = SystemProbe()
time.sleep(0.3)
s = probe.snapshot()
assert 0 <= s.cpu_total <= 1 and 0 <= s.cpu_self <= 1 and 0 <= s.gpu_total <= 1 and 0 <= s.gpu_self <= 1, s
assert s.ram_total == int(os.popen("sysctl -n hw.memsize").read()) and 0 < s.ram_available < s.ram_total and 0 < s.ram_self < s.ram_total
assert s.pressure in (1, 2, 4)
t = time.perf_counter()
for _ in range(100):
    probe.counters()
assert (time.perf_counter() - t) / 100 < 1e-3, "counters must be cheap enough for every step"

# A real CPU loop: measured free, then held to half its free share, not adaptive.
def cpu_loop(gov, seconds):
    a = np.random.default_rng(1).standard_normal((700, 700))
    u0, t0 = os.times(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        if gov:
            gov.before_step()
        with np.errstate(all="ignore"):  # Accelerate's matmul raises spurious warnings
            for _ in range(3):
                a = np.tanh(a @ a / 700)
        if gov:
            gov.after_step()
    u1, t1 = os.times(), time.perf_counter()
    return (u1.user + u1.system - u0.user - u0.system) / ((t1 - t0) * (os.cpu_count() or 1))


free = cpu_loop(None, 3)
cap = free / 2
held = cpu_loop(Governor(Limits(cpu=cap, adaptive=False, pause_below=0.0, margin=0.0), uses_gpu=False), 6)
print(f"CPU loop: {free:.1%} of the machine unlimited, {held:.1%} against a limit of {cap:.1%}")
assert 0.5 * cap <= held <= 1.15 * cap, (free, cap, held)

# Linux readings, from the kernel's own text (samples in its documented formats).
from kansai.resources import parse_meminfo, parse_proc_stat, parse_psi
assert parse_proc_stat("cpu  4705 356 584 3699 23 0 23 0 0 0\ncpu0 1 2 3 4\n") == (4705 + 356 + 584 + 23, 4705 + 356 + 584 + 23 + 3699 + 23)
assert parse_proc_stat("cpu 10 0 5 85\n") == (15, 100)   # older kernels list fewer fields
mi = parse_meminfo("MemTotal:       16303428 kB\nMemFree:          281180 kB\nMemAvailable:    9846480 kB\nHugePages_Total:       0\n")
assert mi["MemTotal"] == 16303428 * 1024 and mi["MemAvailable"] == 9846480 * 1024 and mi["HugePages_Total"] == 0
calm = "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
assert parse_psi(calm) == 1
assert parse_psi(calm.replace("some avg10=0.00", "some avg10=25.30")) == 2
assert parse_psi("some avg10=60.00 avg60=1 avg300=1 total=9\nfull avg10=31.20 avg60=1 avg300=1 total=9\n") == 4
print("resources: all checks passed")
