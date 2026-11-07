"""Resource limits: how much of a machine's CPU, GPU and memory Kansai may take for training, and when it pauses.

The machine's user sets ceilings (`Limits`): a share of all CPU cores, of the GPU's time and of physical memory. In
adaptive mode each ceiling also shrinks to what other programs leave free, so Kansai gives way when something else gets
busy. A run's owner can set a floor and a ceiling for each machine (`Contribution`, kept by `kansai.collab`); the lower
of the two ceilings wins, and the higher of the user's `pause_below` and the owner's floor is the floor. When the share
Kansai may use falls below the floor for any resource it needs, it pauses and takes no new step. It resumes once every
share is `margin` above its floor, so it doesn't flap.

macOS can't cap one program's share of the GPU or CPU, so Kansai holds itself back: after each step it waits long enough
that its busy time stays within its share (a duty cycle). Thread counts are fixed when Kansai starts (`KANSAI_THREADS`,
and `VECLIB_MAXIMUM_THREADS` for Accelerate), so a small CPU share with many threads gives short bursts, not a slow
steady load. Memory can't be handed back in the middle of a step, so for memory the governor only pauses, before a step.

Readings: the whole machine's CPU from the kernel's tick counters, the GPU's utilization from `ioreg`, free memory from
`vm_stat` and the kernel's memory pressure level. Kansai's own CPU time from `getrusage`, its GPU busy time from the
Metal command buffers, and its memory from `phys_footprint`. On Linux the same readings come from `/proc/stat`,
`/proc/meminfo`, `/proc/pressure/memory` and Kansai's resident pages, and there is no GPU to share: Kansai's Linux build
runs on the CPU. Other programs' share is the total less Kansai's, smoothed over a few readings, so the limits are
approximate.
"""

import ctypes
import dataclasses
import os
import re
import resource
import subprocess
import sys
import time

RESOURCES = ("cpu", "gpu", "ram")


@dataclasses.dataclass
class Limits:
    """Set by the machine's user. Shares are fractions of the whole machine, in (0, 1]."""
    cpu: float = 1.0
    gpu: float = 1.0
    ram: float = 1.0
    adaptive: bool = True
    pause_below: float = 0.1
    margin: float = 0.05

    def __post_init__(self):
        for r in RESOURCES:
            if not 0 < getattr(self, r) <= 1:
                raise ValueError(f"the {r} share must be in (0, 1], not {getattr(self, r)}")
        if not 0 <= self.pause_below < 1 or not 0 <= self.margin < 1:
            raise ValueError("pause_below and margin must be in [0, 1)")


@dataclasses.dataclass
class Contribution:
    """Set by the run's owner for a machine: the least it must be able to give, and the most it may."""
    minimum: dict = dataclasses.field(default_factory=dict)
    maximum: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        for name, d in (("minimum", self.minimum), ("maximum", self.maximum)):
            for r, v in d.items():
                if r not in RESOURCES or not 0 <= v <= 1:
                    raise ValueError(f"{name} {r}={v}: resources are cpu, gpu and ram, shares in [0, 1]")
        for r in RESOURCES:
            if self.minimum.get(r, 0) > self.maximum.get(r, 1):
                raise ValueError(f"the minimum {r} share is above the maximum")


@dataclasses.dataclass
class Snapshot:
    """One reading. `*_total` and `*_self` are shares of the whole machine; memory in bytes; pressure is the kernel's
    level: 1 normal, 2 warning, 4 critical."""
    cpu_total: float
    cpu_self: float
    gpu_total: float
    gpu_self: float
    ram_available: int
    ram_self: int
    ram_total: int
    pressure: int = 1


LINUX = sys.platform.startswith("linux")


def _read(path):
    with open(path, encoding="ascii") as f:
        return f.read()


def parse_proc_stat(text):
    """(busy, total) CPU ticks from /proc/stat's first line."""
    v = [int(x) for x in text.split("\n", 1)[0].split()[1:9]]
    user, nice, system, idle, iowait, irq, softirq, steal = v + [0] * (8 - len(v))
    busy = user + nice + system + irq + softirq + steal
    return busy, busy + idle + iowait


def parse_meminfo(text):
    """{field: bytes} from /proc/meminfo."""
    out = {}
    for line in text.splitlines():
        k, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[k] = int(parts[0]) * (1024 if parts[1:2] == ["kB"] else 1)
    return out


def parse_psi(text):
    """The kernel's memory pressure as macOS's levels (1 normal, 2 warning, 4 critical) from /proc/pressure/memory:
    critical when every task stalled on memory over a tenth of the last 10 s, warning when some did."""
    avg = {}
    for line in text.splitlines():
        kind, *fields = line.split()
        avg[kind] = float(dict(f.split("=") for f in fields).get("avg10", 0))
    return 4 if avg.get("full", 0) > 10 else 2 if avg.get("some", 0) > 10 else 1


def _footprint():
    if LINUX:
        return int(_read("/proc/self/statm").split()[1]) * os.sysconf("SC_PAGE_SIZE")
    class Info(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    i = Info()
    if ctypes.CDLL("libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(i)):
        raise OSError("proc_pid_rusage failed")
    return i.f7  # ri_phys_footprint


def _cpu_ticks():
    if LINUX:
        return parse_proc_stat(_read("/proc/stat"))
    libc = ctypes.CDLL(None)
    info, count = (ctypes.c_uint * 4)(), ctypes.c_uint(4)
    if libc.host_statistics(libc.mach_host_self(), 3, info, ctypes.byref(count)):  # HOST_CPU_LOAD_INFO
        raise OSError("host_statistics failed")
    user, system, idle, nice = info
    return user + system + nice, user + system + idle + nice


class SystemProbe:
    """Readings of this machine (macOS, or Linux from /proc). `snapshot` (a few ms of system calls and three small commands) covers the time since the
    previous snapshot; `counters` is cheap enough for every step."""

    def __init__(self):
        self.ncpu = os.cpu_count() or 1
        self.ram_total = (parse_meminfo(_read("/proc/meminfo"))["MemTotal"] if LINUX else
                          int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout))
        self._gpu_seen = self._gpu_base = 0.0
        self._last = self._raw()

    def counters(self):
        """Kansai's own (CPU seconds over all threads, GPU busy seconds) so far."""
        u = resource.getrusage(resource.RUSAGE_SELF)
        try:
            from . import _core
            g = _core.gpu_stats()[2]
        except Exception:
            g = 0.0
        if g < self._gpu_seen:  # someone reset the GPU counters; carry on from where they were
            self._gpu_base += self._gpu_seen
        self._gpu_seen = g
        return u.ru_utime + u.ru_stime, g + self._gpu_base

    def _raw(self):
        cpu, gpu = self.counters()
        return dict(t=time.monotonic(), ticks=_cpu_ticks(), cpu=cpu, gpu=gpu)

    def snapshot(self):
        now, last = self._raw(), self._last
        self._last = now
        dt = max(now["t"] - last["t"], 1e-6)
        busy, total = now["ticks"][0] - last["ticks"][0], now["ticks"][1] - last["ticks"][1]
        return Snapshot(cpu_total=busy / total if total > 0 else 0.0, cpu_self=min(1.0, (now["cpu"] - last["cpu"]) / (dt * self.ncpu)),
                        gpu_total=self._gpu_utilization(), gpu_self=min(1.0, (now["gpu"] - last["gpu"]) / dt),
                        ram_available=self._ram_available(), ram_self=_footprint(), ram_total=self.ram_total, pressure=self._pressure())

    @staticmethod
    def _gpu_utilization():
        if LINUX:
            return 0.0  # Kansai has no GPU path on Linux, so other programs' GPU use doesn't limit it
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        return int(m.group(1)) / 100 if m else 0.0

    @staticmethod
    def _ram_available():
        if LINUX:
            return parse_meminfo(_read("/proc/meminfo"))["MemAvailable"]
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = lambda name: int(re.search(rf"{name}:\s+(\d+)", out).group(1))
        return page * (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative"))

    @staticmethod
    def _pressure():
        if LINUX:
            try:
                return parse_psi(_read("/proc/pressure/memory"))
            except OSError:  # kernels before 4.20, or PSI switched off
                return 1
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout
        return int(out) if out.strip().isdigit() else 1


class Governor:
    """Keeps a training loop within its limits:

        gov = Governor(Limits(gpu=0.5))
        for batch in data:
            gov.before_step()   # waits while paused
            loss = step(batch)  # including the wait for the GPU, e.g. loss.item()
            gov.after_step()    # waits out the duty cycle
    """

    def __init__(self, limits=None, contribution=None, uses_gpu=True, probe=None, interval=2.0, smoothing=0.3,
                 sleep=time.sleep, clock=time.monotonic):
        self.limits, self.contribution = limits or Limits(), contribution or Contribution()
        self.needs = ("cpu", "gpu", "ram") if uses_gpu else ("cpu", "ram")
        self.probe, self.interval, self.smoothing, self.sleep, self.clock = probe or SystemProbe(), interval, smoothing, sleep, clock
        for r in self.needs:
            if self.floor(r) + self.limits.margin > self.ceiling(r):
                raise ValueError(f"the {r} floor {self.floor(r):.2f} plus margin is above its ceiling {self.ceiling(r):.2f}: it would never run")
        self.others = None
        self.paused, self.reason, self.allowed, self.last_sleep = False, None, {r: self.ceiling(r) for r in RESOURCES}, 0.0
        self._checked, self._step_start = None, None

    def ceiling(self, r):
        return min(getattr(self.limits, r), self.contribution.maximum.get(r, 1.0))

    def floor(self, r):
        return max(self.limits.pause_below, self.contribution.minimum.get(r, 0.0))

    def check(self):
        """Take a reading, update the shares Kansai may use, and pause or resume. Returns the reading."""
        s = self.probe.snapshot()
        others = dict(cpu=max(0.0, s.cpu_total - s.cpu_self), gpu=max(0.0, s.gpu_total - s.gpu_self),
                      ram=max(0.0, 1 - (s.ram_available + s.ram_self) / s.ram_total))
        if self.others is None:
            self.others = others
        else:
            a = self.smoothing
            self.others = {r: a * others[r] + (1 - a) * self.others[r] for r in RESOURCES}
        for r in RESOURCES:
            free = 1 - self.others[r] if self.limits.adaptive or r == "ram" else 1.0
            self.allowed[r] = max(0.0, min(self.ceiling(r), free))
        if s.pressure >= 4:
            self.allowed["ram"] = 0.0
        short = [r for r in self.needs if self.allowed[r] < self.floor(r)]
        if self.paused:
            if all(self.allowed[r] >= self.floor(r) + self.limits.margin for r in self.needs) and s.pressure < 4:
                self.paused, self.reason = False, None
        elif short:
            self.paused = True
            self.reason = ", ".join(f"{r} {self.allowed[r]:.0%} below {self.floor(r):.0%}" for r in short)
            if s.pressure >= 4:
                self.reason += " (memory pressure critical)"
        self._checked = self.clock()
        return s

    def before_step(self):
        """Wait while paused. Readings are taken every `interval` seconds."""
        if self._checked is None or self.clock() - self._checked >= self.interval:
            self.check()
        while self.paused:
            self.sleep(self.interval)
            self.check()
        self._step_start = (self.clock(), self.probe.counters())

    def after_step(self):
        """Wait long enough that Kansai's busy share over the step and the wait stays within what it may use."""
        t0, (cpu0, gpu0) = self._step_start
        cpu1, gpu1 = self.probe.counters()
        wall = max(self.clock() - t0, 1e-9)
        busy = dict(cpu=(cpu1 - cpu0) / self.probe.ncpu, gpu=gpu1 - gpu0)
        wait = 0.0
        for r in ("cpu", "gpu"):
            if r in self.needs and busy[r] > 0:
                wait = max(wait, busy[r] / max(self.allowed[r], 1e-3) - wall)
        self.last_sleep = wait
        if wait > 0:
            self.sleep(wait)
        return wait

    def status(self):
        return dict(paused=self.paused, reason=self.reason, allowed=dict(self.allowed), last_sleep=self.last_sleep,
                    ceiling={r: self.ceiling(r) for r in RESOURCES}, floor={r: self.floor(r) for r in RESOURCES})
