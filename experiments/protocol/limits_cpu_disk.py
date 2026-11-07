"""Metronome M0 (KANSAI_PROTOCOL.md section 10.3): the machine's measured ceilings that need no GPU -- CPU matrix
throughput, memory bandwidth, and the internal SSD (sequential and random reads, bypassing the page cache).

Deliberately small and gentle: 256 MB arrays, one 2 GB scratch file (deleted afterwards), no root, no cache purge
(F_NOCACHE is used instead). Run it on an otherwise quiet machine for the cleanest numbers.

    python3 limits_cpu_disk.py [scratch-dir]
"""
import fcntl, json, os, sys, tempfile, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
F_NOCACHE = 48        # macOS: do not keep these pages in the unified buffer cache
OUT = {}


def cpu_matmul():
    from kansai import _core as core
    res = {}
    for n in (512, 1024, 2048, 4096):
        a = core.randn([n, n], std=1.0, seed=1); b = core.randn([n, n], std=1.0, seed=2)
        a.matmul(b)
        best = 1e9
        for _ in range(5):
            t = time.time(); a.matmul(b); best = min(best, time.time() - t)
        res[str(n)] = 2 * n ** 3 / best / 1e12
    return res


def mem_bandwidth():
    n = 32 * 1024 * 1024          # 256 MB of float64
    a = np.ones(n); b = np.ones(n); c = np.empty(n)
    out = {}
    for name, fn, bytes_moved in (("copy", lambda: np.copyto(c, a), 2 * 8 * n),
                                  ("add (a+b)", lambda: np.add(a, b, out=c), 3 * 8 * n),
                                  ("sum (read only)", lambda: a.sum(), 8 * n)):
        fn()
        best = 1e9
        for _ in range(6):
            t = time.time(); fn(); best = min(best, time.time() - t)
        out[name] = bytes_moved / best / 1e9
    return out


def disk(scratch, size_gb=2.0):
    path = os.path.join(scratch, "limits_scratch.bin")
    size = int(size_gb * (1 << 30))
    block = np.random.default_rng(0).integers(0, 256, 8 << 20, dtype=np.uint8).tobytes()
    out = {}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    t = time.time()
    for _ in range(size // len(block)):
        os.write(fd, block)
    os.fsync(fd); os.close(fd)
    out["sequential write GB/s"] = size / (time.time() - t) / 1e9
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    t = time.time(); got = 0
    while got < size:
        got += len(os.pread(fd, 8 << 20, got))
    out["sequential read GB/s"] = size / (time.time() - t) / 1e9
    os.close(fd)

    def rand_reads(bs, threads, seconds=4.0):
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        counts = [0] * threads
        stop = time.time() + seconds
        nblocks = size // bs

        def work(k):
            r = np.random.default_rng(100 + k)
            n = 0
            while time.time() < stop:
                offs = r.integers(0, nblocks, 64) * bs
                for o in offs:
                    os.pread(fd, bs, int(o)); n += 1
            counts[k] = n
        ts = [threading.Thread(target=work, args=(k,)) for k in range(threads)]
        t0 = time.time()
        for x in ts: x.start()
        for x in ts: x.join()
        os.close(fd)
        return sum(counts) / (time.time() - t0)

    for bs in (4096, 16384, 262144):
        for th in (1, 8, 32):
            out[f"random read {bs // 1024} KiB, {th} threads (IOPS)"] = rand_reads(bs, th)
    os.remove(path)
    return out


if __name__ == "__main__":
    scratch = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
    OUT["cpu fp32 matmul TFLOPS by size"] = cpu_matmul()
    OUT["memory bandwidth GB/s (single thread)"] = mem_bandwidth()
    OUT["internal SSD"] = disk(scratch)
    OUT["note"] = "single run on a machine that was also running a GPU training job and a resident 11 GB model"
    print(json.dumps(OUT, indent=1))
    os.makedirs(os.path.join(HERE, "results", "limits"), exist_ok=True)
    json.dump(OUT, open(os.path.join(HERE, "results", "limits", "limits_cpu_disk.json"), "w"), indent=1)
