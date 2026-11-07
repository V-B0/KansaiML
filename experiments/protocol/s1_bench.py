"""S1 (KANSAI_PROTOCOL.md 12.2, frozen): does Strassen's multiply beat plain matmul at real sizes in KansaiML?
    python s1_bench.py --out results/s1/s1.json [--sizes 1024 2048 4096]"""
import argparse, json, os, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import _core as core

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096]); ap.add_argument("--levels", type=int, default=3); a = ap.parse_args()


def part(x, r, c, h):
    return x.slice(0, r * h, (r + 1) * h).slice(1, c * h, (c + 1) * h)


def strassen(A, B, level):
    if level == 0:
        return A.matmul(B)
    h = A.shape[0] // 2
    a, b = [[part(A, r, c, h) for c in (0, 1)] for r in (0, 1)], [[part(B, r, c, h) for c in (0, 1)] for r in (0, 1)]
    go = lambda x, y: strassen(x, y, level - 1)
    m1 = go(a[0][0].add(a[1][1]), b[0][0].add(b[1][1]))
    m2 = go(a[1][0].add(a[1][1]), b[0][0])
    m3 = go(a[0][0], b[0][1].sub(b[1][1]))
    m4 = go(a[1][1], b[1][0].sub(b[0][0]))
    m5 = go(a[0][0].add(a[0][1]), b[1][1])
    m6 = go(a[1][0].sub(a[0][0]), b[0][0].add(b[0][1]))
    m7 = go(a[0][1].sub(a[1][1]), b[1][0].add(b[1][1]))
    top = core.cat([m1.add(m4).sub(m5).add(m7), m3.add(m5)], 1)
    return core.cat([top, core.cat([m2.add(m4), m1.sub(m2).add(m3).add(m6)], 1)], 0)


out = {}
for device, gpu in (("gpu", True), ("cpu", False)):
    kansai.use_gpu(gpu)
    for n in a.sizes:
        rng = np.random.default_rng(n)
        x, y = (core.from_bytes(rng.standard_normal((n, n)).astype(np.float32), core.DType.float32, [n, n]) for _ in range(2))
        with kansai.no_grad():
            ref = None
            for level in range(a.levels + 1):
                times = []
                for _ in range(3):
                    t = time.perf_counter()
                    z = strassen(x, y, level)
                    core.gpu_sync()
                    times.append(time.perf_counter() - t)
                got = np.frombuffer(z.tobytes(), np.float32)
                ref = got if ref is None else ref
                err = float(np.abs(got - ref).max() / np.abs(ref).max())
                out[f"{device}/{n}/{level}"] = dict(seconds=statistics.median(times), error=err)
                print(f"{device} n={n} level {level}: {out[f'{device}/{n}/{level}']['seconds'] * 1000:.1f} ms, error {err:.1e}", flush=True)
    kansai.use_gpu(False)
top = max(a.sizes)
gain = {d: max(out[f"{d}/{top}/0"]["seconds"] / out[f"{d}/{top}/{l}"]["seconds"] for l in range(1, a.levels + 1) if out[f"{d}/{top}/{l}"]["error"] < 1e-3) for d in ("gpu", "cpu")}
res = dict(verdict="PASS" if max(gain.values()) >= 1.3 else "FAIL", gain=gain, runs=out)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(dict(verdict=res["verdict"], gain=gain)))
