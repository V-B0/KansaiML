"""VC1 (KANSAI_PROTOCOL.md, Track VC, frozen): do two different Macs give the same bits? 64 AdamW steps of MX1's dense
model, the SHA-256 of all weights and optimizer state after every step, in three modes: cpu (Accelerate), gpu (Metal and
MPS), portable (Kansai's own loops; the KANSAI_PORTABLE build's package, given with --pkg) and, added 2026-11-03, fixed
(Kansai's fixed-order kernels, kansai.use_fixed_order(): SME where the chip has it, else NEON; the package given with
--fixed-pkg), with fixed-neon forcing NEON on a chip with SME; and, added 2026-11-04, gpu-fixed (the GPU with fixed-order
products; its other ops are Kansai's Metal kernels, which don't match the CPU's arithmetic).
    python vc1_fingerprint.py --mode cpu|gpu [--pkg DIR] --tokens F --out RUN.json   one run (KANSAI_THREADS as set)
    python vc1_fingerprint.py --all [--pkg PORTABLE_DIR] [--fixed-pkg FIXED_DIR] --tokens F --dir D [--modes cpu,gpu,portable,fixed,fixed-neon,gpu-fixed]
                                                                                    this Mac's runs (resumable) and bar A
    python vc1_fingerprint.py --compare A_DIR B_DIR                                   bar B between two Macs' --all runs"""
import argparse, glob, hashlib, json, os, platform, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if "--pkg" in sys.argv and "--all" not in sys.argv:  # a portable run imports that package before x1_train adds the normal one
    sys.path.insert(0, os.path.abspath(sys.argv[sys.argv.index("--pkg") + 1]))
else:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import _core as core
from kansai import optim
from kansai.verify import snapshot, snapshot_hash
sys.path.insert(0, HERE)
from x1_train import BATCH, LM, T
from dl1_train import step

N, SEED, LR, WARMUP = 64, 7000, 0.004, 200
RUNS = {"cpu": [("cpu", 12), ("cpu", 12), ("cpu", 1)], "gpu": [("gpu", None), ("gpu", None)],
        "portable": [("cpu", 12), ("cpu", 12), ("cpu", 1)], "fixed": [("cpu", 12), ("cpu", 12), ("cpu", 1)],
        "fixed-neon": [("cpu", 12)], "gpu-fixed": [("gpu", None), ("gpu", None)]}
MODE_ENV = {"fixed": {"KANSAI_FIXED_ORDER": "1"}, "fixed-neon": {"KANSAI_FIXED_ORDER": "1", "KANSAI_FIXED_SME": "0"},
            "gpu-fixed": {"KANSAI_FIXED_ORDER": "1"}}


def machine():
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    return dict(chip=sh("sysctl", "-n", "machdep.cpu.brand_string"), macos=sh("sw_vers", "-productVersion"),
                python=platform.python_version(), core=os.path.abspath(core.__file__),
                core_sha256=hashlib.sha256(open(core.__file__, "rb").read()).hexdigest(),
                fixed_order=getattr(core, "fixed_order", lambda: False)(), sme=getattr(core, "fixed_sme", lambda: False)(),
                gpu_matrix_unit_chain=getattr(core, "gpu_matrix_unit_matches_fixed_chain", lambda: None)())


def run(mode, tokens):
    kansai.use_gpu(mode == "gpu")
    model = LM("dense", SEED)
    params = model.parameters()
    opt = optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    hashes, t0 = [snapshot_hash(snapshot(params, opt))], time.time()
    for k in range(1, N + 1):
        at = np.random.default_rng([SEED, k]).integers(0, len(tokens) - T - 1, BATCH)  # step k's batch: (seed, k) alone
        w = np.stack([tokens[i:i + T + 1] for i in at]).astype(np.int64)
        opt.lr = LR * min(1.0, k / WARMUP)
        step(model, params, opt, w)
        hashes.append(snapshot_hash(snapshot(params, opt)))
    return hashes, time.time() - t0


def pairs_of(runs):
    """Bar A's pairs within one mode: the two runs at the default threads, and the 12- and 1-thread runs."""
    by = {}
    for r in runs:
        by.setdefault((r["mode_label"], r["threads"]), []).append(r)
    out = []
    for (label, threads), rs in by.items():
        if len(rs) == 2:
            out.append((f"{label} twice" + (f" ({threads} threads)" if threads else ""), rs[0], rs[1]))
    for label in {r["mode_label"] for r in runs}:
        a, b = by.get((label, 12)), by.get((label, 1))
        if a and b:
            out.append((f"{label} 12 vs 1 threads", a[0], b[0]))
    a, b = by.get(("fixed", 12)), by.get(("fixed-neon", 12))
    if a and b:
        out.append(("fixed against fixed-neon (12 threads)", a[0], b[0]))
    return out


def same(a, b):
    return sum(x == y for x, y in zip(a["hashes"], b["hashes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "gpu")); ap.add_argument("--pkg"); ap.add_argument("--tokens")
    ap.add_argument("--out"); ap.add_argument("--all", action="store_true"); ap.add_argument("--dir")
    ap.add_argument("--modes", default="cpu,gpu,portable"); ap.add_argument("--compare", nargs=2); ap.add_argument("--fixed-pkg")
    a = ap.parse_args()
    if a.compare:
        A, B = ([json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "run_*.json")))] for d in a.compare)
        res = {}
        for label in sorted({r["mode_label"] for r in A} & {r["mode_label"] for r in B}):
            x, y = next(r for r in A if r["mode_label"] == label), next(r for r in B if r["mode_label"] == label)
            res[label] = dict(identical=same(x, y), states=N + 1, verdict="PASS" if same(x, y) == N + 1 else "FAIL",
                              machines=[x["machine"], y["machine"]], same_binary=x["machine"]["core_sha256"] == y["machine"]["core_sha256"])
        print(json.dumps(res, indent=1))
        return
    if a.all:
        os.makedirs(a.dir, exist_ok=True)
        for mode in a.modes.split(","):
            for i, (engine, threads) in enumerate(RUNS[mode]):
                f = os.path.join(a.dir, f"run_{mode}_{i}.json")
                if os.path.exists(f):
                    continue
                pkg = {"portable": a.pkg, "fixed": a.fixed_pkg, "fixed-neon": a.fixed_pkg, "gpu-fixed": a.fixed_pkg}.get(mode)
                cmd = [sys.executable, "-u", __file__, "--mode", engine, "--tokens", a.tokens, "--out", f] + (["--pkg", pkg] if pkg else [])
                env = dict(os.environ, **({"KANSAI_THREADS": str(threads)} if threads else {}), **MODE_ENV.get(mode, {}))
                subprocess.run(cmd, env=env, check=True)
                r = json.load(open(f)); r.update(mode_label=mode, threads=threads); json.dump(r, open(f, "w"))
                print(f"{mode} run {i} ({threads or 'default'} threads): {r['wall']:.0f}s", flush=True)
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "run_*.json")))]
        pairs = [dict(pair=name, identical=same(x, y), states=N + 1) for name, x, y in pairs_of(runs)]
        cpu, port, fixed = [next((r for r in runs if r["mode_label"] == m), None) for m in ("cpu", "portable", "fixed")]
        res = dict(test="VC1 bar A", machine=machine(), pairs=pairs,
                   binaries={r["mode_label"]: r["machine"]["core_sha256"] for r in runs},
                   verdict="PASS" if pairs and all(p["identical"] == p["states"] for p in pairs) else "FAIL",
                   cpu_vs_portable=same(cpu, port) if cpu and port else None,
                   cpu_vs_fixed=same(cpu, fixed) if cpu and fixed else None, portable_vs_fixed=same(port, fixed) if port and fixed else None,
                   fixed_vs_gpu_fixed=same(fixed, next((r for r in runs if r["mode_label"] == "gpu-fixed"), None))
                   if fixed and any(r["mode_label"] == "gpu-fixed" for r in runs) else None,
                   gpu_vs_cpu=same(cpu, next((r for r in runs if r["mode_label"] == "gpu"), None)) if cpu and any(r["mode_label"] == "gpu" for r in runs) else None)
        json.dump(res, open(os.path.join(a.dir, "bar_a.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    tokens = np.fromfile(a.tokens, np.uint16)
    hashes, wall = run(a.mode, tokens)
    json.dump(dict(mode=a.mode, threads_env=os.environ.get("KANSAI_THREADS"), hashes=hashes, wall=wall, machine=machine()), open(a.out, "w"))


if __name__ == "__main__":
    main()
