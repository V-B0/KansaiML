"""Does a change keep KansaiML's training bits? Run before opening a pull request that touches kernels, autograd or ops.

    python3 tests/exactness_check.py --save BEFORE      # on main (or before your change): this Mac's fingerprints
    python3 tests/exactness_check.py --compare BEFORE   # after your change: every mode must be identical

Each mode trains VC1's model (MX1's dense transformer, 6.9 M parameters) for 64 AdamW steps and hashes all weights and
optimizer state after every step (experiments/protocol/vc1_fingerprint.py). Modes: cpu (Accelerate), fixed (fixed-order
products), fixed-neon (the NEON kernel, on a Mac with SME), gpu (Metal) and gpu-fixed, as far as this Mac has them.

With no arguments it compares with the M4 Pro's published reference (experiments/protocol/results/vc/vc1b_ref). The
CPU's fixed-order modes (fixed, fixed-neon) are meant to give those bits on any Mac (being checked: VC1 bar B); cpu, gpu
and gpu-fixed may differ on another chip,
so compare those with your own --save from before your change. About 80 seconds on an M4 Pro. Not part of the test loop
(tests/test_*.py), since it trains for a while."""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "..", "experiments", "protocol")
TOKENS = os.path.join(PROTO, "results", "vc", "vc1_tokens.u16")
REFERENCE = os.path.join(PROTO, "results", "vc", "vc1b_ref")
MODES = {   # mode: (engine, environment)
    "cpu": ("cpu", {"KANSAI_THREADS": "12"}),
    "fixed": ("cpu", {"KANSAI_FIXED_ORDER": "1", "KANSAI_THREADS": "12"}),
    "fixed-neon": ("cpu", {"KANSAI_FIXED_ORDER": "1", "KANSAI_FIXED_SME": "0", "KANSAI_THREADS": "12"}),
    "gpu": ("gpu", {}),
    "gpu-fixed": ("gpu", {"KANSAI_FIXED_ORDER": "1"}),
}


def probe():
    """(Metal available, SME available) on this Mac, with the source tree's build"""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from kansai import _core as c; "
            "print(int(c.metal_available()), int(getattr(c, 'fixed_sme', lambda: False)()))")
    out = subprocess.run([sys.executable, "-c", code, os.path.join(HERE, "..", "python")], capture_output=True, text=True, check=True)
    metal, sme = out.stdout.split()
    return metal == "1", sme == "1"


def run_modes(out_dir):
    metal, sme = probe()
    os.makedirs(out_dir, exist_ok=True)
    done = []
    for mode, (engine, env) in MODES.items():
        if engine == "gpu" and not metal or mode == "fixed-neon" and not sme:
            continue
        out = os.path.join(out_dir, f"run_{mode}_0.json")
        e = {k: v for k, v in os.environ.items() if not k.startswith("KANSAI_")}
        e.update(env)
        subprocess.run([sys.executable, os.path.join(PROTO, "vc1_fingerprint.py"), "--mode", engine, "--tokens", TOKENS,
                        "--out", out], env=e, check=True, stdout=subprocess.DEVNULL)
        print(f"  {mode}: {json.load(open(out))['wall']:.0f} s", flush=True)
        done.append(mode)
    return done


def compare(new_dir, ref_dir, modes):
    ok = True
    for mode in modes:
        ref = os.path.join(ref_dir, f"run_{mode}_0.json")
        if not os.path.exists(ref):
            print(f"  {mode}: no reference in {ref_dir}")
            continue
        a, b = (json.load(open(os.path.join(d, f"run_{mode}_0.json")))["hashes"] for d in (new_dir, ref_dir))
        first = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if first is None and len(a) == len(b):
            print(f"  {mode}: identical at all {len(a)} states")
        else:
            ok = False
            print(f"  {mode}: DIFFERENT, first at state {first} of {len(b)}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", metavar="DIR", help="write this build's fingerprints to DIR")
    ap.add_argument("--compare", metavar="DIR", help="compare this build with fingerprints saved in DIR (default: the reference)")
    a = ap.parse_args()
    if a.save:
        print(f"fingerprints of this build -> {a.save}")
        run_modes(a.save)
        return
    import tempfile
    ref = a.compare or REFERENCE
    tmp = tempfile.mkdtemp(prefix="kansai_exact_")
    print("fingerprints of this build:")
    modes = run_modes(tmp)
    print(f"against {ref}:")
    if not compare(tmp, ref, modes):
        if not a.compare:
            print("(only fixed and fixed-neon are meant to match the M4 Pro's on another chip: for the other modes, compare with your "
                  "own --save from before the change)")
        sys.exit(1)
    print("the training bits are unchanged")


if __name__ == "__main__":
    main()
