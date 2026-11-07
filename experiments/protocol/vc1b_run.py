"""VC1 bar B (KANSAI_PROTOCOL.md, VC1, clarified 2026-11-05): run the frozen packages' VC1 modes on this machine from
the bar B kit, one run per mode, so a second Mac needs nothing but the kit.
    python vc1b_run.py --kit KIT --dir DIR [--modes cpu,gpu,fixed,fixed-neon,gpu-fixed,portable]
    python KIT/scripts/vc1_fingerprint.py --compare REF_DIR DIR          bar B: this Mac's runs against another's
Every mode runs vc1_fingerprint.py's single-run path with its package given explicitly (vc_fixed2 for all modes but
portable, vc1_portable for portable), with the same environment vc1_fingerprint.py --all gives that mode's first run.
A GPU mode on a machine without Metal is recorded in DIR/skipped.json instead of run."""
import argparse, json, os, subprocess, sys

PKG = {"cpu": "vc_fixed2", "gpu": "vc_fixed2", "fixed": "vc_fixed2", "fixed-neon": "vc_fixed2", "gpu-fixed": "vc_fixed2",
       "portable": "vc1_portable"}
ENGINE = {"cpu": "cpu", "gpu": "gpu", "fixed": "cpu", "fixed-neon": "cpu", "gpu-fixed": "gpu", "portable": "cpu"}
ENV = {"fixed": {"KANSAI_FIXED_ORDER": "1"}, "fixed-neon": {"KANSAI_FIXED_ORDER": "1", "KANSAI_FIXED_SME": "0"},
       "gpu-fixed": {"KANSAI_FIXED_ORDER": "1"}}
THREADS = {"cpu": 12, "fixed": 12, "fixed-neon": 12, "portable": 12}   # as vc1_fingerprint.py's RUNS, first run of each


def has_metal(pkg):
    code = "import sys; sys.path.insert(0, sys.argv[1]); from kansai import _core as c; print(int(c.metal_available()))"
    out = subprocess.run([sys.executable, "-c", code, pkg], capture_output=True, text=True)
    return out.stdout.strip() == "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--modes", default="cpu,gpu,fixed,fixed-neon,gpu-fixed")
    a = ap.parse_args()
    kit = os.path.abspath(a.kit)
    os.makedirs(a.dir, exist_ok=True)
    fp, tokens = os.path.join(kit, "scripts", "vc1_fingerprint.py"), os.path.join(kit, "vc1_tokens.u16")
    skipped = {}
    for mode in a.modes.split(","):
        out = os.path.join(a.dir, f"run_{mode}_0.json")
        if os.path.exists(out):
            continue
        pkg = os.path.join(kit, PKG[mode])
        if ENGINE[mode] == "gpu" and not has_metal(pkg):
            skipped[mode] = "Metal not available on this machine"
            print(f"{mode}: skipped, no Metal", flush=True)
            continue
        env = {k: v for k, v in os.environ.items() if not k.startswith("KANSAI_")}
        env.update(ENV.get(mode, {}))
        if mode in THREADS:
            env["KANSAI_THREADS"] = str(THREADS[mode])
        subprocess.run([sys.executable, "-u", fp, "--mode", ENGINE[mode], "--pkg", pkg, "--tokens", tokens, "--out", out],
                       env=env, check=True)
        r = json.load(open(out))
        r.update(mode_label=mode, threads=THREADS.get(mode))
        json.dump(r, open(out, "w"))
        print(f"{mode}: {r['wall']:.0f}s, last state {r['hashes'][-1][:16]}", flush=True)
    if skipped:
        json.dump(skipped, open(os.path.join(a.dir, "skipped.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
