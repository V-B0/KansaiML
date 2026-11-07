"""MP1d's measured runs (KANSAI_PROTOCOL.md): MP1b's Kansai and MLX arms again, unchanged (mp1_qwen.py), after the
speed work. Seeds 1-3, 200 steps, one fresh process per run, the arms' order alternated per seed (Kansai first in seeds 1
and 3, MLX first in seed 2). MP1b's void rule: a run whose swap grew by more than 1 GB is void and rerun once. Each run
starts only when at least 17 GB is held by no program (MP1c's gate).

    python3 run_mp1d.py            # checks the frozen files' SHA-256 first, then runs, then mp1d_analyze.py"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_mp1c import available_mb, free_inactive_mb, swap_mb, MIN_AVAILABLE_MB  # noqa: E402

OUT = os.path.join(HERE, "results", "mp1d")
HOME = os.path.expanduser("~")
CMD = {"kansai": ["/usr/bin/python3", "mp1_qwen.py", "--framework", "kansai"],
       "mlx": [f"{HOME}/KansaiData/venv_mlx/bin/python", "mp1_qwen.py", "--framework", "mlx"]}
ORDER = {1: ("kansai", "mlx"), 2: ("mlx", "kansai"), 3: ("kansai", "mlx")}
STEPS = 200


def log(msg):
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def run(fw, seed):
    name = f"{fw}_s{seed}"
    out = os.path.join(OUT, name + ".json")
    for attempt in (1, 2):
        waited = time.time()
        while available_mb() < MIN_AVAILABLE_MB:
            if time.time() - waited > 300:
                log(f"{name}: only {available_mb():.0f} MB available after 5 minutes; stopping")
                sys.exit("not enough memory available")
            time.sleep(10)
        env = dict(os.environ)
        if fw == "kansai":
            env["KANSAI_CACHE_MB"] = "0"
        avail, free = available_mb(), free_inactive_mb()
        with open(os.path.join(OUT, name + ".log"), "w") as lf:
            rc = subprocess.run(CMD[fw] + ["--seed", str(seed), "--steps", str(STEPS), "--out", out], cwd=HERE,
                                stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        ok = rc == 0 and os.path.exists(out)
        if ok:
            r = json.load(open(out))
            r["available_mb_start"], r["free_inactive_mb_start"] = round(avail), round(free)
            json.dump(r, open(out, "w"))
            if r["swap_mb_after"] - r["swap_mb_before"] <= 1024:
                log(f"done {name} (attempt {attempt}, median {r['median_step_s']:.4f} s)")
                return
            log(f"{name}: swap grew by more than 1 GB (attempt {attempt})")
            os.rename(out, os.path.join(OUT, f"{name}.void{attempt}.json"))
        else:
            log(f"{name}: failed with code {rc} (attempt {attempt})")
    log(f"{name}: void twice")


def main():
    os.makedirs(OUT, exist_ok=True)
    check = subprocess.run(["shasum", "-a", "256", "-c", os.path.join(OUT, "frozen.sha256")], cwd=HERE,
                           capture_output=True, text=True)
    if check.returncode != 0:
        sys.exit("frozen files changed:\n" + check.stdout + check.stderr)
    if subprocess.run(["pgrep", "-f", "ollama"], capture_output=True).returncode == 0:
        sys.exit("the other large process is running: stop it first")
    log("start")
    for seed in (1, 2, 3):
        for fw in ORDER[seed]:
            run(fw, seed)
    log("DONE")
    subprocess.run([sys.executable, "mp1d_analyze.py"], cwd=HERE)


if __name__ == "__main__":
    main()
