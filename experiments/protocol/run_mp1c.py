"""MP1c's measured runs (KANSAI_PROTOCOL.md): five arms, seed 1, 100 steps each, one fresh process per run.

Each run starts only when at least 17 GB of memory is held by no program (the machine's memory minus app, wired and
compressed memory; waiting up to 5 minutes, else the queue stops), and is watched: it is stopped when swap use has grown by more than 1 GB since it started, or after 45 minutes, and a
run that stops, fails or ends with more than 1 GB of new swap (MP1b's void rule) is tried once more. An arm fits when one
of its two attempts completes within those limits. The checkpointing arms run first and the standard MLX and PyTorch arms
last, because a run that overflows memory pushes other programs into swap and would disturb the runs after it.

    python3 run_mp1c.py            # checks the frozen files' SHA-256 first, then runs, then mp1c_analyze.py"""

import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "mp1c")
HOME = os.path.expanduser("~")
MLX_PY = f"{HOME}/KansaiData/venv_mlx/bin/python"
TORCH_PY = f"{HOME}/KansaiData/venv/bin/python"
KANSAI_PY = "/usr/bin/python3"
SEED, STEPS = 1, 100
SWAP_LIMIT_MB, TIME_LIMIT_S, POLL_S = 1024, 45 * 60, 2
MIN_AVAILABLE_MB = 17 * 1024
ARMS = [
    ("mlx_ckpt", MLX_PY, ["--framework", "mlx", "--grad-checkpoint"]),
    ("torch_ckpt", TORCH_PY, ["--framework", "torch", "--grad-checkpoint"]),
    ("kansai", KANSAI_PY, ["--framework", "kansai"]),
    ("mlx", MLX_PY, ["--framework", "mlx"]),
    ("torch", TORCH_PY, ["--framework", "torch"]),
]


def swap_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


def _pages():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    pages = {l.split(":")[0]: int(l.split(":")[1].strip().rstrip(".")) for l in out.splitlines()[1:] if ":" in l}
    return pages, page


def available_mb():
    """memory no program holds: the machine's memory minus app (anonymous), wired and compressed memory. Cached files
    count as available, since macOS drops them on demand without swapping (clarified before any measured run: the
    first version counted only free, inactive and speculative pages, so the model's own file cache counted as used)"""
    pages, page = _pages()
    held = sum(pages[k] for k in ("Anonymous pages", "Pages wired down", "Pages occupied by compressor"))
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    return (total - held * page) / 2**20


def free_inactive_mb():
    """free + inactive + speculative pages (the first version's measure, still recorded)"""
    pages, page = _pages()
    return sum(pages[k] for k in ("Pages free", "Pages inactive", "Pages speculative")) * page / 2**20


def log(msg):
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def attempt(name, py, args, n):
    out = os.path.join(OUT, f"{name}.json")
    for f in (out, out + ".partial.json"):
        if os.path.exists(f):
            os.remove(f)
    env = dict(os.environ)
    if name == "kansai":
        env["KANSAI_CACHE_MB"] = "0"
    waited = time.time()
    while available_mb() < MIN_AVAILABLE_MB:     # a quiet machine: wait up to 5 minutes, else stop the queue
        if time.time() - waited > 300:
            log(f"{name} attempt {n}: only {available_mb():.0f} MB available after 5 minutes; stopping")
            sys.exit(f"less than {MIN_AVAILABLE_MB} MB available")
        time.sleep(10)
    swap0, avail0, free0, t0 = swap_mb(), available_mb(), free_inactive_mb(), time.time()
    with open(os.path.join(OUT, f"{name}.a{n}.log"), "w") as logf:
        p = subprocess.Popen([py, "mp1c_qwen.py", *args, "--seed", str(SEED), "--steps", str(STEPS), "--out", out],
                             cwd=HERE, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        reason, growth = None, 0.0
        while p.poll() is None:
            time.sleep(POLL_S)
            growth = max(growth, swap_mb() - swap0)
            if growth > SWAP_LIMIT_MB:
                reason = "swap"
            elif time.time() - t0 > TIME_LIMIT_S:
                reason = "time"
            if reason:
                os.killpg(p.pid, signal.SIGKILL)
                break
        rc = p.wait()
    if reason is None:
        if rc != 0 or not os.path.exists(out):
            reason = "error"
        else:
            r = json.load(open(out))
            if r["swap_mb_after"] - r["swap_mb_before"] > SWAP_LIMIT_MB:
                reason = "swap"
    partial = json.load(open(out + ".partial.json")) if os.path.exists(out + ".partial.json") else {}
    if reason and os.path.exists(out):
        os.rename(out, os.path.join(OUT, f"{name}.a{n}.stopped.json"))
    tail = open(os.path.join(OUT, f"{name}.a{n}.log")).read().splitlines()[-12:]
    return dict(arm=name, attempt=n, outcome=reason or "ok", returncode=rc, wall_s=round(time.time() - t0, 1),
                swap_mb_start=swap0, swap_growth_mb_max=round(growth, 1), available_mb_start=round(avail0),
                free_inactive_mb_start=round(free0),
                stage_reached=partial.get("stage"), steps_done=partial.get("steps_done", 0),
                valid_before=partial.get("valid_before"), log_tail=tail if reason else [])


def main():
    os.makedirs(OUT, exist_ok=True)
    check = subprocess.run(["shasum", "-a", "256", "-c", os.path.join(OUT, "frozen.sha256")], cwd=HERE,
                           capture_output=True, text=True)
    if check.returncode != 0:
        sys.exit("frozen files changed:\n" + check.stdout + check.stderr)
    if subprocess.run(["pgrep", "-f", "ollama"], capture_output=True).returncode == 0:
        sys.exit("the other large process is running: stop it first")
    runs = []
    log("start")
    for name, py, args in ARMS:
        for n in (1, 2):
            r = attempt(name, py, args, n)
            runs.append(r)
            log(f"{name} attempt {n}: {r['outcome']} ({r['steps_done']} steps, swap +{r['swap_growth_mb_max']} MB, "
                f"{r['wall_s']} s)")
            json.dump(runs, open(os.path.join(OUT, "runs.json"), "w"), indent=1)
            if r["outcome"] == "ok":
                break
    log("DONE")
    subprocess.run([sys.executable, "mp1c_analyze.py"], cwd=HERE)


if __name__ == "__main__":
    main()
