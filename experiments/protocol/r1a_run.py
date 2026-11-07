"""R1a (KANSAI_PROTOCOL.md 12.2, frozen): OutOfCoreAdam against optim.Adam in RAM on a small model.
    python r1a_run.py --dir SCRATCH_DIR --out results/r1a/r1a.json"""
import argparse, hashlib, json, os, statistics, struct, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from kansai import _core as core
from kansai import nn, optim
from kansai.outofcore import OutOfCoreAdam
from r2a_run import footprint

VOCAB, D, HEADS, FF, BLOCKS, BATCH, SEQ, STEPS, LR = 512, 384, 8, 1536, 32, 8, 256, 10, 1e-3


class First(nn.Module):
    def __init__(self):
        self.tok = nn.Embedding(VOCAB, D, seed=11)
        self.pos = nn.Embedding(SEQ, D, seed=12)

    def forward(self, ids):
        return self.tok(ids).add(self.pos([list(range(SEQ))] * BATCH))


class Last(nn.Module):
    def __init__(self):
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, seed=13)

    def forward(self, x):
        return self.head(self.norm(x))


def build():
    return [First()] + [nn.TransformerBlock(D, HEADS, FF, seed=20 + i) for i in range(BLOCKS)] + [Last()]


def batches():
    rng = np.random.default_rng(2033)
    for _ in range(STEPS):
        ids = rng.integers(0, VOCAB, size=(BATCH, SEQ + 1))
        yield ids[:, :-1].tolist(), ids[:, 1:].reshape(-1).astype(np.int64)


def loss_for(targets):
    return lambda out: out.reshape([BATCH * SEQ, VOCAB]).cross_entropy_index(targets)


def guard():
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    if used > 10000:
        raise SystemExit(f"INVALID: swap {used:.0f} MB")


def child(mode, hashing, path):
    import time
    rows = []
    if mode == "ram":
        layers = build()
        params = [(i, name, p) for i, layer in enumerate(layers) for name, p in layer.named_parameters()]
        opt = optim.Adam([p for _, _, p in params], lr=LR)
        for ids, targets in batches():
            t0 = time.perf_counter()
            opt.zero_grad()
            x = ids
            for layer in layers:
                x = layer(x)
            loss = loss_for(targets)(x)
            value = struct.unpack("f", loss.to(core.DType.float32).tobytes())[0]
            loss.backward()
            opt.step()
            del x, loss
            row = dict(loss=value, wall=time.perf_counter() - t0)
            if hashing:
                h = hashlib.sha256()
                for k, (i, name, p) in enumerate(params):
                    for t in (p, opt.m[k], opt.v[k]):
                        h.update(t.tobytes())
                row["hash"] = h.hexdigest()
            rows.append(row)
            guard(); print(f"ram: {row['wall']:.2f}s loss {value:.5f}", file=sys.stderr, flush=True)
        size = 12 * sum(int(np.prod(p.shape)) for _, _, p in params)
    else:
        layers = build()
        t = OutOfCoreAdam(layers, path, lr=LR, overlap=mode == "overlap")
        size = t.size
        for ids, targets in batches():
            value = t.step(ids, loss_for(targets))
            row = dict(loss=value, **t.last)
            if hashing:
                h = hashlib.sha256()
                for li in range(len(layers)):
                    for _, trio in t.state(li).items():
                        for raw in trio:
                            h.update(raw)
                row["hash"] = h.hexdigest()
            rows.append(row)
            print(f"{mode}: {row['wall']:.2f}s (read wait {row['read_wait']:.2f}, write wait {row['write_wait']:.2f}) loss {value:.5f}", file=sys.stderr, flush=True)
            guard()
        t.close()
        os.remove(path)
    json.dump(dict(rows=rows, size=size, peak=footprint()[1]), sys.stdout)


ap = argparse.ArgumentParser(); ap.add_argument("--dir"); ap.add_argument("--out"); ap.add_argument("--child"); ap.add_argument("--hash", type=int, default=1); a = ap.parse_args()
if a.child:
    child(a.child, a.hash, os.path.join(a.dir, "r1a.bin"))
    raise SystemExit
os.makedirs(a.dir, exist_ok=True); os.makedirs(os.path.dirname(a.out), exist_ok=True)


def run(mode, hashing):
    print(f"-- {mode}, hashing {hashing}; swap {subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True).split('used = ')[1].split(' ')[0]}", flush=True)
    return json.loads(subprocess.check_output([sys.executable, __file__, "--dir", a.dir, "--child", mode, "--hash", str(hashing)]))


ram, over, inline = run("ram", 1), run("overlap", 1), run("inline", 1)
ram_peak, over_peak = run("ram", 0)["peak"], run("overlap", 0)["peak"]
same = lambda x: all(p["loss"] == q["loss"] and p["hash"] == q["hash"] for p, q in zip(x["rows"], ram["rows"]))
stall = lambda x: statistics.median((r["read_wait"] + r["write_wait"]) / r["wall"] for r in x["rows"][-8:])
wall = lambda x: statistics.median(r["wall"] for r in x["rows"][-8:])
met = dict(a=same(over) and same(inline), b=over_peak <= 0.5 * ram_peak, c=stall(over) <= 0.5 * stall(inline))
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, same_overlap=same(over), same_inline=same(inline), state_bytes=ram["size"], peak_ram=ram_peak, peak_streamed=over_peak,
           stall_overlap=stall(over), stall_inline=stall(inline), wall_ram=wall(ram), wall_overlap=wall(over), wall_inline=wall(inline), loss_first=ram["rows"][0]["loss"], loss_last=ram["rows"][-1]["loss"],
           ram=ram["rows"], overlap=over["rows"], inline=inline["rows"])
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("ram", "overlap", "inline")}, indent=1))
