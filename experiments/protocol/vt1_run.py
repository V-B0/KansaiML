"""VT1 (KANSAI_PROTOCOL.md): version control for training, on MX1's dense model (6.9 M parameters), with
kansai.lineage, in fixed-order mode.
    python vt1_run.py --tokens results/vc/vc1_tokens.u16 --store DIR --out results/vt1/vt1.json
Four schedules share their first 96 steps (warm-up to 0.004) and then decay four ways for 32 steps. They are trained
through one store, then each alone with no store. A fifth schedule then meets a forged checkpoint at step 96. A poisoned
version of schedule 2 trains a random 256-token canary (one sequence, 16 times) in place of step 101's batch, at lr
0.02, and bisect looks for the step after which the canary's loss is 0.2 nats below its loss at the start. Undo trains schedule 2 again with step 101
back to normal."""
import argparse, json, math, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
import kansai
from kansai import lineage, optim
from kansai.verify import snapshot, snapshot_hash
from x1_train import BATCH, LM, T, V
from dl1_train import step as train_step

SEED, PEAK, SHARED, AFTER, EVERY = 7000, 0.004, 96, 32, 16
INIT = dict(model="MX1 dense", seed=SEED, optimizer="AdamW betas (0.9, 0.95) wd 0.1 clip 1.0")


def schedules():
    warm = [dict(lr=PEAK * k / SHARED, batch=k) for k in range(1, SHARED + 1)]
    tail = {"cosine": lambda j: PEAK * 0.5 * (1 + math.cos(math.pi * j / AFTER)), "linear": lambda j: PEAK * (1 - j / AFTER),
            "constant": lambda j: PEAK, "step": lambda j: PEAK * (0.1 if j > AFTER // 2 else 1.0)}
    return {name: warm + [dict(lr=f(j), batch=SHARED + j) for j in range(1, AFTER + 1)] for name, f in tail.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True); ap.add_argument("--store", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kansai.use_fixed_order(True)
    tokens = np.fromfile(a.tokens, np.uint16)
    canary = np.repeat(np.random.default_rng([SEED, 999]).integers(0, V, (1, T + 1)), BATCH, 0).astype(np.int64)

    def init():
        model = LM("dense", SEED)
        params = model.parameters()
        opt = optim.AdamW(params, lr=PEAK, betas=(0.9, 0.95), weight_decay=0.1)
        opt.model = model
        return params, opt

    def step(params, opt, spec, k):
        if spec.get("canary"):
            w = canary
        else:
            at = np.random.default_rng([SEED, spec["batch"]]).integers(0, len(tokens) - T - 1, BATCH)
            w = np.stack([tokens[i:i + T + 1] for i in at]).astype(np.int64)
        opt.lr = spec["lr"]
        train_step(opt.model, params, opt, w)

    def canary_loss(params, opt):
        with kansai.no_grad():
            return float(opt.model(canary[:, :-1].tolist()).reshape([BATCH * T, V]).cross_entropy_index(canary[:, 1:].reshape(-1)).tolist()[0])

    def alone(specs):
        params, opt = init()
        for k, s in enumerate(specs, 1):
            step(params, opt, s, k)
        return snapshot_hash(snapshot(params, opt))

    code = lineage.code_identity(__file__, os.path.join(HERE, "x1_train.py"), os.path.join(HERE, "dl1_train.py"))
    if os.path.exists(a.store):
        shutil.rmtree(a.store)
    store = lineage.Store(a.store)
    sch = schedules()
    out, t0 = dict(code=code), time.perf_counter()

    # (a, b) the sweep through the store, then each schedule alone
    sweep, work = {}, 0
    for name, specs in sch.items():
        _, _, rep = lineage.train(store, code, INIT, init, step, specs, every=EVERY)
        sweep[name] = rep
        work += rep["computed"] + rep["replayed_to_check"]
    out["sweep_seconds"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    alone_hash = {name: alone(specs) for name, specs in sch.items()}
    out["alone_seconds"] = time.perf_counter() - t1
    out["a_same_as_alone"] = {name: sweep[name]["state"] == alone_hash[name] for name in sch}
    out["b_work"] = dict(steps_of_work=work, steps_alone=sum(len(s) for s in sch.values()),
                         ratio=work / sum(len(s) for s in sch.values()), per_run={n: dict(computed=r["computed"], replayed=r["replayed_to_check"]) for n, r in sweep.items()})

    # (c) a forged checkpoint at step 96, met by a fifth schedule that shares those steps
    fifth = sch["linear"][:SHARED] + [dict(lr=PEAK * 0.5, batch=SHARED + j) for j in range(1, AFTER + 1)]
    addr = lineage.addresses(code, INIT, fifth)
    snap = store.load(addr[SHARED])
    snap["params"][0] = snap["params"][0].copy(); snap["params"][0].flat[0] += 1e-3
    store.save(addr[SHARED], snap, dict(store.meta(addr[SHARED]), state=snapshot_hash(snap)))
    _, _, rep = lineage.train(store, code, INIT, init, step, fifth, every=EVERY)
    _, _, rep2 = lineage.train(store, code, INIT, init, step, fifth, every=EVERY)
    out["c_forged"] = dict(refused=[r["step"] for r in rep["refused"]], started_from=rep["started_from"],
                           same_as_alone=rep["state"] == alone(fifth), replaced=not rep2["refused"] and rep2["started_from"] == len(fifth))

    # (d) bisect a poisoned step; (e) undo it
    poisoned = [dict(s) for s in sch["linear"]]
    poisoned[100] = dict(poisoned[100], canary=True, lr=0.02)
    lineage.train(store, code, INIT, init, step, poisoned, every=EVERY)
    start = canary_loss(*init())
    t2 = time.perf_counter()
    k, brep = lineage.bisect(store, code, INIT, init, step, poisoned, lambda p, o: canary_loss(p, o) < start - 0.2, every=EVERY)
    out["d_bisect"] = dict(found=k, poisoned_step=101, probes=brep["probes"], replayed=brep["replayed"], seconds=time.perf_counter() - t2,
                           canary_loss_start=start)
    _, _, urep = lineage.train(store, code, INIT, init, step, sch["linear"], every=EVERY)
    out["e_undo"] = dict(same_as_clean_alone=urep["state"] == alone_hash["linear"], computed=urep["computed"],
                         replayed=urep["replayed_to_check"], started_from=urep["started_from"])
    bars = dict(a=all(out["a_same_as_alone"].values()), b=out["b_work"]["ratio"] <= 0.6,
                c=out["c_forged"]["refused"] == [SHARED] and out["c_forged"]["same_as_alone"] and out["c_forged"]["replaced"],
                d=k == 101, e=out["e_undo"]["same_as_clean_alone"])
    out.update(bars=bars, verdict="PASS" if all(bars.values()) else "FAIL", seconds=time.perf_counter() - t0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
