"""CR1 (KANSAI_PROTOCOL.md): one round of crowd training on machines that never see each other, every worker's work
checked by replaying a sample of its steps, the accepted work combined into a result one machine can reproduce bit for bit.

    python cr1_crowd.py prepare   --kit KIT --tokens T              once, by the coordinator: the round's start and data
    python cr1_crowd.py work      --kit KIT --worker W --out D [--lazy]      each worker: train, publish a claim
    python cr1_crowd.py challenge --kit KIT --claims D0 D1 .. --out C.json   after every claim is published: draw the checks
    python cr1_crowd.py reveal    --kit KIT --worker W --challenge C.json --out D [--lazy]   each worker: the states asked for
    python cr1_crowd.py combine   --kit KIT --claims D0 .. --reveals R0 .. --challenge C.json --out RESULT.json
    python cr1_crowd.py reference --kit KIT --out RESULT.json [--neon-workers]   the whole round, every role, on this machine

KIT holds pkg/ (the frozen Kansai package), scripts/ (VC1's model and training step) and round/ (tokens.u16 and
round.json, written by prepare). The start's 84 MB aren't shipped: each machine recomputes the start (`make_start`) and
must get round.json's `start_hash`.

The round. Every worker loads the published start (weights, Adam's moments and step count; its SHA-256 is `start_hash`
in round.json), trains `inner` steps on its own quarter of the tokens and publishes a claim: the hash of its state after
every step, its losses, and its final state. The model, the step and the mode are VC1's: MX1's dense model
(scripts/x1_train.py), DL1's step (scripts/dl1_train.py: cross-entropy, clipping to 1.0, AdamW), on the CPU with
fixed-order matrix products, the mode VC1 found bit-identical with SME and with NEON on the M4 Pro. Nothing but data in
fixed formats crosses between machines: npz arrays and JSON, never code.

The checks. Once every claim is published, `challenge` draws, for each worker, `sample` of its steps, from a hash of all
the claims, so no worker knows beforehand which steps will be checked. Each worker then reveals the state before each
drawn step (recomputed from the start; a worker can't change it without its hash changing). The coordinator accepts a
worker only if every revealed state has the claimed hash, every drawn step replayed on the coordinator's own machine
gives the claimed next hash, and the final state has the claimed final hash: refereed delegation (kansai.verify), one
step per check. A worker that skips f of its n steps escapes s checks with probability C(n-f, s) / C(n, s).

The cheat. A `--lazy` worker saves half its work by training every step on half its batch while claiming the whole: its
claim and its revealed states are self-consistent, but no step replays, so any check catches it.

The outcome. The accepted workers' final weights are averaged, in worker order, in float64, then rounded to float32 (one
outer step at learning rate 1, without momentum); the outcome is its SHA-256. CR1's bar is that the round run on
separate machines gives the same outcome hash as `reference` on the M4 Pro, with the lazy worker rejected and every
honest one accepted. An honest worker on a machine that computes different bits would fail its checks and be rejected,
and the outcome would differ: CR1 holds only if the machines agree bit for bit (VC1's bar B)."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKERS, INNER, SAMPLE, SEED, LR = 4, 16, 4, 20261105, 1e-3


def setup(kit):
    """the kit's own package and VC1's scripts, next to this file (run it from inside the kit), in VC1's exact mode"""
    pkg = os.path.join(HERE, "pkg")
    sys.path.insert(0, pkg)
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import kansai
    from kansai import _core as core
    if not os.path.abspath(kansai.__file__).startswith(pkg):
        raise SystemExit(f"imported {kansai.__file__}, not the kit's package in {pkg}")
    kansai.use_gpu(False)
    kansai.use_fixed_order(True)
    return kansai, core


class Trainer:
    def __init__(self):
        from kansai import optim
        from kansai.verify import restore, snapshot, snapshot_hash
        from x1_train import BATCH, LM, T
        from dl1_train import step
        self._restore, self._snapshot, self._hash, self._step = restore, snapshot, snapshot_hash, step
        self.T, self.BATCH = T, BATCH
        self.model = LM("dense", SEED)
        self.params = self.model.parameters()
        self.opt = optim.AdamW(self.params, lr=LR, betas=(0.9, 0.95), weight_decay=0.1)

    def state(self):
        return self._snapshot(self.params, self.opt)

    def load(self, snap):
        self._restore(self.params, self.opt, snap)

    def hash(self, snap=None):
        return self._hash(snap if snap is not None else self.state())

    def train(self, w):
        return self._step(self.model, self.params, self.opt, w).tolist()[0]

    def batch(self, tokens, worker, k, lazy=False):
        """worker's batch for step k (1-based): BATCH windows of T+1 tokens at offsets drawn from (SEED, worker, k) in
        its quarter of the tokens; lazy, only the first half of them. Worker -1 is the warm-up step's, from all tokens."""
        if worker < 0:
            lo, n = 0, len(tokens)
        else:
            n = len(tokens) // WORKERS
            lo = worker * n
        at = lo + np.random.default_rng([SEED, worker + 1, k]).integers(0, n - self.T - 1, self.BATCH)
        w = np.stack([tokens[i:i + self.T + 1] for i in at]).astype(np.int64)
        return w[: self.BATCH // 2] if lazy else w


def save(path, snap):
    arrays = {f"{part}_{i}": a for part in ("params", "m", "v") for i, a in enumerate(snap[part])}
    np.savez(path, t=np.array(snap["t"]), **arrays)


def load(path):
    z = np.load(path)
    n = sum(k.startswith("params_") for k in z.files)
    return dict(params=[z[f"params_{i}"] for i in range(n)], m=[z[f"m_{i}"] for i in range(n)],
                v=[z[f"v_{i}"] for i in range(n)], t=int(z["t"]))


def machine():
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    from kansai import _core as core
    return dict(cpu=sh("sysctl", "-n", "machdep.cpu.brand_string"), macos=sh("sw_vers", "-productVersion"),
                python=platform.python_version(), numpy=np.__version__,
                core_sha256=hashlib.sha256(open(core.__file__, "rb").read()).hexdigest(),
                sme=getattr(core, "fixed_sme", lambda: None)())


def spec_and_tokens(kit):
    spec = json.load(open(os.path.join(kit, "round.json")))
    tokens = np.fromfile(os.path.join(kit, "tokens.u16"), np.uint16)
    if hashlib.sha256(tokens.tobytes()).hexdigest() != spec["tokens_sha256"]:
        raise SystemExit("tokens.u16 isn't the round's data")
    return spec, tokens


def prepare(a):
    setup(a.kit)
    os.makedirs(a.kit, exist_ok=True)
    tokens = np.fromfile(a.tokens, np.uint16)
    tr, snap = make_start(tokens)   # one warm-up step, so the start has Adam moments, as a mid-run round would
    save(os.path.join(a.kit, "start.npz"), snap)
    tokens.tofile(os.path.join(a.kit, "tokens.u16"))
    spec = dict(test="CR1", workers=WORKERS, inner=INNER, sample=SAMPLE, seed=SEED, lr=LR, start_hash=tr.hash(snap),
                tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(), prepared_on=machine())
    json.dump(spec, open(os.path.join(a.kit, "round.json"), "w"), indent=1)
    print(json.dumps(dict(start_hash=spec["start_hash"])), flush=True)


def make_start(tokens):
    """the round's start: VC1's model at its seed after one warm-up step on a batch from all the tokens"""
    tr = Trainer()
    tr.train(tr.batch(tokens, -1, 0))
    return tr, tr.state()


def start_state(kit, spec, tokens):
    """the published start. The kit ships its hash, not its 84 MB: a machine without start.npz recomputes it and must
    get that hash, which is itself a check that this machine computes the same bits."""
    path = os.path.join(kit, "start.npz")
    if os.path.exists(path):
        snap = load(path)
    else:
        tr, snap = make_start(tokens)
        if tr.hash(snap) != spec["start_hash"]:
            raise SystemExit("this machine's start doesn't have the published start's hash")
        save(path, snap)
    return snap


def run_from_start(a, spec, tokens, until, keep=()):
    """this worker's steps 1..until from the published start; returns (hashes, losses, {k: state after step k} for k in keep)"""
    tr = Trainer()
    tr.load(start_state(a.kit, spec, tokens))
    hashes, losses, kept = [tr.hash()], [], {}
    if hashes[0] != spec["start_hash"]:
        raise SystemExit("this machine doesn't give the published start's hash")
    for k in range(1, until + 1):
        losses.append(tr.train(tr.batch(tokens, a.worker, k, lazy=a.lazy)))
        snap = tr.state()
        hashes.append(tr.hash(snap))
        if k in keep:
            kept[k] = snap
    return hashes, losses, kept


def work(a):
    setup(a.kit)
    spec, tokens = spec_and_tokens(a.kit)
    os.makedirs(a.out, exist_ok=True)
    hashes, losses, kept = run_from_start(a, spec, tokens, spec["inner"], keep=(spec["inner"],))
    save(os.path.join(a.out, "final.npz"), kept[spec["inner"]])
    claim = dict(test="CR1", worker=a.worker, hashes=hashes, losses=losses, machine=machine())
    json.dump(claim, open(os.path.join(a.out, "claim.json"), "w"), indent=1)
    print(json.dumps(dict(worker=a.worker, final=hashes[-1][:16], loss_first=losses[0], loss_last=losses[-1])), flush=True)


def draw(spec, claims):
    """for each worker, the steps checked: drawn from the hash of every claim, in worker order"""
    digest = hashlib.sha256(json.dumps([[c["worker"], c["hashes"]] for c in claims]).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    return {str(c["worker"]): sorted(int(k) for k in rng.choice(np.arange(1, spec["inner"] + 1), spec["sample"], replace=False))
            for c in claims}


def read_claims(dirs):
    claims = [json.load(open(os.path.join(d, "claim.json"))) for d in dirs]
    if sorted(c["worker"] for c in claims) != list(range(len(claims))):
        raise SystemExit("claims must come from workers 0..n-1, one each")
    return sorted(claims, key=lambda c: c["worker"])


def challenge(a):
    spec = json.load(open(os.path.join(a.kit, "round.json")))
    claims = read_claims(a.claims)
    out = dict(test="CR1", claims_sha256=hashlib.sha256(json.dumps([c["hashes"] for c in claims]).encode()).hexdigest(),
               checks=draw(spec, claims))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["checks"]), flush=True)


def reveal(a):
    setup(a.kit)
    spec, tokens = spec_and_tokens(a.kit)
    steps = json.load(open(a.challenge))["checks"][str(a.worker)]
    before = sorted({k - 1 for k in steps if k > 1})
    os.makedirs(a.out, exist_ok=True)
    _, _, kept = run_from_start(a, spec, tokens, max(before, default=0), keep=before)
    for k, snap in kept.items():
        save(os.path.join(a.out, f"state_{k}.npz"), snap)
    print(json.dumps(dict(worker=a.worker, revealed=before)), flush=True)


def combine(a):
    setup(a.kit)
    spec, tokens = spec_and_tokens(a.kit)
    claims = read_claims(a.claims)
    reveals = {json.load(open(os.path.join(d, "claim.json")))["worker"]: r for d, r in zip(a.claims, a.reveals)}
    ch = json.load(open(a.challenge))
    if ch["checks"] != draw(spec, claims):
        raise SystemExit("the challenge wasn't drawn from these claims")
    finals = {json.load(open(os.path.join(d, "claim.json")))["worker"]: os.path.join(d, "final.npz") for d in a.claims}
    tr = Trainer()
    report, accepted = [], []
    for c in claims:
        w, problems = c["worker"], []
        if c["hashes"][0] != spec["start_hash"]:
            problems.append("the claim doesn't start from the published start")
        for k in ch["checks"][str(w)]:
            before = start_state(a.kit, spec, tokens) if k == 1 else load(os.path.join(reveals[w], f"state_{k - 1}.npz"))
            if tr.hash(before) != c["hashes"][k - 1]:
                problems.append(dict(step=k, problem="the revealed state before this step doesn't have the claimed hash"))
                continue
            tr.load(before)
            tr.train(tr.batch(tokens, w, k))
            replayed = tr.hash()
            if replayed != c["hashes"][k]:
                problems.append(dict(step=k, problem="replay differs", claimed=c["hashes"][k], replayed=replayed))
        final = load(finals[w])
        if tr.hash(final) != c["hashes"][-1]:
            problems.append("the final state doesn't have the claimed final hash")
        ok = not problems
        report.append(dict(worker=w, machine=c["machine"], checked=ch["checks"][str(w)], accepted=ok, problems=problems,
                           loss_first=c["losses"][0], loss_last=c["losses"][-1]))
        if ok:
            accepted.append(final["params"])
    out = dict(test="CR1", start_hash=spec["start_hash"], claims_sha256=ch["claims_sha256"], workers=report,
               accepted=[r["worker"] for r in report if r["accepted"]], combined_on=machine())
    if accepted:
        h = hashlib.sha256(b"kansai-cr1-outcome\0")
        for i in range(len(accepted[0])):
            x = accepted[0][i].astype(np.float64)
            for arrs in accepted[1:]:
                x = x + arrs[i].astype(np.float64)
            x = (x / len(accepted)).astype(np.float32)
            h.update(f"{list(x.shape)}".encode())
            h.update(np.ascontiguousarray(x, "<f4").tobytes())
        out["outcome_hash"] = h.hexdigest()
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(accepted=out["accepted"], outcome=out.get("outcome_hash"))), flush=True)


def reference(a):
    """every role on this machine, each in its own process: honest workers 0..2, a lazy worker 3, then challenge,
    reveal and combine"""
    import tempfile
    tmp = a.tmp or tempfile.mkdtemp(prefix="cr1_ref_")
    me = [sys.executable, "-u", os.path.abspath(__file__)]
    lazy = lambda w: ["--lazy"] if w == WORKERS - 1 else []
    # --neon-workers (CR1's L2): the workers' and reveals' processes use the NEON kernel an M1 has, the coordinator SME
    wenv = dict(os.environ, KANSAI_FIXED_SME="0") if a.neon_workers else None
    claims = [os.path.join(tmp, f"claim_w{w}") for w in range(WORKERS)]
    reveals = [os.path.join(tmp, f"reveal_w{w}") for w in range(WORKERS)]
    ch = os.path.join(tmp, "challenge.json")
    for w in range(WORKERS):
        subprocess.run(me + ["work", "--kit", a.kit, "--worker", str(w), "--out", claims[w]] + lazy(w), check=True, env=wenv)
    subprocess.run(me + ["challenge", "--kit", a.kit, "--claims", *claims, "--out", ch], check=True)
    for w in range(WORKERS):
        subprocess.run(me + ["reveal", "--kit", a.kit, "--worker", str(w), "--challenge", ch, "--out", reveals[w]] + lazy(w),
                       check=True, env=wenv)
    subprocess.run(me + ["combine", "--kit", a.kit, "--claims", *claims, "--reveals", *reveals, "--challenge", ch,
                         "--out", a.out], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "work", "challenge", "reveal", "combine", "reference"])
    ap.add_argument("--kit", required=True, help="the round's directory (KIT/round)")
    ap.add_argument("--tokens")
    ap.add_argument("--worker", type=int)
    ap.add_argument("--lazy", action="store_true")
    ap.add_argument("--claims", nargs="*")
    ap.add_argument("--reveals", nargs="*")
    ap.add_argument("--challenge")
    ap.add_argument("--tmp")
    ap.add_argument("--neon-workers", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    globals()[a.command](a)


if __name__ == "__main__":
    main()
