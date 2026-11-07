"""FT1 (KANSAI_PROTOCOL.md): Kimi K2 fine-tuned on this laptop, automatically.
    python ft1_run.py replay --run RUN --out RUN_B --steps 12          a second run from RUN's frozen files, 12 steps
    python ft1_run.py check  --gguf K --run RUN --replay RUN_B --out results/ft1/ft1.json
The run itself is `python -m kansai.llm.finetune --model K --data DATA --out RUN`, with its own plan (once with
--stop-after 6, then again to resume). replay copies RUN's plan, windows and frozen layers' output into RUN_B and
trains its first steps uninterrupted. check (a fresh process) compares RUN's frozen output for training window 0 with
K2's own input of that layer in a one-call batch-invariant prefill of the window, compares RUN's step hashes with
RUN_B's, and runs test window 0 through K2's normal forward with and without the best adapters, plus a greedy
continuation of its first 64 tokens."""
import argparse, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint


def frozen(run):
    """The frozen layers' output for every window: training windows first, then held-out, then test."""
    side = json.load(open(os.path.join(run, "frozen.progress.json")))["in"]
    return np.load(os.path.join(run, "frozen." + "ab"[side] + ".npy"), mmap_mode="r")


def replay(a):
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.run):
        if f.startswith(("plan.json", "windows.npz", "frozen.")):
            shutil.copyfile(os.path.join(a.run, f), os.path.join(a.out, f))
    p = json.load(open(os.path.join(a.out, "plan.json")))
    from kansai.llm import finetune as FT
    FT.run(p["model"], p["data"], a.out, stop_after=a.steps)


def check(a):
    import kansai
    from kansai import _core as core
    from kansai.llm import finetune as FT
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(True)
    p = json.load(open(os.path.join(a.run, "plan.json")))
    z = np.load(os.path.join(a.run, "windows.npz"))
    train, held = z["train"], z["held"]
    S, first = p["window"], p["first"]
    out = {}
    # (a) the frozen layers' output against the model's own, for training window 0
    got = {}
    model.on_layer = lambda li, x, c, pos, n: got.setdefault(li, x.tobytes()) if li == first - 1 else None
    t0 = time.perf_counter()
    model.forward([int(t) for t in train[0, :S]], model.new_cache(S + 1), last_only=False)
    model.on_layer = None
    out["a_frozen_equals_model"] = dict(identical=np.ascontiguousarray(frozen(a.run)[0]).tobytes() == got[first - 1],
                                        seconds=time.perf_counter() - t0)
    # (c, d) step hashes: RUN (stopped and resumed) against RUN_B (uninterrupted)
    ha = json.load(open(os.path.join(a.run, "state.json")))["hashes"]
    hb = json.load(open(os.path.join(a.replay, "state.json")))["hashes"]
    n = len(hb)
    out["cd_replay"] = dict(steps_compared=n, identical=ha[:n] == hb, stopped_after=a.stopped_after)
    # (d) the best adapters in K2's normal forward (batch-invariant, int8), test window 0; and a greedy continuation
    def nll(logits, targets):
        x = np.frombuffer(logits.tobytes(), np.float32).reshape(len(targets), -1).astype(np.float64)
        x -= x.max(1, keepdims=True)
        return float(np.mean(np.log(np.exp(x).sum(1)) - x[np.arange(len(targets)), targets]))
    test = z["test"]
    ids, tg = [int(t) for t in test[0, :S]], test[0, 1:].astype(np.int64)

    def greedy(n=32, k=64):
        c, seq = model.new_cache(k + n + 1), [int(t) for t in test[0, :k]]
        lg, out_ids = model.forward(seq, c), []
        for _ in range(n):
            t = int(np.argmax(np.frombuffer(lg.tobytes(), np.float32)))
            out_ids.append(t)
            lg = model.forward([t], c)
        return out_ids
    before = nll(model.forward(ids, model.new_cache(S + 1), last_only=False), tg)
    g_before = greedy()
    FT.attach(model, os.path.join(a.run, "best"))
    after = nll(model.forward(ids, model.new_cache(S + 1), last_only=False), tg)
    g_after = greedy()
    FT.remove_adapters(model)
    st.detach()
    from kansai import llm
    tok = llm.load_tokenizer(a.gguf)
    summ = json.load(open(os.path.join(a.run, "summary.json")))
    out["d_in_normal_use"] = dict(test_window_0_before=before, test_window_0_after=after, lower_with_adapters=after < before,
                                  prompt=tok.decode([int(t) for t in test[0, :64]]), continuation_before=tok.decode(g_before),
                                  continuation_after=tok.decode(g_after), continuation_after_text_in_window=tok.decode([int(t) for t in test[0, 64:96]]))
    out["summary"] = summ
    out["peak_footprint"] = footprint()[1]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("replay", "check"))
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--gguf"); ap.add_argument("--replay"); ap.add_argument("--stopped-after", type=int, default=6)
    a = ap.parse_args()
    dict(replay=replay, check=check)[a.cmd](a)
