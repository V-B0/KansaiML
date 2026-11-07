"""Automatic fine-tuning (llm.finetune) on the tiny K2 fixture: the frozen layers' output equals the model's own at that
layer; the adapters' gradients match finite differences; training lowers the loss; two runs give the same bits at every
step; a run stopped and rerun ends where an uninterrupted run ends, bit for bit; saved adapters load for generation."""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import numpy as np
from _k2_fixture import build_k2
import kansai
from kansai import _core as core
from kansai import llm
from kansai.llm import finetune as FT
from kansai.diloco import put

np.seterr(all="ignore")


class Bytes:
    """A stand-in tokenizer: one id per byte, folded into the fixture's vocabulary."""
    eos_id = 1

    def __init__(self, V):
        self.V = V

    def encode(self, text, add_special_tokens=False):
        return [2 + b % (self.V - 2) for b in text.encode()]


S = 16
with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    data = os.path.join(tmp, "notes.md")
    rng = np.random.default_rng(3)
    with open(data, "w") as f:                       # documents with a pattern a small model can pick up
        for d in range(40):
            words = ["kansai", "exact", "bits", "replay", "expert", "layer"]
            f.write(f"## note {d}\n" + " ".join(words[(d + i) % 6] for i in range(30)) + "\n")
    model = llm.load(path)
    tok = Bytes(model.cfg.vocab_size)
    common = dict(window=S, held_percent=15, max_train_tokens=S * 24, max_held_tokens=S * 4, steps=12, top=2,
                  test_percent=15, max_test_tokens=S * 4,
                  tokenizer=tok, plan_overrides=dict(eval_every=4, ckpt_every=3, patience=10, lr=2e-2, warmup=2))

    # the frozen part: the input of the first adapted layer, as the model computes it in a one-call prefill
    kansai.use_batch_invariant(True)
    core.set_packed_int8_activations(True)
    train, held = FT.windows(tok, FT.documents([data]), S, 15, S * 24, S * 4, 1)
    first = len(model.layers) - 2
    states = FT.frozen_prefix(model, None, train, first, os.path.join(tmp, "fz"), print)
    for w in (0, len(train) - 1):
        got = {}
        model.on_layer = lambda li, x, c, pos, n: got.setdefault(li, x.tobytes())
        model.forward([int(t) for t in train[w, :S]], model.new_cache(S + 1), last_only=False)
        model.on_layer = None
        assert np.ascontiguousarray(states[w]).tobytes() == got[first - 1], f"window {w}: frozen output differs"
    print(f"frozen layers' output equals the model's own at layer {first}: OK")

    # gradients of the adapters against central differences (B made non-zero first, so A has a gradient), in the
    # mode the trained layers run in
    FT.train_mode()
    ad = FT.add_adapters(model, [first, first + 1], r=4, alpha=8, seed=5)
    g_rng = np.random.default_rng(9)
    for a in ad.values():
        put([a.B], [g_rng.normal(0, 0.05, list(a.B.shape)).astype(np.float32)])
    layers = [first, first + 1]
    loss = FT.window_loss(model, layers, states[0], train[0, 1:])
    loss.backward()
    worst = 0.0
    for name in ad:                                  # every adapter, at its largest gradient entry
        for which in ("A", "B"):
            t = getattr(ad[name], which)
            g = np.frombuffer(t.grad.tobytes(), np.float32).reshape(list(t.shape))
            base = FT._np(t)
            i = np.unravel_index(int(np.argmax(np.abs(g))), g.shape)
            errs = []
            for eps in (1e-2, 3e-3):                 # curvature at the larger step, float32 noise at the smaller
                vals = []
                for sgn in (1, -1):
                    b2 = base.copy(); b2[i] += sgn * eps
                    put([t], [b2])
                    with kansai.no_grad():
                        vals.append(float(FT.window_loss(model, layers, states[0], train[0, 1:]).tolist()[0]))
                fd = (vals[0] - vals[1]) / (2 * eps)
                errs.append(abs(fd - g[i]) / max(abs(fd), 1e-2))   # float32 loss resolves about 5e-5 per unit
            put([t], [base])
            worst = max(worst, min(errs))
    assert worst < 0.02, worst
    # held storage stays flat across training steps (a reference cycle in causal_softmax once kept every step's graph)
    import gc
    for t in ad.values():
        t.A.zero_grad(); t.B.zero_grad()
    held = []
    for _ in range(4):
        loss = FT.window_loss(model, layers, states[0], train[0, 1:])
        loss.backward()
        del loss
        for t in ad.values():
            t.A.zero_grad(); t.B.zero_grad()
        gc.collect()
        held.append(core.storage_bytes()[0])
    assert held[1] == held[2] == held[3], held
    FT.remove_adapters(model)
    print(f"adapter gradients match central differences in the trained layers' mode (worst relative error {worst:.4f}); "
          f"held storage flat across steps: OK")

    # a run, a second run, and a run stopped after step 5 and rerun
    a = FT.run(path, [data], os.path.join(tmp, "a"), model=model, **common)
    b = FT.run(path, [data], os.path.join(tmp, "b"), model=model, **common)
    ha = json.load(open(os.path.join(tmp, "a", "state.json")))["hashes"]
    hb = json.load(open(os.path.join(tmp, "b", "state.json")))["hashes"]
    assert ha == hb and len(ha) == 12, "two runs differ"
    FT.run(path, [data], os.path.join(tmp, "c"), model=model, stop_after=5, **common)
    c = FT.run(path, [data], os.path.join(tmp, "c"), model=model, **common)
    hc = json.load(open(os.path.join(tmp, "c", "state.json")))["hashes"]
    assert hc == ha and c["last_hash"] == a["last_hash"], "a resumed run differs from an uninterrupted one"
    losses = [l for _, l in json.load(open(os.path.join(tmp, "a", "state.json")))["train_losses"]]
    assert np.mean(losses[-3:]) < np.mean(losses[:3]), losses
    assert a["best_held_loss"] < a["baseline_held_loss"], a
    assert "test_after" in a and a["test_after"] < a["test_before"], a
    print(f"training: loss {np.mean(losses[:3]):.3f} -> {np.mean(losses[-3:]):.3f}, held-out {a['baseline_held_loss']:.4f} -> "
          f"{a['best_held_loss']:.4f}, test {a['test_before']:.4f} -> {a['test_after']:.4f}; two runs and a stopped-and-rerun run give the same bits at all 12 steps: OK")

    # saved adapters, loaded into the model, give the training path's held-out loss through the training path, and
    # change the model's own generation logits
    hz = np.load(os.path.join(tmp, "a", "windows.npz"))["held"]
    side = json.load(open(os.path.join(tmp, "a", "frozen.progress.json")))["in"]
    n_train = len(np.load(os.path.join(tmp, "a", "windows.npz"))["train"])
    hs = np.load(os.path.join(tmp, "a", "frozen." + "ab"[side] + ".npy"))[n_train:n_train + len(hz)]
    plain = model.forward([int(t) for t in hz[0, :S]], model.new_cache(S + 1)).tobytes()
    FT.attach(model, os.path.join(tmp, "a", "best"))
    FT.train_mode()
    with kansai.no_grad():
        e = np.mean([float(FT.window_loss(model, layers, hs[w], hz[w, 1:]).tolist()[0]) for w in range(len(hz))])
    core.set_packed_int8_activations(True)
    tuned = model.forward([int(t) for t in hz[0, :S]], model.new_cache(S + 1)).tobytes()
    FT.remove_adapters(model)
    assert abs(e - a["best_held_loss"]) < 1e-6, (e, a["best_held_loss"])
    assert tuned != plain and model.forward([int(t) for t in hz[0, :S]], model.new_cache(S + 1)).tobytes() == plain
    print("saved adapters load back, give the best held-out loss again, and change generation until removed: OK")
    kansai.use_batch_invariant(False)
    kansai.use_fixed_order(False)
