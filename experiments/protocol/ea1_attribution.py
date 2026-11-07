"""EA1 (KANSAI_PROTOCOL.md): which of Kimi K2's experts does one token of its answer depend on? Exact knockouts.
    python ea1_attribution.py --gguf F --witness DIR/honest --calls 1 9 13 --out results/ea1/ea1.json
From VR1's honest receipt and witness: for each decode call C, recompute that one token from MoE layer l to the last
layer with one of its 8 picked experts at layer l knocked out (its output replaced by zeros, the router's weights left
as they were), for every MoE layer l and every picked expert, and record the change in the log-probability of the
token that followed (llama.cpp's) and the KL from the unchanged distribution. Every recompute with nothing knocked out
must give the receipt's logits bit for bit, so each difference is the knockout's own and not noise."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint
from vr1_run import read


def main(a):
    from kansai import _core as core
    from kansai.llm import receipt as R
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    receipt, witness = read(a.witness)
    core.set_packed_int8_activations(receipt["int8_activations"])
    cfg, layers = model.cfg, model.layers
    moe = [li for li, L in enumerate(layers) if L.moe is not None]
    out = dict(calls={}, control_identical=[])
    t0 = time.time()
    for c in a.calls:
        call = receipt["calls"][c]
        pos, nxt = call["pos"], receipt["calls"][c + 1]["ids"][0] if c + 1 < len(receipt["calls"]) else None
        cache = model.new_cache(pos + 2)
        for c2 in range(c):                                  # every layer's rows from the earlier calls, checked
            w2, s2, p2 = witness[c2]["steps"], receipt["calls"][c2]["steps"], receipt["calls"][c2]["pos"]
            for li in range(len(layers)):
                cache.k[li].slice_assign_(2, p2, R._verified(*w2[li]["k"], s2[li]["k"], f"call {c2} layer {li} keys"))
                cache.v[li].slice_assign_(2, p2, R._verified(*w2[li]["v"], s2[li]["v"], f"call {c2} layer {li} values"))

        def logits_from(l, knock=None):
            x = R._layer_input(model, receipt, witness, c, l)
            for li in range(l, len(layers)):
                if knock is not None and li == l:
                    D = cfg.hidden_size
                    layers[li].moe.remote = lambda by_expert, h: ({knock: (lambda n=len(by_expert[knock][0]): core.zeros([n, D]))}
                                                                  if knock in by_expert else {})
                try:
                    x = model.forward_layer(li, x, cache, pos)
                finally:
                    layers[li].moe and setattr(layers[li].moe, "remote", None)
            return np.frombuffer(model.lm_head.matmul(x.slice(1, x.shape[1] - 1, x.shape[1]).rms_norm(model.final_norm, cfg.rms_norm_eps)).tobytes(), np.float32).astype(np.float64)

        base = logits_from(moe[0])
        same = R._h(base.astype(np.float32).tobytes()) == call["logits"]
        out["control_identical"].append(dict(call=c, identical=bool(same)))
        lp = base - base.max(); lp -= np.log(np.exp(lp).sum()); p = np.exp(lp)
        target = nxt if nxt is not None else int(base.argmax())
        rows = []
        for l in moe:
            for e in sorted(witness[c]["steps"][l]["by_expert"]):
                guard()
                k = logits_from(l, e)
                lq = k - k.max(); lq -= np.log(np.exp(lq).sum())
                weight = witness[c]["steps"][l]["by_expert"][e][1][0]
                rows.append(dict(layer=l, expert=int(e), router_weight=float(weight), dlogp=float(lq[target] - lp[target]),
                                 kl=float((p * (lp - lq)).sum()), top_changed=bool(int(k.argmax()) != int(base.argmax()))))
        rows.sort(key=lambda r: r["dlogp"])
        tot = sum(abs(r["dlogp"]) for r in rows)
        top10 = sum(abs(r["dlogp"]) for r in sorted(rows, key=lambda r: -abs(r["dlogp"]))[:10])
        out["calls"][c] = dict(target=int(target), logp=float(lp[target]), knockouts=len(rows), rows=rows,
                               top10_share=top10 / tot if tot else None, top_changed=sum(r["top_changed"] for r in rows),
                               corr_weight_effect=float(np.corrcoef([r["router_weight"] for r in rows], [abs(r["dlogp"]) for r in rows])[0, 1]))
        print(f"call {c}: control identical {same}; {len(rows)} knockouts; log p {lp[target]:.4f}; most harmful "
              f"{[(r['layer'], r['expert'], round(r['dlogp'], 4)) for r in rows[:5]]}; top 10 share {out['calls'][c]['top10_share']:.3f}; "
              f"{time.time() - t0:.0f}s", flush=True)
    st.detach()
    out["peak_footprint"] = footprint()[1]
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--witness", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--calls", type=int, nargs="+", default=[1, 9, 13])
    main(ap.parse_args())
