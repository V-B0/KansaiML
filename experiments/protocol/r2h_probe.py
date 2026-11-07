"""R2h, a diagnostic and not a result: where a K2 token's time goes in Kansai, and what each speed-up could buy.
    python r2h_probe.py io    --gguf F --out results/r2h/io.json            cold reads of a token's experts: threads x piece x barrier
    python r2h_probe.py trace --gguf F --ref results/r2/reference.json --out results/r2h/trace.json [--pin]
    python r2h_probe.py sim   --trace results/r2h/trace.json --io results/r2h/io.json --out results/r2h/sim.json
The trace runs R2's normal mode on its 3 prompts with llama.cpp's tokens fed back, as R2's step 3 does, and records every
MoE layer's picks (prompt and decode), the next layer's router applied to this layer's input, and each token's time,
reads, hits and major page faults. --pin locks the always-read tensors in RAM first. sim replays the picks offline."""
import argparse, collections, json, os, resource, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
from r2_run import all_cold, guard, load
from r2a_run import footprint

R_INTERNAL = 3.2e9      # the internal disk's sustained read speed (DEVLOG, R2's read-ahead runs)


def pieces(ranges, piece):
    return [(f, off + i, min(piece, n - i)) for f, off, n in ranges for i in range(0, n, piece)]


def io(a):
    """Cold reads of 8 distinct experts per MoE layer (a token's worth), 3 passes per setting, fresh experts each pass."""
    guard()
    model, st = load(a.gguf, 8)
    k = model.cfg.num_experts_per_tok
    all_cold(model, st)
    settings = [(t, p, b) for t in (4, 8, 16) for p in (8 << 20, 2 << 20) for b in ("layer", "token")]
    out, base = [], 0
    for threads, piece, barrier in settings:
        pool, speeds = ThreadPoolExecutor(threads), []
        for _ in range(3):
            guard()
            per_layer = {li: pieces([r for e in range(base, base + k) for r in st.expert_ranges(li, e % model.cfg.num_experts)], piece) for li in st.lru}
            base += k
            n = sum(r[2] for rs in per_layer.values() for r in rs)
            t0 = time.perf_counter()
            if barrier == "layer":
                for rs in per_layer.values():
                    list(pool.map(lambda r: r[0].prefetch(r[1], r[2]), rs))
            else:
                list(pool.map(lambda r: r[0].prefetch(r[1], r[2]), [r for rs in per_layer.values() for r in rs]))
            speeds.append(n / (time.perf_counter() - t0))
            for rs in per_layer.values():
                st.evict(rs)
        pool.shutdown()
        out.append(dict(threads=threads, piece=piece, barrier=barrier, speeds=speeds, mean=statistics.mean(speeds)))
        print(f"{threads:2d} threads, {piece >> 20} MiB pieces, {barrier:5s} barrier: {statistics.mean(speeds) / 1e9:.3f} GB/s "
              f"({', '.join(f'{s / 1e9:.3f}' for s in speeds)})", flush=True)
    st.detach()
    json.dump(dict(settings=out, bytes_per_token=n), open(a.out, "w"), indent=1)


def trace(a):
    from kansai import _core as core
    guard()
    model, st = load(a.gguf, a.slots)
    moe = [li for li, L in enumerate(model.layers) if L.moe is not None]
    nxt = dict(zip(moe, moe[1:]))
    orig = {li: model.layers[li].moe.picks for li in moe}
    call, pred = {}, {}                          # this forward's picks per layer, in the order on_experts sees them;
    for li in moe:                               # and each layer's picks as the layer before it predicted them
        def picks(h, top, li=li):
            r = orig[li](h, top)
            call[li] = list(dict.fromkeys(e for row in r for e, _ in row))
            if h.shape[0] == 1 and li in nxt:
                pred[nxt[li]] = [e for e, _ in orig[nxt[li]](h, top)[0]]
            return r
        model.layers[li].moe.picks = picks
    expert_bytes = {li: sum(r[2] for r in st.expert_ranges(li, 0)) for li in moe}
    all_cold(model, st)
    t0 = time.perf_counter(); st.warm(); warm_s = time.perf_counter() - t0
    locked = st.pin() if a.pin else 0
    print(f"warm {warm_s:.1f}s, pinned {locked / 1e9:.2f} GB, footprint {footprint()[0] / 2**30:.2f} GiB", flush=True)
    core.set_packed_int8_activations(True)
    ref, prompts = json.load(open(a.ref))["prompts"], []
    for pi, r in enumerate(ref):
        ids, n = r["prompt_ids"], min(a.tokens, len(r["tokens"]))
        c = model.new_cache(len(ids) + n + 1)
        call.clear(); model.forward(ids, c)
        steps = [dict(kind="prompt", picks=dict(call))]
        for t in r["tokens"][:n - 1]:
            guard()
            r0, e0, h0, m0, f0 = st.read_seconds, st.evict_seconds, st.hits, st.misses, resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            call.clear(); pred.clear(); t1 = time.perf_counter()
            model.forward([t], c)
            steps.append(dict(kind="decode", wall=time.perf_counter() - t1, read=st.read_seconds - r0, evict=st.evict_seconds - e0,
                              hits=st.hits - h0, misses=st.misses - m0, majflt=resource.getrusage(resource.RUSAGE_SELF).ru_majflt - f0,
                              picks=dict(call), pred=dict(pred)))
        d = [s for s in steps if s["kind"] == "decode"]
        print(f"prompt {pi}: {statistics.mean(s['wall'] for s in d):.2f} s/token, other {statistics.mean(s['wall'] - s['read'] - s['evict'] for s in d):.2f} s, "
              f"{statistics.mean(s['majflt'] for s in d):.0f} major faults/token, hit rate {sum(s['hits'] for s in d) / sum(s['hits'] + s['misses'] for s in d):.3f}", flush=True)
        prompts.append(steps)
    st.detach()
    json.dump(dict(slots=a.slots, pinned=locked, warm_seconds=warm_s, experts=model.cfg.num_experts, top=model.cfg.num_experts_per_tok,
                   expert_bytes=expert_bytes, prompts=prompts, peak_footprint=footprint()[1]), open(a.out, "w"))


def replay(prompts, layers, keep):
    """Hits and misses per decode token under a per-layer cache. keep(li) gives a policy object with use(needed) -> misses."""
    caches, rows = {li: keep(li) for li in layers}, []
    for steps in prompts:
        for s in steps:
            miss = {li: caches[li].use(s["picks"][li]) for li in layers}
            if s["kind"] == "decode":
                rows.append(miss)
    return rows


class LRU:
    """WeightStream's policy: mark what this call needs as most recent, then drop the oldest not needed past `slots`."""
    def __init__(self, slots):
        self.held, self.slots = collections.OrderedDict(), slots

    def use(self, needed):
        miss = []
        for e in needed:
            if e in self.held:
                self.held.move_to_end(e)
            else:
                self.held[e] = True
                miss.append(e)
        over = [e for e in self.held if e not in needed][:max(0, len(self.held) - self.slots)]
        for e in over:
            del self.held[e]
        return miss


class LFU(LRU):
    """Drop the least used past `slots` (ties: oldest), counts kept for every expert ever seen."""
    def __init__(self, slots):
        super().__init__(slots)
        self.count = collections.Counter()

    def use(self, needed):
        self.count.update(needed)
        miss = [e for e in needed if e not in self.held]
        for e in needed:
            self.held[e] = True
            self.held.move_to_end(e)
        order = list(self.held)
        for e in sorted((e for e in order if e not in needed), key=lambda e: (self.count[e], order.index(e)))[:max(0, len(order) - self.slots)]:
            del self.held[e]                   # what this call needs is never dropped, as in WeightStream
        return miss


def sim(a):
    t, io_ = json.load(open(a.trace)), json.load(open(a.io))
    for s in (s for steps in t["prompts"] for s in steps):                 # JSON made the layer keys strings
        s["picks"] = {int(k): v for k, v in s["picks"].items()}
        s["pred"] = {int(k): v for k, v in s.get("pred", {}).items()}
    eb = {int(k): v for k, v in t["expert_bytes"].items()}
    layers = sorted(eb)
    dec = [s for steps in t["prompts"] for s in steps if s["kind"] == "decode"]
    Tc = statistics.mean(s["wall"] - s["read"] - s["evict"] for s in dec)
    measured_h = sum(s["hits"] for s in dec) / sum(s["hits"] + s["misses"] for s in dec)
    base = next(x["mean"] for x in io_["settings"] if (x["threads"], x["piece"], x["barrier"]) == (4, 8 << 20, "layer"))
    best = max(io_["settings"], key=lambda x: x["mean"])
    per = t["top"] * len(layers)

    def cost(rows, R):
        return statistics.mean(sum(len(m[li]) * eb[li] for li in layers) for m in rows) / R

    out = dict(T_c=Tc, measured_hit=measured_h, R_now=base, R_best=best["mean"], best_io=best, policies=[])
    sizes = sorted({t["slots"], 8, 10, 12, 16, 24})          # the trace's own size first checks the replay against the run
    for name, keep in [(f"lru{n}", lambda li, n=n: LRU(n)) for n in sizes] + [(f"lfu{n}", lambda li, n=n: LFU(n)) for n in (8, 12)]:
        rows = replay(t["prompts"], layers, keep)
        h = 1 - statistics.mean(sum(len(m[li]) for li in layers) for m in rows) / per
        gb = statistics.mean(sum(len(m[li]) * eb[li] for li in layers) for m in rows) / 1e9
        out["policies"].append(dict(policy=name, hit=h, gb_read_per_token=gb, s_now=Tc + cost(rows, base), s_best_io=Tc + cost(rows, best["mean"]),
                                    s_best_io_overlapped=max(Tc, cost(rows, best["mean"]))))
    # hot experts on the internal disk: chosen from the other prompts' picks, each prompt judged on its own (held out)
    for gb in (10, 20, 30):
        ssd = []
        for hold in range(len(t["prompts"])):
            freq = collections.Counter((li, e) for pi, steps in enumerate(t["prompts"]) if pi != hold for s in steps for li in layers for e in s["picks"][li])
            hot, used = set(), 0
            for (li, e), _ in freq.most_common():
                if used + eb[li] > gb * 1e9:
                    break
                hot.add((li, e)); used += eb[li]
            rows = replay([t["prompts"][hold]], layers, lambda li: LRU(8))
            ssd += [(sum(len([e for e in m[li] if (li, e) not in hot]) * eb[li] for li in layers), sum(len([e for e in m[li] if (li, e) in hot]) * eb[li] for li in layers)) for m in rows]
        s = statistics.mean(x / best["mean"] + y / R_INTERNAL for x, y in ssd)
        out["policies"].append(dict(policy=f"lru8+internal{gb}GB", share_internal=sum(y for _, y in ssd) / sum(x + y for x, y in ssd), s_best_io=Tc + s))
    pred = [len(set(p) & set(s["picks"][li])) / t["top"] for s in dec for li, p in s["pred"].items()]
    out["next_layer_prediction"] = dict(mean_overlap=statistics.mean(pred), share_all_right=sum(p == 1 for p in pred) / len(pred))
    print(f"T_c {Tc:.2f} s, measured hit rate {measured_h:.3f}, R now {base / 1e9:.3f} GB/s, best {best['mean'] / 1e9:.3f} "
          f"({best['threads']} threads, {best['piece'] >> 20} MiB, {best['barrier']} barrier)")
    for p in out["policies"]:
        print("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in p.items()))
    print(f"next layer's router on this layer's input: {out['next_layer_prediction']['mean_overlap']:.3f} of the 8 right on average")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("io", "trace", "sim"))
    ap.add_argument("--gguf"); ap.add_argument("--ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--trace"); ap.add_argument("--io")
    ap.add_argument("--slots", type=int, default=8); ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--pin", action="store_true")
    a = ap.parse_args()
    dict(io=io, trace=trace, sim=sim)[a.cmd](a)
