"""R2a's diagnostic (reported, not judged; written after the verdict): at each place Kansai and llama.cpp disagreed, how close was the
choice? And are Kansai's exact activations nearer the reference than its int8 ones, which is what llama.cpp also uses?
    python r2a_diag.py --gguf F --ref results/r2a/reference.json"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai import _core as core
from kansai import llm

ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True)
a = ap.parse_args()
model = llm.load(a.gguf); tok = llm.load_tokenizer(a.gguf)
ref = json.load(open(a.ref))["prompts"]
OUT = {}


def walk(r, limit):
    c = model.new_cache(len(r["prompt_ids"]) + 66)
    lg = model.forward(r["prompt_ids"], c)
    rows = []
    for i, (t, top) in enumerate(zip(r["tokens"][:limit], r["top"][:limit])):
        q = lg.tolist(); m = max(q); ex = [math.exp(x - m) for x in q]; z = sum(ex)
        p = {k: math.exp(v) for k, v in top}
        s_p = sum(p.values()); s_q = sum(ex[k] for k in p) / z
        kl = sum(v * math.log(v / max(ex[k] / z, 1e-30)) for k, v in p.items() if v > 0)
        if 1 - s_p > 1e-9:
            kl += (1 - s_p) * math.log((1 - s_p) / max(1 - s_q, 1e-30))
        rows.append(dict(i=i, kl=kl, ref=t, mine=q.index(m), p_ref_top=max(p.values()), p_mine_top=ex[q.index(m)] / z, ref_on_mine=p.get(q.index(m)), mine_on_ref=ex[t] / z))
        if i + 1 < limit:
            lg = model.forward([t], c)
    return rows


for ip, limit in ((0, 17), (2, 50)):
    r = ref[ip]
    for mode, on in (("int8", True), ("exact", False)):
        core.set_packed_int8_activations(on)
        t0 = time.time(); rows = walk(r, limit)
        core.set_packed_int8_activations(True)
        diff = [x for x in rows if x["mine"] != x["ref"]]
        print(f"prompt {ip}, {mode}: mean KL {sum(x['kl'] for x in rows) / len(rows):.5f}, max {max(x['kl'] for x in rows):.4f}; {len(rows)} tokens, {time.time() - t0:.0f}s", flush=True)
        for x in diff:
            print(f"  position {x['i']}: llama.cpp chose {tok.decode([x['ref']])!r} (p {x['p_ref_top']:.4f}; it gave Kansai's choice {x['ref_on_mine']}); Kansai chose {tok.decode([x['mine']])!r} (p {x['p_mine_top']:.4f}; it gave llama.cpp's choice {x['mine_on_ref']:.4f})", flush=True)
        OUT[f"{ip}_{mode}"] = rows
json.dump(OUT, open(os.path.join(HERE, "results", "r2a", "diag.json"), "w"), indent=1)
