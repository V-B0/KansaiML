"""R2b's diagnostic (reported, not judged; written after part (b) missed its bar): where does llama.cpp differ from the
float64 model? The same weights stored as plain float32 leave llama.cpp no activation rounding to do, so what remains is the
architecture, plus rounding where the router nearly ties. On the quantized file, a float64 model with llama.cpp's activation
rounding added at every packed product shows how much of the gap that rounding explains.
    python r2b_diag.py --dir D --out results/r2b/diag.json"""
import argparse, json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import numpy as np
import _k2_fixture as F
from _k2_fixture import SIZE, build_k2, k2_forward

SERVER = "/Applications/Ollama.app/Contents/Resources/llama-server"
N, PORT = 64, 49780
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
np.seterr(all="ignore")
V = SIZE["V"]


def post(route, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{route}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


def llama_probs(path, seqs, log_path):
    log = open(log_path, "w")
    srv = subprocess.Popen([SERVER, "-m", path, "--device", "none", "-ngl", "0", "-t", "4", "-c", "256", "-np", "1", "--no-warmup", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
    try:
        for _ in range(120):
            if srv.poll() is not None:
                raise SystemExit(f"llama-server exited with {srv.returncode}; see {log_path}")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        out = []
        for sq in seqs:
            rows = []
            for t in range(1, N + 1):
                r = post("/completion", {"prompt": sq[:t], "n_predict": 1, "temperature": 0.0, "top_k": 1, "n_probs": V, "cache_prompt": False, "ignore_eos": True, "seed": 1})
                lp = np.full(V, -np.inf)
                for x in r["completion_probabilities"][0]["top_logprobs"]:
                    lp[x["id"]] = x["logprob"]
                rows.append(lp)
            out.append(np.array(rows))
        return out
    finally:
        srv.terminate(); srv.wait(30)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl(lp, lq):
    p = np.exp(lp)
    return np.where(p > 0, p * (lp - lq), 0.0).sum(-1)


def round_kq(x):
    """quantize_row_q8_K_ref: 256 activations per block, one float scale."""
    out = np.array(x, dtype=np.float64)
    for r in out:
        for b in range(0, r.size, 256):
            v = r[b:b + 256]
            big = v[np.abs(v).argmax()]
            if big:
                iscale = np.float32(-127.0) / np.float32(big)
                v[:] = np.minimum(127, np.rint(iscale * v.astype(np.float32))) / iscale
    return out


def round_q80(x):
    """quantize_row_q8_0_ref: 32 activations per block; the scale is stored as float16, after the codes were computed with it unrounded."""
    out = np.array(x, dtype=np.float64)
    for r in out:
        for b in range(0, r.size, 32):
            v = r[b:b + 32]
            d = np.float32(np.abs(v).max()) / np.float32(127)
            if d:
                v[:] = np.round(v.astype(np.float32) / d) * float(np.float16(d))
    return out


def act(x, name):
    return round_q80(x) if any(k in name for k in ("attn_kv_a_mqa", "attn_k_b", "attn_v_b")) else round_kq(x)


margins = []
pick = F.router_picks
def recording(p, bias, top, scale):
    c = np.sort(p + bias)[::-1]
    margins.append(float(c[top - 1] - c[top]))
    return pick(p, bias, top, scale)


rng = np.random.default_rng(1)
seqs = [[int(t) for t in rng.integers(4, V, N)] for _ in range(3)]
d = os.path.join(a.dir, "plain"); os.makedirs(d, exist_ok=True)
path, W = build_k2(d, plain=True)
got = llama_probs(path, seqs, a.out + ".plain.log")
res = dict(plain=[], quantized=[])
ROUTED = SIZE["L"] - 1
for sq, lg in zip(seqs, got):
    margins.clear(); F.router_picks = recording
    lr = log_softmax(k2_forward(W, sq))
    F.router_picks = pick
    m = np.array(margins).reshape(ROUTED, N).min(0)            # the closest call at each position, across the routed layers
    k = kl(lr, lg)
    worst = np.argsort(-k)[:5]
    near = k > 0.001
    res["plain"].append(dict(kl=float(k.mean()), median_kl=float(np.median(k)), max_kl=float(k.max()), same_top=float((lr.argmax(1) == lg.argmax(1)).mean()),
                             positions_over_0_001=int(near.sum()), worst=[dict(position=int(p), kl=float(k[p]), closest_router_margin=float(m[p])) for p in worst],
                             median_margin=float(np.median(m)), kl_without_those_positions=float(k[~near].mean())))
    print("plain:", json.dumps(res["plain"][-1]), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
res["ablations"] = {}
for name, c in (("one dense layer only", dict(SIZE, L=1)), ("two layers, every expert selected", dict(SIZE, L=2, TOP=SIZE["E"])), ("two layers, no selection bias", dict(SIZE, L=2, BIAS=0.0)), ("two layers, as designed", dict(SIZE, L=2)), ("three layers, as designed", SIZE)):
    vd = os.path.join(a.dir, "abl"); os.makedirs(vd, exist_ok=True)
    vp, VW = build_k2(vd, c=c, plain=True)
    vg = llama_probs(vp, seqs[:1], a.out + ".abl.log")[0]
    lr = log_softmax(k2_forward(VW, seqs[0], c=c))
    k = kl(lr, vg)
    res["ablations"][name] = dict(kl=float(k.mean()), median_kl=float(np.median(k)), max_kl=float(k.max()), same_top=float((lr.argmax(1) == vg.argmax(1)).mean()), by_position=[float(x) for x in k])
    print(f"{name}: KL {k.mean():.3e}, median {np.median(k):.3e}, max {k.max():.3e}, same top {res['ablations'][name]['same_top']:.3f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for f in os.listdir(vd):
        os.remove(os.path.join(vd, f))
qd = os.path.join(a.dir, "quantized"); os.makedirs(qd, exist_ok=True)
qpath, QW = build_k2(qd)
qgot = llama_probs(qpath, seqs, a.out + ".quantized.log")
for sq, lg in zip(seqs, qgot):
    lr = log_softmax(k2_forward(QW, sq))
    le = log_softmax(k2_forward(QW, sq, act=act))
    k_r, k_e = kl(lg, lr), kl(lg, le)
    res["quantized"].append(dict(kl_from_exact=float(k_r.mean()), kl_from_rounded=float(k_e.mean()), median_kl_from_exact=float(np.median(k_r)), median_kl_from_rounded=float(np.median(k_e)),
                                 same_top_exact=float((lr.argmax(1) == lg.argmax(1)).mean()), same_top_rounded=float((le.argmax(1) == lg.argmax(1)).mean())))
    print("quantized:", json.dumps(res["quantized"][-1]), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
