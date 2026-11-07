"""R2c's diagnostic (reported, not judged; written after the verdict): at each position where two engines pick different tokens, how close was the choice?
Kansai's exact logits stand in for the float64 model, which they match to a KL of about 4e-12.   python r2c_diag.py"""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "r2c"); LOGITS = os.path.expanduser("~/KansaiData/r2c")
ref = json.load(open(os.path.join(OUT, "reference.json")))["prompts"]


def dist(x):
    x = x - x.max()
    e = np.exp(x.astype(np.float64))
    return e / e.sum()


out = []
for pi, r in enumerate(ref):
    ex, i8 = [np.load(os.path.join(LOGITS, f"kansai_{m}_{pi}.npy")) for m in ("exact", "int8")]
    for i, t in enumerate(r["tokens"]):
        pe, pi8 = dist(ex[i]), dist(i8[i])
        a, b = int(pe.argmax()), int(pi8.argmax())
        if a == t and b == t:
            continue
        top = dict(r["top"][i] and [(k, math.exp(v)) for k, v in r["top"][i]])
        two = np.argsort(-pe)[:2].tolist()
        row = dict(prompt=pi, position=i, llama_token=t, exact_token=a, int8_token=b, exact_top2=[pe[two[0]], pe[two[1]]], exact_margin=float(pe[two[0]] - pe[two[1]]),
                   int8_on_those=[float(pi8[two[0]]), float(pi8[two[1]])], llama_on_those=[top.get(two[0], 0.0), top.get(two[1], 0.0)])
        row["exact_top2"] = [float(x) for x in row["exact_top2"]]
        out.append(row)
        print(f"prompt {pi}, token {i}: llama {t}, exact {a}, int8 {b}; exact {row['exact_top2'][0]:.4f} / {row['exact_top2'][1]:.4f} (margin {row['exact_margin']:.4f}); int8 {row['int8_on_those'][0]:.4f} / {row['int8_on_those'][1]:.4f}; llama {row['llama_on_those'][0]:.4f} / {row['llama_on_those'][1]:.4f}")
json.dump(out, open(os.path.join(OUT, "diag.json"), "w"), indent=1)
m = [r["exact_margin"] for r in out]
print(f"{len(out)} positions of {64 * len(ref)}; exact margin median {np.median(m):.4f}, largest {max(m):.4f}")
print("llama disagrees with exact:", sum(r["llama_token"] != r["exact_token"] for r in out), "; int8 disagrees with exact:", sum(r["int8_token"] != r["exact_token"] for r in out), "; int8 disagrees with llama:", sum(r["int8_token"] != r["llama_token"] for r in out))
