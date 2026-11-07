"""Q1: Kansai's quantizer against llama.cpp's on the same float input, tensor by tensor and block by block.
    python q1_compare.py --input F16.gguf --ours OUT.json [--llama NAME=QUANT.gguf ...] [--threads-check]
For every tensor that a llama.cpp output stored as Q4_K / Q5_K / Q6_K / Q8_0, Kansai quantizes the input's float
values (F16 or F32 there, widened exactly to float32) and compares, block by block, with each llama.cpp file; the
llama.cpp files are also compared with each other. Kansai's own bytes are hashed per tensor, so runs on different
machines, builds or thread counts can be checked against one another."""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
from kansai import _core as core
from kansai.llm import GGUFFile

FMT = {"Q4_K": ("gguf_q4_k", 256, 144), "Q5_K": ("gguf_q5_k", 256, 176), "Q6_K": ("gguf_q6_k", 256, 210), "Q8_0": ("gguf_q8_0", 32, 34)}


def raw(g, t):
    return t.file.read(t.offset, t.nbytes) if hasattr(t, "file") else g.read(t.name)


def floats(g, t):
    b = raw(g, t)
    if t.type_name == "F16":
        return np.frombuffer(b, np.float16).astype(np.float32)
    if t.type_name == "F32":
        return np.frombuffer(b, np.float32)
    raise SystemExit(f"{t.name}: input type {t.type_name} isn't float")


def blocks_differing(a, b, size):
    x = np.frombuffer(a, np.uint8).reshape(-1, size)
    y = np.frombuffer(b, np.uint8).reshape(-1, size)
    return int((x != y).any(1).sum()), x.shape[0]


def main(a):
    inp = GGUFFile(a.input)
    llama = {k: GGUFFile(v) for k, v in (s.split("=", 1) for s in a.llama)}
    ref = next(iter(llama.values())) if llama else None
    if ref:
        names = [n for n, t in ref.tensors.items() if t.type_name in FMT]
    else:                                                  # every float matrix whose rows fit the format's blocks
        names = [n for n, t in inp.tensors.items() if t.type_name in ("F16", "F32") and len(t.shape) >= 2 and t.shape[-1] % FMT[a.format][1] == 0]
    out = dict(input=a.input, threads=core.parallel_threads() if hasattr(core, "parallel_threads") else None, tensors={}, totals={})
    tot = {}
    t0 = time.time()
    for i, name in enumerate(names):
        tq = (ref.tensors if ref else inp.tensors)[name]
        fmt, blk, size = FMT[tq.type_name if ref else a.format]
        ti = inp.tensors[name]
        cols = ti.shape[-1]
        rows = int(np.prod(ti.shape[:-1]))
        ours = core.kquant_quantize(fmt, floats(inp, ti), rows, cols)
        rec = dict(type=tq.type_name if ref else a.format, rows=rows, cols=cols, sha256=hashlib.sha256(ours).hexdigest())
        for k, g in llama.items():
            theirs = raw(g, g.tensors[name])
            d, n = blocks_differing(ours, theirs, size)
            rec[f"kansai_vs_{k}"] = d
            tot.setdefault(f"kansai_vs_{k}", [0, 0]); tot[f"kansai_vs_{k}"][0] += d; tot[f"kansai_vs_{k}"][1] += n
        keys = list(llama)
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                d, n = blocks_differing(raw(llama[keys[x]], llama[keys[x]].tensors[name]), raw(llama[keys[y]], llama[keys[y]].tensors[name]), size)
                rec[f"{keys[x]}_vs_{keys[y]}"] = d
                tot.setdefault(f"{keys[x]}_vs_{keys[y]}", [0, 0]); tot[f"{keys[x]}_vs_{keys[y]}"][0] += d; tot[f"{keys[x]}_vs_{keys[y]}"][1] += n
        out["tensors"][name] = rec
        if i % 50 == 0 or i == len(names) - 1:
            print(f"{i + 1}/{len(names)} tensors, {time.time() - t0:.0f}s: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in tot.items()), flush=True)
    out["totals"] = {k: dict(blocks_differing=v[0], blocks=v[1]) for k, v in tot.items()}
    out["kansai_digest"] = hashlib.sha256("".join(out["tensors"][n]["sha256"] for n in names).encode()).hexdigest()
    print("kansai digest", out["kansai_digest"][:16], flush=True)
    json.dump(out, open(a.ours, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--ours", required=True)
    ap.add_argument("--llama", action="append", default=[], help="NAME=path of a llama.cpp output to compare with")
    ap.add_argument("--format", default="Q4_K", help="with no --llama: the format to quantize every quantizable tensor to")
    main(ap.parse_args())
