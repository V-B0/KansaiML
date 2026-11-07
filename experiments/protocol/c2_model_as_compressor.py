"""C2 (KANSAI_PROTOCOL.md section 9.4): how many bits per byte does a language model need on text it did not train on,
compared with general-purpose compressors on the same bytes?

A language model is a compressor: its next-token probabilities drive an arithmetic coder, and the code length is the
cross-entropy. This script measures that cross-entropy (the ideal code length; no coder is run) in bits per byte of
text, for

  S         the size-S model of Gate 1(a)/C7 trained on half of WikiText-103 (PyTorch, from a saved state dict)
  tinyllama TinyLlama-1.1B (Kansai runtime, bf16)
  qwen15    Qwen2.5-1.5B (Kansai runtime, bf16)

against zlib -9, bzip2 -9 and xz -9e on exactly the bytes each model's windows cover. Windows are 512 tokens, scored
independently (the first token of each window is context only), so larger contexts would score lower still.

Two texts: the WikiText-103 test set (held out for S; the big models have very probably seen Wikipedia) and this
repository's DEVLOG.md (written after every model's training data was collected; out of domain for S).

    python c2_model_as_compressor.py --which s --work <C7 work dir> --data <wikitext103 dir>
    python c2_model_as_compressor.py --which tinyllama --model-path <dir> --data <wikitext103 dir>
"""
import argparse, bz2, json, lzma, math, os, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, HERE)
WINDOW = 512
WINDOWS = 40


def texts(data):
    wt = open(os.path.join(data, "wikitext-103-raw", "wiki.test.raw"), encoding="utf-8").read()
    dev = open(os.path.join(ROOT, "DEVLOG.md"), encoding="utf-8").read()
    return {"wikitext-103 test": wt[:400_000], "DEVLOG (unseen, technical prose)": dev[len(dev) // 3: len(dev) // 3 + 400_000]}


def classical(b):
    return {"zlib -9": len(zlib.compress(b, 9)), "bzip2 -9": len(bz2.compress(b, 9)),
            "xz -9e": len(lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))}


def score_s(a, text_map):
    import torch, torch.nn.functional as F
    from tokenizers import Tokenizer
    from gate1a_train import LM, SIZES, VOCAB
    dev = torch.device("mps")
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.work, "ref0.pt"), map_location=dev))
    model.eval()
    tok = Tokenizer.from_file(os.path.join(a.data, "tok8k.json"))
    nbytes = sum(p.numel() for p in model.parameters()) * 2
    res = {}
    for name, text in text_map.items():
        ids = tok.encode(text).ids
        n_win = min(WINDOWS, len(ids) // WINDOW)
        cov = ids[: n_win * WINDOW]
        total = 0.0
        with torch.no_grad():
            for w in range(n_win):
                x = torch.tensor([cov[w * WINDOW:(w + 1) * WINDOW]], device=dev)
                logits = model(x)[0, :-1]
                total += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        res[name] = (total, n_win * (WINDOW - 1), tok.decode(cov), len(cov))
    return nbytes, res


def score_kansai(a, text_map):
    from kansai import llm
    path = a.model_path
    model = llm.load_model(path, fmt="bf16", head_fmt="bf16")
    tok = llm.Tokenizer.from_pretrained(path)
    nbytes = model.num_parameters() * 2
    res = {}
    for name, text in text_map.items():
        ids = tok.encode(text)
        n_win = min(WINDOWS, len(ids) // WINDOW)
        cov = ids[: n_win * WINDOW]
        t0 = time.time()
        ppl, count = llm.perplexity(model, cov, WINDOW)
        res[name] = (math.log(ppl) * count, count, tok.decode(cov), len(cov))
        print(f"  {name}: {n_win} windows in {time.time() - t0:.0f}s", flush=True)
    return nbytes, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["s", "tinyllama", "qwen15"], required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--data", required=True, help="the wikitext103 directory (tok8k.json, wikitext-103-raw/)")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "c2"))
    a = ap.parse_args()
    text_map = texts(a.data)
    t0 = time.time()
    nbytes, res = score_s(a, text_map) if a.which == "s" else score_kansai(a, text_map)
    out = {"model": a.which, "model_bytes_16bit": nbytes, "window": WINDOW, "windows": WINDOWS, "texts": {}}
    print(f"\n{a.which}: model {nbytes / 1e6:.1f} MB at 16 bits")
    print(f"{'text':36} {'tokens':>7} {'bytes':>8} {'model bpb':>9} {'xz bpb':>7} {'bzip2':>7} {'zlib':>7} {'model vs xz':>12} {'break-even text':>16}")
    for name, (nll_nats, count, covered, ntok) in res.items():
        raw = covered.encode("utf-8")
        scored_bytes = len(raw) * count / max(1, ntok)       # bytes belonging to scored tokens (first token of a window is not scored)
        bpb = nll_nats / math.log(2) / scored_bytes
        cl = classical(raw)
        xz_bpb, bz_bpb, zl_bpb = (8 * cl[k] / len(raw) for k in ("xz -9e", "bzip2 -9", "zlib -9"))
        be = nbytes / (xz_bpb / 8 - bpb / 8) if xz_bpb > bpb else float("inf")
        out["texts"][name] = dict(tokens=ntok, bytes=len(raw), scored_tokens=count, model_bpb=bpb, xz_bpb=xz_bpb,
                                  bzip2_bpb=bz_bpb, zlib_bpb=zl_bpb, break_even_text_bytes=be)
        print(f"{name:36} {ntok:7d} {len(raw):8d} {bpb:9.3f} {xz_bpb:7.3f} {bz_bpb:7.3f} {zl_bpb:7.3f} {xz_bpb / bpb:11.2f}x {be / 1e6:13.1f} MB")
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"c2_{a.which}.json"), "w"), indent=1)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
