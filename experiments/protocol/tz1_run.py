"""TZ1 (KANSAI_PROTOCOL.md): text coded with a language model, decoded in another process to the exact same text.
    python tz1_run.py encode --gguf F --text T --chars 2048 --out DIR/x.tz
    python tz1_run.py decode --gguf F --tz DIR/x.tz --text T --chars 2048 --out results/tz1/tz1.json
The text is the first N characters of R2's held-out WikiText-103 file, tokenized with the model file's own tokenizer
(which gives the text back exactly here) and coded with llm.textzip, one token at a time. decode runs in a fresh
process and compares the text it gets with the original; it also records gzip, bzip2 and xz at their strongest
settings on the same UTF-8 bytes."""
import argparse, bz2, gzip, json, lzma, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
from r2_run import guard
from r2a_run import footprint


def text_of(a):
    return open(a.text, encoding="utf-8").read()[:a.chars]


def encode(a):
    from kansai import _core as core
    from kansai import llm
    from kansai.llm import textzip as T
    guard()
    model, tok = llm.load(a.gguf), llm.load_tokenizer(a.gguf)
    core.set_packed_int8_activations(True)
    text = text_of(a)
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "the tokenizer doesn't give this text back"
    t0 = time.perf_counter()
    data = T.encode(model, ids)
    secs = time.perf_counter() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "wb").write(data)
    json.dump(dict(ids=len(ids), bytes=len(data), seconds=secs), open(a.out + ".info.json", "w"))
    print(f"encoded {len(text)} chars, {len(ids)} ids, into {len(data)} bytes in {secs:.0f}s", flush=True)


def decode(a):
    from kansai import _core as core
    from kansai import llm
    from kansai.llm import textzip as T
    guard()
    model, tok = llm.load(a.gguf), llm.load_tokenizer(a.gguf)
    core.set_packed_int8_activations(True)
    data = open(a.tz, "rb").read()
    t0 = time.perf_counter()
    ids = T.decode(model, data)
    secs = time.perf_counter() - t0
    text, got = text_of(a), tok.decode(ids)
    raw = text.encode("utf-8")
    sizes = dict(textzip=len(data), gzip9=len(gzip.compress(raw, 9)), bzip2_9=len(bz2.compress(raw, 9)),
                 xz9e=len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)))
    info = json.load(open(a.tz + ".info.json"))
    out = dict(chars=len(text), utf8_bytes=len(raw), ids=len(ids), identical=got == text, sizes=sizes,
               bits_per_char={k: 8 * v / len(text) for k, v in sizes.items()}, encode_seconds=info["seconds"], decode_seconds=secs,
               peak_footprint=footprint()[1])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("encode", "decode"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--text", required=True); ap.add_argument("--chars", type=int, default=2048)
    ap.add_argument("--out", required=True); ap.add_argument("--tz")
    a = ap.parse_args()
    dict(encode=encode, decode=decode)[a.cmd](a)
