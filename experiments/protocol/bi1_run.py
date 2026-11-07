"""BI1 (KANSAI_PROTOCOL.md): batch invariance on real models.
    python bi1_run.py qwen   --gguf Q --text T --out results/bi1/qwen.json
    python bi1_run.py encode --gguf Q --text T --out DIR/wiki2048_prefill.tz
    python bi1_run.py decode --gguf Q --text T --tz DIR/wiki2048_prefill.tz --out results/bi1/textzip.json
    python bi1_run.py k2     --gguf K --ref REF --out results/bi1/k2.json
qwen: the first 512 ids of TZ1's text, in default mode and in batch-invariant mode, run in one call, one token at a
time and (batch-invariant only) in chunks of 64; compares every position's logits and every cache row, and times
each. encode codes TZ1's 2,048 characters from one batch-invariant call; decode, a fresh process, decodes them one
token at a time in batch-invariant mode. k2: R2's prompt 0 and its first 56 llama.cpp tokens (64 ids) in one call and
one token at a time, batch-invariant, normal mode."""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint


def run(model, ids, split):
    """Logits at every position and every layer's cache rows, running ids in the chunks of `split`; seconds taken."""
    cache, V, out, at = model.new_cache(len(ids) + 1), model.cfg.vocab_size, [], 0
    t0 = time.perf_counter()
    for n in split:
        guard()
        lg = model.forward(ids[at:at + n], cache, last_only=False)
        out.append(lg.tobytes())
        at += n
    secs = time.perf_counter() - t0
    logits = np.frombuffer(b"".join(out), np.float32).reshape(len(ids), V)
    rows = [(k.slice(2, 0, len(ids)).tobytes(), v.slice(2, 0, len(ids)).tobytes()) for k, v in zip(cache.k, cache.v)]
    return logits, rows, secs


def compare(a, b):
    pos = int(sum(x.tobytes() == y.tobytes() for x, y in zip(a[0], b[0])))
    cache = all(x == y for x, y in zip(a[1], b[1]))
    return dict(positions_identical=pos, of=len(a[0]), cache_rows_identical=cache)


def qwen(a):
    import kansai
    from kansai import _core as core
    from kansai import llm
    guard()
    model, tok = llm.load(a.gguf), llm.load_tokenizer(a.gguf)
    core.set_packed_int8_activations(True)
    ids = tok.encode(open(a.text, encoding="utf-8").read()[:a.chars])[:512]
    assert len(ids) == 512
    run(model, ids[:64], [64])                                   # warm the page cache and the kernels
    res, t = {}, {}
    kansai.use_batch_invariant(False); kansai.use_fixed_order(False)
    d_one = run(model, ids, [512]); d_tok = run(model, ids, [1] * 512)
    kansai.use_batch_invariant(True)
    b_one = run(model, ids, [512]); b_tok = run(model, ids, [1] * 512); b_mix = run(model, ids, [64] * 8)
    kansai.use_batch_invariant(False); kansai.use_fixed_order(False)
    res["batch_invariant_one_call_vs_one_token"] = compare(b_one, b_tok)
    res["batch_invariant_one_call_vs_chunks_of_64"] = compare(b_one, b_mix)
    res["default_one_call_vs_one_token"] = compare(d_one, d_tok)
    res["batch_invariant_vs_default_one_token"] = compare(b_tok, d_tok)
    t = dict(default_prefill_512=d_one[2], batch_invariant_prefill_512=b_one[2], default_per_token=d_tok[2] / 512,
             batch_invariant_per_token=b_tok[2] / 512, batch_invariant_chunks_of_64=b_mix[2])
    t["prefill_ratio"] = t["batch_invariant_prefill_512"] / t["default_prefill_512"]
    t["per_token_ratio"] = t["batch_invariant_per_token"] / t["default_per_token"]
    out = dict(model=os.path.basename(a.gguf), ids=512, results=res, seconds=t, peak_footprint=footprint()[1])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def encode(a):
    import kansai
    from kansai import _core as core
    from kansai import llm
    from kansai.llm import textzip as T
    guard()
    model, tok = llm.load(a.gguf), llm.load_tokenizer(a.gguf)
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(True)
    text = open(a.text, encoding="utf-8").read()[:a.chars]
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    t0 = time.perf_counter()
    data = T.encode(model, ids, prefill=True)
    secs = time.perf_counter() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "wb").write(data)
    json.dump(dict(ids=len(ids), bytes=len(data), seconds=secs, sha256=hashlib.sha256(data).hexdigest()), open(a.out + ".info.json", "w"))
    print(f"encoded {len(text)} chars, {len(ids)} ids, into {len(data)} bytes in {secs:.1f}s with one call", flush=True)


def decode(a):
    import kansai
    from kansai import _core as core
    from kansai import llm
    from kansai.llm import textzip as T
    guard()
    model, tok = llm.load(a.gguf), llm.load_tokenizer(a.gguf)
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(True)
    data = open(a.tz, "rb").read()
    t0 = time.perf_counter()
    ids = T.decode(model, data)
    secs = time.perf_counter() - t0
    text = open(a.text, encoding="utf-8").read()[:a.chars]
    info = json.load(open(a.tz + ".info.json"))
    tz1 = json.load(open(os.path.join(HERE, "results", "tz1", "tz1.json")))
    out = dict(chars=len(text), identical=tok.decode(ids) == text, bytes=len(data), tz1_bytes=tz1["sizes"]["textzip"],
               encode_seconds_one_call=info["seconds"], tz1_encode_seconds=tz1["encode_seconds"], decode_seconds=secs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


def k2(a):
    import kansai
    from kansai import _core as core
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(True)
    r = json.load(open(a.ref))["prompts"][0]
    ids = (r["prompt_ids"] + r["tokens"])[:64]
    assert len(ids) == 64
    one = run(model, ids, [64])
    tok = run(model, ids, [1] * 64)
    st.detach()
    out = dict(ids=64, result=compare(one, tok), seconds=dict(one_call=one[2], one_token_at_a_time=tok[2], ratio=tok[2] / one[2]),
               peak_footprint=footprint()[1])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("qwen", "encode", "decode", "k2"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--text"); ap.add_argument("--chars", type=int, default=2048)
    ap.add_argument("--ref", default="results/r2/reference.json"); ap.add_argument("--out", required=True); ap.add_argument("--tz")
    a = ap.parse_args()
    dict(qwen=qwen, encode=encode, decode=decode, k2=k2)[a.cmd](a)
