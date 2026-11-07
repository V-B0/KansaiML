"""L1 (KANSAI_PROTOCOL.md 12.2, frozen): does a hyperzip library let a model answer what it can't answer from its weights?
    python l1_run.py --raw wiki.train.raw --lib LIB.hzip --gguf QWEN3.gguf --out results/l1/l1.json"""
import argparse, json, os, random, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
from kansai import llm
from kansai.library import Library, build
from r2a_run import footprint

ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--lib", required=True); ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True); os.makedirs(os.path.dirname(a.lib), exist_ok=True)
YEAR, HEAD = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b"), re.compile(r"^ = ([^=].*?) = $")
RETRIEVAL, MODEL, TOP, SEED = 1000, 100, 3, 2033


def documents():
    title, lines = None, []
    with open(a.raw, encoding="utf8") as f:
        for line in f:
            m = HEAD.match(line.rstrip("\n"))
            if m:
                if title is not None:
                    yield title, "".join(lines)
                title, lines = m.group(1), []
            elif title is not None:
                lines.append(line)
    if title is not None:
        yield title, "".join(lines)


def guard():
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    if used > 10000:
        raise SystemExit(f"stopped: swap {used:.0f} MB")


t0 = time.time()
man = build(a.lib, documents())
built = time.time() - t0
size = os.path.getsize(a.lib)
print(f"built in {built:.0f}s: {man['documents']} documents, {man['passages']} passages, {man['terms']} terms, {man['postings']} postings; {man['raw_bytes'] / 1e6:.1f} MB raw, {size / 1e6:.1f} MB, ratio {size / man['raw_bytes']:.4f}", flush=True)
lib = Library(a.lib)
exact = all(lib.document(d) == text for d, (_, text) in enumerate(documents()))
print(f"every document's text returned exactly: {exact}", flush=True)
# questions: a seeded walk through the passages, taking the first sentence of each that fits
order = list(range(lib.n)); random.Random(SEED).shuffle(order)
questions = []
for pid in order:
    if len(questions) == RETRIEVAL:
        break
    for sentence in lib.passage(pid).split(" . "):
        words = sentence.split()
        years = YEAR.findall(sentence)
        if 8 <= len(words) <= 40 and len(years) == 1 and "\n" not in sentence.strip():
            hit = lib._hit(pid, 0.0)
            questions.append(dict(pid=pid, title=hit.title, answer=years[0], sentence=sentence.strip(), blank=YEAR.sub("____", sentence.strip())))
            break
assert len(questions) == RETRIEVAL
times, found = [], 0
for q in questions:
    t = time.perf_counter()
    hits = lib.search(f"{q['title']} {q['blank']}", TOP)
    times.append(time.perf_counter() - t)
    q["hit"] = any(h.passage == q["pid"] or q["sentence"] in h.text for h in hits)
    q["answer_shown"] = any(q["answer"] in h.text for h in hits)
    found += q["hit"]
recall, latency = found / RETRIEVAL, statistics.median(times)
print(f"source in top {TOP}: {recall:.3f}; median search {latency * 1000:.0f} ms, slowest {max(times) * 1000:.0f} ms; footprint {footprint()[1] / 1e9:.2f} GB", flush=True)
search_peak = footprint()[1]
# the model
tok = llm.load_tokenizer(a.gguf); fmt = llm.detect_chat_format(tok); model = llm.load(a.gguf)
stop = tok.encode("<|im_end|>", add_special_tokens=False)
session = llm.generate.Session(model, max_len=2560)


def ask(content):
    text = llm.apply_chat_template([{"role": "user", "content": content}], fmt, bos=tok.bos_token or "")
    g = session.generate(tok.encode(text, add_special_tokens=False), max_new_tokens=8, temperature=0, stop_ids=stop)
    return tok.decode(g.ids), g.prefill_tokens


rows = []
for i, q in enumerate(questions[:MODEL]):
    guard()
    closed = f"Fill in the blank with the correct year. Reply with only the year.\n\nFrom the Wikipedia article \"{q['title']}\": {q['blank']}"
    hits = lib.search(f"{q['title']} {q['blank']}", TOP)
    passages = "\n\n".join(f"Passage {k + 1} ({h.title}): {h.text.strip()}" for k, h in enumerate(hits))
    opened = f"Use the passages below to fill in the blank with the correct year. Reply with only the year.\n\n{passages}\n\nFrom the Wikipedia article \"{q['title']}\": {q['blank']}"
    said_closed, _ = ask(closed)
    said_open, n = ask(opened)
    right = lambda said: (YEAR.findall(said) or [None])[0] == q["answer"]
    rows.append(dict(q, said_closed=said_closed, said_open=said_open, closed=right(said_closed), open=right(said_open), tokens=n))
    print(f"{i + 1}: {q['answer']} closed {said_closed!r} open {said_open!r}; {sum(r['closed'] for r in rows)}/{sum(r['open'] for r in rows)} of {i + 1}", flush=True)
    json.dump(rows, open(a.out + ".partial", "w"), indent=0)
closed_acc, open_acc = sum(r["closed"] for r in rows) / MODEL, sum(r["open"] for r in rows) / MODEL
met = dict(a=recall >= 0.7, b=exact, c=size <= 0.6 * man["raw_bytes"], d=latency <= 1.0 and search_peak <= 2e9, e=open_acc - closed_acc >= 0.2 and open_acc >= 0.5)
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, ratio=size / man["raw_bytes"], size=size, raw=man["raw_bytes"], recall=recall, answer_shown=sum(q["answer_shown"] for q in questions) / RETRIEVAL, latency=latency, slowest=max(times), search_peak=search_peak,
           closed=closed_acc, open=open_acc, open_given_hit=sum(r["open"] for r in rows if r["hit"]) / max(1, sum(r["hit"] for r in rows)), hits_in_model_set=sum(r["hit"] for r in rows), build_seconds=built, manifest={k: v for k, v in man.items() if k != "heads"}, rows=rows)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "met", "ratio", "recall", "latency", "closed", "open", "open_given_hit")}, indent=1))
