"""Jobs that need no syncing (python/kansai/jobs.py), on a tiny real model: a teacher job's labels match the model
computed directly at every position, the host's sampled recomputation passes an honest result and catches falsified
ones, every malformed field is refused, a job for another model is refused, and a teacher pack round-trips."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))
from _llm_fixtures import make_checkpoint
from kansai.jobs import (JobError, check, decode_job, decode_result, encode_job, hash_model, make_jobs, model_teacher,
                         read_pack, run, windows, write_pack, _RESULT)
from kansai.llm import load_model

tmp = tempfile.TemporaryDirectory()
CFG = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
           num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=64,
           tie_word_embeddings=False, hidden_act="silu")
d = os.path.join(tmp.name, "teacher")
os.makedirs(d)
make_checkpoint(d, CFG, seed=5)
teacher = model_teacher(load_model(d, fmt="q4nl", group=32))
mh = hash_model(d)
other = os.path.join(tmp.name, "other")
os.makedirs(other)
make_checkpoint(other, CFG, seed=6)
assert len(mh) == 32 and hash_model(other) != mh


def refused(fn, *args, has="", **kw):
    try:
        fn(*args, **kw)
    except JobError as e:
        assert has in str(e), (has, str(e))
        return
    raise AssertionError(f"{fn.__name__} was not refused")


# Windows cover every position once, each after the first half-window with at least half a window of context.
for n, c in ((300, 64), (64, 64), (10, 64), (65, 64), (1000, 100)):
    w = windows(n, c)
    labelled = [p for s, e, f in w for p in range(f, e)]
    assert labelled == list(range(n)), (n, c)
    assert all(e - s <= c and (f == 0 or f - s >= c // 2) for s, e, f in w)

# A job, done honestly: labels match the model computed directly on each window.
rng = np.random.default_rng(0)
tokens = rng.integers(0, 101, 300)
job = encode_job(tokens, mh, vocab=101, k=8, context=64)
res = run(job, teacher, mh)
j = decode_job(job)
ids, lps = decode_result(res, j)
for s, e, f in windows(300, 64):
    logits = teacher([int(t) for t in tokens[s:e]]).astype(np.float64)
    lp = logits - logits.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    want = np.argsort(-lp, axis=-1, kind="stable")[f - s:, :8]
    assert (np.take_along_axis(lp[f - s:], ids[f:e].astype(np.int64), -1) - lps[f:e]).__abs__().max() < 2e-3
    assert (ids[f:e, 0] == want[:, 0]).all()
assert (np.exp(lps).sum(-1) <= 1.001).all()
t, i2, l2 = check(job, res, teacher, samples=99)
assert (t == tokens).all() and (i2 == ids).all()
print(f"job: {len(job)} bytes for 300 tokens; result: {len(res)} bytes (k=8)")

# Falsified results are caught when a falsified window is sampled.
def tamper(fn):
    raw = bytearray(res)
    n, k = ids.shape
    a = np.frombuffer(raw, "<u4", n * k, _RESULT.size).reshape(n, k).copy()
    b = np.frombuffer(raw, "<f2", n * k, _RESULT.size + 4 * n * k).reshape(n, k).copy()
    fn(a, b)
    raw[_RESULT.size:_RESULT.size + 4 * n * k] = a.tobytes()
    raw[_RESULT.size + 4 * n * k:] = b.tobytes()
    return bytes(raw)


def shift_values(a, b):          # every log-probability a bit more confident than the model is
    b[:] = np.minimum(b + 0.2, 0)
    b[:] = -np.sort(-b, axis=1)


def wrong_top(a, b):             # one window's top token replaced by one outside the top k
    for p in range(100, 132):
        a[p, 0] = next(v for v in range(101) if v not in a[p])


def random_labels(a, b):         # labels made up without running the model
    r = np.random.default_rng(1)
    for p in range(len(a)):
        a[p] = r.choice(101, size=a.shape[1], replace=False)


for name, fn in (("shifted values", shift_values), ("wrong top token", wrong_top), ("random labels", random_labels)):
    refused(check, job, tamper(fn), teacher, samples=99, has="disagrees")
caught = 0
for trial in range(40):          # half the windows falsified, 4 sampled: caught unless all 4 land on honest ones
    def half(a, b, trial=trial):
        r = np.random.default_rng(100 + trial)
        for s, e, f in windows(300, 64):
            if r.random() < 0.5:
                b[f:e] = np.minimum(b[f:e] + 0.3, 0)
    try:
        check(job, tamper(half), teacher, samples=4, rng=np.random.default_rng(trial))
    except JobError:
        caught += 1
print(f"half the windows falsified, 4 of {len(windows(300, 64))} sampled: caught {caught} of 40")
assert caught >= 30

# Malformed jobs and results.
refused(decode_job, job[:-1], has="length")
refused(decode_job, b"XJOB" + job[4:], has="not a teacher job")
refused(encode_job, [5, 200], mh, vocab=101, has="below vocab")
refused(encode_job, tokens, mh, vocab=101, k=0, has="k in")
refused(run, job, teacher, hash_model(other), has="different model")
refused(decode_result, res[:-2], j, has="length")
other_job = decode_job(encode_job(tokens, mh, vocab=101, k=8, context=64))
refused(decode_result, res, other_job, has="doesn't answer")
refused(decode_result, res, dict(j, tokens=tokens[::-1].astype("<u4")), has="other tokens")
refused(decode_result, tamper(lambda a, b: a.__setitem__((0, 0), 101)), j, has="outside the vocabulary")
refused(decode_result, tamper(lambda a, b: b.__setitem__((0, 0), 0.5)), j, has="at most 0")
refused(decode_result, tamper(lambda a, b: b.__setitem__((0, 1), b[0, 0] + 1 if b[0, 0] < -1 else 0.0) if b[0, 0] < -1 else b.__setitem__((0, 0), -50.0)), j, has="sorted")
refused(decode_result, tamper(lambda a, b: a.__setitem__((0, 1), a[0, 0])), j, has="twice")
nan = tamper(lambda a, b: b.__setitem__((3, 2), np.nan))
refused(decode_result, nan, j, has="finite")

# Jobs from a long token array, and a teacher pack.
jobs = make_jobs(rng.integers(0, 101, 1000), mh, vocab=101, k=4, context=64, shard=400)
assert [len(decode_job(x)["tokens"]) for x in jobs] == [400, 400, 200]
checked = [check(x, run(x, teacher, mh), teacher, samples=2) for x in jobs]
pack = os.path.join(tmp.name, "teacher.hzip")
write_pack(pack, checked)
back = list(read_pack(pack))
assert len(back) == 3 and all((a[0] == b[0]).all() and (a[1] == b[1]).all() and (a[2] == b[2]).all() for a, b in zip(back, checked))
print(f"teacher pack: 1,000 tokens with 4 labels each in {os.path.getsize(pack):,} bytes")

print("test_jobs: all passed")
