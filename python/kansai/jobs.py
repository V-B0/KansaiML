"""Work a machine can do for a run without ever syncing: jobs.

Training on several machines with DiLoCo (`kansai.diloco`) still has every machine send its weights every few hundred
steps. Some useful work needs no syncing at all, and that is where volunteer machines help most: one on a slow home
connection, or one that comes and goes, can still do it. The first kind here is labelling text with a teacher model:
its top-k next-token log-probabilities over a shard of tokens. A small model trained against such labels (a teacher
pack) gets more signal per token than from the raw text alone (knowledge distillation, Hinton et al., 2015). Whether
that saves training time here is for an experiment to show, not assumed.

A job is data in a fixed binary format: the model and the tokens named by SHA-256, the number of labels per position
(k), the context window and the vocabulary size. A machine runs a computation Kansai already has on a model it already
holds; it is never sent code. Its result comes back in a fixed format too, and is checked field by field (sizes, ids in
range, log-probabilities finite, at most 0 and sorted) before anything reads it.

Whether the numbers are right: trust is earned. The host recomputes every window of a new machine's first 5 results,
and again for a week after any of its results is rejected; after that, a random sample of windows from the result of
every machine without `trusted_updates`, and rejects the result if a sampled position's log-probabilities differ by more than the tolerance
or a token outside the claimed top k clearly beats one inside it. A machine that falsifies a share f of its windows is
caught with probability 1 - (1 - f)^s for s sampled windows (s = 4 and f = 0.5 give 94 %). One that falsifies rarely
can slip through: that is the price of not recomputing everything.

Results that pass are written to a teacher pack: a hyperzip file of byte chunks, one per job, read back with hyperzip's
budgeted, checksummed decoding.

Formats, little-endian:
    job      "KJOB", u8 version, u8 kind, u16 k, u32 context, u32 vocab, u32 n tokens, 16-byte job id,
             32-byte model SHA-256, then n u32 token ids
    result   "KRES", u8 version, u8 kind, u16 k, u32 n positions, 16-byte job id, 32-byte model SHA-256,
             32-byte SHA-256 of the job's tokens, then ids u32[n, k], then log-probabilities float16[n, k]
    pack     one hyperzip byte chunk per result: u32 n, u16 k, u16 0, tokens u32[n], ids u32[n, k], logprobs f16[n, k]
"""

import hashlib
import os
import secrets
import struct

import numpy as np

from .models import hash_model  # noqa: F401  (kept here too: jobs name their model by it)

KIND_TEACHER_TOPK = 1
VERSION = 1
MAX_TOKENS, MAX_K, MAX_VOCAB, MAX_CONTEXT = 1 << 20, 64, 1 << 24, 1 << 16
_JOB = struct.Struct("<4sBBHIII16s32s")
_RESULT = struct.Struct("<4sBBHI16s32s32s")
_PACK = struct.Struct("<IHH")


class JobError(Exception):
    """A malformed job or result, or a result that failed its check; the message says why."""


def sha256(data):
    return hashlib.sha256(data).digest()


def _private(path, mode="wb"):
    """A file only this user can read: jobs, labels and the run's teacher path are the run's business."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if "a" in mode else os.O_TRUNC), 0o600), mode)


# Jobs.

def make_jobs(tokens, model_hash, vocab, k=8, context=512, shard=4096):
    """Split a token array into teacher jobs of `shard` tokens each."""
    tokens = np.asarray(tokens)
    return [encode_job(tokens[i:i + shard], model_hash, vocab, k, context) for i in range(0, len(tokens), shard)]


def encode_job(tokens, model_hash, vocab, k=8, context=512, job_id=None):
    tokens = np.ascontiguousarray(tokens, dtype="<u4")
    if not (0 < len(tokens) <= MAX_TOKENS and 0 < k <= MAX_K and 1 < context <= MAX_CONTEXT and k <= vocab <= MAX_VOCAB):
        raise JobError("a job needs 1..2^20 tokens, k in 1..64, a context of 2..65536 and k <= vocab <= 2^24")
    if len(model_hash) != 32 or int(tokens.max()) >= vocab:
        raise JobError("the model hash is 32 bytes and every token is below vocab")
    return _JOB.pack(b"KJOB", VERSION, KIND_TEACHER_TOPK, k, context, vocab, len(tokens), job_id or secrets.token_bytes(16),
                     bytes(model_hash)) + tokens.tobytes()


def decode_job(data):
    """A job's fields and tokens, refusing anything malformed."""
    if len(data) < _JOB.size:
        raise JobError("job too short")
    magic, version, kind, k, context, vocab, n, job_id, model = _JOB.unpack_from(data)
    if magic != b"KJOB" or version != VERSION or kind != KIND_TEACHER_TOPK:
        raise JobError("not a teacher job this version reads")
    if not (0 < n <= MAX_TOKENS and 0 < k <= MAX_K and 1 < context <= MAX_CONTEXT and k <= vocab <= MAX_VOCAB):
        raise JobError("job fields out of range")
    if len(data) != _JOB.size + 4 * n:
        raise JobError("job length doesn't match its token count")
    tokens = np.frombuffer(data, "<u4", n, _JOB.size)
    if int(tokens.max()) >= vocab:
        raise JobError("a token is outside the vocabulary")
    return dict(k=k, context=context, vocab=vocab, id=job_id, model=model, tokens=tokens)


def windows(n, context):
    """(start, end, label_from) for each window over n tokens: windows of `context` tokens overlapping by half, each
    labelling the positions the one before didn't, so every position after the first half-window sees at least half
    a window of context."""
    out, start, half = [], 0, context // 2
    while True:
        end = min(n, start + context)
        out.append((start, end, start if start == 0 else start + half))
        if end == n:
            return out
        start += half


def _log_softmax(logits):
    z = logits.astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _topk(lp, k):
    idx = np.argpartition(-lp, k - 1, axis=-1)[:, :k]
    vals = np.take_along_axis(lp, idx, -1)
    order = np.argsort(-vals, axis=-1, kind="stable")
    return np.take_along_axis(idx, order, -1), np.take_along_axis(vals, order, -1)


WORKER_MAX_TOKENS, WORKER_MAX_K = 1 << 16, 32
PROBATION = 5  # results checked in full before a machine's work is only sampled


def run(job_bytes, teacher, model_hash, max_tokens=WORKER_MAX_TOKENS, max_k=WORKER_MAX_K):
    """Do a job: `teacher(tokens)` returns float32 logits [len(tokens), vocab] for the model this machine holds, whose
    SHA-256 is `model_hash`. Refuses a job for another model, or one bigger than this machine agreed to (a host could
    otherwise ask a volunteer for a million positions at k = 64: gigabytes of labels). Returns the result's bytes."""
    job = decode_job(job_bytes)
    if len(job["tokens"]) > max_tokens or job["k"] > max_k:
        raise JobError(f"this job is larger than this machine takes ({max_tokens} tokens, k up to {max_k})")
    if job["model"] != bytes(model_hash):
        raise JobError("this job is for a different model than the one this machine holds")
    tokens, k = job["tokens"], job["k"]
    ids = np.empty((len(tokens), k), "<u4")
    lps = np.empty((len(tokens), k), "<f2")
    for start, end, label_from in windows(len(tokens), job["context"]):
        logits = np.asarray(teacher([int(t) for t in tokens[start:end]]), np.float32)
        if logits.shape != (end - start, job["vocab"]):
            raise JobError(f"the teacher gave logits of shape {logits.shape}, not {(end - start, job['vocab'])}")
        i, v = _topk(_log_softmax(logits[label_from - start:]), k)
        ids[label_from:end], lps[label_from:end] = i, v
    return _RESULT.pack(b"KRES", VERSION, KIND_TEACHER_TOPK, k, len(tokens), job["id"], job["model"],
                        sha256(tokens.tobytes())) + ids.tobytes() + lps.tobytes()


def decode_result(data, job):
    """A result's ids and log-probabilities, after checking every field against its job (decoded) and itself."""
    if len(data) < _RESULT.size:
        raise JobError("result too short")
    magic, version, kind, k, n, job_id, model, tokens_hash = _RESULT.unpack_from(data)
    if magic != b"KRES" or version != VERSION or kind != KIND_TEACHER_TOPK:
        raise JobError("not a teacher result this version reads")
    if (job_id, model, k, n) != (job["id"], job["model"], job["k"], len(job["tokens"])):
        raise JobError("the result doesn't answer this job")
    if tokens_hash != sha256(job["tokens"].tobytes()):
        raise JobError("the result was computed on other tokens")
    if len(data) != _RESULT.size + 6 * n * k:
        raise JobError("result length doesn't match its shape")
    ids = np.frombuffer(data, "<u4", n * k, _RESULT.size).reshape(n, k)
    lps = np.frombuffer(data, "<f2", n * k, _RESULT.size + 4 * n * k).reshape(n, k).astype(np.float32)
    if int(ids.max()) >= job["vocab"]:
        raise JobError("an id is outside the vocabulary")
    if not np.isfinite(lps).all() or (lps > 0).any() or (np.diff(lps, axis=1) > 0).any():
        raise JobError("log-probabilities must be finite, at most 0 and sorted from the largest")
    if k > 1 and (np.sort(ids, axis=1)[:, 1:] == np.sort(ids, axis=1)[:, :-1]).any():
        raise JobError("an id appears twice at one position")
    return ids, lps


def check(job_bytes, result_bytes, teacher, samples=4, atol=0.05, rng=None):
    """Recompute `samples` random windows of a result with the host's own teacher and compare. Raises `JobError` if the
    result is malformed or a sampled position disagrees; returns the decoded (tokens, ids, logprobs) if it passes."""
    job = decode_job(job_bytes)
    ids, lps = decode_result(result_bytes, job)
    rng = rng or np.random.default_rng()
    wins = windows(len(job["tokens"]), job["context"])
    for w in rng.choice(len(wins), size=min(samples, len(wins)), replace=False):
        start, end, label_from = wins[w]
        lp = _log_softmax(np.asarray(teacher([int(t) for t in job["tokens"][start:end]]), np.float32))[label_from - start:]
        claimed_ids, claimed = ids[label_from:end], lps[label_from:end]
        actual = np.take_along_axis(lp, claimed_ids.astype(np.int64), -1)
        bad = np.abs(actual - claimed) > atol
        kth = np.sort(lp, axis=-1)[:, -job["k"]]  # the true k-th best; nothing outside the claim may clearly beat the claim's worst
        bad |= (kth > claimed[:, -1] + atol)[:, None]
        if bad.any():
            p = int(np.argwhere(bad)[0][0]) + label_from
            raise JobError(f"position {p} disagrees with the host's own computation")
    return job["tokens"], ids, lps


def model_teacher(model):
    """A teacher from a `kansai.llm` model: logits at every position of a window, from a fresh cache."""
    def teacher(tokens):
        out = model.forward(tokens, model.new_cache(len(tokens)), last_only=False)
        return np.frombuffer(out.tobytes(), np.float32).reshape(len(tokens), -1)
    return teacher


# Teacher packs.

def write_pack(path, checked, tokenizer_hash=b"\0" * 32, codec="zlib"):
    """Write checked results, an iterable of (tokens, ids, logprobs) from `check`, as a teacher pack."""
    from .hzip import HzipWriter
    with HzipWriter(path, kind="bytes", tokenizer_hash=tokenizer_hash, codec=codec) as w:
        for tokens, ids, lps in checked:
            n, k = ids.shape
            w.add_chunk(_PACK.pack(n, k, 0) + np.ascontiguousarray(tokens, "<u4").tobytes() + np.ascontiguousarray(ids, "<u4").tobytes()
                        + np.ascontiguousarray(lps, "<f2").tobytes())


def read_pack(path):
    """Yield (tokens, ids, logprobs) for each chunk of a teacher pack."""
    from .hzip import HzipReader
    with HzipReader(path) as r:
        for i in range(r.n_chunks):
            data = r.read_chunk(i)
            n, k, _ = _PACK.unpack_from(data)
            if not (0 < n <= MAX_TOKENS and 0 < k <= MAX_K) or len(data) != _PACK.size + 4 * n + 6 * n * k:
                raise JobError(f"pack chunk {i} is malformed")
            o = _PACK.size
            tokens = np.frombuffer(data, "<u4", n, o)
            ids = np.frombuffer(data, "<u4", n * k, o + 4 * n).reshape(n, k)
            lps = np.frombuffer(data, "<f2", n * k, o + 4 * n + 4 * n * k).reshape(n, k).astype(np.float32)
            yield tokens, ids, lps


# The host's side: a run's jobs on disk, handed out and checked.

class JobBoard:
    """A run's teacher jobs, in `<run>/jobs/`: `config.json` (the model's SHA-256 and, on the host, its path for
    checking), `pending/` and `done/` job files, accepted results beside their jobs in `done/`, and `rejected.jsonl`.
    A machine holds one job at a time (asking again returns the same one); a job not returned within `deadline` seconds
    goes to the next machine that asks. Safe to call from several threads; jobs added by another process are picked up
    on the next `take`."""

    def __init__(self, run_path, deadline=3600.0, samples=4, clock=None):
        import threading
        import time
        self.dir = os.path.join(run_path, "jobs")
        self.deadline, self.samples, self.clock = deadline, samples, clock or time.time
        self.assigned, self._lock, self._teacher = {}, threading.Lock(), None
        for d in ("", "pending", "done"):  # one at a time: makedirs gives only the last folder its mode
            os.makedirs(os.path.join(self.dir, d), mode=0o700, exist_ok=True)
            os.chmod(os.path.join(self.dir, d), 0o700)

    @property
    def config(self):
        import json
        p = os.path.join(self.dir, "config.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def add(self, tokens, teacher_path, vocab, k=8, context=512, shard=4096):
        """Jobs over a token array for the model at `teacher_path` (kept on this host for checking). Returns their ids."""
        import json
        mh = hash_model(teacher_path)
        cfg = self.config
        if cfg is not None and cfg["model"] != mh.hex():
            raise JobError("this run's jobs are for another model; one model per run")
        with _private(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(dict(model=mh.hex(), teacher=os.path.abspath(teacher_path), vocab=vocab), f)
        ids = []
        for job in make_jobs(tokens, mh, vocab, k, context, shard):
            jid = decode_job(job)["id"].hex()
            with _private(os.path.join(self.dir, "pending", jid + ".kjob.tmp")) as f:
                f.write(job)
            os.replace(os.path.join(self.dir, "pending", jid + ".kjob.tmp"), os.path.join(self.dir, "pending", jid + ".kjob"))
            ids.append(jid)
        return ids

    def status(self):
        pend = [n for n in os.listdir(os.path.join(self.dir, "pending")) if n.endswith(".kjob")]
        done = [n for n in os.listdir(os.path.join(self.dir, "done")) if n.endswith(".kres")]
        now = self.clock()
        out_now = sum(1 for _, (_, t) in self.assigned.items() if t > now)
        cfg = self.config
        return dict(model=cfg and cfg["model"], pending=len(pend) - out_now, out=out_now, done=len(done), rejected=self._rejections())

    def _rejections(self):
        p = os.path.join(self.dir, "rejected.jsonl")
        return sum(1 for _ in open(p)) if os.path.exists(p) else 0

    def take(self, machine):
        """(job id, job bytes) for `machine`, or None when there's nothing to do."""
        with self._lock:
            now = self.clock()
            for jid, (holder, until) in self.assigned.items():  # one job out per machine: the same one again
                if holder == machine and until > now and os.path.exists(os.path.join(self.dir, "pending", jid + ".kjob")):
                    with open(os.path.join(self.dir, "pending", jid + ".kjob"), "rb") as f:
                        return jid, f.read()
            for name in sorted(os.listdir(os.path.join(self.dir, "pending"))):
                if not name.endswith(".kjob"):
                    continue
                jid = name[:-5]
                holder = self.assigned.get(jid)
                if holder is None or holder[1] <= now:
                    self.assigned[jid] = (machine, now + self.deadline)
                    with open(os.path.join(self.dir, "pending", name), "rb") as f:
                        return jid, f.read()
            return None

    def rejections(self, machine, within=86400.0):
        """How many of `machine`'s results were rejected in the last `within` seconds."""
        import json
        p, since, n = os.path.join(self.dir, "rejected.jsonl"), self.clock() - within, 0
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    e = json.loads(line)
                    n += e.get("machine") == machine and e.get("t", 0) >= since
        return n

    def teacher(self):
        if self._teacher is None:
            from .llm import load
            self._teacher = model_teacher(load(self.config["teacher"]))
        return self._teacher

    def submit(self, machine, jid, result, trusted=False, rng=None):
        """Check and keep a result from `machine` for job `jid`. Returns None if accepted, else the reason it wasn't."""
        import json
        with self._lock:
            holder = self.assigned.get(jid)
            if holder is None or holder[0] != machine:
                return "this machine doesn't hold that job (it may have run past its deadline)"
            path = os.path.join(self.dir, "pending", jid + ".kjob")
            with open(path, "rb") as f:
                job = f.read()
        try:
            if trusted:
                decode_result(result, decode_job(job))
            else:
                check(job, result, self.teacher(), samples=self.samples_for(machine), rng=rng)
        except JobError as e:
            with self._lock:
                self.assigned.pop(jid, None)
                with _private(os.path.join(self.dir, "rejected.jsonl"), "a") as f:
                    f.write(json.dumps(dict(job=jid, machine=machine, reason=str(e), t=self.clock())) + "\n")
            return str(e)
        with self._lock:
            if self.assigned.get(jid, (None,))[0] != machine:
                return "the job was handed to another machine meanwhile"
            with _private(os.path.join(self.dir, "done", jid + ".kres")) as f:
                f.write(result)
            os.replace(path, os.path.join(self.dir, "done", jid + ".kjob"))
            del self.assigned[jid]
            with _private(os.path.join(self.dir, "accepted.jsonl"), "a") as f:
                f.write(json.dumps(dict(job=jid, machine=machine, t=self.clock())) + "\n")
        return None

    def accepted(self, machine):
        import json
        p = os.path.join(self.dir, "accepted.jsonl")
        if not os.path.exists(p):
            return 0
        with open(p) as f:
            return sum(json.loads(line).get("machine") == machine for line in f if line.strip())

    def samples_for(self, machine):
        """How many windows of an untrusted machine's result the host recomputes. Trust is earned: every window of a
        machine's first PROBATION results, and again for a week after any of its results was rejected; then a sample."""
        if self.accepted(machine) < PROBATION or self.rejections(machine, within=7 * 86400):
            return 1 << 30  # every window
        return self.samples

    def pack(self, out_path):
        """A teacher pack of every accepted result. Returns the number of jobs in it."""
        done = os.path.join(self.dir, "done")
        names = sorted(n[:-5] for n in os.listdir(done) if n.endswith(".kres"))

        def items():
            for jid in names:
                job = decode_job(open(os.path.join(done, jid + ".kjob"), "rb").read())
                ids, lps = decode_result(open(os.path.join(done, jid + ".kres"), "rb").read(), job)
                yield job["tokens"], ids, lps
        write_pack(out_path, items())
        return len(names)
