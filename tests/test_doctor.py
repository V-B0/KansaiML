"""Checks before taking part (python/kansai/doctor.py), trust that's earned (kansai.jobs probation) and bans
(kansai.collab): `kansai doctor` finds what would let another user or program interfere and `--fix` repairs it;
join, host and work refuse while anything critical is found; a new machine's results are checked in full, so even
one falsified window is caught; banned addresses can't join, an IPv6 /64 counting as one."""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.dirname(__file__))
from kansai.collab import Collab, CollabError
from kansai.doctor import _mode, check, fix

tmp = tempfile.TemporaryDirectory()
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"), NO_COLOR="1")
for v in ("PYTHONSTARTUP", "PYTHONINSPECT", "DYLD_INSERT_LIBRARIES"):
    ENV.pop(v, None)


def k(home, *args, env=None, ok=True):
    r = subprocess.run([sys.executable, "-m", "kansai", *args], env=dict(env or ENV, KANSAI_HOME=home), capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == ok, (args, r.stdout, r.stderr)
    return r.stdout + r.stderr


# A clean home has nothing to report.
H = os.path.join(tmp.name, "h")
k(H, "create", "clean")
assert check(H) == [], check(H)
assert "Nothing found" in k(H, "doctor")

# Secrets readable by others, an open folder, a planted symlink: critical; join refuses until fixed.
os.chmod(os.path.join(H, "hosted", "clean", "owner.json"), 0o644)
os.chmod(os.path.join(H, "hosted"), 0o755)
os.symlink("/etc/hosts", os.path.join(H, "joined", "planted.json"))
found = check(H)
assert sum(f["level"] == "critical" for f in found) == 3, found
out = k(H, "join", "1234-5678-9012-3452", "--host", "127.0.0.1:1", ok=False)
assert "isn't set up safely" in out, out
out = k(H, "join", "1234-5678-9012-3452", "--host", "127.0.0.1:1", "--unsafe", ok=False)
assert "Going ahead despite 2 critical" in out and "Connection refused" in out, out  # past the gate, to the network
assert _mode(os.path.join(H, "hosted")) == 0o700                       # the CLI already closed the folder it owns
assert fix(H) == 1                                                       # owner.json
assert not any(f["what"].endswith("can't be read") for f in check(H))     # the planted link isn't followed
assert [f["what"] for f in check(H)] == [f"{os.path.join(H, 'joined', 'planted.json')} is a symlink; KansaiML's files are never links"]
os.remove(os.path.join(H, "joined", "planted.json"))                      # links are for a person to look at, not --fix
assert check(H) == []

# The process: code injection through the environment.
bad = dict(ENV, DYLD_INSERT_LIBRARIES="/usr/lib/libz.1.dylib", PYTHONSTARTUP=os.devnull)  # harmless, but it's the mechanism
out = k(H, "doctor", "--json", env=bad)
d = json.loads(out.strip().splitlines()[-1])
assert [f["level"] for f in d["findings"]] == ["critical", "warning"], d
writable = os.path.join(tmp.name, "shared")
os.makedirs(writable)
os.chmod(writable, 0o777)
d = json.loads(k(H, "doctor", "--json", env=dict(ENV, PYTHONPATH=ENV["PYTHONPATH"] + os.pathsep + writable)).strip().splitlines()[-1])
assert any("PYTHONPATH" in f["what"] for f in d["findings"]), d
assert "isn't set up safely" in k(H, "host", "--port", "0", env=bad, ok=False)

# Bans: by address (IPv6 by its /64) and by user, with the addresses they joined from.
now = [1e9]
c = Collab.create(os.path.join(tmp.name, "run"), run="r", owner="Ann", machine="a", key="ka", kdf_rounds=1000, clock=lambda: now[0])
o = c.owner
c.ban(o, "203.0.113.9")
try:
    c.join(c.invite(o, "viewer"), "m1", "k1", source="203.0.113.9")
    raise AssertionError("a banned address joined")
except CollabError as e:
    assert "banned" in str(e)
from kansai.net import _source_key
c.ban(o, "2001:db8:5:6::1")
try:
    c.join(c.invite(o, "viewer"), "m2", "k2", source=_source_key("2001:db8:5:6:ffff::42"))  # same /64
    raise AssertionError("a banned /64 joined")
except CollabError as e:
    assert "banned" in str(e)
u, m = c.join(c.invite(o, "worker"), "m3", "k3", "Mallory", source="198.51.100.4")
assert c.ban(o, u) == 1 and c.state["users"][u]["removed"]
try:
    c.join(c.invite(o, "viewer"), "m4", "k4", source="198.51.100.4")
    raise AssertionError("the banned user's address joined")
except CollabError as e:
    assert "banned" in str(e)
assert "198.51.100.4" not in json.dumps(c.state["bans"]) and "203.0.113.9" not in open(os.path.join(tmp.name, "run", "audit.jsonl")).read()
c.unban(o, "203.0.113.9")
c.join(c.invite(o, "viewer"), "m5", "k5", source="203.0.113.9")

# Trust is earned: a new machine's results are checked in every window, so one falsified window is always caught;
# after five honest results it's sampled (and the same trick gets through sometimes, as it's meant to with sampling).
from _llm_fixtures import make_checkpoint
from kansai.jobs import PROBATION, _RESULT, JobBoard, decode_job, model_teacher, run as run_job
from kansai.llm import load
model = os.path.join(tmp.name, "teacher")
os.makedirs(model)
make_checkpoint(model, dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
                            num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=64,
                            tie_word_embeddings=False, hidden_act="silu"), seed=5)
teacher = model_teacher(load(model))
board = JobBoard(os.path.join(tmp.name, "run"))
board.add(np.random.default_rng(2).integers(0, 101, 300 * 12), model, vocab=101, k=4, context=64, shard=300)
mh = bytes.fromhex(board.config["model"])


def one_window_off(result, job):
    n = len(decode_job(job)["tokens"])
    raw = bytearray(result)
    lps = np.frombuffer(result, "<f2", n * 4, _RESULT.size + 4 * n * 4).copy().reshape(n, 4)
    lps[290:300] = np.minimum(lps[290:300] + 0.5, 0)                  # only inside the last window
    raw[_RESULT.size + 4 * n * 4:] = lps.astype("<f2").tobytes()
    return bytes(raw)


assert board.samples_for("m-new") > 1000                               # probation: every window
jid, job = board.take("m-new")
assert board.submit("m-new", jid, one_window_off(run_job(job, teacher, mh), job)) is not None
for i in range(PROBATION):
    jid, job = board.take("m-good")
    assert board.submit("m-good", jid, run_job(job, teacher, mh)) is None
assert board.samples_for("m-good") == board.samples                     # earned: sampled from now on
assert board.samples_for("m-new") > 1000                                # a rejection keeps a machine on probation
print("test_doctor: all passed")
