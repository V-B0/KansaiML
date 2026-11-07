"""Labelling jobs over the network (kansai.jobs.JobBoard through kansai.net and `kansai work --model`): a machine takes a
job, runs it and returns it; the host spot-checks and keeps it; a falsified result is rejected and the job goes back
out; a trusted machine's result is only format-checked; a job past its deadline goes to the next machine; accepted
results pack for training; and `kansai work` does all of this unattended within the machine's limits."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.dirname(__file__))
from _llm_fixtures import make_checkpoint
from kansai.collab import Collab
from kansai.jobs import _RESULT, JobBoard, decode_job, model_teacher, read_pack, run
from kansai.llm import load
from kansai.net import Host, NetError, Session, join

tmp = tempfile.TemporaryDirectory()
CFG = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
           num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=64,
           tie_word_embeddings=False, hidden_act="silu")
model_dir = os.path.join(tmp.name, "teacher")
os.makedirs(model_dir)
make_checkpoint(model_dir, CFG, seed=5)
teacher = model_teacher(load(model_dir))

owner_secret = os.urandom(32)
path = os.path.join(tmp.name, "run")
c = Collab.create(path, run="labels", owner="Ann", machine="ann-mac", key=hashlib.sha256(owner_secret).hexdigest(), kdf_rounds=1000)
ann, ann_m = c.owner, c.machine_by_key(hashlib.sha256(owner_secret).hexdigest())
board = JobBoard(path)
assert board.config is None and board.status()["model"] is None
ids = board.add(np.random.default_rng(3).integers(0, 101, 600), model_dir, vocab=101, k=4, context=64, shard=200)
assert len(ids) == 3 and board.status() == dict(model=board.config["model"], pending=3, out=0, done=0, rejected=0)

host = Host(path, bind="127.0.0.1", port=0, discovery_port=None).start()
addr = f"127.0.0.1:{host.port}"
creds = {}
for name, role in (("bob", "worker"), ("eve", "worker"), ("tia", "trusted"), ("val", "viewer")):
    creds[name] = join(addr, host.call(ann, "invite", role=role)["code"], f"{name}-pc", name.title())
bob, eve, tia, val = (Session(creds[n]) for n in ("bob", "eve", "tia", "val"))
mh = bytes.fromhex(board.config["model"])

# A viewer may watch but not work.
assert val.call("jobs")["pending"] == 3
try:
    val.call("job_take")
    raise AssertionError("a viewer took a job")
except NetError as e:
    assert "may not train" in str(e)

# Honest work is accepted.
j = bob.call("job_take")
assert j["model"] == mh.hex()
res = run(base64.b64decode(j["job"]), teacher, mh)
assert bob.call("job_submit", id=j["id"], result=base64.b64encode(res).decode()) == dict(accepted=True, reason=None)
assert bob.call("jobs")["done"] == 1

# A falsified result is rejected and its job goes back out.
j = eve.call("job_take")
job = base64.b64decode(j["job"])
good = run(job, teacher, mh)
n = len(decode_job(job)["tokens"])
lps = np.frombuffer(good, "<f2", n * 4, _RESULT.size + 4 * n * 4).copy()
bad = good[:_RESULT.size + 4 * n * 4] + np.minimum(lps + 0.5, 0).astype("<f2").tobytes()
v = eve.call("job_submit", id=j["id"], result=base64.b64encode(bad).decode())
assert v["accepted"] is False and "disagrees" in v["reason"], v
assert board.status()["rejected"] == 1 and board.status()["pending"] == 2
v = eve.call("job_submit", id=j["id"], result=base64.b64encode(good).decode())   # it must take the job again first
assert v["accepted"] is False and "doesn't hold" in v["reason"]

# A trusted machine's result is only checked for format: falsified numbers pass, malformed bytes don't.
j = tia.call("job_take")
assert tia.call("job_submit", id=j["id"], result=base64.b64encode(b"KRES" + b"\0" * 40).decode())["accepted"] is False
j = tia.call("job_take")
job = base64.b64decode(j["job"])
assert tia.call("job_submit", id=j["id"], result=base64.b64encode(run(job, teacher, mh)).decode())["accepted"]

# Past its deadline, a job goes to the next machine, and the first can't hand it in.
host.jobs.deadline = 0.3
j1 = bob.call("job_take")
time.sleep(0.5)
j2 = eve.call("job_take")
assert j2["id"] == j1["id"]
r = run(base64.b64decode(j1["job"]), teacher, mh)
assert bob.call("job_submit", id=j1["id"], result=base64.b64encode(r).decode())["accepted"] is False
assert eve.call("job_submit", id=j2["id"], result=base64.b64encode(r).decode())["accepted"]
assert bob.call("job_take") is None and board.status()["done"] == 3

# The accepted labels, packed for training.
pack = os.path.join(tmp.name, "labels.hzip")
assert board.pack(pack) == 3
assert sum(len(t) for t, _, _ in read_pack(pack)) == 600
for s in (bob, eve, tia, val):
    s.close()
host.stop()

# `kansai work --model`: a second run, a host process, and a machine that labels unattended.
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"), NO_COLOR="1")
A, B = os.path.join(tmp.name, "a"), os.path.join(tmp.name, "b")


def k(home, *args):
    r = subprocess.run([sys.executable, "-m", "kansai", *args, "--json"], env=dict(ENV, KANSAI_HOME=home), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (args, r.stdout, r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


k(A, "create", "labels2")
toks = os.path.join(tmp.name, "toks.u16")
np.random.default_rng(4).integers(0, 101, 900).astype("<u2").tofile(toks)
assert k(A, "jobs", "add", "--tokens", toks, "--teacher", model_dir, "--k", "4", "--context", "64", "--shard", "300")["added"] == 3
hostp = subprocess.Popen([sys.executable, "-m", "kansai", "host", "--port", "0", "--no-discovery", "--json"], env=dict(ENV, KANSAI_HOME=A),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
port = json.loads(hostp.stdout.readline())["port"]
code = k(A, "invite", "--role", "worker")["code"]
k(B, "join", code, "--host", f"127.0.0.1:{port}", "--name", "b-pc")
k(B, "limits", "--cpu", "90%", "--ram", "90%", "--pause-below", "1%")
work = subprocess.Popen([sys.executable, "-m", "kansai", "work", "--model", model_dir, "--interval", "0.3", "--json"], env=dict(ENV, KANSAI_HOME=B),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
deadline = time.time() + 120
while time.time() < deadline and (k(A, "jobs") or {}).get("done", 0) < 3:
    time.sleep(0.5)
st = k(A, "jobs")
work.send_signal(2)
out, _ = work.communicate(timeout=30)
hostp.send_signal(2)
hostp.wait(30)
assert st["done"] == 3 and st["rejected"] == 0, (st, out[-2000:])
last = json.loads([l for l in out.splitlines() if l.startswith("{")][-1])
assert last["jobs_accepted"] == 3, last
pack2 = os.path.join(tmp.name, "labels2.hzip")
assert k(A, "jobs", "pack", "--out", pack2)["jobs"] == 3
print("kansai work --model: 3 jobs taken, labelled within the limits, checked and accepted")
print("test_jobs_net: all passed")
