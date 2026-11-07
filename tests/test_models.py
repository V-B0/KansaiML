"""Models a run shares (python/kansai/models.py), and the second security pass on the network layer: safe paths only,
no pickled weights, reads bounded to listed files, downloads that resume, check every file and refuse a hostile host's
tricks; `kansai models get` and `kansai work --model auto` end to end; a machine replacing its secret, even when
interrupted; one job per machine; automatic suspension after repeated bad results; request and session limits."""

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
from kansai.cli import Home, open_session, rekey
from kansai.collab import Collab
from kansai.jobs import JobBoard
from kansai.models import CHUNK, Catalog, ModelError, check_listing, fetch, hash_model, manifest, safe_path
from kansai.net import MAX_REJECTIONS, MAX_SESSIONS_PER_MACHINE, REQUEST_BURST, Host, NetError, Session, join

tmp = tempfile.TemporaryDirectory()


def refused(fn, *args, has="", exc=(ModelError, NetError), **kw):
    try:
        fn(*args, **kw)
    except exc as e:
        assert has in str(e), (has, str(e))
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} was not refused")


# Paths and file types.
for ok in ("model.safetensors", "sub/tokenizer.json", "a/b/c.gguf", "config.json"):
    assert safe_path(ok) == ok
for bad in ("../x.gguf", "/abs.gguf", "a/../b.gguf", ".hidden.gguf", "a//b.json", "x.bin", "x.pt", "run.py", "a/b/c/d.json", "", "a\\b.json"):
    refused(safe_path, bad)

CFG = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
           num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=64,
           tie_word_embeddings=False, hidden_act="silu")
model = os.path.join(tmp.name, "teacher")
os.makedirs(model)
make_checkpoint(model, CFG, seed=5)
open(os.path.join(model, ".DS_Store"), "w").write("finder junk")
m = manifest(model)
assert m["kind"] == "dir" and m["hash"] == hash_model(model).hex() and all(not f["path"].startswith(".") for f in m["files"])
bad_dir = os.path.join(tmp.name, "pickled")
os.makedirs(bad_dir)
open(os.path.join(bad_dir, "pytorch_model.bin"), "wb").write(b"\x80\x04")
refused(manifest, bad_dir, has="pickled")
link_dir = os.path.join(tmp.name, "linked")
os.makedirs(link_dir)
os.symlink(os.path.join(model, "config.json"), os.path.join(link_dir, "config.json"))
refused(manifest, link_dir, has="symlink")

# The host reads only listed files, inside their bounds.
run = os.path.join(tmp.name, "run")
os.makedirs(run)
cat = Catalog(run)
assert cat.add("teacher", model)["hash"] == m["hash"]
refused(cat.add, "../evil", model, has="name")
refused(cat.read, "nope", 0, 0, 10, has="no model")
refused(cat.read, "teacher", 99, 0, 10, has="no such file")
refused(cat.read, "teacher", 0, 0, CHUNK + 1, has="at most")
refused(cat.read, "teacher", 0, -1, 10, has="inside")
assert "source" not in json.dumps(cat.listing()) and model not in json.dumps(cat.listing())  # where it lives stays private

# Downloads: complete, resumed, corrupted, oversent, hostile listings.
entry = cat.listing()[0]
dest = os.path.join(tmp.name, "dl")
path = fetch(lambda i, o, n: cat.read("teacher", i, o, n), entry, dest)
assert hash_model(path).hex() == entry["hash"] and not os.path.exists(path + ".part")
assert fetch(lambda *x: (_ for _ in ()).throw(AssertionError("read again")), entry, dest) == path   # already here
calls = [0]


def flaky(i, o, n):
    calls[0] += 1
    if calls[0] == 3:
        raise NetError("the host closed the connection")
    return cat.read("teacher", i, o, min(n, 4096))


dest2 = os.path.join(tmp.name, "dl2")
refused(fetch, flaky, entry, dest2, has="closed")
calls[0] = -10 ** 9
assert hash_model(fetch(flaky, entry, dest2)).hex() == entry["hash"]                                    # resumed
refused(fetch, lambda i, o, n: b"x" * n, entry, os.path.join(tmp.name, "dl3"), has="checksum")
refused(fetch, lambda i, o, n: cat.read("teacher", i, o, n) + b"!", entry, os.path.join(tmp.name, "dl4"), has="listed size")
for evil in ("../../.zshrc", "/etc/x.json", "a/../../b.json", "x.bin"):
    hostile = dict(entry, files=[dict(path=evil, size=10, sha256="00" * 32)])
    refused(fetch, lambda *x: b"", hostile, os.path.join(tmp.name, "dl5"))
assert not os.path.exists(os.path.join(tmp.name, "dl5", entry["hash"] + ".part", "x.bin"))
refused(check_listing, dict(entry, hash="nothex"), has="malformed")
refused(check_listing, dict(entry, files=[entry["files"][0], entry["files"][0]]), has="twice")
slept = []
clock = [0.0]
fetch(lambda i, o, n: cat.read("teacher", i, o, n), entry, os.path.join(tmp.name, "dl6"), rate=100_000,
      clock=lambda: clock[0], sleep=lambda t: (slept.append(t), clock.__setitem__(0, clock[0] + t)))
assert abs(clock[0] - entry["size"] / 100_000) < 0.01, (clock[0], entry["size"])   # the rate held

# Over the network, with permissions; a machine replaces its secret.
owner_secret = os.urandom(32)
c = Collab.create(run, run="share", owner="Ann", machine="ann-mac", key=hashlib.sha256(owner_secret).hexdigest(), kdf_rounds=1000)
owner = c.owner
def ticking(start=time.time()):
    """A clock that moves 61 s at every reading, so key changes in a row aren't refused as less than a minute apart."""
    t = [start]

    def clock():
        t[0] += 61
        return t[0]
    return clock


CLOCK = ticking()  # one clock for every host below, so times recorded by one are in the past for the next

with Host(run, bind="127.0.0.1", port=0, discovery_port=None) as h:
    h.collab.clock = CLOCK
    addr = f"127.0.0.1:{h.port}"
    w = join(addr, h.call(owner, "invite", role="worker")["code"], "w-pc", "Wes")
    s = Session(w)
    refused(s.call, "models", has="may not download_model")                          # workers can't by default
    h.call(owner, "grant", target=w["user"], permissions=["download_model"])
    s.poll(timeout=1)
    assert [x["name"] for x in s.call("models")] == ["teacher"]
    refused(s.call, "model_read", name="teacher", file=0, offset=0, length=CHUNK + 1, has="at most")
    assert any(e["action"] == "model_download" for e in h.collab.log()) is False
    from kansai.models import chunk_reader
    got = fetch(chunk_reader(s, "teacher"), s.call("models")[0], os.path.join(tmp.name, "net"))
    assert hash_model(got).hex() == m["hash"] and any(e["action"] == "model_download" for e in h.collab.log())

    # Rekeying: the old secret stops working, the new one works; a rekey interrupted after the host took it recovers.
    home = Home(os.path.join(tmp.name, "home"))
    home.save_creds("share", w)
    s.close()
    s = open_session(home, "share", "joined", home.creds("share"))
    new = rekey(home, "share", "joined", s)
    s.close()
    refused(Session, w, has="isn't a member")
    assert Session(new).call("whoami")["machine_name"] == "w-pc"
    nxt = os.urandom(32)
    home.save_creds("share", dict(new, next_secret=nxt.hex()))                         # written down, then sent...
    with Session(new) as s2:
        s2.call("rekey", key=hashlib.sha256(nxt).hexdigest())                            # ...the host took it, then a crash
    s3 = open_session(home, "share", "joined", home.creds("share"))                      # recovers with the next secret
    assert s3.call("whoami")["machine_name"] == "w-pc" and "next_secret" not in home.creds("share")
    assert home.creds("share")["secret"] == nxt.hex()
    s3.close()

    # Sessions per machine and requests per second.
    cur = home.creds("share")
    many = [Session(cur) for _ in range(MAX_SESSIONS_PER_MACHINE)]
    refused(Session, cur, has="sessions open")
    burst = 0
    try:
        for _ in range(REQUEST_BURST + 100):
            many[0].call("whoami")
            burst += 1
    except NetError as e:
        assert "too many requests" in str(e)
    assert REQUEST_BURST <= burst < REQUEST_BURST + 100, burst
    for x in many:
        x.close()

# Jobs: one at a time per machine; results that keep failing their check suspend the machine.
board = JobBoard(run)
board.add(np.random.default_rng(1).integers(0, 101, 400), model, vocab=101, k=4, context=64, shard=100)
with Host(run, bind="127.0.0.1", port=0, discovery_port=None) as h:
    w = home.creds("share")
    w["address"] = f"127.0.0.1:{h.port}"
    s = Session(w)
    j1, j2 = s.call("job_take"), s.call("job_take")
    assert j1["id"] == j2["id"]                                                           # the same job again
    for k in range(MAX_REJECTIONS):
        if k:
            j1 = s.call("job_take")
        v = s.call("job_submit", id=j1["id"], result=base64.b64encode(b"KRES" + b"\0" * 40).decode())
        assert v["accepted"] is False
    refused(s.poll, timeout=2, has="suspended or removed")
    assert any(e["action"] == "auto_suspend" for e in h.collab.log())
    refused(Session, w, has="suspended")
    h.call(owner, "suspend", machine=w["machine"], suspended=False)                       # the owner can lift it
    assert Session(w).call("whoami")["machine_name"] == "w-pc"

# `kansai work --model auto`: the machine fetches the run's teacher and labels its jobs.
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"), NO_COLOR="1")
A, B = os.path.join(tmp.name, "a"), os.path.join(tmp.name, "b")


def k(home_dir, *args):
    r = subprocess.run([sys.executable, "-m", "kansai", *args, "--json"], env=dict(ENV, KANSAI_HOME=home_dir), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (args, r.stdout, r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


k(A, "create", "auto")
toks = os.path.join(tmp.name, "toks.u16")
np.random.default_rng(4).integers(0, 101, 600).astype("<u2").tofile(toks)
added = k(A, "jobs", "add", "--tokens", toks, "--teacher", model, "--k", "4", "--context", "64", "--shard", "300")
assert added["added"] == 2 and added["model"] == m["hash"]
hostp = subprocess.Popen([sys.executable, "-m", "kansai", "host", "--port", "0", "--no-discovery", "--json"], env=dict(ENV, KANSAI_HOME=A),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
port = json.loads(hostp.stdout.readline())["port"]
k(B, "join", k(A, "invite", "--role", "trusted")["code"], "--host", f"127.0.0.1:{port}", "--name", "b-pc")
k(B, "limits", "--cpu", "90%", "--ram", "90%", "--pause-below", "1%")
work = subprocess.Popen([sys.executable, "-m", "kansai", "work", "--model", "auto", "--interval", "0.3", "--json"], env=dict(ENV, KANSAI_HOME=B),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
deadline = time.time() + 120
while time.time() < deadline and (k(A, "jobs") or {}).get("done", 0) < 2:
    time.sleep(0.5)
st = k(A, "jobs")
work.send_signal(2)
out, _ = work.communicate(timeout=30)
hostp.send_signal(2)
hostp.wait(30)
assert st["done"] == 2, (st, out[-1500:])
assert os.path.exists(os.path.join(B, "models", m["hash"], "config.json"))
print("kansai work --model auto: fetched the teacher (checked), took and labelled 2 jobs")
# Two kansai processes changing the same machine's key at once (a pentest locked a machine out this way).
with Host(run, bind="127.0.0.1", port=0, discovery_port=None) as h:
    h.collab.clock = CLOCK
    h.call(owner, "suspend", machine=home.creds("share")["machine"], suspended=False)
    home.save_creds("share", dict(home.creds("share"), address=f"127.0.0.1:{h.port}"))
    worker = (f"import sys; sys.path.insert(0, {os.path.join(ROOT, 'python')!r})\n"
              "from kansai.cli import Home, open_session, rekey\n"
              "home = Home(sys.argv[1])\n"
              "for _ in range(8):\n"
              "    s = open_session(home, 'share', 'joined', home.creds('share')); rekey(home, 'share', 'joined', s); s.close()\n")
    racers = [subprocess.Popen([sys.executable, "-c", worker, home.root], stderr=subprocess.PIPE, text=True) for _ in range(2)]
    codes = [r.wait(120) for r in racers]
    assert codes == [0, 0], [r.stderr.read()[-800:] for r in racers]
    s = open_session(home, "share", "joined", home.creds("share"))
    assert s.call("whoami")["machine_name"] == "w-pc" and "next_secret" not in home.creds("share")
    s.close()

# A machine can't change its key in a loop: each change is a save and a log line.
with Host(run, bind="127.0.0.1", port=0, discovery_port=None) as h:
    frozen = CLOCK()
    h.collab.clock = lambda: frozen
    cur = dict(home.creds("share"), address=f"127.0.0.1:{h.port}")
    home.save_creds("share", cur)
    s = open_session(home, "share", "joined", cur)
    rekey(home, "share", "joined", s)
    from kansai.cli import CliError
    refused(rekey, home, "share", "joined", s, has="less than a minute", exc=(CliError,))
    s.close()
    s = open_session(home, "share", "joined", home.creds("share"))            # the refused change left no stray key
    assert s.call("whoami")["machine_name"] == "w-pc" and "next_secret" not in home.creds("share")
    s.close()

print("test_models: all passed")
