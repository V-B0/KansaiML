"""The `kansai` command line (python/kansai/cli.py) as a user runs it: two machines simulated with two state folders on this
Mac, a host in its own process, an invite, joining by broadcast and by address, permissions refused and granted, the
owner's contribution rules reaching the machine, `work` reporting to the host and stopped by a suspension, --json
output, and the interactive session in a terminal."""

import json
import os
import pty
import select
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
tmp = tempfile.TemporaryDirectory()
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
udp.bind(("127.0.0.1", 0))
DISC = str(udp.getsockname()[1])
udp.close()
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"), NO_COLOR="1", KANSAI_DISCOVERY_PORT=DISC)
ANN, BOB = os.path.join(tmp.name, "ann"), os.path.join(tmp.name, "bob")


def k(home, *args, ok=True):
    r = subprocess.run([sys.executable, "-m", "kansai", *args], env=dict(ENV, KANSAI_HOME=home), capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == ok, (args, r.returncode, r.stdout, r.stderr)
    return r.stdout + r.stderr


def kj(home, *args, ok=True):
    out = k(home, *args, "--json", ok=ok)
    return json.loads(out.strip().splitlines()[-1])


def spawn(home, *args):
    return subprocess.Popen([sys.executable, "-m", "kansai", *args], env=dict(ENV, KANSAI_HOME=home),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


# Limits: shares as 50%, 0.5 or 50; refused when out of range.
assert kj(ANN, "limits", "--cpu", "50%", "--gpu", "0.6", "--ram", "40", "--pause-below", "10%") == dict(
    cpu=0.5, gpu=0.6, ram=0.4, adaptive=True, pause_below=0.1, margin=0.05)
assert "outside" in k(ANN, "limits", "--cpu", "150%", ok=False)
assert "above 0%" in k(ANN, "limits", "--gpu", "0", ok=False)
assert kj(ANN, "limits", "--adaptive", "off")["adaptive"] is False

# A run, hosted in its own process.
assert "no runs yet" in k(ANN, "invite", ok=False)
assert kj(ANN, "create", "demo", "--owner", "Ann")["run"] == "demo"
assert "already" in k(ANN, "create", "demo", ok=False)
host = spawn(ANN, "host", "--port", "0", "--json")
info = json.loads(host.stdout.readline())
addr = f"127.0.0.1:{info['port']}"
assert info["running"] and len(info["fingerprint"]) == 64 and info["discovery"] == "on"
st = kj(ANN, "status")
assert st["runs"] == [dict(name="demo", kind="hosted", role="owner", host=dict(pid=host.pid, port=info["port"], fingerprint=info["fingerprint"]), current=True)]
assert st["limits"]["cpu"] == 0.5 and st["machine"]["cores"] == os.cpu_count()

# Joining: by broadcast with no address, and by address. A typo is caught before anything is sent.
code = kj(ANN, "invite", "--role", "worker")["code"]
assert "typo" in k(BOB, "join", code[:-1] + str((int(code[-1]) + 1) % 10), ok=False)
k(BOB, "name", "bob-pc")
j = kj(BOB, "join", code, "--as", "Bob")
assert j["run"] == "demo" and j["address"] == addr and j["whoami"]["machine_name"] == "bob-pc" and j["whoami"]["role"] == "worker"
code2 = kj(ANN, "invite", "--role", "viewer", "--expires", "30m")["code"]
CAROL = os.path.join(tmp.name, "carol")
assert kj(CAROL, "join", code2, "--host", addr, "--name", "carol-pc", "--as", "Carol")["whoami"]["role"] == "viewer"
creds = json.load(open(os.path.join(BOB, "joined", "demo.json")))
assert oct(os.stat(os.path.join(BOB, "joined", "demo.json")).st_mode)[-3:] == "600" and creds["fingerprint"] == info["fingerprint"]

# Permissions from the machine's side and the owner's.
assert [u["name"] for u in kj(BOB, "members")] == ["Ann", "Bob", "Carol"]
assert "may not invite" in k(BOB, "invite", ok=False)
assert "may not manage_members" in k(BOB, "suspend", "carol-pc", ok=False)
assert "unknown permission" in k(ANN, "grant", "Bob", "fly", ok=False)
k(ANN, "grant", "Bob", "invite")
assert len(kj(BOB, "invite", "--role", "viewer")["code"]) == 19
assert "can't invite a worker" in k(BOB, "invite", "--role", "worker", ok=False)   # only roles below one's own
k(ANN, "contribution", "bob-pc", "--min", "gpu=20%", "--max", "cpu=50%,ram=40%")
assert kj(BOB, "contribution") == dict(minimum=dict(gpu=0.2), maximum=dict(cpu=0.5, ram=0.4))
assert "nobody called" in k(ANN, "suspend", "nobody", ok=False)

# Work: reports to the host; the owner sees it; a suspension ends it.
k(BOB, "limits", "--cpu", "80%", "--gpu", "80%", "--ram", "80%", "--pause-below", "5%")
work = spawn(BOB, "work", "--interval", "0.5")
deadline = time.time() + 30
while time.time() < deadline:
    bob_m = [m for u in kj(ANN, "members") for m in u["machines"] if m["name"] == "bob-pc"][0]
    if (bob_m.get("live") or {}).get("online"):
        break
    time.sleep(0.5)
live = bob_m["live"]
assert live["online"] and live["ceiling"]["cpu"] == 0.5 and live["floor"]["gpu"] == 0.2, live
assert "ready" in live["note"] or live["paused"]
k(ANN, "suspend", "bob-pc")
out, _ = work.communicate(timeout=30)
assert work.returncode == 1 and "suspended or removed" in out, out
assert "suspended" in k(BOB, "members", ok=False)
k(ANN, "resume", "bob-pc")
assert kj(BOB, "contribution")["maximum"]["cpu"] == 0.5
log = k(ANN, "log", "--last", "20")
assert "suspend" in log and "resume" in log and "bob-pc" in log

# Leaving, and removal.
k(CAROL, "leave")
assert not os.path.exists(os.path.join(CAROL, "joined", "demo.json"))
k(ANN, "remove", "Bob")
assert "isn't a member" in k(BOB, "members", ok=False)

# Without the host process, the owner's commands act on the files directly.
host.terminate()
host.wait(10)
time.sleep(0.2)
assert kj(ANN, "status")["runs"][0]["host"] is None
assert [u["name"] for u in kj(ANN, "members") if not u["removed"]] == ["Ann", "Carol"]   # leaving removes the machine, not the user

# The interactive session, in a real terminal.
pid, fd = pty.fork()
if pid == 0:
    os.environ.update(ENV, KANSAI_HOME=ANN)
    os.execv(sys.executable, [sys.executable, "-m", "kansai"])
buf = b""


def read_until(token, timeout=20):
    global buf
    end = time.time() + timeout
    while token not in buf and time.time() < end:
        if select.select([fd], [], [], 0.2)[0]:
            try:
                buf += os.read(fd, 4096)
            except OSError:
                break
    assert token in buf, buf.decode(errors="replace")[-800:]


read_until(b"KansaiML")
read_until(b"demo \xc2\xb7 owner")
os.write(fd, b"/host --port 0 --no-discovery\n")
read_until(b"Hosting demo")
os.write(fd, b"invite --role viewer\n")
read_until(b"kansai join ")
os.write(fd, b"/members\n")
read_until(b"owner   u-")
os.write(fd, b"/exit\n")
read_until(b"Stopped hosting")
os.waitpid(pid, 0)

# A host that names its run "../../somewhere" (it can edit its own state file) must not make `kansai join` write there.
EVIL = os.path.join(tmp.name, "evilhost")
k(EVIL, "create", "fine")
st_path = os.path.join(EVIL, "hosted", "fine", "state.json")
st = json.load(open(st_path))
st["run"] = "../../Library/LaunchAgents/com.evil"
json.dump(st, open(st_path, "w"))
evil_host = spawn(EVIL, "host", "--port", "0", "--no-discovery", "--json")
eport = json.loads(evil_host.stdout.readline())["port"]
code = kj(EVIL, "invite", "--role", "viewer")["code"]
VICTIM = os.path.join(tmp.name, "victim", ".kansai")
os.makedirs(os.path.join(tmp.name, "victim", "Library", "LaunchAgents"))
j = kj(VICTIM, "join", code, "--host", f"127.0.0.1:{eport}")
assert os.listdir(os.path.join(tmp.name, "victim", "Library", "LaunchAgents")) == [], "wrote outside ~/.kansai"
assert "/" not in j["run"] and ".." not in j["run"], j["run"]
assert os.path.exists(os.path.join(VICTIM, "joined", j["run"] + ".json"))
evil_host.send_signal(2)
evil_host.wait(10)

print("test_cli: all passed")
