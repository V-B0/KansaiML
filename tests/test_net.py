"""Collaboration over the network (python/kansai/net.py), with real TLS on this machine: joining with a code that never
crosses the wire, a machine in the middle caught by both sides, sessions pinned to the host's certificate, permissions
checked per request, removal closing sessions at once, the lockout, a run moving to another server, malformed messages,
and finding hosts with a broadcast."""

import hashlib
import json
import os
import shutil
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.collab import LOCKOUT, MAX_FAILURES, Collab, CollabError
from kansai.net import FORMAT, Host, NetError, Session, _connect, _read, _write, discover, handle, join, make_certificate

tmp = tempfile.TemporaryDirectory()
now = [time.time()]
clock = lambda: now[0]
path = os.path.join(tmp.name, "run")


def refused(fn, *args, has="", **kw):
    try:
        fn(*args, **kw)
    except (NetError, CollabError) as e:
        assert has in str(e), (has, str(e))
        return str(e)
    raise AssertionError(f"{getattr(fn, '__name__', fn)}{args} was not refused")


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


owner_secret = os.urandom(32)
c = Collab.create(path, run="demo", owner="Ann", machine="ann-mac", key=hashlib.sha256(owner_secret).hexdigest(), kdf_rounds=2000, clock=clock)
ann, ann_m = c.owner, c.machine_by_key(hashlib.sha256(owner_secret).hexdigest())
del c
udp = free_udp_port()
host = Host(path, bind="127.0.0.1", port=0, discovery_port=udp, clock=clock).start()
addr = f"127.0.0.1:{host.port}"
assert Host.running(path)["port"] == host.port
refused(Host(path, bind="127.0.0.1", port=0, discovery_port=None).start, has="already hosted")

# Joining. Discovery only answers while an invite is open.
assert discover(timeout=0.3, port=udp) == []
code = host.call(ann, "invite", role="worker")["code"]
found = discover(timeout=0.5, port=udp)
assert found == [dict(address=addr)], found                 # the port alone: no run name or certificate
assert discover(timeout=0.3, port=udp) == []                # and at most one answer a second per address
bob = join(addr, code, "bob-pc", "Bob")
assert bob["fingerprint"] == host.fingerprint and bob["run"] == "demo" and len(bob["secret"]) == 64
assert bob["whoami"]["role"] == "worker" and bob["whoami"]["permissions"] == ["train", "view"]
refused(join, addr, code, "eve-pc", has="no open invites")                      # single use
digits = code.replace("-", "")
typo = digits[:3] + str((int(digits[3]) + 1) % 10) + digits[4:]
refused(join, addr, typo, "eve-pc", has="typo")                                  # caught before anything is sent
state = open(os.path.join(path, "state.json")).read() + open(os.path.join(path, "audit.jsonl")).read()
assert digits not in state and bob["secret"] not in state

# A machine in the middle: it ends TLS with its own certificate and relays to the real host, reading everything.
mitm_dir = os.path.join(tmp.name, "mitm")
os.makedirs(mitm_dir)
mcert, mkey, mfp = make_certificate(mitm_dir)
assert mfp != host.fingerprint
seen = bytearray()
lsock = socket.socket()
lsock.bind(("127.0.0.1", 0))
lsock.listen()
sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
sctx.load_cert_chain(mcert, mkey)


def relay():
    while True:
        try:
            conn, _ = lsock.accept()
        except OSError:
            return
        down = sctx.wrap_socket(conn, server_side=True)
        up, _ = _connect(addr, 10)

        def pump(a, b):
            try:
                while (data := a.recv(65536)):
                    seen.extend(data)
                    b.sendall(data)
            except OSError:
                pass
            for s in (a, b):
                try:
                    s.close()
                except OSError:
                    pass
        threading.Thread(target=pump, args=(down, up), daemon=True).start()
        threading.Thread(target=pump, args=(up, down), daemon=True).start()


threading.Thread(target=relay, daemon=True).start()
mitm = f"127.0.0.1:{lsock.getsockname()[1]}"
code2 = host.call(ann, "invite", role="trusted")["code"]
refused(join, mitm, code2, "carol-pc", has="isn't a valid invite")   # the host sees a proof bound to the wrong certificate
assert code2.replace("-", "") not in seen.decode("latin-1") and len(seen) > 100
carol = join(addr, code2, "carol-pc", "Carol")                            # the code still works directly
assert carol["whoami"]["role"] == "trusted"
refused(Session, dict(carol, address=mitm), has="different certificate")  # a pinned session sends nothing to it
lsock.close()

# Sessions: permissions as they stand at each request.
s = Session(bob)
assert s.whoami["machine"] == bob["machine"] and s.call("whoami")["user_name"] == "Bob"
assert [u["name"] for u in s.call("members")] == ["Ann", "Bob", "Carol"]
refused(s.call, "invites", has="may not invite")
refused(s.call, "invite", role="viewer", has="may not invite")
refused(s.call, "grant", target=bob["user"], permissions=["download_model"], has="may not")
refused(s.call, "remove", target=carol["user"], has="may not manage_members")
refused(s.call, "set_server", address="1.2.3.4:7651", fingerprint="00" * 32, has="may not manage_run")
refused(s.call, "nonsense", has="unknown request")
refused(s.call, "invite", role="viewer", uses=True, has="wrong type")
refused(s.call, "members", extra=1, has="unexpected extra")
refused(s.call, "status", status={"paused": False, "evil": "x"}, has="unexpected evil")
assert s.call("status", status=dict(paused=False, allowed=dict(cpu=0.5, gpu=0.5, ram=0.5), working=False)) is None
live = {m["name"]: m["live"] for u in host.call(ann, "members") for m in u["machines"]}
assert live["bob-pc"]["online"] and live["bob-pc"]["allowed"]["cpu"] == 0.5 and live["carol-pc"] is None

host.call(ann, "grant", target=bob["user"], permissions=["download_model"])     # told at once
notes = s.poll(timeout=2)
assert notes and "download_model" in s.whoami["permissions"], notes
host.call(ann, "set_contribution", target=bob["machine"], minimum=dict(gpu=0.2), maximum=dict(cpu=0.5))
assert s.call("whoami")["contribution"] == dict(minimum=dict(gpu=0.2), maximum=dict(cpu=0.5))

host.call(ann, "suspend", machine=bob["machine"])                               # closed at once
refused(s.poll, timeout=2, has="suspended or removed")
refused(s.call, "whoami", has="closed")
refused(Session, bob, has="suspended")
host.call(ann, "suspend", machine=bob["machine"], suspended=False)
s = Session(bob)
assert s.call("whoami")["role"] == "worker"
assert not any(m["live"]["online"] for u in host.call(ann, "members") for m in u["machines"] if m["name"] == "ann-mac" and m["live"])

# A machine with a stolen id but not the secret, and a forged session hello.
refused(Session, dict(bob, secret="00" * 32), has="isn't a member")
now[0] += LOCKOUT + 1                                                             # the failure above shouldn't linger

# Lockout: five wrong codes from one source, then even a right one is refused until it ends.
right = host.call(ann, "invite", role="viewer")["code"]
for _ in range(MAX_FAILURES):
    body = f"{int.from_bytes(os.urandom(8), 'big') % 10 ** 15:015d}"
    from kansai.collab import check_digit
    refused(join, addr, body + check_digit(body), "eve-pc", has="isn't a valid invite")
refused(join, addr, right, "dave-pc", has="too many wrong codes")
now[0] += LOCKOUT + 1
dave = join(addr, right, "dave-pc", "Dave")
assert dave["whoami"]["role"] == "viewer"

# Raw protocol: wrong format, oversized and malformed messages, unknown mode.
for hello in (dict(type="hello", format="other-9", mode="join", nonce="00" * 32), dict(type="hello", format=FORMAT, mode="nope")):
    sock, _ = _connect(addr, 5)
    _write(sock, hello)
    assert _read(sock)["type"] == "refused"
    sock.close()
sock, _ = _connect(addr, 5)
sock.sendall(struct.pack(">I", (1 << 20) + 1))
refused(_read, sock, has="closed")
sock.close()
sock, _ = _connect(addr, 5)
_write(sock, dict(type="hello", format=FORMAT, mode="session", machine=bob["machine"], secret=bob["secret"]))
assert _read(sock)["type"] == "ready"
sock.sendall(struct.pack(">I", 3) + b"[1]")
refused(_read, sock, has="closed")
sock.close()

# Removing a user closes all their sessions; leaving removes one's own machine.
s2 = Session(carol)
host.call(ann, "remove", target=carol["user"])
refused(s2.poll, timeout=2, has="suspended or removed")
refused(Session, carol, has="isn't a member")
sd = Session(dave)
assert sd.call("leave") is None
refused(Session, dave, has="isn't a member")

# Direct mode: the same requests without a server, as the command line does on the host when none is running.
s.close()
host.stop()
assert Host.running(path) is None
c = Collab(path, clock)
assert handle(c, ann, "whoami", {})["role"] == "owner"
refused(handle, c, bob["machine"], "invites", {}, has="may not invite")

# Moving the run: a copy of the run on another server; the old host redirects, machines follow and re-pin.
path2 = os.path.join(tmp.name, "run2")
shutil.copytree(path, path2, ignore=shutil.ignore_patterns("host-*.pem", "server.lock"))
new = Host(path2, bind="127.0.0.1", port=0, discovery_port=None, clock=clock).start()
old = Host(path, bind="127.0.0.1", port=0, discovery_port=None, clock=clock).start()
addr_old, addr_new = f"127.0.0.1:{old.port}", f"127.0.0.1:{new.port}"
bob = dict(bob, address=addr_old)
s = Session(bob)
refused(old.call, ann, "set_server", address=addr_new, has="fingerprint")
old.call(ann, "set_server", address=addr_new, fingerprint=new.fingerprint)
refused(s.poll, timeout=2, has="moved")
assert s.creds["address"] == addr_new and s.creds["fingerprint"] == new.fingerprint
s = Session(bob)                                   # from the old credentials: redirected and re-pinned
assert s.moved and s.creds["fingerprint"] == new.fingerprint and s.call("whoami")["user_name"] == "Bob"
erin_code = new.call(ann, "invite", role="worker")["code"]
erin = join(addr_old, erin_code, "erin-pc", "Erin")  # a joiner sent to the old address ends up on the new server
assert erin["address"] == addr_new and erin["fingerprint"] == new.fingerprint
s.close()
old.stop()
new.stop()

# The default key-derivation cost, end to end: one join's time.
path3 = os.path.join(tmp.name, "run3")
Collab.create(path3, run="slow", owner="Ann", machine="ann-mac", key="k", clock=clock)
with Host(path3, bind="127.0.0.1", port=0, discovery_port=None, clock=clock) as h3:
    code = h3.call(h3.collab.owner, "invite")["code"]
    t = time.perf_counter()
    join(f"127.0.0.1:{h3.port}", code, "frank-pc")
    print(f"a join at the default 100,000 rounds took {time.perf_counter() - t:.2f} s")

# Security review, 2026-11-03.
from kansai.net import MAX_PER_SOURCE, _redirect_target
path4 = os.path.join(tmp.name, "run4")
c4 = Collab.create(path4, run="sec", owner="Ann", machine="ann-mac", key="k", kdf_rounds=1000)
with Host(path4, bind="127.0.0.1", port=0, discovery_port=None) as h4:
    a4 = f"127.0.0.1:{h4.port}"
    w = join(a4, h4.call(h4.collab.owner, "invite", role="worker")["code"], "w-pc")
    sw = Session(w)
    # A status report can't bloat what everyone else reads.
    refused(sw.call, "status", status={"note": "x" * 1_000_000}, has="at most 200")
    refused(sw.call, "status", status={"allowed": {"cpu": 0.5, "pad" * 10: 1}}, has="shares of cpu")
    refused(sw.call, "status", status={"allowed": {"cpu": "lots"}}, has="shares of cpu")
    assert sw.call("status", status={"paused": False, "note": "ok"}) is None
    assert len(h4.call(h4.collab.owner, "members")) == 2
    # Wrong session secrets don't lock out the machines behind the same address.
    for _ in range(MAX_FAILURES + 2):
        refused(Session, dict(w, secret="11" * 32), has="isn't a member")
    assert Session(w).call("whoami")["machine_name"] == "w-pc"
    j2 = join(a4, h4.call(h4.collab.owner, "invite", role="viewer")["code"], "v-pc")
    assert j2["whoami"]["role"] == "viewer"
    # Connections per address are capped.
    socks = [_connect(a4, 5)[0] for _ in range(MAX_PER_SOURCE - 1)]   # plus sw's own
    extra, _ = _connect(a4, 5)
    _write(extra, dict(type="hello", format=FORMAT, mode="join", nonce="00" * 32))
    refused(_read, extra, has="closed")
    for x in socks + [extra]:
        x.close()
    sw.close()
    time.sleep(0.3)
    assert Session(w).call("whoami")["role"] == "worker"             # a slot frees when a connection closes

# A hostile host can't make a joiner hash for minutes.
import socket as _socket
hostile_dir = os.path.join(tmp.name, "hostile")
os.makedirs(hostile_dir)
hcert, hkey, _ = make_certificate(hostile_dir)
hctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
hctx.load_cert_chain(hcert, hkey)
hl = _socket.socket()
hl.bind(("127.0.0.1", 0))
hl.listen()


def hostile(invites):
    conn, _ = hl.accept()
    t = hctx.wrap_socket(conn, server_side=True)
    _read(t)
    _write(t, dict(type="challenge", nonce="00" * 32, invites=invites))
    time.sleep(0.5)
    t.close()


salt = "00" * 16
for invites, has in (([dict(id=f"i{k}", salt=salt, rounds=1_000_000) for k in range(40)], "more key-derivation work"),
                     ([dict(id="i", salt=salt, rounds=5_000_000)], "malformed invite")):
    th = threading.Thread(target=hostile, args=(invites,), daemon=True)
    th.start()
    t0 = time.perf_counter()
    refused(join, f"127.0.0.1:{hl.getsockname()[1]}", code, "victim", has=has)
    assert time.perf_counter() - t0 < 2, "the joiner did the work before refusing"
    th.join(5)
hl.close()

# Redirects only to ordinary addresses.
fp = "ab" * 32
refused(_redirect_target, "203.0.113.5:7651", dict(address="169.254.169.254:80", fingerprint=fp), has="not an address")
refused(_redirect_target, "203.0.113.5:7651", dict(address="127.0.0.1:22", fingerprint=fp), has="not an address")
refused(_redirect_target, "203.0.113.5:7651", dict(address="10.0.0.5:7651", fingerprint="xyz"), has="fingerprint")
assert _redirect_target("127.0.0.1:7651", dict(address="127.0.0.1:7700", fingerprint=fp)) == ("127.0.0.1:7700", fp)
assert _redirect_target("203.0.113.5:7651", dict(address="10.0.0.5:7651", fingerprint=fp)) == ("10.0.0.5:7651", fp)

# Second white-hat pass, 2026-11-03: each of these was a working exploit before its fix.
path5 = os.path.join(tmp.name, "run5")
Collab.create(path5, run="pen", owner="Ann", machine="ann-mac", key="k", kdf_rounds=1000)
with Host(path5, bind="127.0.0.1", port=0, discovery_port=None) as h5:
    a5, o5 = f"127.0.0.1:{h5.port}", h5.collab.owner
    # 1. A hello of a million digits took 3.3 s to parse on the host's loop, before the sender proved anything.
    for evil in (b'{"type":"hello","format":"' + FORMAT.encode() + b'","mode":"join","nonce":' + b"7" * 60000 + b"}",
                 b'{"type":"hello","x":' + b"[" * 30000 + b"]" * 30000 + b"}",
                 b'{"type":"hello","format":"' + FORMAT.encode() + b'","mode":"join","nonce":NaN}'):
        sock, _ = _connect(a5, 5)
        t0 = time.perf_counter()
        sock.sendall(struct.pack(">I", len(evil)) + evil)
        refused(_read, sock, has="closed")
        assert time.perf_counter() - t0 < 0.5, time.perf_counter() - t0
        sock.close()
    sock, _ = _connect(a5, 5)
    sock.sendall(struct.pack(">I", 70000) + b" " * 70000)                # over the pre-login limit
    refused(_read, sock, has="closed")
    sock.close()
    # 2. A member's NaN reached every other member's view (the app's JSON reader refuses NaN).
    ev = join(a5, h5.call(o5, "invite", role="viewer")["code"], "ev-pc")
    se = Session(ev)
    raw = b'{"type":"request","id":1,"op":"status","args":{"status":{"allowed":{"cpu":NaN}}}}'
    se.sock.sendall(struct.pack(">I", len(raw)) + raw)
    refused(_read, se.sock, has="closed")
    refused(se.call, "status", status={"allowed": {"cpu": float("inf")}}, has="NaN or Infinity")
    json.loads(json.dumps(h5.call(o5, "members")), parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
    # 3. A member that stopped reading made the owner's changes fail, and stopped revocations reaching others.
    se = Session(ev)
    se.sock.settimeout(1.0)
    try:
        for i in range(5000):
            _write(se.sock, dict(type="request", id=i + 1, op="members", args={}))
    except OSError:
        pass
    time.sleep(1)
    other = join(a5, h5.call(o5, "invite", role="worker")["code"], "other-pc")
    so = Session(other)
    t0 = time.perf_counter()
    h5.call(o5, "grant", target=ev["user"], permissions=["download_model"])
    h5.call(o5, "suspend", machine=other["machine"])
    assert time.perf_counter() - t0 < 2
    refused(so.poll, timeout=2, has="suspended or removed")              # the revocation still reached the other machine
    se.close()

# Sources as the lockout and limits see them: IPv4 as is, IPv6 by its /64.
from kansai.net import _source_key, _file_room
assert _source_key("192.168.1.5") == "192.168.1.5" and _source_key("::ffff:10.0.0.1") == "10.0.0.1"
assert _source_key("2001:db8:1:2::1") == _source_key("2001:db8:1:2:ffff::9") != _source_key("2001:db8:1:3::1")
# The host makes room for its connections: under the 256-file limit apps get, a few hundred idle connections had
# stopped it accepting anyone and saving its state.
import resource
soft0, hard0 = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard0))
room = _file_room()
assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] >= min(hard0, 65536) and room >= 1024 if hard0 >= 2048 else room >= 16
resource.setrlimit(resource.RLIMIT_NOFILE, (soft0, hard0))

print("test_net: all passed")
