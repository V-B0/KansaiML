"""Networking for a collaborative run: a host that machines join with an invite code, and their sessions after.

The host listens on TCP (port 7651 by default) with TLS, using a self-signed certificate it makes on its first start with
the system's `openssl`. A connection learns nothing about the run until it proves who it is, in one of two ways:

* **Joining**, with an invite code. The code never crosses the network. The host sends each open invite's salt; the
  joiner derives each invite's key from its code (the slow hash the host stored, `kansai.collab`) and sends an HMAC of
  the connection's transcript, which includes the SHA-256 of the certificate the joiner saw. The host checks it against
  its stored hashes and answers with its own HMAC under the matching key. So the joiner knows it reached the host that
  made the code, and a machine in between with its own certificate fails both checks. The joiner registers the hash of a
  32-byte secret it keeps as its key, and pins the host's certificate.
* **A session**, for a machine that has joined: it checks the host's certificate against the pinned one before sending
  anything, then sends its secret, which the host checks against the stored hash.

After that every message is a request from a fixed list (`REQUESTS`), checked field by field and answered under the
asking machine's permissions as they stand at that moment. When a machine is removed or suspended the host closes its
sessions at once; when its permissions change, its sessions are told. A host whose run has moved (`set_server`) answers
every connection with the new address and certificate fingerprint, and machines follow it.

Messages are length-prefixed JSON of at most 1 MiB, and carry data only: a machine is never sent code to run. That
includes jobs (`kansai.jobs`): a machine with `train` takes a teacher job and returns its labels, both in fixed binary
formats, and the host spot-checks every result from a machine without `trusted_updates` before keeping it.

What a code's secrecy rests on: anyone who connects to the host gets a transcript they could test guesses against
offline, each guess costing a 100,000-round PBKDF2. Fifteen random digits make that about 10^20 hash operations for one
code, and an invite is single-use and expires (after a day by default), so guessing offline is out of reach and guessing
online is held back by the lockout. A key exchange made for short codes (a PAKE such as SPAKE2) would leak nothing at
all; the standard library has none, and this avoids writing one.

On a local network a joiner can find hosts without an address: `discover` sends a UDP broadcast (port 7652), and hosts
with open invites answer with their port and nothing else, at most once a second per address. `--no-discovery` turns
this off on networks you don't trust.

Limits on what others can make a host or machine do: 1,024 connections at once and 32 per address; 20 s to finish a
handshake and 180 s of silence before a session is closed; status reports of a few hundred bytes; and a joiner hashes at
most 32 million key-derivation rounds for one host (a real host asks 100,000 per open invite). A wrong session secret
doesn't count toward the invite lockout, so it can't be used to lock out machines behind the same address. A machine
may hold 4 sessions and make 200 requests a second (400 at once). It holds one job at a time, and if 3 of its results
fail their check within a day, the run suspends it on the owner's authority. TLS 1.2 is limited to ECDHE key exchange
with AES-GCM or ChaCha20-Poly1305.

Machines can fetch the models a run publishes (`kansai.models`), in checked chunks, with `download_model`; and replace
their own secret (`rekey`), so one that leaked stops working.
"""

import asyncio
import base64
import dataclasses
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import select
import socket
import ssl
import struct
import subprocess
import threading
import time

from .collab import Collab, CollabError, _kdf, normalize_code

FORMAT = "kansai-net-1"
PORT, DISCOVERY_PORT = 7651, int(os.environ.get("KANSAI_DISCOVERY_PORT", 7652))
MAX_MESSAGE = 1 << 20
PREAUTH_MESSAGE = 64 << 10  # a hello or a join (256 proofs of 64 hex) is far below this
SEND_BUFFER, WRITE_TIMEOUT = 8 << 20, 30.0  # a session that falls this far behind reading, or stops for this long, is closed
HANDSHAKE_TIMEOUT, IDLE_TIMEOUT = 10.0, 180.0
MAX_REDIRECTS, MAX_INVITES_OFFERED = 3, 256
MAX_ROUNDS, MAX_TOTAL_ROUNDS = 1_000_000, 32_000_000  # what a joiner will hash for one host: about 10 s at most
MAX_CONNECTIONS, MAX_PER_SOURCE, DISCOVERY_EVERY = 1024, 32, 1.0
MAX_SESSIONS_PER_MACHINE, REQUESTS_PER_SECOND, REQUEST_BURST = 4, 200, 400
MAX_REJECTIONS = 3  # results failing their check within a day before the run suspends the machine
CIPHERS = "ECDHE+AESGCM:ECDHE+CHACHA20"  # forward secrecy and authenticated encryption only, for TLS 1.2
_PROBE = b"kansai-discover-1"
_NONE = type(None)


class NetError(Exception):
    """A refused, failed or malformed exchange; the message says why."""


# Certificates.

def fingerprint(der):
    """The SHA-256 of a certificate in DER form, as hex: what machines pin."""
    return hashlib.sha256(der).hexdigest()


def make_certificate(directory):
    """The host's certificate and key in `directory`, made with `openssl` if missing. Returns (cert, key, fingerprint)."""
    cert, key = os.path.join(directory, "host-cert.pem"), os.path.join(directory, "host-key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        old = os.umask(0o077)
        try:
            # RSA: macOS's LibreSSL writes `-newkey ec` keys with explicit curve parameters, which no TLS server accepts
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                            "-days", "3650", "-subj", "/CN=kansai-host"], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as e:
            raise NetError(f"couldn't make the host's TLS certificate with openssl: {e}") from None
        finally:
            os.umask(old)
    with open(cert, encoding="ascii") as f:
        return cert, key, fingerprint(ssl.PEM_cert_to_DER_cert(f.read()))


# Messages.

def _encode(msg):
    try:
        data = json.dumps(msg, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    except ValueError:
        raise NetError("a message can't hold NaN or Infinity") from None
    if len(data) > MAX_MESSAGE:
        raise NetError("message too large")
    return struct.pack(">I", len(data)) + data


def _int(text):
    # Python 3.9 turns a decimal string into an int in time quadratic in its length: 1 MB of digits took 3.3 s, all of
    # it on the host's event loop, before the sender had proven anything. No field here needs more than 20 digits.
    if len(text) > 20:
        raise NetError("a number in the message is too long")
    return int(text)


def _float(text):
    if len(text) > 40:
        raise NetError("a number in the message is too long")
    return float(text)


def _no_constant(name):
    raise NetError(f"{name} isn't JSON")  # Python reads NaN and Infinity; other readers (the app's) refuse them


def _decode(data):
    try:
        msg = json.loads(data, parse_int=_int, parse_float=_float, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise NetError("malformed message") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise NetError("malformed message")
    return msg


async def _aread(reader, timeout, limit=MAX_MESSAGE):
    (n,) = struct.unpack(">I", await asyncio.wait_for(reader.readexactly(4), timeout))
    if n > limit:
        raise NetError("message too large")
    return _decode(await asyncio.wait_for(reader.readexactly(n), timeout))


async def _awrite(writer, msg):
    writer.write(_encode(msg))
    await writer.drain()


def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise NetError("the host closed the connection")
        buf += chunk
    return buf


def _read(sock):
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    if n > MAX_MESSAGE:
        raise NetError("message too large")
    return _decode(_recv_exact(sock, n))


def _write(sock, msg):
    sock.sendall(_encode(msg))


def _fields(msg, spec, what):
    """Check a message's fields against {name: (types, required)}; anything else is refused."""
    extra = set(msg) - set(spec)
    if extra:
        raise NetError(f"{what}: unexpected {', '.join(sorted(extra))}")
    for name, (types, required) in spec.items():
        if name not in msg:
            if required:
                raise NetError(f"{what}: missing {name}")
            continue
        v = msg[name]
        if not isinstance(v, types) or (isinstance(v, bool) and bool not in (types if isinstance(types, tuple) else (types,))):
            raise NetError(f"{what}: {name} has the wrong type")
    return msg


def _hex(v, nbytes, what):
    if not isinstance(v, str) or len(v) != 2 * nbytes:
        raise NetError(f"{what} must be {nbytes} bytes of hex")
    try:
        return bytes.fromhex(v)
    except ValueError:
        raise NetError(f"{what} must be hex") from None


def _transcript(cert_fingerprint, nonce_joiner, nonce_host):
    return b"|".join([FORMAT.encode(), bytes.fromhex(cert_fingerprint), nonce_joiner, nonce_host])


def _mac(key, label, transcript):
    return hmac.new(key, label + b"|" + transcript, hashlib.sha256).hexdigest()


# Requests: the same whether they arrive over the network or come from the command line on the host itself.

_S, _N, _ON = str, (int, float), (str, _NONE)
REQUESTS = {
    # op: ({arg: (types, required)}, permission checked here; kansai.collab checks the rest)
    "whoami": ({}, None),
    "members": ({}, "view"),
    "invites": ({}, "invite"),
    "invite": ({"role": (_S, False), "for_user": (_ON, False), "expires": (_N, False), "uses": (int, False)}, None),
    "cancel_invite": ({"invite": (_S, True)}, None),
    "grant": ({"target": (_S, True), "permissions": (list, True)}, None),
    "revoke": ({"target": (_S, True), "permissions": (list, True)}, None),
    "set_role": ({"user": (_S, True), "role": (_S, True)}, None),
    "suspend": ({"machine": (_S, True), "suspended": (bool, False)}, None),
    "remove": ({"target": (_S, True)}, None),
    "set_contribution": ({"target": (_ON, False), "minimum": (dict, False), "maximum": (dict, False)}, None),
    "set_server": ({"address": (_ON, True), "fingerprint": (_ON, False)}, None),
    "log": ({"last": (int, False)}, "manage_members"),
    "addresses": ({}, "manage_members"),
    "set_retention": ({"days": (int, True)}, None),
    "forget": ({"user": (_S, True)}, None),
    "ban": ({"target": (_S, True)}, None),
    "unban": ({"address": (_S, True)}, None),
    "status": ({"status": (dict, True)}, None),
    "leave": ({}, None),
    "jobs": ({}, "view"),
    "job_take": ({}, "train"),
    "job_submit": ({"id": (_S, True), "result": (_S, True)}, "train"),
    "models": ({}, "download_model"),
    "model_read": ({"name": (_S, True), "file": (int, True), "offset": (int, True), "length": (int, True)}, "download_model"),
    "rekey": ({"key": (_S, True)}, None),
}
MAX_RESULT = 700_000  # base64 characters: a 4,096-token job at k = 8 is about 262,000
CHANGES = {"invite", "cancel_invite", "grant", "revoke", "set_role", "suspend", "remove", "set_contribution", "set_server", "leave",
           "set_retention", "forget", "ban", "unban",
           "job_submit"}  # a rejected result can suspend the machine
_STATUS = {"paused": (bool, False), "reason": (_ON, False), "allowed": (dict, False), "ceiling": (dict, False),
           "floor": (dict, False), "last_sleep": (_N, False), "working": (bool, False), "note": (_ON, False)}


def _status(st):
    """A machine's status report, checked: shares are numbers for cpu, gpu and ram, texts at most 200 characters."""
    _fields(st, _STATUS, "status")
    for k in ("allowed", "ceiling", "floor"):
        d = st.get(k, {})
        if set(d) - {"cpu", "gpu", "ram"} or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d.values()):
            raise NetError(f"status: {k} holds shares of cpu, gpu and ram")
    for k in ("reason", "note"):
        if st.get(k) is not None and len(st[k]) > 200:
            raise NetError(f"status: {k} is at most 200 characters")
    return st


def whoami(collab, actor):
    """Who a user or machine is in the run, what it may do and what its owner asks of it."""
    if actor in collab.state["users"]:
        uid, machine = actor, None
    else:
        machine = collab.state["machines"][actor]
        uid = machine["user"]
    user = collab.state["users"][uid]
    out = dict(run=collab.state["run"], user=uid, user_name=user["name"], role=user["role"],
               permissions=sorted(collab.permissions(actor)), server=collab.server)
    if machine is not None:
        out.update(machine=actor, machine_name=machine["name"], contribution=dataclasses.asdict(collab.contribution(actor)))
    return out


def _admit(collab, actor, op, args):
    """A request's shape and the sender's right to make it, checked before anything is done."""
    if op not in REQUESTS:
        raise NetError(f"unknown request {op!r}")
    spec, permission = REQUESTS[op]
    if not isinstance(args, dict):
        raise NetError(f"{op}: arguments must be an object")
    _fields(args, spec, op)
    if not collab.permissions(actor):
        raise CollabError("this machine or user was removed or suspended")
    if permission:
        collab.require(actor, permission)


def _submit_args(args):
    if len(args["result"]) > MAX_RESULT:
        raise NetError("result too large")
    if not re.fullmatch(r"[0-9a-f]{32}", args["id"]):
        raise NetError("not a job id")
    try:
        return base64.b64decode(args["result"], validate=True)
    except ValueError:
        raise NetError("the result isn't base64") from None


def handle(collab, actor, op, args, board=None, jobs=None, models=None):
    """Carry out one request for `actor`, a user or machine id, and return its result. `board` holds the machines' latest
    status reports, `jobs` the run's `kansai.jobs.JobBoard`, `models` its `kansai.models.Catalog`. Raises `CollabError`
    or `NetError` with the reason when refused."""
    _admit(collab, actor, op, args)
    board = {} if board is None else board
    if op == "whoami":
        return whoami(collab, actor)
    if op == "members":
        out = collab.members()
        for u in out:
            for m in u["machines"]:
                m["live"] = board.get(m["id"])
        return out
    if op == "invites":
        return collab.invites()
    if op == "invite":
        return dict(code=collab.invite(actor, role=args.get("role", "worker"), for_user=args.get("for_user"),
                                       expires=args.get("expires", 24 * 3600), uses=args.get("uses", 1)))
    if op == "cancel_invite":
        return collab.cancel_invite(actor, args["invite"])
    if op in ("grant", "revoke"):
        if not all(isinstance(p, str) for p in args["permissions"]):
            raise NetError(f"{op}: permissions are names")
        return getattr(collab, op)(actor, args["target"], *args["permissions"])
    if op == "set_role":
        return collab.set_role(actor, args["user"], args["role"])
    if op == "suspend":
        return collab.suspend(actor, args["machine"], args.get("suspended", True))
    if op == "remove":
        return collab.remove(actor, args["target"])
    if op == "set_contribution":
        for d in (args.get("minimum") or {}, args.get("maximum") or {}):
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d.values()):
                raise NetError("set_contribution: shares are numbers")
        try:
            return collab.set_contribution(actor, args.get("target"), args.get("minimum"), args.get("maximum"))
        except ValueError as e:
            raise CollabError(str(e)) from None
    if op == "set_server":
        if args["address"] is not None:
            _address(args["address"])
            if args.get("fingerprint") is None:
                raise CollabError("moving the run needs the new server's certificate fingerprint")
            _hex(args["fingerprint"], 32, "fingerprint")
        return collab.set_server(actor, args["address"], args.get("fingerprint"))
    if op == "log":
        return collab.log()[-max(1, args.get("last", 50)):]
    if op == "addresses":
        return collab.addresses()
    if op == "set_retention":
        return collab.set_retention(actor, args["days"])
    if op == "forget":
        return collab.forget(actor, args["user"])
    if op == "ban":
        return dict(addresses=collab.ban(actor, args["target"]))
    if op == "unban":
        return collab.unban(actor, args["address"])
    if op == "status":
        if actor not in collab.state["machines"]:
            raise CollabError("only a machine reports a status")
        board[actor] = dict(_status(args["status"]), t=time.time(), online=True)
        return None
    if op == "leave":
        if actor not in collab.state["machines"]:
            raise CollabError("only a machine can leave; a user is removed by someone above them")
        return collab.remove(actor, actor)
    if op == "rekey":
        if actor not in collab.state["machines"]:
            raise CollabError("only a machine has a key")
        _hex(args["key"], 32, "key")
        return collab.rekey(actor, args["key"])
    if op in ("models", "model_read"):
        from .models import ModelError
        if models is None:
            return [] if op == "models" else None
        try:
            if op == "models":
                return models.listing()
            data = models.read(args["name"], args["file"], args["offset"], args["length"])
        except ModelError as e:
            raise NetError(str(e)) from None
        except OSError:
            raise NetError("the host couldn't read that model") from None
        if args["file"] == 0 and args["offset"] == 0:
            collab._log(actor, "model_download", name=args["name"])
        return dict(data=base64.b64encode(data).decode())
    if jobs is None or jobs.config is None:
        if op == "jobs":
            return None
        raise CollabError("this run has no jobs")
    if op == "jobs":
        return jobs.status()
    if actor not in collab.state["machines"]:
        raise CollabError("only a machine takes and returns jobs")
    if op == "job_take":
        got = jobs.take(actor)
        return None if got is None else dict(id=got[0], job=base64.b64encode(got[1]).decode(), model=jobs.config["model"])
    if op == "job_submit":
        result = _submit_args(args)
        reason = jobs.submit(actor, args["id"], result, trusted=collab.can(actor, "trusted_updates"))
        if reason is not None and jobs.rejections(actor) >= MAX_REJECTIONS:
            collab.auto_suspend(actor, f"{MAX_REJECTIONS} results failed their check within a day")
        return dict(accepted=reason is None, reason=reason)


def _address(address):
    host, sep, port = str(address).rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise NetError(f"{address!r} isn't host:port")
    return host.strip("[]"), int(port)


def _file_room():
    """Connections the host can take without running out of file descriptors. Apps on macOS start with a soft limit of
    256: a few hundred idle connections then left the host unable to accept anyone or save its own state. So raise the
    soft limit as far as the hard one allows (to 65,536), and keep 256 descriptors back for files."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            soft = want
        except (ValueError, OSError):
            pass
    return max(16, min(MAX_CONNECTIONS, soft - 256))


def _source_key(ip):
    """Where a connection comes from, for limits and the lockout: an IPv4 address, or an IPv6 address's /64, since one
    machine usually holds a whole /64 and could otherwise count as billions of sources."""
    import ipaddress
    try:
        a = ipaddress.ip_address(str(ip).split("%")[0])
    except ValueError:
        return str(ip)
    if a.version == 4:
        return str(a)
    if a.ipv4_mapped is not None:
        return str(a.ipv4_mapped)
    return str(ipaddress.ip_network(f"{a}/64", strict=False))


# The host.

class Host:
    """Serves one run from its directory (see `kansai.collab`). `start` runs it in a background thread; `call` makes a
    request as a user or machine from this same process, as the command line on the host does."""

    def __init__(self, path, bind="0.0.0.0", port=PORT, discovery_port=DISCOVERY_PORT, clock=time.time):
        self.path, self.bind, self.port, self.discovery_port = path, bind, port, discovery_port
        self.collab = Collab(path, clock)
        self.cert, self.key, self.fingerprint = make_certificate(path)
        try:
            from .jobs import JobBoard
            self.jobs = JobBoard(path)
        except ImportError:  # jobs need NumPy; the rest of hosting doesn't
            self.jobs = None
        from .models import Catalog
        self.models = Catalog(path)
        self.board, self.sessions = {}, {}  # machine -> status; writer -> [machine, permissions last told]
        self._reporters = {}                # machine -> the session whose reports the board shows
        self._open_count, self._per_source, self._answered, self._downloads = 0, {}, {}, {}
        self.max_connections = MAX_CONNECTIONS
        self.discovery_error = None
        self._loop = self._thread = self._server = self._error = None

    # Running.

    @staticmethod
    def running(path):
        """The lock of a host process serving this run ({pid, port, fingerprint}), or None."""
        try:
            with open(os.path.join(path, "server.lock"), encoding="utf-8") as f:
                lock = json.load(f)
            os.kill(lock["pid"], 0)
            return lock
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def start(self):
        self.max_connections = _file_room()
        lock = Host.running(self.path)
        if lock is not None:
            raise NetError(f"this run is already hosted by process {lock['pid']} on port {lock['port']}")
        ready = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(ready,), name="kansai-host", daemon=True)
        self._thread.start()
        ready.wait(15)
        if self._error is not None:
            raise NetError(f"couldn't start the host: {self._error}")
        with open(os.path.join(self.path, "server.lock"), "w", encoding="utf-8") as f:
            json.dump(dict(pid=os.getpid(), port=self.port, fingerprint=self.fingerprint), f)
        return self

    def stop(self):
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop).result(10)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)
        lock = Host.running(self.path)
        if lock is not None and lock["pid"] == os.getpid():
            os.remove(os.path.join(self.path, "server.lock"))

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def call(self, actor, op, **args):
        """A request as `actor` from this process, handled on the host's thread like any other."""
        return asyncio.run_coroutine_threadsafe(self._call(actor, op, args), self._loop).result(60)

    async def _call(self, actor, op, args):
        result = handle(self.collab, actor, op, args, self.board, self.jobs, self.models)
        if op in CHANGES:
            await self._enforce()
        return result

    def _run(self, ready):
        loop = self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.set_ciphers(CIPHERS)
            ctx.load_cert_chain(self.cert, self.key)
            self._server = loop.run_until_complete(asyncio.start_server(self._connection, self.bind, self.port, ssl=ctx,
                                                                        ssl_handshake_timeout=HANDSHAKE_TIMEOUT))
            self.port = self._server.sockets[0].getsockname()[1]
            if self.discovery_port is not None:
                try:
                    loop.run_until_complete(loop.create_datagram_endpoint(lambda: _Discovery(self), local_addr=("0.0.0.0", self.discovery_port),
                                                                          reuse_port=True, allow_broadcast=True))
                except OSError as e:
                    self.discovery_error = str(e)
        except Exception as e:  # reported by start()
            self._error = e
            ready.set()
            return
        ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)  # connections still being read: end them before the loop goes
            for t in pending:
                t.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _shutdown(self):
        self._server.close()
        for w in list(self.sessions):
            w.close()
        await self._server.wait_closed()

    def _moved(self):
        fp = self.collab.server_fingerprint
        return (self.collab.server, fp) if self.collab.server and fp != self.fingerprint else None

    # Connections.

    async def _connection(self, reader, writer):
        try:
            source = _source_key((writer.get_extra_info("peername") or ("?",))[0])
        except Exception:
            source = "?"
        if self._open_count >= self.max_connections or self._per_source.get(source, 0) >= MAX_PER_SOURCE:
            writer.close()
            return
        self._open_count += 1
        self._per_source[source] = self._per_source.get(source, 0) + 1
        try:
            hello = await _aread(reader, HANDSHAKE_TIMEOUT, PREAUTH_MESSAGE)
            if hello.get("type") != "hello" or hello.get("format") != FORMAT:
                return await self._refuse(writer, f"this host speaks {FORMAT}")
            moved = self._moved()
            if moved:
                return await _awrite(writer, dict(type="redirect", address=moved[0], fingerprint=moved[1]))
            if hello.get("mode") == "join":
                await self._join(reader, writer, hello, source)
            elif hello.get("mode") == "session":
                if await self._open(writer, hello, source):
                    await self._serve(reader, writer)
            else:
                await self._refuse(writer, "unknown mode")
        except (NetError, CollabError, asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, ssl.SSLError, OSError):
            pass
        except Exception:  # a bug in handling one connection mustn't take others down; the connection just ends
            pass
        finally:
            self._open_count -= 1
            self._per_source[source] -= 1
            if not self._per_source[source]:
                del self._per_source[source]
            entry = self.sessions.pop(writer, None)
            if entry is not None and self._reporters.get(entry[0]) is writer:  # the session that was reporting has gone
                del self._reporters[entry[0]]
                self.board[entry[0]]["online"] = False
            writer.close()

    async def _refuse(self, writer, reason):
        await _awrite(writer, dict(type="refused", reason=reason))

    async def _join(self, reader, writer, hello, source):
        _fields(hello, {"type": (_S, True), "format": (_S, True), "mode": (_S, True), "nonce": (_S, True)}, "hello")
        nonce_j = _hex(hello["nonce"], 32, "nonce")
        try:
            self.collab._unlocked(source)
        except CollabError as e:
            return await self._refuse(writer, str(e))
        offered = self.collab.open_invites()[:MAX_INVITES_OFFERED]
        if not offered:
            return await self._refuse(writer, "this run has no open invites")
        nonce_h = secrets.token_bytes(32)
        await _awrite(writer, dict(type="challenge", nonce=nonce_h.hex(), invites=[dict(id=i, salt=s, rounds=r) for i, s, r in offered]))
        msg = await _aread(reader, HANDSHAKE_TIMEOUT, PREAUTH_MESSAGE)
        _fields(msg, {"type": (_S, True), "proofs": (list, True), "machine": (_S, True), "user": (_ON, False), "key": (_S, True)}, "join")
        if msg["type"] != "join" or len(msg["proofs"]) != len(offered) or not all(isinstance(p, str) for p in msg["proofs"]):
            raise NetError("malformed join")
        if not 0 < len(msg["machine"]) <= 64 or len(msg.get("user") or "") > 64:
            return await self._refuse(writer, "names are 1 to 64 characters")
        _hex(msg["key"], 32, "key")
        transcript = _transcript(self.fingerprint, nonce_j, nonce_h)
        proofs = {i: p for (i, _, _), p in zip(offered, msg["proofs"])}
        matched = {}

        def proved(iid, inv):
            key = bytes.fromhex(inv["hash"])
            if iid in proofs and hmac.compare_digest(_mac(key, b"join", transcript), proofs[iid]):
                matched.update(id=iid, key=key)
                return True
            return False

        try:
            _, mid = self.collab.join_by_proof(proved, msg["machine"], msg["key"], msg.get("user"), source)
        except CollabError as e:
            return await self._refuse(writer, str(e))
        await _awrite(writer, dict(type="welcome", invite=matched["id"], proof=_mac(matched["key"], b"host", transcript),
                                   whoami=whoami(self.collab, mid)))

    async def _open(self, writer, hello, source):
        _fields(hello, {"type": (_S, True), "format": (_S, True), "mode": (_S, True), "machine": (_S, True), "secret": (_S, True)}, "hello")
        secret = _hex(hello["secret"], 32, "secret")
        m = self.collab.state["machines"].get(hello["machine"])
        if m is None or m["removed"] or not hmac.compare_digest(m["key"], hashlib.sha256(secret).hexdigest()):
            return await self._refuse(writer, "this machine isn't a member of the run")
        perms = self.collab.permissions(hello["machine"])
        if not perms:
            return await self._refuse(writer, "this machine or its user is suspended or removed")
        if sum(e[0] == hello["machine"] for e in self.sessions.values()) >= MAX_SESSIONS_PER_MACHINE:
            return await self._refuse(writer, f"this machine already has {MAX_SESSIONS_PER_MACHINE} sessions open")
        self.sessions[writer] = [hello["machine"], perms, [float(REQUEST_BURST), time.monotonic()]]
        await _awrite(writer, dict(type="ready", whoami=whoami(self.collab, hello["machine"])))
        return True

    async def _serve(self, reader, writer):
        while writer in self.sessions:
            msg = await _aread(reader, IDLE_TIMEOUT)
            if msg.get("type") != "request" or not isinstance(msg.get("id"), int) or not isinstance(msg.get("op"), str):
                raise NetError("malformed request")
            mid, op = self.sessions[writer][0], msg["op"]
            try:
                now = time.monotonic()
                bucket = self.sessions[writer][2]
                bucket[0] = min(REQUEST_BURST, bucket[0] + (now - bucket[1]) * REQUESTS_PER_SECOND)
                bucket[1] = now
                if bucket[0] < 1:
                    raise NetError("too many requests; slow down")
                bucket[0] -= 1
                args = msg.get("args", {})
                if op in ("job_submit", "model_read") and self.jobs is not None:
                    result = await self._off_loop(mid, op, args)
                else:
                    result = handle(self.collab, mid, op, args, self.board, self.jobs, self.models)
                reply = dict(type="response", id=msg["id"], ok=True, result=result)
            except (CollabError, NetError) as e:
                reply = dict(type="response", id=msg["id"], ok=False, error=str(e))
            try:
                frame = _encode(reply)
            except NetError as e:  # e.g. an answer over the size limit
                reply = dict(type="response", id=msg["id"], ok=False, error=str(e))
                frame = _encode(reply)
            await self._reply(writer, frame)
            if reply["ok"] and op == "status":
                self._reporters[mid] = writer
            if reply["ok"] and op in CHANGES:
                await self._enforce()

    async def _off_loop(self, mid, op, args):
        """A teacher's check or a disk read runs on a worker thread; its checks before and its changes to the run after
        run here, on the loop, the only thread that touches the run's state and log."""
        _admit(self.collab, mid, op, args)
        loop = asyncio.get_running_loop()
        if op == "model_read":
            from .models import ModelError
            try:
                data = await loop.run_in_executor(None, self.models.read, args["name"], args["file"], args["offset"], args["length"])
            except ModelError as e:
                raise NetError(str(e)) from None
            except OSError:
                raise NetError("the host couldn't read that model") from None
            if args["file"] == 0 and args["offset"] == 0 and time.monotonic() - self._downloads.get((mid, args["name"]), -math.inf) > 3600:
                self._downloads[(mid, args["name"])] = time.monotonic()  # logged once an hour, not once per read
                self.collab._log(mid, "model_download", name=args["name"])
            return dict(data=base64.b64encode(data).decode())
        if self.jobs.config is None:
            raise CollabError("this run has no jobs")
        result = _submit_args(args)
        trusted = self.collab.can(mid, "trusted_updates")
        reason = await loop.run_in_executor(None, self.jobs.submit, mid, args["id"], result, trusted)
        if reason is not None and self.jobs.rejections(mid) >= MAX_REJECTIONS:
            self.collab.auto_suspend(mid, f"{MAX_REJECTIONS} results failed their check within a day")
        return dict(accepted=reason is None, reason=reason)

    async def _reply(self, writer, frame):
        """An answer to the session's own request. Only this session's handler waits on its writer, so waits never
        overlap; a reader that stops for WRITE_TIMEOUT, or falls SEND_BUFFER behind, is closed."""
        writer.write(frame)
        if writer.transport.get_write_buffer_size() > SEND_BUFFER:
            raise NetError("this machine stopped reading")
        await asyncio.wait_for(writer.drain(), WRITE_TIMEOUT)

    def _push(self, writer, msg):
        """A notice to a session from someone else's request: queued without waiting, so a machine that stops reading
        can't hold up the owner; one too far behind is closed instead."""
        writer.write(_encode(msg))
        if writer.transport.get_write_buffer_size() > SEND_BUFFER:
            raise NetError("this machine stopped reading")

    async def _enforce(self):
        """Close the sessions of machines that may no longer do anything; tell the others whose permissions changed."""
        moved = self._moved()
        for w, entry in list(self.sessions.items()):
            mid, told = entry[0], entry[1]
            try:
                if moved:
                    self._push(w, dict(type="redirect", address=moved[0], fingerprint=moved[1]))
                    raise _Done
                perms = self.collab.permissions(mid)
                if not perms:
                    self._push(w, dict(type="revoked", reason="this machine or its user was suspended or removed"))
                    raise _Done
                if perms != told:
                    entry[1] = perms
                    self._push(w, dict(type="changed", whoami=whoami(self.collab, mid)))
            except Exception:  # told to go, gone already, or too far behind: either way the session ends here
                self.sessions.pop(w, None)
                w.close()


class _Done(Exception):
    pass


class _Discovery(asyncio.DatagramProtocol):
    def __init__(self, host):
        self.host, self.transport = host, None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        """Answer with the port alone: the run's name and certificate are for those who prove an invite. Once a second
        per address at most, and the answer is barely larger than the question, so it can't amplify a flood."""
        h, now = self.host, time.monotonic()
        if data != _PROBE or h._answered.get(addr[0], -math.inf) > now - DISCOVERY_EVERY or not h.collab.open_invites() or h._moved():
            return
        if len(h._answered) > 4096:
            h._answered.clear()
        h._answered[addr[0]] = now
        self.transport.sendto(json.dumps(dict(format=FORMAT, port=h.port)).encode(), addr)


def discover(timeout=1.0, port=DISCOVERY_PORT):
    """Hosts on the local network (and this machine) with open invites: [{address}]. What they say about
    themselves is unchecked; joining checks the host."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    found = {}
    try:
        for target in ("255.255.255.255", "127.0.0.1"):
            try:
                s.sendto(_PROBE, (target, port))
            except OSError:
                pass
        end = time.monotonic() + timeout
        while (left := end - time.monotonic()) > 0:
            if not select.select([s], [], [], left)[0]:
                break
            data, (ip, _) = s.recvfrom(4096)
            try:
                d = json.loads(data)
                if d.get("format") == FORMAT and isinstance(d.get("port"), int) and 0 < d["port"] < 65536:
                    address = f"{ip}:{d['port']}"
                    found[address] = dict(address=address)
            except (ValueError, AttributeError):
                continue
    finally:
        s.close()
    # This machine answers the broadcast on its own network address as well as on loopback: keep it once, as loopback.
    loop_ports = {a.rsplit(":", 1)[1] for a in found if a.startswith("127.")}
    return [v for a, v in found.items() if a.startswith("127.") or a.rsplit(":", 1)[1] not in loop_ports
            or not _is_own_address(a.rsplit(":", 1)[0])]


def _is_own_address(ip):
    """True if `ip` is one of this machine's addresses (a socket can bind to it)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as t:
            t.bind((ip, 0))
        return True
    except OSError:
        return False


# Machines.

def _redirect_target(current, msg):
    """Where a redirect points, refused if it isn't a plain host:port with a certificate fingerprint, or if it points at
    link-local, multicast or unspecified addresses (cloud metadata services live there), or from a remote host to this
    machine's own loopback."""
    address, fp = str(msg.get("address")), msg.get("fingerprint")
    host, _ = _address(address)
    _hex(fp, 32, "fingerprint")
    import ipaddress
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        raise NetError(f"the run moved to {address}, which doesn't resolve") from None
    here_local = ipaddress.ip_address(socket.getaddrinfo(_address(current)[0], None)[0][4][0]).is_loopback
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or (ip.is_loopback and not here_local):
            raise NetError(f"refusing a redirect to {address}: not an address a run moves to")
    return address, fp


def _connect(address, timeout):
    host, port = _address(address)
    raw = socket.create_connection((host, port), timeout=timeout)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # checked by fingerprint or by the code instead
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.set_ciphers(CIPHERS)
    try:
        sock = ctx.wrap_socket(raw, server_hostname=host)
    except (ssl.SSLError, OSError):
        raw.close()
        raise
    return sock, fingerprint(sock.getpeercert(binary_form=True))


def join(address, code, machine_name, user_name=None, timeout=30.0):
    """Join the run hosted at `address` ("host:port") with an invite code. Returns the machine's credentials, to keep
    private: {format, run, address, fingerprint, user, machine, secret, whoami}."""
    digits = normalize_code(code)  # a typo is caught before anything is sent
    expect = None
    for _ in range(MAX_REDIRECTS + 1):
        sock, seen = _connect(address, timeout)
        with sock:
            if expect is not None and seen != expect:
                raise NetError("the server the run moved to has a different certificate from the one the old host named")
            nonce_j = secrets.token_bytes(32)
            _write(sock, dict(type="hello", format=FORMAT, mode="join", nonce=nonce_j.hex()))
            msg = _read(sock)
            if msg["type"] == "redirect":
                address, expect = _redirect_target(address, msg)
                continue
            if msg["type"] == "refused":
                raise NetError(str(msg.get("reason")))
            if msg["type"] != "challenge" or not isinstance(msg.get("invites"), list) or len(msg["invites"]) > MAX_INVITES_OFFERED:
                raise NetError("the host sent something unexpected")
            nonce_h = _hex(msg.get("nonce"), 32, "nonce")
            keys = {}
            if sum(inv.get("rounds", 0) if isinstance(inv, dict) and isinstance(inv.get("rounds"), int) else 0
                   for inv in msg["invites"]) > MAX_TOTAL_ROUNDS:
                raise NetError("the host asked for more key-derivation work than any real run needs; not joining")
            for inv in msg["invites"]:
                if not (isinstance(inv, dict) and isinstance(inv.get("id"), str) and isinstance(inv.get("rounds"), int)
                        and 1 <= inv["rounds"] <= MAX_ROUNDS):
                    raise NetError("the host sent a malformed invite")
                _hex(inv.get("salt"), 16, "salt")
                keys[inv["id"]] = bytes.fromhex(_kdf(digits, inv["salt"], inv["rounds"]))
            transcript = _transcript(seen, nonce_j, nonce_h)
            secret = secrets.token_bytes(32)
            _write(sock, dict(type="join", proofs=[_mac(keys[inv["id"]], b"join", transcript) for inv in msg["invites"]],
                              machine=machine_name, user=user_name, key=hashlib.sha256(secret).hexdigest()))
            msg = _read(sock)
            if msg["type"] == "refused":
                raise NetError(str(msg.get("reason")))
            if msg["type"] != "welcome" or msg.get("invite") not in keys or not isinstance(msg.get("proof"), str):
                raise NetError("the host sent something unexpected")
            if not hmac.compare_digest(msg["proof"], _mac(keys[msg["invite"]], b"host", transcript)):
                raise NetError("the host couldn't prove it made this code, so this machine won't use it; something may be "
                               "between you and the host")
            who = msg.get("whoami") or {}
            return dict(format=FORMAT, run=who.get("run"), address=address, fingerprint=seen, user=who.get("user"),
                        machine=who.get("machine"), secret=secret.hex(), whoami=who)
    raise NetError("too many redirects")


class Session:
    """A machine's connection to its run's host, from the credentials `join` returned. If the run has moved, the session
    follows the host's redirect, and `creds` holds the new address and fingerprint for the caller to keep."""

    def __init__(self, creds, timeout=30.0):
        address, pinned = creds["address"], creds["fingerprint"]
        for _ in range(MAX_REDIRECTS + 1):
            sock, seen = _connect(address, timeout)
            if seen != pinned:
                sock.close()
                raise NetError(f"the host at {address} has a different certificate from the one this machine pinned when it "
                               "joined, so nothing was sent. If the run moved, its old host would have said so.")
            _write(sock, dict(type="hello", format=FORMAT, mode="session", machine=creds["machine"], secret=creds["secret"]))
            msg = _read(sock)
            if msg["type"] == "redirect":
                sock.close()
                address, pinned = _redirect_target(address, msg)
                continue
            if msg["type"] != "ready":
                sock.close()
                raise NetError(str(msg.get("reason", "the host refused")))
            break
        else:
            raise NetError("too many redirects")
        self.sock, self.whoami, self.notices, self._next = sock, msg.get("whoami") or {}, [], 1
        self.creds = dict(creds, address=address, fingerprint=pinned)
        self.moved = (address, pinned) != (creds["address"], creds["fingerprint"])

    def call(self, op, **args):
        """One request; returns its result or raises `NetError` with the host's reason."""
        if self.sock is None:
            raise NetError("this session is closed")
        rid, self._next = self._next, self._next + 1
        _write(self.sock, dict(type="request", id=rid, op=op, args=args))
        while True:
            msg = self._take(_read(self.sock))
            if msg["type"] == "response" and msg.get("id") == rid:
                if msg.get("ok"):
                    return msg.get("result")
                raise NetError(str(msg.get("error")))

    def poll(self, timeout=0.0):
        """Notices the host has sent since the last call (permissions changed, removed, moved), waiting up to `timeout`."""
        while self.sock is not None and select.select([self.sock], [], [], timeout)[0]:
            self._take(_read(self.sock))
            timeout = 0.0
        out, self.notices = self.notices, []
        return out

    def _take(self, msg):
        if msg["type"] == "changed":
            self.whoami = msg.get("whoami") or self.whoami
            self.notices.append(msg)
        elif msg["type"] in ("revoked", "redirect"):
            if msg["type"] == "redirect":
                address, pinned = _redirect_target(self.creds["address"], msg)
                self.creds = dict(self.creds, address=address, fingerprint=pinned)
                self.moved = True
            self.close()
            self.notices.append(msg)
            raise NetError(msg.get("reason") or f"the run moved to {msg.get('address')}")
        return msg

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
