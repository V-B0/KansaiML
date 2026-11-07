"""`kansai`: the command line for this machine's limits and for collaborative runs.

    kansai                      an interactive session (commands with or without a leading /)
    kansai status               this machine, its limits and its runs
    kansai limits --cpu 50% --gpu 60% --ram 40% --pause-below 10%
    kansai create NAME          a run hosted on this machine, owned by you
    kansai host                 serve it to other machines (port 7651)
    kansai invite --role worker a 16-digit code for another machine
    kansai join CODE [--host ADDRESS]
    kansai members | grant | revoke | role | suspend | resume | remove | contribution | move | log | leave
    kansai work                 give this machine to the run, within its limits

Every command takes `--json` and then prints only its result as JSON, for scripts and the app. State lives in
`~/.kansai` (or `$KANSAI_HOME`): `config.json` (limits, this machine's name, the current run), `hosted/<run>/` for runs
this machine hosts and `joined/<run>.json` for runs it joined, both readable by you alone.

On the host the command line acts as the owner's machine: directly on the run's files when no host is running, through
the running host otherwise, so that one process holds the run at a time.
"""

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time

from . import net
from .collab import PERMISSIONS, RANK, Collab, CollabError, normalize_code
from .net import Host, NetError, Session, handle

try:
    from importlib.metadata import version as _version
    VERSION = _version("kansaiml")
except Exception:
    VERSION = "1.0.0"


class CliError(Exception):
    pass


# Looks. The accent is Kansai's red; NO_COLOR or a pipe turns colour off.

class Style:
    def __init__(self, enabled):
        self.on = enabled
        truecolor = os.environ.get("COLORTERM") in ("truecolor", "24bit")
        self.codes = dict(
            red="38;2;200;40;40" if truecolor else "38;5;160", light="38;2;255;176;160" if truecolor else "38;5;217",
            dim="2", bold="1", green="38;5;114", yellow="38;5;221", gray="38;5;245")

    def __call__(self, text, *names):
        if not self.on or not names:
            return str(text)
        return "\033[" + ";".join(self.codes[n] for n in names) + "m" + str(text) + "\033[0m"


S = Style(sys.stdout.isatty() and "NO_COLOR" not in os.environ)


def _visible(s):
    return len(re.sub(r"\033\[[0-9;]*m", "", s))


def box(lines, width=None):
    width = width or max(_visible(l) for l in lines) + 2
    out = [S("╭" + "─" * width + "╮", "red")]
    for l in lines:
        out.append(S("│", "red") + " " + l + " " * (width - 1 - _visible(l)) + S("│", "red"))
    out.append(S("╰" + "─" * width + "╯", "red"))
    return "\n".join(out)


def clean(value):
    """Data from another machine, made safe to print: any control character (a terminal escape, a carriage return
    that overwrites a line) becomes "?". Applied to everything a host returns before it is shown."""
    if isinstance(value, str):
        return "".join(ch if ch.isprintable() else "?" for ch in value)
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    return value


def pct(x):
    return "—" if x is None else f"{x * 100:.0f}%"


# Parsing.

def share(text):
    """'50%', '50' or '0.5' -> 0.5. Without a % sign, numbers above 1 are percentages."""
    t = str(text).strip()
    try:
        v = float(t.rstrip("%")) / 100 if t.endswith("%") else float(t)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a share like 50% or 0.5") from None
    v = v / 100 if not t.endswith("%") and v > 1 else v
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is outside 0–100%")
    return v


def duration(text):
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", str(text))
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a duration like 30m, 24h or 7d")
    return float(m.group(1)) * dict(s=1, m=60, h=3600, d=86400, **{"": 1})[m.group(2)]


def shares(text):
    """'cpu=20%,gpu=10%' -> {'cpu': 0.2, 'gpu': 0.1}."""
    out = {}
    for part in filter(None, str(text).split(",")):
        k, sep, v = part.partition("=")
        if not sep or k.strip() not in ("cpu", "gpu", "ram"):
            raise argparse.ArgumentTypeError(f"{part!r} isn't like cpu=20%")
        out[k.strip()] = share(v)
    return out


def _rate(text):
    """'20MB', '500KB', '1GB' or a number of bytes -> bytes per second."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMG]?)B?\s*", str(text), re.I)
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a rate like 20MB")
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}[m.group(2).upper()]


def onoff(text):
    if str(text).lower() in ("on", "yes", "true", "1"):
        return True
    if str(text).lower() in ("off", "no", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("on or off")


# State on disk.

_LOCAL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}")


def local_name(text):
    """A run's name as a file name here, refused if it could reach outside ~/.kansai."""
    if not isinstance(text, str) or not _LOCAL.fullmatch(text) or ".." in text:
        raise CliError(f"{text!r} isn't a safe run name")
    return text


def _from_host(run, address):
    """A name for a run joined from a host: the host chose it, so it's reduced to safe characters first. A host named
    its run "../../Library/LaunchAgents/x" in a test, which would otherwise have been written outside ~/.kansai."""
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", str(run))[:48].replace("..", "_").strip("._-") or "run"
    return base, base + "@" + re.sub(r"[^A-Za-z0-9.-]", "_", address.rsplit(":", 1)[0])[:64].strip(".")


class Home:
    def __init__(self, root=None):
        self.root = root or os.environ.get("KANSAI_HOME") or os.path.expanduser("~/.kansai")
        for d in ("", "hosted", "joined"):
            os.makedirs(os.path.join(self.root, d), mode=0o700, exist_ok=True)
            if not os.path.islink(os.path.join(self.root, d)):
                os.chmod(os.path.join(self.root, d), 0o700)  # also when it was there already, made more open

    def _private(self, path, obj):
        """Write a file only this user can read, atomically: a temp file of its own (two processes never share one),
        flushed to disk, then renamed over the old one."""
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def _load(self, path, what):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise CliError(f"no {what} at {path}") from None
        except ValueError:
            raise CliError(f"the {what} at {path} is damaged; it can't be read") from None

    def lock(self, name):
        """An exclusive lock on one run's credentials, held while they're read, changed and written back, so two
        `kansai` processes can't interleave a key change and lock the machine out."""
        import contextlib
        import fcntl
        d = os.path.join(self.root, "locks")
        os.makedirs(d, mode=0o700, exist_ok=True)

        @contextlib.contextmanager
        def held():
            fd = os.open(os.path.join(d, local_name(name) + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        return held()

    def load_any(self, name, kind):
        return self.owner_creds(name) if kind == "hosted" else self.creds(name)

    @property
    def config(self):
        try:
            with open(os.path.join(self.root, "config.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def set_config(self, **changes):
        cfg = self.config
        cfg.update(changes)
        self._private(os.path.join(self.root, "config.json"), cfg)

    def machine_name(self):
        return self.config.get("machine_name") or _computer_name()

    def limits(self):
        from .resources import Limits
        return Limits(**self.config.get("limits", {}))

    def hosted(self):
        d = os.path.join(self.root, "hosted")
        return sorted(n for n in os.listdir(d) if os.path.exists(os.path.join(d, n, "state.json")))

    def joined(self):
        d = os.path.join(self.root, "joined")
        return sorted(n[:-5] for n in os.listdir(d) if n.endswith(".json"))

    def run_path(self, name):
        return os.path.join(self.root, "hosted", local_name(name))

    def owner_creds(self, name):
        return self._load(os.path.join(self.run_path(name), "owner.json"), "owner's credentials")

    def creds(self, name):
        return self._load(os.path.join(self.root, "joined", local_name(name) + ".json"), "machine's credentials")

    def save_creds(self, name, creds):
        self._private(os.path.join(self.root, "joined", local_name(name) + ".json"), creds)

    def save_any(self, name, kind, creds):
        """Keep a machine's credentials after a redirect or a new key: a joined run's whole record, or for a hosted run
        the owner's (whose address comes from the running host each time)."""
        if kind == "joined":
            self.save_creds(name, creds)
        else:
            keep = {k: v for k, v in creds.items() if k not in ("address", "fingerprint")}
            self._private(os.path.join(self.run_path(name), "owner.json"), keep)

    @property
    def models_dir(self):
        return os.path.join(self.root, "models")

    def pick(self, name=None):
        """The run a command is about: the one named, else the current one, else the only one."""
        runs = [(n, "hosted") for n in self.hosted()] + [(n, "joined") for n in self.joined()]
        if name is None:
            name = self.config.get("current")
            if name is None or name not in [n for n, _ in runs]:
                if len(runs) == 1:
                    return runs[0]
                if not runs:
                    raise CliError("no runs yet: `kansai create NAME` to host one, or `kansai join CODE` to join one")
                raise CliError(f"which run? {', '.join(n for n, _ in runs)} (pick with --run NAME or `kansai use NAME`)")
        for n, kind in runs:
            if n == name:
                return n, kind
        raise CliError(f"no run called {name!r}")


def _computer_name():
    try:
        out = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True, text=True, timeout=2).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return socket.gethostname().split(".")[0]


def _sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _chip():
    if sys.platform == "darwin":
        return _sysctl("machdep.cpu.brand_string") or None
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lower().startswith(("model name", "hardware", "cpu model")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _ram_bytes():
    if sys.platform == "darwin":
        return int(_sysctl("hw.memsize") or 0)
    try:
        from .resources import _read, parse_meminfo
        return parse_meminfo(_read("/proc/meminfo")).get("MemTotal", 0)
    except OSError:
        return 0


def lan_address():
    """This machine's address on its local network (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# Talking to a run: directly, through a host in this process, or through a host over the network.

def open_session(home, name, kind, creds):
    """A session for a run, keeping its credentials current: after a redirect, and after a new key that reached the host
    but wasn't saved here (the new secret is written down before it's sent, as `next_secret`)."""
    changed = False
    try:
        s = Session(creds)
    except NetError as e:
        if "isn't a member" not in str(e):
            raise
        with home.lock(name):  # maybe another process changed the key meanwhile, or one was cut short: read again
            disk = {k: v for k, v in home.load_any(name, kind).items()}
            for secret in (disk.get("secret"), disk.get("next_secret")):
                if secret and secret != creds.get("secret"):
                    try:
                        s = Session(dict(creds, secret=secret))
                        creds = dict(creds, secret=secret, rekeyed=disk.get("rekeyed", time.time()))
                        changed = True
                        break
                    except NetError:
                        continue
            else:
                raise
    if s.moved:
        creds, changed = dict(creds, address=s.creds["address"], fingerprint=s.creds["fingerprint"]), True
    if changed:
        creds.pop("next_secret", None)
        home.save_any(name, kind, creds)
    s.creds = creds
    return s


REKEY_EVERY = 7 * 86400


def rekey(home, name, kind, s):
    """Give this machine a new secret, in two steps so a crash can't lock it out: write the new one down, tell the host,
    then make it the secret."""
    with home.lock(name):
        disk = home.load_any(name, kind)
        if disk.get("secret") != s.creds.get("secret"):  # another kansai process got there first: keep its key
            s.creds = dict(s.creds, secret=disk["secret"], rekeyed=disk.get("rekeyed", time.time()))
            return s.creds
        new = os.urandom(32)
        creds = dict(s.creds, next_secret=new.hex())
        home.save_any(name, kind, creds)
        try:
            s.call("rekey", key=hashlib.sha256(new).hexdigest())
        except NetError as e:  # refused (e.g. changed less than a minute ago): the old secret stays
            creds.pop("next_secret")
            home.save_any(name, kind, creds)
            raise CliError(f"the host didn't take a new key: {e}") from None
        creds = dict(creds, secret=new.hex(), rekeyed=time.time())
        creds.pop("next_secret")
        home.save_any(name, kind, creds)
    s.creds = creds
    return creds


class Context:
    """What a command needs: the home directory, and hosts this process runs (the interactive session's /host)."""

    def __init__(self, home):
        self.home, self.hosts = home, {}

    def endpoint(self, name=None):
        name, kind = self.home.pick(name)
        if kind == "hosted":
            owner = self.home.owner_creds(name)
            if name in self.hosts:
                h = self.hosts[name]
                return name, kind, lambda op, **a: clean(h.call(owner["machine"], op, **a))
            lock = Host.running(self.home.run_path(name))
            if lock is None:
                c = Collab(self.home.run_path(name))
                return name, kind, lambda op, **a: clean(handle(c, owner["machine"], op, a))
            creds = dict(owner, address=f"127.0.0.1:{lock['port']}", fingerprint=lock["fingerprint"])
        else:
            creds = self.home.creds(name)
        home = self.home

        def call(op, **a):
            with open_session(home, name, kind, creds) as s:
                return clean(s.call(op, **a))
        return name, kind, call

    def resolve(self, call, who, kinds=("user", "machine")):
        """A user or machine id from an id or a name."""
        members = call("members")
        hits = []
        for u in members:
            if "user" in kinds and who in (u["id"], u["name"]):
                hits.append(u["id"])
            for m in u["machines"]:
                if "machine" in kinds and who in (m["id"], m["name"]):
                    hits.append(m["id"])
        hits = list(dict.fromkeys(hits))
        if not hits:
            raise CliError(f"nobody called {who!r} in this run")
        if len(hits) > 1:
            raise CliError(f"{who!r} could be {', '.join(hits)}: use the id")
        return hits[0]


# Commands. Each returns a result (printed as JSON with --json) and prints its own human form otherwise.

def safe_to_start(home, a, out):
    """Refuse to join, host or work while `kansai doctor` finds anything critical, unless --unsafe."""
    from .doctor import check
    critical = [f for f in check(home.root) if f["level"] == "critical"]
    if not critical:
        return
    if getattr(a, "unsafe", False):
        out and out(S(f"Going ahead despite {len(critical)} critical finding(s) (--unsafe): " + "; ".join(f["what"] for f in critical), "yellow"))
        return
    raise CliError("this machine isn't set up safely to take part: " + "; ".join(f"{f['what']} ({f['fix']})" for f in critical)
                   + ". Run `kansai doctor` for the list.")


def cmd_doctor(ctx, a, out):
    from .doctor import check, fix
    home = ctx.home
    changed = fix(home.root) if a.fix else 0
    found = check(home.root)
    if out:
        if a.fix:
            out(f"Fixed the permissions of {changed} file(s) and folder(s)." if changed else "Nothing to fix.")
        if not found:
            out(S("●", "green") + " Nothing found: this machine is set up safely to take part.")
        for f in found:
            out((S("● critical", "red") if f["level"] == "critical" else S("● warning ", "yellow")) + f"  {f['what']}" + S(f"\n    {f['fix']}", "gray"))
        out(S("KansaiML checks only its own files and this process; it never looks at anything else on your computer.", "gray"))
    return dict(findings=found, fixed=changed)


def cmd_status(ctx, a, out):
    from .resources import SystemProbe
    home = ctx.home
    try:
        r = SystemProbe().snapshot()
        reading = dataclasses.asdict(r)
    except Exception as e:  # the probe is macOS-only for now
        reading = dict(error=str(e))
    runs = []
    for n in home.hosted():
        lock = Host.running(home.run_path(n)) or ({"port": ctx.hosts[n].port, "fingerprint": ctx.hosts[n].fingerprint} if n in ctx.hosts else None)
        runs.append(dict(name=n, kind="hosted", role="owner", host=lock))
    for n in home.joined():
        c = home.creds(n)
        runs.append(dict(name=n, kind="joined", role=(c.get("whoami") or {}).get("role"), address=c["address"]))
    current = home.config.get("current")
    for r_ in runs:
        r_["current"] = r_["name"] == current or len(runs) == 1
    info = dict(name=home.machine_name(), chip=_chip(), cores=os.cpu_count(), ram_gb=round(_ram_bytes() / 2 ** 30, 1) or None)
    res = dict(machine=info, limits=dataclasses.asdict(home.limits()), reading=reading, runs=runs, version=VERSION)
    if out:
        L = home.limits()
        out(S(info["name"], "bold") + S(f"  {info['chip'] or ''} · {info['cores']} cores · {info['ram_gb']} GB", "gray"))
        out(f"  limits   cpu {S(pct(L.cpu), 'light')}  gpu {S(pct(L.gpu), 'light')}  ram {S(pct(L.ram), 'light')}  "
            f"{'adaptive' if L.adaptive else 'fixed'}, pauses below {pct(L.pause_below)}")
        if "error" not in reading:
            out(f"  now      cpu {pct(reading['cpu_total'])} in use · gpu {pct(reading['gpu_total'])} · "
                f"{reading['ram_available'] / 2 ** 30:.1f} GB free · memory pressure {dict({1: 'normal', 2: 'warning', 4: 'critical'}).get(reading['pressure'], reading['pressure'])}")
        if not runs:
            out(S("  no runs yet: create one or join one", "gray"))
        for r_ in runs:
            mark = S("●", "red") if r_["current"] else " "
            where = (f"hosting on :{r_['host']['port']}" if r_.get("host") else "not hosting") if r_["kind"] == "hosted" else f"host {r_['address']}"
            out(f"  {mark} {S(r_['name'], 'bold')}  {r_['role']} · {where}")
    return res


def cmd_limits(ctx, a, out):
    from .resources import Limits
    home = ctx.home
    cur = dataclasses.asdict(home.limits())
    for k in ("cpu", "gpu", "ram", "pause_below"):
        if getattr(a, k) is not None:
            cur[k] = getattr(a, k)
    if a.adaptive is not None:
        cur["adaptive"] = a.adaptive
    for k in ("cpu", "gpu", "ram"):
        if cur[k] <= 0:
            raise CliError(f"the {k} limit must be above 0%")
    try:
        Limits(**cur)
    except ValueError as e:
        raise CliError(str(e)) from None
    if any(getattr(a, k) is not None for k in ("cpu", "gpu", "ram", "pause_below", "adaptive")):
        home.set_config(limits=cur)
    if out:
        out(f"cpu {S(pct(cur['cpu']), 'light')}  gpu {S(pct(cur['gpu']), 'light')}  ram {S(pct(cur['ram']), 'light')}")
        out(("adaptive: gives way when other programs get busy" if cur["adaptive"] else "fixed: uses up to the limits whatever else runs")
            + f"; pauses when less than {pct(cur['pause_below'])} is free")
    return cur


def cmd_create(ctx, a, out):
    home = ctx.home
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", a.name):
        raise CliError("a run's name is letters, digits, '.', '_' or '-', up to 64")
    if a.name in home.hosted() or a.name in home.joined():
        raise CliError(f"there's already a run called {a.name}")
    secret = os.urandom(32)
    owner = a.owner or os.environ.get("USER") or "owner"
    c = Collab.create(home.run_path(a.name), run=a.name, owner=owner, machine=home.machine_name(), key=hashlib.sha256(secret).hexdigest())
    machine = c.machine_by_key(hashlib.sha256(secret).hexdigest())
    home._private(os.path.join(home.run_path(a.name), "owner.json"), dict(run=a.name, user=c.owner, machine=machine, secret=secret.hex()))
    home.set_config(current=a.name)
    if out:
        out(f"Created {S(a.name, 'bold')}, owned by {owner} on {home.machine_name()}.")
        out(S("As the owner you'll hold members' names, IP addresses and machine status; you decide how they're used "
              "(PRIVACY.md says what's kept).", "gray"))
        out(S("Next: `host` to let machines connect, then `invite` for a code.", "gray"))
    return dict(run=a.name, user=c.owner, machine=machine)


def _stop_on_signals():
    """Let SIGTERM, and SIGINT when a shell started us in the background with it ignored, end a long-running command the
    way Ctrl-C does, so it cleans up (a host removes its lock)."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
        signal.signal(signal.SIGINT, stop)


def cmd_host(ctx, a, out, background=False):
    home = ctx.home
    name, kind = home.pick(a.run)
    if kind != "hosted":
        raise CliError(f"{name} is hosted elsewhere; this machine joined it")
    if name in ctx.hosts:
        if a.stop:
            ctx.hosts.pop(name).stop()
            out and out(f"Stopped hosting {name}.")
            return dict(run=name, running=False)
        raise CliError(f"already hosting {name} on :{ctx.hosts[name].port}")
    if a.stop:
        raise CliError("this session isn't hosting it")
    safe_to_start(home, a, out)
    h = Host(home.run_path(name), bind=a.bind, port=a.port, discovery_port=None if a.no_discovery else net.DISCOVERY_PORT).start()
    res = dict(run=name, running=True, port=h.port, address=f"{lan_address()}:{h.port}", fingerprint=h.fingerprint,
               discovery=None if a.no_discovery else (h.discovery_error or "on"))
    if out:
        out(f"Hosting {S(name, 'bold')} at {S(res['address'], 'light')}")
        out(S(f"  certificate {h.fingerprint[:16]}…  machines check it when they join", "gray"))
        if h.discovery_error:
            out(S(f"  finding hosts by broadcast is off: {h.discovery_error}", "yellow"))
        out(S("  Machines outside this network need port {} forwarded to this one, or a server they can reach.".format(h.port), "gray"))
    if background:
        ctx.hosts[name] = h
        return res
    _stop_on_signals()
    if a.json:
        print(json.dumps(res), flush=True)
    else:
        out(S("Ctrl-C stops it.", "gray"))
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        h.stop()
    return None


def cmd_invite(ctx, a, out):
    name, kind, call = ctx.endpoint(a.run)
    for_user = ctx.resolve(call, a.for_user, ("user",)) if a.for_user else None
    res = call("invite", role=a.role, for_user=for_user, expires=a.expires, uses=a.uses)
    lock = Host.running(ctx.home.run_path(name)) if kind == "hosted" else None
    port = ctx.hosts[name].port if name in ctx.hosts else (lock or {}).get("port")
    res.update(run=name, address=f"{lan_address()}:{port}" if port else None, expires_in=a.expires)
    if out:
        what = f"another machine of {a.for_user}" if a.for_user else f"a new {a.role}"
        out(f"Invite for {what} to {S(name, 'bold')}, {a.uses} use{'s' if a.uses > 1 else ''}, valid for {_ago(a.expires)}:")
        out("")
        out("    " + S(res["code"], "bold", "red"))
        out("")
        out(f"On the other machine:  {S('kansai join ' + res['code'], 'light')}")
        if res["address"]:
            out(S(f"  On the same network it finds this host by itself; from elsewhere add --host {res['address']}", "gray"))
        elif kind == "hosted":
            out(S("  This run isn't being hosted yet: start `host` before they join.", "yellow"))
        out(S("The code is shown once. It isn't stored anywhere, only a slow hash of it.", "gray"))
    return res


def _ago(seconds):
    for unit, n in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= n:
            v = seconds / n
            return f"{v:.0f} {unit}{'s' if round(v) != 1 else ''}"
    return f"{seconds:.0f} s"


def cmd_invites(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    res = call("invites")
    if out:
        if not res:
            out(S("No open invites.", "gray"))
        for i in res:
            out(f"  {i['id']}  {i['role'] or 'another machine'}  {i['uses']} use(s) left, ends in {_ago(max(0, i['expires'] - time.time()))}")
    return res


def cmd_cancel(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    call("cancel_invite", invite=a.invite)
    out and out(f"Cancelled {a.invite}.")
    return dict(cancelled=a.invite)


JOIN_NOTICE = """Joining shares with the run's host, and with members who can view the run:
  - your name in the run and this machine's name ({machine})
  - this machine's IP address, which the host's log keeps
  - while `kansai work` runs: how much CPU, GPU and memory Kansai may use, and whether it's paused
The host can't run code here; it can send jobs and models only within the limits you set. See PRIVACY.md."""


def cmd_join(ctx, a, out):
    home = ctx.home
    normalize_code(a.code)  # catch a typo before looking for hosts
    safe_to_start(home, a, out)
    if out:
        out(S(JOIN_NOTICE.format(machine=a.name or home.machine_name()), "gray"))
        if not a.yes and sys.stdin.isatty():
            if input("Join? [y/N] ").strip().lower() not in ("y", "yes"):
                raise CliError("not joined")
    address = a.host
    if address is None:
        out and out(S("Looking for hosts on this network…", "gray"))
        found = net.discover(timeout=1.5)
        if not found:
            raise CliError("no host with open invites answered on this network; add --host ADDRESS:PORT")
        if len(found) > 1:
            raise CliError("several hosts answered: " + ", ".join(f["address"] for f in found) + "; pick one with --host")
        address = found[0]["address"]
    elif ":" not in address:
        address = f"{address}:{net.PORT}"
    creds = net.join(address, a.code, a.name or home.machine_name(), a.as_user)
    run, alt = _from_host(creds["run"], creds["address"])
    if run in home.hosted() or run in home.joined():
        run = alt
    if run in home.hosted() or run in home.joined():
        raise CliError(f"this machine already has a run called {run}")
    home.save_creds(run, creds)
    home.set_config(current=run)
    who = clean(creds["whoami"])
    if out:
        out(f"Joined {S(run, 'bold')} as {who['user_name']} ({who['role']}), this machine as {who['machine_name']}.")
        out(S(f"  host {creds['address']}, certificate pinned {creds['fingerprint'][:16]}…", "gray"))
        out(S("Next: `limits` to set what it may use, then `work`.", "gray"))
    return dict(run=run, address=creds["address"], whoami=who)


def cmd_members(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    res = call("members")
    if out:
        shown = [u for u in res if a.all or not u["removed"]]
        uw = max([len(u["name"]) for u in shown] + [4])
        mw = max([len(m["name"]) for u in shown for m in u["machines"] if a.all or not m["removed"]] + [4])
        for u in shown:
            role = S(f"{u['role']:<8}", "red" if u["role"] == "owner" else "light")
            out(f"{S(u['name'].ljust(uw), 'bold')}  {role}" + S(f"{u['id']}" + ("  removed" if u["removed"] else ""), "gray"))
            for m in u["machines"]:
                if m["removed"] and not a.all:
                    continue
                live = m.get("live") or {}
                if m["suspended"] or m["removed"]:
                    dot, state = S("○", "yellow"), S("suspended" if m["suspended"] else "removed", "yellow")
                elif not live.get("online"):
                    dot, state = S("○", "gray"), S("not working", "gray")
                elif live.get("paused"):
                    dot, state = S("●", "yellow"), S(f"paused: {live.get('reason')}", "yellow")
                else:
                    al = live.get("allowed") or {}
                    dot = S("●", "green")
                    state = f"{'working' if live.get('working') else 'ready':<8} cpu {pct(al.get('cpu')):>4}  gpu {pct(al.get('gpu')):>4}  ram {pct(al.get('ram')):>4}"
                out(f"  {dot} {m['name'].ljust(mw)}  {state}" + S(f"  {m['id']}", "gray"))
            extra = sorted(set(u["permissions"]) ^ set(_role_perms(u["role"])))
            if extra and not u["removed"]:
                out(S("    permissions: " + ", ".join(u["permissions"]), "gray"))
    return res


def _role_perms(role):
    from .collab import ROLES
    return ROLES.get(role, frozenset())


def cmd_change(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    op = a.command
    if op in ("grant", "revoke"):
        bad = set(a.permissions) - set(PERMISSIONS)
        if bad:
            raise CliError(f"unknown permission {', '.join(sorted(bad))}; they are {', '.join(PERMISSIONS)}")
        target = ctx.resolve(call, a.who)
        call(op, target=target, permissions=a.permissions)
        msg = f"{'Granted' if op == 'grant' else 'Revoked'} {', '.join(a.permissions)} {'to' if op == 'grant' else 'from'} {a.who}."
    elif op == "role":
        target = ctx.resolve(call, a.who, ("user",))
        call("set_role", user=target, role=a.role)
        msg = f"{a.who} is now {a.role}."
    elif op in ("suspend", "resume"):
        target = ctx.resolve(call, a.who, ("machine",))
        call("suspend", machine=target, suspended=op == "suspend")
        msg = f"{'Suspended' if op == 'suspend' else 'Resumed'} {a.who}."
    elif op == "remove":
        target = ctx.resolve(call, a.who)
        call("remove", target=target)
        msg = f"Removed {a.who}."
    out and out(msg)
    return dict(done=op, target=target)


def cmd_contribution(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    target = ctx.resolve(call, a.who) if a.who else None
    if a.min is not None or a.max is not None:
        call("set_contribution", target=target, minimum=a.min or {}, maximum=a.max or {})
        out and out(f"Set for {a.who or 'every machine'}: minimum {_shares(a.min)}, maximum {_shares(a.max)}. "
                    "A machine that can't give its minimum pauses.")
        return dict(target=target, minimum=a.min or {}, maximum=a.max or {})
    me = call("whoami")
    res = me.get("contribution")
    out and out(f"This machine: minimum {_shares((res or {}).get('minimum'))}, maximum {_shares((res or {}).get('maximum'))}")
    return res


def _shares(d):
    return ", ".join(f"{k} {pct(v)}" for k, v in (d or {}).items()) or "none"


def cmd_move(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    if a.back:
        call("set_server", address=None)
        out and out("Machines connect to this host again.")
        return dict(server=None)
    if not a.address or not a.fingerprint:
        raise CliError("give the new server's ADDRESS:PORT and --fingerprint (shown when it starts hosting)")
    call("set_server", address=a.address, fingerprint=a.fingerprint)
    out and out(f"Machines that reach this host are now sent to {a.address}.")
    return dict(server=a.address)


def cmd_log(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    res = call("log", last=a.last)
    addresses = call("addresses") if a.addresses else {}
    if a.addresses:
        for e in res:
            if e["detail"].get("source") in addresses:
                e["detail"]["address"] = addresses[e["detail"]["source"]]
    if out:
        names = {}
        for u in call("members"):
            names[u["id"]] = u["name"]
            names.update((m["id"], m["name"]) for m in u["machines"])
        for e in res:
            detail = " ".join(f"{k}={names.get(v, v) if isinstance(v, str) else v}" for k, v in e["detail"].items() if v not in (None, {}, []))
            out(S(time.strftime("%m-%d %H:%M", time.localtime(e["t"])), "gray") + f"  {e['action']:<18} {names.get(e['actor'], e['actor'] or '')}  " + S(detail, "gray"))
    return res


def cmd_forget(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    target = ctx.resolve(call, a.who, ("user",))
    call("forget", user=target)
    out and out(f"Forgot {a.who}: their names, keys and addresses are gone; the log keeps only random ids.")
    return dict(forgot=target)


def cmd_ban(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    if a.command == "unban":
        call("unban", address=a.who)
        out and out(f"{a.who} may join again.")
        return dict(unbanned=a.who)
    try:
        target = ctx.resolve(call, a.who, ("user",))
    except CliError:
        target = a.who  # not a member's name or id: an address
    n = call("ban", target=target)["addresses"]
    out and out(f"Banned {a.who}" + (f": removed, and {n} address(es) it joined from can't join again." if target != a.who else ": it can't join again."))
    return dict(banned=target, addresses=n)


def cmd_retention(ctx, a, out):
    _, _, call = ctx.endpoint(a.run)
    call("set_retention", days=a.days)
    out and out(f"Members' IP addresses are now kept for {a.days} days.")
    return dict(ip_retention_days=a.days)


def cmd_leave(ctx, a, out):
    home = ctx.home
    name, kind = home.pick(a.run)
    if kind == "hosted":
        raise CliError("you own this run; hand it over first or delete its folder yourself")
    _, _, call = ctx.endpoint(name)
    call("leave")
    os.remove(os.path.join(home.root, "joined", name + ".json"))
    out and out(f"Left {name}.")
    return dict(left=name)


def cmd_runs(ctx, a, out):
    runs = cmd_status(ctx, a, None)["runs"]
    if out:
        for r in runs:
            out(f"{S('●', 'red') if r['current'] else ' '} {r['name']}  {r['role']} ({r['kind']})")
    return runs


def cmd_use(ctx, a, out):
    name, _ = ctx.home.pick(a.name)
    ctx.home.set_config(current=name)
    out and out(f"Commands now act on {name}.")
    return dict(current=name)


def cmd_name(ctx, a, out):
    ctx.home.set_config(machine_name=a.name)
    out and out(f"This machine is now called {a.name} in new runs.")
    return dict(machine_name=a.name)


def cmd_work(ctx, a, out):
    """Give this machine to the run: report to the host and follow its limits, until Ctrl-C or the host removes it."""
    from .resources import Contribution, Governor
    home = ctx.home
    safe_to_start(home, a, out)
    name, kind = home.pick(a.run)
    if kind == "hosted":
        creds = home.owner_creds(name)
        lock = Host.running(home.run_path(name)) or ({"port": ctx.hosts[name].port, "fingerprint": ctx.hosts[name].fingerprint} if name in ctx.hosts else None)
        if lock is None:
            raise CliError("start `host` first")
        creds = dict(creds, address=f"127.0.0.1:{lock['port']}", fingerprint=lock["fingerprint"])
    else:
        creds = home.creds(name)
    s = open_session(home, name, kind, creds)
    if time.time() - s.creds.get("rekeyed", 0) > REKEY_EVERY:
        rekey(home, name, kind, s)
        out and out(S("Gave this machine a new secret (done weekly).", "gray"))

    teacher, model_hash = None, None
    if a.model == "auto":
        a.model = _fetch_teacher(home, s, a, out)
    if a.model:
        from .jobs import model_teacher
        from .llm import load
        out and out(S(f"Checking {a.model}…", "gray"))
        model_hash = _model_hash(home, a.model)
        teacher = model_teacher(load(a.model))

    def governor():
        try:  # jobs run on the CPU; otherwise the GPU counts too on a Mac (Linux builds run on the CPU)
            return Governor(home.limits(), Contribution(**s.whoami.get("contribution", {})),
                            uses_gpu=not a.cpu_only and teacher is None and sys.platform == "darwin"), None
        except ValueError as e:
            return None, f"can't contribute: {e}. Raise your limits or ask the owner to lower the minimum"

    def governed(tokens):
        gov.before_step()
        out_ = teacher(tokens)
        gov.after_step()
        return out_

    def report(st):
        s.call("status", status=st)
        if a.json:
            print(json.dumps(dict(st, run=name, t=time.time())), flush=True)
        elif out:
            al = st.get("allowed") or {}
            line = (S("paused: ", "yellow") + str(st["reason"])) if st["paused"] else \
                   (S("working" if st.get("working") else "ready", "green") + f"  may use cpu {pct(al.get('cpu'))} gpu {pct(al.get('gpu'))} "
                    f"ram {pct(al.get('ram'))}" + S(f"  {st.get('note') or ''}", "gray"))
            sys.stdout.write("\r\033[K" + line if S.on else line + "\n")
            sys.stdout.flush()

    gov, problem = governor()
    done = rejected = 0
    _stop_on_signals()
    if out:
        out(f"Working for {S(name, 'bold')}, within this machine's limits. Ctrl-C stops.")
        if teacher is None:
            out(S("No model given, so this machine only reports its state; `--model PATH` lets it take labelling jobs.", "gray"))
    try:
        while True:
            if gov is None:
                report(dict(paused=True, reason=problem, working=False))
            else:
                gov.check()
                job = None
                if teacher is not None and not gov.paused and "train" in s.whoami.get("permissions", []):
                    job = s.call("job_take")
                if job is not None and job["model"] != model_hash:
                    report(dict(gov.status(), working=False, note=f"the run's jobs need model {job['model'][:12]}…, not the one given"))
                    job = None
                if job is None:
                    report(dict(gov.status(), working=False, note="ready, no job" if teacher is not None else "ready, reporting only"))
                else:
                    from .jobs import JobError, run as run_job
                    report(dict(gov.status(), working=True, note=f"job {job['id'][:8]}"))
                    try:
                        result = run_job(base64.b64decode(job["job"]), governed, bytes.fromhex(model_hash))
                    except JobError as e:  # e.g. bigger than this machine takes: stop rather than take it again
                        raise CliError(f"this machine won't do the run's job: {e}") from None
                    verdict = s.call("job_submit", id=job["id"], result=base64.b64encode(result).decode())
                    done, rejected = done + verdict["accepted"], rejected + (not verdict["accepted"])
                    report(dict(gov.status(), working=False, note=f"{done} jobs accepted" + (f", {rejected} rejected: {verdict['reason']}" if rejected else "")))
                    continue  # straight to the next job
            for n in s.poll(timeout=a.interval):
                if n["type"] == "changed":
                    gov, problem = governor()
                    out and out("\n" + S("The run's rules for this machine changed.", "gray"))
    except KeyboardInterrupt:
        out and out("\nStopped.")
    except NetError as e:
        if s.moved and kind == "joined":
            home.save_creds(name, s.creds)
        raise CliError(f"the host ended this machine's session: {e}") from None
    finally:
        s.close()
    return dict(stopped=True, jobs_accepted=done, jobs_rejected=rejected)


def _fetch_teacher(home, s, a, out):
    """The model this run's jobs need, from the host if it isn't here yet."""
    from .models import ModelError, chunk_reader, fetch
    jobs = s.call("jobs")
    if not jobs:
        raise CliError("this run has no jobs, so there's no teacher to fetch")
    try:
        listing = [m for m in s.call("models") if m["hash"] == jobs["model"]]
    except NetError as e:
        raise CliError(f"{e}: ask the run's owner to grant this machine download_model") from None
    if not listing:
        raise CliError("the host doesn't share the model its jobs need; ask the owner to publish it (kansai models add)")
    try:
        return fetch(chunk_reader(s, listing[0]["name"]), listing[0], home.models_dir, rate=getattr(a, "limit_rate", None),
                     progress=_progress(out, listing[0]["name"]), max_size=getattr(a, "max_size", None) or 100e9)
    except ModelError as e:
        raise CliError(str(e)) from None


def _progress(out, label):
    last = [0.0]

    def show(done, total):
        if out and (time.monotonic() - last[0] > 0.5 or done == total):
            last[0] = time.monotonic()
            line = f"{label}: {done / 1e9:.2f} of {total / 1e9:.2f} GB ({done / max(total, 1):.0%})"
            sys.stdout.write("\r\033[K" + line if S.on else line + "\n")
            sys.stdout.flush()
    return show


def cmd_models(ctx, a, out):
    """Models the run shares. On the host: publish one (add) or stop sharing it (remove); on a machine: fetch one (get)."""
    from .models import Catalog, ModelError, chunk_reader, fetch
    home = ctx.home
    if a.action in ("add", "remove"):
        name, kind = home.pick(a.run)
        if kind != "hosted":
            raise CliError("models are published on the machine that hosts the run")
        try:
            if a.action == "add":
                if not (a.name and a.path):
                    raise CliError("give a NAME and the PATH of the model (a file, or a folder)")
                res = Catalog(home.run_path(name)).add(a.name, a.path)
                out and out(f"Sharing {a.name}: {res['size'] / 1e9:.2f} GB in {res['files']} file(s)" + S(f"  {res['hash'][:16]}…", "gray"))
                out and out(S("Machines with download_model can fetch it: kansai models get " + a.name, "gray"))
                out and out(S("Share only models whose licence lets you give them to this run's members.", "gray"))
                return res
            Catalog(home.run_path(name)).remove(a.name)
            out and out(f"Stopped sharing {a.name}.")
            return dict(removed=a.name)
        except ModelError as e:
            raise CliError(str(e)) from None
    name, kind = home.pick(a.run)
    creds = home.owner_creds(name) if kind == "hosted" else home.creds(name)
    if kind == "hosted":
        lock = Host.running(home.run_path(name))
        if lock is None:
            from .models import Catalog as C
            res = C(home.run_path(name)).listing()
            return _show_models(res, out)
        creds = dict(creds, address=f"127.0.0.1:{lock['port']}", fingerprint=lock["fingerprint"])
    with open_session(home, name, kind, creds) as s:
        listing = clean(s.call("models"))
        if a.action == "list":
            return _show_models(listing, out)
        entry = next((m for m in listing if m["name"] == a.name), None)
        if entry is None:
            raise CliError(f"the run shares no model called {a.name}")
        try:
            path = fetch(chunk_reader(s, entry["name"]), entry, a.to or home.models_dir, rate=a.limit_rate,
                         progress=_progress(out, entry["name"]), max_size=a.max_size or 100e9)
        except ModelError as e:
            raise CliError(str(e)) from None
    out and out(f"\nFetched {entry['name']}, checked: {path}")
    return dict(name=entry["name"], path=path, hash=entry["hash"])


def _show_models(listing, out):
    if out:
        if not listing:
            out(S("This run shares no models.", "gray"))
        for m in listing:
            out(f"{m['name']}  {m['size'] / 1e9:.2f} GB, {len(m['files'])} file(s)" + S(f"  {m['hash'][:16]}…", "gray"))
    return listing


def cmd_rekey(ctx, a, out):
    home = ctx.home
    name, kind = home.pick(a.run)
    creds = home.owner_creds(name) if kind == "hosted" else home.creds(name)
    if kind == "hosted":
        lock = Host.running(home.run_path(name))
        if lock is None:
            raise CliError("start `host` first: the host records the new key")
        creds = dict(creds, address=f"127.0.0.1:{lock['port']}", fingerprint=lock["fingerprint"])
    with open_session(home, name, kind, creds) as s:
        rekey(home, name, kind, s)
    out and out("This machine has a new secret; the old one no longer works.")
    return dict(rekeyed=True)


def _model_hash(home, path):
    """A model's SHA-256, remembered by path, size and modification time so a big file is hashed once."""
    from .jobs import hash_model
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"
    known = home.config.get("model_hashes", {})
    if key not in known:
        known = dict(known, **{key: hash_model(path).hex()})
        home.set_config(model_hashes=known)
    return known[key]


def cmd_community(ctx, a, out):
    """Kansai Odysseus 1.0, the community run: whether its owner has opened it (a signed announcement on the website),
    and, for the owner, making the key and the announcement. Nothing here runs in the background."""
    from . import community as cm
    try:
        if a.action == "keygen":
            pub = cm.keygen()
            trusted = pub == cm.OWNER_KEY
            if out:
                out(f"The community key is in {cm.key_path()} (only you can read it). Keep a copy somewhere safe: without it "
                    "no announcement can be signed, and a new key means a new release.")
                out(f"Public key: {pub}")
                out(S("This copy of KansaiML trusts it." if trusted else
                      "This copy of KansaiML trusts a different key: set community.OWNER_KEY to the key above.",
                      "gray" if trusted else "red"))
            return dict(public_key=pub, key_file=cm.key_path(), trusted=trusted)
        if a.action == "announce":
            if not a.summary:
                raise CliError("an announcement needs --summary: one or two sentences on what the run is")
            payload = dict(run=a.name, status=a.status, summary=a.summary,
                           issued=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            for k in ("opens", "expires"):
                if getattr(a, k):
                    payload[k] = getattr(a, k)
            join = {k: v for k, v in (("how", a.how), ("host", a.host), ("fingerprint", a.fingerprint)) if v}
            if join:
                payload["join"] = join
            links = []
            for link in a.link or []:
                title, _, url = link.partition("=")
                if not url:
                    raise CliError(f"--link is TITLE=https://..., not {link!r}")
                links.append(dict(title=title, url=url))
            if links:
                payload["links"] = links
            doc = cm.announce(payload)
            cm.read(json.dumps(doc))   # what every reader will do, before anything is written
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(doc, f, indent=1)
                f.write("\n")
            if out:
                out(f"Signed and written to {a.out}: {a.name}, {a.status}.")
                out(S("It shows on the website, in `kansai community` and in the app once that file is published (commit and "
                      "push it). To take it down, announce --status closed, or delete the file.", "gray"))
            return dict(payload, written=a.out)
        st = cm.status(url=a.url, file=a.file)
        if out:
            if not st["verified"]:
                out(st["reason"] + ".")
            else:
                mark = {"open": ("open", "green"), "paused": ("paused", "yellow")}.get(st["status"], (st["status"], "gray"))
                out(S(st["run"], "bold") + " · " + S(mark[0], mark[1]) + S("  signed by KansaiML's owner", "gray"))
                out(st["summary"])
                if st.get("opens"):
                    out(f"Opens: {st['opens']}")
                j = st.get("join") or {}
                if j.get("how"):
                    out(f"How to join: {j['how']}")
                if j.get("host"):
                    out(f"Host: {j['host']}" + (f"  fingerprint {j['fingerprint']}" if j.get("fingerprint") else ""))
                for l in st.get("links", []):
                    out(f"{l.get('title', 'Link')}: {l['url']}")
        return st
    except cm.CommunityError as e:
        raise CliError(str(e))


def cmd_jobs(ctx, a, out):
    """The run's labelling jobs: their state, or (on the host) add some or pack the accepted results for training."""
    home = ctx.home
    if a.action == "status":
        _, _, call = ctx.endpoint(a.run)
        res = call("jobs")
        if out:
            out("This run has no jobs." if res is None else f"{res['pending']} waiting, {res['out']} out, {res['done']} done, {res['rejected']} rejected" + S(f"  model {res['model'][:12]}…", "gray"))
        return res
    name, kind = home.pick(a.run)
    if kind != "hosted":
        raise CliError("jobs are added and packed on the machine that hosts the run")
    from .jobs import JobBoard
    board = JobBoard(home.run_path(name))
    if a.action == "pack":
        if not a.out:
            raise CliError("give --out FILE.hzip")
        n = board.pack(a.out)
        out and out(f"Packed {n} jobs' labels into {a.out}.")
        return dict(jobs=n, out=a.out)
    if not (a.tokens and a.teacher):
        raise CliError("give --tokens FILE (.u16, .u32 or .npy) and --teacher MODEL")
    import numpy as np
    from .llm import load
    tokens = np.load(a.tokens) if a.tokens.endswith(".npy") else np.fromfile(a.tokens, "<u2" if a.tokens.endswith(".u16") else "<u4")
    vocab = load(a.teacher).cfg.vocab_size
    ids = board.add(tokens, a.teacher, vocab, k=a.k, context=a.context, shard=a.shard)
    from .models import Catalog
    shared = Catalog(home.run_path(name)).add("teacher", a.teacher)  # so machines can fetch it: kansai work --model auto
    out and out(f"Added {len(ids)} jobs over {len(tokens):,} tokens (top {a.k} labels, windows of {a.context}).")
    out and out(S(f"Sharing the teacher as 'teacher' ({shared['size'] / 1e9:.2f} GB) with machines that have download_model.", "gray"))
    return dict(added=len(ids), tokens=int(len(tokens)), model=shared["hash"])


# The parser.

HELP = """{title}

{h_machine}
  status          this machine, its limits and its runs
  limits          how much CPU, GPU and memory Kansai may use here
  name            this machine's name in runs
  doctor          check this machine is set up safely to take part (--fix repairs)

{h_runs}
  create NAME     a run hosted on this machine, owned by you
  host            let other machines connect (port 7651)
  join CODE       join a run with a 16-digit invite code
  runs, use NAME  list your runs; pick the one commands act on
  leave           leave a run this machine joined

{h_members}
  members         who's in, and what each machine is doing
  invite          a code for a new member or another machine
  invites, cancel open invites; cancel one
  grant, revoke   permissions for a user or one machine
  role            change a user's role
  suspend, resume stop a machine for now; let it back
  remove          remove a user or machine
  forget          erase a removed member's names, keys and addresses
  ban, unban      keep a member or an address out of the run
  retention DAYS  how long members' IP addresses are kept (default 90)
  contribution    the least and most a machine must and may give
  move            send machines to a server elsewhere
  log             the run's audit log

{h_work}
  work            give this machine to the run, within its limits
  jobs            the run's labelling jobs; on the host, add or pack them
  models          models the run shares; publish one on the host, or get one
  rekey           give this machine a new secret (done weekly by work)

{h_community}
  community       is Kansai Odysseus 1.0, the community run, open? (checks the website once)

Every command takes --json. kansai COMMAND --help shows its options.
With no command, kansai opens an interactive session."""


def print_help():
    print(HELP.format(title=S("KansaiML", "bold") + S(f" {VERSION}", "gray") + "  this machine's limits and collaborative runs",
                      h_machine=S("This machine", "red"), h_runs=S("Runs", "red"), h_members=S("Members (owner and admins)", "red"),
                      h_work=S("Work", "red"), h_community=S("Community", "red")))


def parser():
    p = argparse.ArgumentParser(prog="kansai", add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--version", action="version", version=f"kansai {VERSION}")
    sub = p.add_subparsers(dest="command")

    def cmd(name, fn, help, run=True):
        c = sub.add_parser(name, help=help, description=help)
        c.set_defaults(fn=fn)
        c.add_argument("--json", action="store_true", help="print only the result, as JSON")
        if run:
            c.add_argument("--run", help="which run (default: the current one)")
        return c

    cmd("status", cmd_status, "this machine, its limits and its runs", run=False)
    c = cmd("limits", cmd_limits, "show or set how much of this machine Kansai may use", run=False)
    for r in ("cpu", "gpu", "ram"):
        c.add_argument(f"--{r}", type=share, help=f"the most of the {r.upper()} it may use, e.g. 50%%")
    c.add_argument("--adaptive", type=onoff, help="on: give way when other programs get busy")
    c.add_argument("--pause-below", dest="pause_below", type=share, help="pause when less than this share is free")
    c = cmd("create", cmd_create, "create a run hosted on this machine, owned by you", run=False)
    c.add_argument("name")
    c.add_argument("--owner", help="your name in the run (default: your login)")
    c = cmd("host", cmd_host, "serve a run to other machines")
    c.add_argument("--port", type=int, default=net.PORT)
    c.add_argument("--bind", default="0.0.0.0", help="address to listen on (default: all)")
    c.add_argument("--no-discovery", action="store_true", help="don't answer broadcasts from machines looking for hosts")
    c.add_argument("--stop", action="store_true", help="stop hosting (interactive session)")
    c.add_argument("--unsafe", action="store_true", help="host even though `kansai doctor` finds something critical")
    c = cmd("invite", cmd_invite, "make an invite code")
    c.add_argument("--role", default="worker", choices=[r for r in RANK if r != "owner"])
    c.add_argument("--for", dest="for_user", help="another machine for this existing user instead of a new user")
    c.add_argument("--expires", type=duration, default=24 * 3600, help="e.g. 30m, 24h, 7d (default 24h)")
    c.add_argument("--uses", type=int, default=1)
    cmd("invites", cmd_invites, "open invites")
    c = cmd("cancel", cmd_cancel, "cancel an invite")
    c.add_argument("invite")
    c = cmd("join", cmd_join, "join a run with an invite code", run=False)
    c.add_argument("code")
    c.add_argument("--yes", action="store_true", help="don't ask before joining (you've read what the host will see)")
    c.add_argument("--unsafe", action="store_true", help="join even though `kansai doctor` finds something critical")
    c.add_argument("--host", help="the host's address[:port]; found on this network if left out")
    c.add_argument("--name", help="this machine's name in the run")
    c.add_argument("--as", dest="as_user", help="your name in the run")
    c = cmd("members", cmd_members, "who is in the run, their machines and how each is doing")
    c.add_argument("--all", action="store_true", help="include removed members")
    for op, help in (("grant", "give permissions to a user or machine"), ("revoke", "take permissions away")):
        c = cmd(op, cmd_change, help)
        c.add_argument("who")
        c.add_argument("permissions", nargs="+", metavar="permission", help=", ".join(PERMISSIONS))
    c = cmd("role", cmd_change, "change a user's role")
    c.add_argument("who")
    c.add_argument("role", choices=[r for r in RANK if r != "owner"])
    for op, help in (("suspend", "stop a machine for now"), ("resume", "let a suspended machine back"), ("remove", "remove a user or machine")):
        c = cmd(op, cmd_change, help)
        c.add_argument("who")
    c = cmd("contribution", cmd_contribution, "the least and most a machine must and may give (owner)")
    c.add_argument("who", nargs="?", help="a user or machine (default: every machine)")
    c.add_argument("--min", type=shares, help="e.g. cpu=20%%,gpu=10%%")
    c.add_argument("--max", type=shares, help="e.g. cpu=50%%,ram=40%%")
    c = cmd("move", cmd_move, "send machines to a server elsewhere (owner)")
    c.add_argument("address", nargs="?")
    c.add_argument("--fingerprint")
    c.add_argument("--back", action="store_true", help="machines connect to this host again")
    c = cmd("log", cmd_log, "the run's audit log")
    c.add_argument("--last", type=int, default=30)
    c.add_argument("--addresses", action="store_true", help="show the IP addresses still kept beside their pseudonyms")
    c = cmd("forget", cmd_forget, "erase a removed member's names, keys and addresses (on request, e.g. under the GDPR)")
    c.add_argument("who")
    c = cmd("ban", cmd_ban, "keep a member (and the addresses they joined from) or an address out of the run")
    c.add_argument("who", help="a member's name or id, or an IP address")
    c = cmd("unban", cmd_ban, "let a banned address join again")
    c.add_argument("who", help="the IP address")
    c = cmd("retention", cmd_retention, "how many days the run keeps members' IP addresses (owner)")
    c.add_argument("days", type=int)
    cmd("leave", cmd_leave, "leave a run this machine joined")
    cmd("runs", cmd_runs, "the runs this machine hosts or joined", run=False)
    c = cmd("use", cmd_use, "pick the run commands act on", run=False)
    c.add_argument("name")
    c = cmd("name", cmd_name, "this machine's name in runs it creates or joins", run=False)
    c.add_argument("name")
    c = cmd("work", cmd_work, "give this machine to the run, within its limits")
    c.add_argument("--interval", type=float, default=5.0, help="seconds between reports")
    c.add_argument("--cpu-only", action="store_true", help="don't use the GPU")
    c.add_argument("--model", help="the run's teacher model on this machine, or auto to fetch it from the host")
    c.add_argument("--unsafe", action="store_true", help="work even though `kansai doctor` finds something critical")
    c.add_argument("--limit-rate", dest="limit_rate", type=_rate, help="with --model auto: the most it may download, e.g. 20MB (per second)")
    c.add_argument("--max-size", dest="max_size", type=_rate, help="with --model auto: the largest model it accepts (default 100GB)")
    c = cmd("models", cmd_models, "models the run shares; publish one on the host, or fetch one")
    c.add_argument("action", nargs="?", default="list", choices=["list", "add", "remove", "get"])
    c.add_argument("name", nargs="?")
    c.add_argument("path", nargs="?", help="add: the model's file or folder")
    c.add_argument("--to", help="get: where to put it (default ~/.kansai/models)")
    c.add_argument("--limit-rate", dest="limit_rate", type=_rate, help="get: the most it may download, e.g. 20MB (per second)")
    c.add_argument("--max-size", dest="max_size", type=_rate, help="get: the largest model it accepts, e.g. 400GB (default 100GB)")
    cmd("rekey", cmd_rekey, "give this machine a new secret for the run")
    c = cmd("doctor", cmd_doctor, "check this machine is set up safely to take part", run=False)
    c.add_argument("--fix", action="store_true", help="make KansaiML's folders 0700 and files 0600 (never deletes)")
    c = cmd("community", cmd_community, "Kansai Odysseus 1.0, the community run: is it open? (owner: keygen, announce)", run=False)
    c.add_argument("action", nargs="?", default="status", choices=["status", "keygen", "announce"])
    c.add_argument("--url", help="status: where the announcement is (default: the KansaiML website)")
    c.add_argument("--file", help="status: read the announcement from a file instead")
    c.add_argument("--name", default="Kansai Odysseus 1.0", help="announce: the run's name")
    c.add_argument("--status", default="open", choices=["open", "paused", "closed", "finished"], help="announce: its state")
    c.add_argument("--summary", help="announce: one or two sentences on what the run is")
    c.add_argument("--opens", help="announce: when it opens, UTC, e.g. 2026-12-01T18:00:00Z")
    c.add_argument("--expires", help="announce: when the announcement stops being shown, UTC")
    c.add_argument("--how", help="announce: how to join, in a sentence")
    c.add_argument("--host", help="announce: the host's address[:port], if machines join it directly")
    c.add_argument("--fingerprint", help="announce: the host's certificate fingerprint")
    c.add_argument("--link", action="append", help="announce: TITLE=https://..., repeatable")
    c.add_argument("--out", default="docs/community.json", help="announce: the file to write (default docs/community.json)")
    c = cmd("jobs", cmd_jobs, "the run's labelling jobs; on the host, add some or pack the results")
    c.add_argument("action", nargs="?", default="status", choices=["status", "add", "pack"])
    c.add_argument("--tokens", help="add: a token file (.u16, .u32 or .npy)")
    c.add_argument("--teacher", help="add: the model whose labels the jobs ask for")
    c.add_argument("--k", type=int, default=8, help="add: labels per position")
    c.add_argument("--context", type=int, default=512, help="add: window length")
    c.add_argument("--shard", type=int, default=4096, help="add: tokens per job")
    c.add_argument("--out", help="pack: the teacher pack to write (.hzip)")
    return p


def run(argv, ctx, background_host=False):
    """Parse and run one command line. Returns its exit status."""
    p = parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return e.code or 0
    if a.command is None or (a.help and a.command is None):
        print_help()
        return 0
    out = None if a.json else print
    try:
        if a.fn is cmd_host:
            res = cmd_host(ctx, a, out, background=background_host)
        else:
            res = a.fn(ctx, a, out)
        if a.json and res is not None:
            print(json.dumps(res, ensure_ascii=False))
        return 0
    except (CliError, CollabError, NetError, OSError, ValueError) as e:
        if a.json:
            print(json.dumps(dict(error=clean(str(e)))))
        else:
            e = clean(str(e))
            print(S("error: ", "red", "bold") + str(e), file=sys.stderr)
        return 1


# The interactive session.

SLASH = ["help", "exit", "status", "limits", "create", "host", "invite", "invites", "cancel", "join", "members", "grant",
         "revoke", "role", "suspend", "resume", "remove", "contribution", "move", "log", "leave", "runs", "use", "name", "work", "jobs",
         "models", "rekey", "forget", "retention", "doctor", "ban", "unban", "community", "clear"]


def _context_line(ctx):
    home = ctx.home
    try:
        name, kind = home.pick()
    except CliError:
        return S("  no run yet · /create NAME or /join CODE", "gray")
    if kind == "hosted":
        lock = Host.running(home.run_path(name))
        port = ctx.hosts[name].port if name in ctx.hosts else (lock or {}).get("port")
        where = f"hosting on :{port}" if port else "not hosting"
        role = "owner"
    else:
        c = home.creds(name)
        where, role = f"host {c['address']}", (c.get("whoami") or {}).get("role", "?")
    L = home.limits()
    return S(f"  {name} · {role} · {where} · limits cpu {pct(L.cpu)} gpu {pct(L.gpu)} ram {pct(L.ram)}", "gray")


def interactive(ctx):
    try:
        import readline
        hist = os.path.join(ctx.home.root, "history")
        try:
            readline.read_history_file(hist)
        except OSError:
            pass
        readline.set_history_length(1000)

        def complete(text, state):
            buf = readline.get_line_buffer()
            if " " in buf.lstrip():
                return None
            opts = [("/" if buf.lstrip().startswith("/") else "") + s for s in SLASH if s.startswith(text.lstrip("/"))]
            return opts[state] if state < len(opts) else None
        readline.set_completer(complete)
        readline.set_completer_delims(" ")
        readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "") else "tab: complete")
    except ImportError:
        readline = None
    home = ctx.home
    print(box([S("✻ ", "red") + S("KansaiML", "bold") + S(f" {VERSION}", "gray"), "",
               S("/help", "light") + " for commands, " + S("/exit", "light") + " to leave",
               S(f"this machine: {home.machine_name()}", "gray")]))
    try:
        while True:
            print()
            print(_context_line(ctx))
            try:
                line = input(S("❯ ", "red") if not S.on else "\001\033[38;5;160m\002❯ \001\033[0m\002")
            except EOFError:
                print()
                break
            line = line.strip()
            if not line:
                continue
            words = shlex.split(line[1:] if line.startswith("/") else line)
            if readline is not None and words and words[0] == "join":  # an invite code doesn't belong in a history file
                readline.remove_history_item(readline.get_current_history_length() - 1)
            if words[0] in ("exit", "quit", "q"):
                break
            if words[0] == "clear":
                print("\033[2J\033[H", end="")
                continue
            if words[0] in ("help", "?"):
                print_help()
                print(S("\nIn this session `host` keeps running in the background while you type; `host --stop` ends it.", "gray"))
                continue
            try:
                run(words, ctx, background_host=True)
            except KeyboardInterrupt:
                print()
    except KeyboardInterrupt:
        print()
    finally:
        for h in ctx.hosts.values():
            h.stop()
        if ctx.hosts:
            print(S("Stopped hosting.", "gray"))
        if readline is not None:
            try:
                readline.write_history_file(hist)
            except OSError:
                pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ctx = Context(Home())
    if not argv and sys.stdin.isatty():
        interactive(ctx)
        return 0
    return run(argv, ctx)


if __name__ == "__main__":
    sys.exit(main())
