"""Collaboration: who may join a training run, and what each user and machine may do.

This is the first part of training across several machines: membership, with no networking yet. The owner's machine
hosts a run, or points members at a server elsewhere (`set_server`). Machines join with an invite: a 16-digit code,
shown as four groups of four. Fifteen digits are random and the last is a check digit, so a mistyped digit is caught at
once. A code is single-use unless made otherwise, expires, and carries a fixed role. The host keeps only a slow salted
hash of it and can't show it again, and a source that sends several wrong codes is locked out for a while. A joining
machine registers its own key, and from then on it is known by that key, never by the code. Over the network
(`kansai.net`) the key is the hash of a secret only the machine keeps, and the code itself never leaves the joiner.

Roles, highest first: owner, admin, trusted, worker, viewer. Permissions:
    view             see the run's progress and metrics
    train            take work and send back updates
    trusted_updates  updates applied without being checked against another machine's
    download_model   fetch checkpoints
    upload_data      add training data
    invite           make invite codes for roles below one's own
    manage_members   grant, revoke, suspend or remove users and machines below one's own role
    manage_run       start, stop and change the run, and move its server
A user has their role's permissions, plus any granted, minus any revoked. A machine has its user's, minus any revoked
for that machine alone: a machine can be narrowed but never given more than its user. Nobody can change a user of their
own role or higher, or grant a permission they don't hold. Anyone may narrow, suspend or remove their own machines, but a
restriction is lifted only by whoever placed it or someone who outranks them with `manage_members`: a member can't
undo the owner's suspension of their machine. The owner can't be narrowed or removed, only replaced with
`transfer_ownership`. An invite carries its maker's authority: once the maker is removed, or no longer outranks the role
it invites, the code stops working. Names are 1 to 64 printable characters.

With `manage_run`, the owner also sets how much of a machine's CPU, GPU and memory it must be able to give and may give
(`set_contribution`), for the whole run, one user's machines or one machine; `kansai.resources` pauses a machine that
can't give its minimum.

The run's `state.json` holds each open invite's slow hash, and over the network that hash, not the code, is what a
joiner proves it knows. So anyone who reads `state.json` can join with any open invite: the file is the run's most
sensitive, kept readable by its owner only, and an invite is short-lived. Only a key exchange made for this (a PAKE)
would avoid it.

Every change is appended to `audit.jsonl`, each entry holding the hash of the one before, so `verify_log` catches an
entry edited or removed anywhere in the history. It can't catch the host rewriting the whole chain. Lockouts live in
memory and end when the host restarts.
"""

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import time

FORMAT = "kansai-collab-1"
PERMISSIONS = ("view", "train", "trusted_updates", "download_model", "upload_data", "invite", "manage_members", "manage_run")
ROLES = {
    "owner": frozenset(PERMISSIONS),
    "admin": frozenset(PERMISSIONS) - {"manage_run"},
    "trusted": frozenset({"view", "train", "trusted_updates", "download_model"}),
    "worker": frozenset({"view", "train"}),
    "viewer": frozenset({"view"}),
}
RANK = {"viewer": 0, "worker": 1, "trusted": 2, "admin": 3, "owner": 4}
KDF_ROUNDS = 100_000
MAX_FAILURES, FAILURE_WINDOW, LOCKOUT = 5, 60.0, 600.0
MAX_OPEN_INVITES = 50  # per user: each is in state.json, which every change rewrites
_NO_HASH = "0" * 64


class CollabError(Exception):
    """A refused or malformed request; the message says why."""


def check_digit(digits):
    """The Luhn check digit for a string of digits."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 == 0 else 1)
        total += d - 9 if d > 9 else d
    return str(-total % 10)


def normalize_code(code):
    """The 16 digits of an invite code typed with or without spaces and dashes. Refuses a malformed or mistyped one."""
    digits = "".join(ch for ch in str(code) if ch not in " -")
    if len(digits) != 16 or any(ch not in "0123456789" for ch in digits):
        raise CollabError("an invite code is 16 digits")
    if check_digit(digits[:15]) != digits[15]:
        raise CollabError("that code has a typo: its last digit doesn't match the others")
    return digits


def _check_name(name, what):
    """Names show up in other members' terminals and windows: printable characters only, no outer spaces."""
    if not isinstance(name, str) or not 0 < len(name) <= 64 or not name.isprintable() or name != name.strip():
        raise CollabError(f"a {what} name is 1 to 64 printable characters")
    return name


def _new_code():
    body = f"{secrets.randbelow(10 ** 15):015d}"
    digits = body + check_digit(body)
    return "-".join(digits[i:i + 4] for i in range(0, 16, 4))


def _id(prefix):
    return f"{prefix}-{secrets.token_hex(4)}"


def _kdf(digits, salt_hex, rounds):
    return hashlib.pbkdf2_hmac("sha256", digits.encode(), bytes.fromhex(salt_hex), rounds).hex()


class Collab:
    """A run's members, invites and audit log, kept in a directory. Each method that changes something takes the acting
    user or machine id first, checks that it may, then saves and logs. A machine acts with its own permissions."""

    def __init__(self, path, clock=time.time):
        try:
            with open(os.path.join(path, "state.json"), encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, ValueError) as e:
            raise CollabError(f"{path} is not a Kansai collaboration: {e}") from None
        if not isinstance(state, dict) or state.get("format") != FORMAT:
            raise CollabError(f"{path} is not a Kansai collaboration")
        self._open(path, clock, state)

    def _open(self, path, clock, state):
        self.path, self.clock, self.state, self._failures = path, clock, state, {}
        self._last, self._seq = _NO_HASH, 0
        log = os.path.join(path, "audit.jsonl")
        if os.path.exists(log):
            with open(log, "rb") as f:
                lines = f.read().splitlines()
            if lines:
                self._last, self._seq = hashlib.sha256(lines[-1]).hexdigest(), len(lines)

    @classmethod
    def create(cls, path, run, owner, machine, key, kdf_rounds=KDF_ROUNDS, clock=time.time):
        """A new run hosted by `owner` (a display name) on `machine`, whose public key is `key`."""
        if os.path.exists(os.path.join(path, "state.json")):
            raise CollabError(f"{path} already holds a collaboration")
        for name, what in ((run, "run"), (owner, "owner"), (machine, "machine")):
            _check_name(name, what)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", run) or ".." in run:
            raise CollabError("a run's name is letters, digits, '.', '_' or '-', up to 64 (it becomes a file name)")
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
        uid, mid = _id("u"), _id("m")
        state = dict(format=FORMAT, run=run, server=None, kdf_rounds=kdf_rounds, invites={},
                     users={uid: dict(name=owner, role="owner", granted=[], revoked=[], removed=False)},
                     machines={mid: dict(name=machine, user=uid, key=key, revoked=[], suspended=False, removed=False, joined=clock())})
        self = cls.__new__(cls)
        self._open(path, clock, state)
        self._save()
        self._log(uid, "create", run=run, user=uid, machine=mid)
        return self

    # Who may do what.

    @property
    def owner(self):
        return next(u for u, v in self.state["users"].items() if v["role"] == "owner")

    @property
    def server(self):
        """Where members should connect, or None for the owner's machine."""
        return self.state["server"]

    def permissions(self, who):
        """What a user or machine may do now: nothing if it was removed or suspended."""
        if who in self.state["users"]:
            u = self.state["users"][who]
            return frozenset() if u["removed"] else frozenset((ROLES[u["role"]] | set(u["granted"])) - set(u["revoked"]))
        m = self._machine(who)
        if m["removed"] or m["suspended"]:
            return frozenset()
        return self.permissions(m["user"]) - set(m["revoked"])

    def can(self, who, permission):
        return permission in self.permissions(who)

    def require(self, who, permission):
        if not self.can(who, permission):
            raise CollabError(f"{self._name(who)} may not {permission}")

    def machine_by_key(self, key):
        """The machine registered with this public key, or None if there is none or it was removed."""
        return next((m for m, v in self.state["machines"].items() if v["key"] == key and not v["removed"]), None)

    def members(self):
        """Every user with their role and permissions, and their machines."""
        out = []
        for uid, u in self.state["users"].items():
            machines = [dict(id=m, name=v["name"], suspended=v["suspended"], removed=v["removed"], permissions=sorted(self.permissions(m)))
                        for m, v in self.state["machines"].items() if v["user"] == uid]
            out.append(dict(id=uid, name=u["name"], role=u["role"], removed=u["removed"], permissions=sorted(self.permissions(uid)), machines=machines))
        return out

    def invites(self):
        """Open invites, oldest first. The codes themselves are not kept."""
        now = self.clock()
        return [dict(id=i, role=v["role"], for_user=v["for_user"], by=v["by"], expires=v["expires"], uses=v["uses"])
                for i, v in self.state["invites"].items() if self._live(v, now)]

    def _prune(self, now):
        """Drop invites that are cancelled, used up or expired, so state.json doesn't grow with every invite ever made;
        the audit log keeps their history."""
        for i in [i for i, v in self.state["invites"].items() if v["cancelled"] or v["uses"] <= 0 or v["expires"] <= now]:
            del self.state["invites"][i]

    def _live(self, inv, now):
        """An invite can be used: not cancelled, used up or expired, and its maker still may make it."""
        if inv["cancelled"] or inv["uses"] <= 0 or inv["expires"] <= now:
            return False
        by = self.state["users"].get(inv["by"])
        if by is None or by["removed"] or "invite" not in self.permissions(inv["by"]):
            return False
        if inv["for_user"] is None:
            return RANK[inv["role"]] < RANK[by["role"]]
        target = self.state["users"].get(inv["for_user"])
        if target is None or target["removed"]:
            return False
        return inv["for_user"] == inv["by"] or ("manage_members" in self.permissions(inv["by"]) and RANK[by["role"]] > RANK[target["role"]])

    # Invites and joining.

    def invite(self, actor, role="worker", for_user=None, expires=24 * 3600, uses=1):
        """A new invite code for a new user of `role`, or for another machine of `for_user`. Shown only this once."""
        uid = self._actor(actor, "invite")
        if for_user is not None:
            if self._user(for_user)["removed"]:
                raise CollabError(f"{self._name(for_user)} was removed")
            if for_user != uid:
                self._actor(actor, "manage_members")
                self._outranks(uid, for_user)
            role = None
        elif role not in RANK or role == "owner" or RANK[role] >= self._rank(uid):
            raise CollabError(f"{self._name(actor)} can't invite a {role}: only roles below their own")
        if not (isinstance(expires, (int, float)) and 0 < expires <= 30 * 86400 and isinstance(uses, int) and 1 <= uses <= 1000):
            raise CollabError("an invite lasts up to 30 days and has 1 to 1,000 uses")
        self._prune(self.clock())
        if sum(v["by"] == uid for v in self.state["invites"].values() if self._live(v, self.clock())) >= MAX_OPEN_INVITES:
            raise CollabError(f"{self._name(actor)} has {MAX_OPEN_INVITES} open invites; cancel some or let them expire")
        code, salt, rounds = _new_code(), secrets.token_hex(16), self.state["kdf_rounds"]
        iid = _id("i")
        self.state["invites"][iid] = dict(salt=salt, rounds=rounds, hash=_kdf(normalize_code(code), salt, rounds), role=role,
                                          for_user=for_user, by=uid, expires=self.clock() + expires, uses=uses, cancelled=False)
        self._save()
        self._log(actor, "invite", invite=iid, role=role, for_user=for_user, expires=expires, uses=uses)
        return code

    def cancel_invite(self, actor, invite_id):
        inv = self.state["invites"].get(invite_id)
        if inv is None:
            raise CollabError(f"no invite {invite_id}")
        uid = self._actor_user(actor)
        if inv["by"] != uid:
            self._actor(actor, "manage_members")
            self._outranks(uid, inv["by"])
        inv["cancelled"] = True
        self._save()
        self._log(actor, "cancel_invite", invite=invite_id)

    def join(self, code, machine_name, key, user_name=None, source="?"):
        """Add a machine with an invite code. `source` is where the request came from, for the lockout. Returns the
        (user id, machine id)."""
        now = self._unlocked(source)
        try:
            digits = normalize_code(code)
        except CollabError:
            self._fail(source, now)
            raise
        return self._admit(now, source, lambda inv: hmac.compare_digest(_kdf(digits, inv["salt"], inv["rounds"]), inv["hash"]),
                           machine_name, key, user_name)

    def join_by_proof(self, proved, machine_name, key, user_name=None, source="?"):
        """`join` for a code the host never sees: `proved(invite_id, invite)` gets each open invite's id and record
        (salt, rounds and the stored hash) and says whether the joiner showed it knows that invite's code. `kansai.net`
        joins this way."""
        now = self._unlocked(source)
        return self._admit(now, source, proved, machine_name, key, user_name, with_id=True)

    def open_invites(self):
        """(id, salt, rounds) of each invite that can still be used: what a joiner needs to prove it holds a code."""
        now = self.clock()
        return [(i, v["salt"], v["rounds"]) for i, v in self.state["invites"].items() if self._live(v, now)]

    def _unlocked(self, source):
        now = self.clock()
        if source not in (None, "?") and self._pseudo(source) in self.state.get("bans", []):
            raise CollabError("this address is banned from the run")
        locked = self._failures.get(source, {}).get("until", 0.0)
        if locked > now:
            raise CollabError(f"too many wrong codes from {source}; try again in {math.ceil((locked - now) / 60)} min")
        return now

    def _admit(self, now, source, matches, machine_name, key, user_name, with_id=False):
        found = next((i for i, v in self.state["invites"].items() if self._live(v, now)
                      and (matches(i, v) if with_id else matches(v))), None)
        if found is None:
            self._fail(source, now)
            raise CollabError("that code isn't a valid invite: it's wrong, used up, expired or cancelled")
        if not isinstance(key, str) or not key:
            raise CollabError("a machine needs a public key to join")
        if self.machine_by_key(key) is not None:
            raise CollabError("a machine with that key has already joined")
        _check_name(machine_name, "machine")
        if user_name is not None:
            _check_name(user_name, "user")
        inv = self.state["invites"][found]
        if inv["for_user"] is not None:
            uid = inv["for_user"]
            if self.state["users"][uid]["removed"]:
                raise CollabError(f"{self._name(uid)} was removed")
        else:
            uid = _id("u")
            self.state["users"][uid] = dict(name=user_name or machine_name, role=inv["role"], granted=[], revoked=[], removed=False)
        mid = _id("m")
        self.state["machines"][mid] = dict(name=machine_name, user=uid, key=key, revoked=[], suspended=False, removed=False, joined=now)
        inv["uses"] -= 1
        self._save()
        self._log(mid, "join", invite=found, user=uid, machine=mid, source=self._remember(source))
        return uid, mid

    def _fail(self, source, now):
        f = self._failures.setdefault(source, dict(times=[], until=0.0))
        f["times"] = [t for t in f["times"] if now - t < FAILURE_WINDOW] + [now]
        if len(f["times"]) >= MAX_FAILURES:
            f["times"], f["until"] = [], now + LOCKOUT
            self._log(None, "lockout", source=self._remember(source), seconds=LOCKOUT)

    # Changing members.

    def grant(self, actor, target, *permissions):
        """Give permissions to a user, or give back ones revoked from a machine."""
        self._known(permissions)
        uid = self._actor_user(actor)
        lacking = set(permissions) - self.permissions(actor)
        if lacking:
            raise CollabError(f"{self._name(actor)} may not {', '.join(sorted(lacking))}, so can't grant it")
        if target in self.state["users"]:
            self._manages(actor, uid, target)
            u = self.state["users"][target]
            u["granted"] = sorted(set(u["granted"]) | set(permissions))
            u["revoked"] = sorted(set(u["revoked"]) - set(permissions))
        else:
            m = self._machine(target)
            if m["user"] != uid:
                self._manages(actor, uid, m["user"])
            beyond = set(permissions) - self.permissions(m["user"])
            if beyond:
                raise CollabError(f"{self._name(target)} can't have {', '.join(sorted(beyond))}: its user doesn't. Grant it to the user.")
            by = m.setdefault("revoked_by", {})
            for perm in permissions:
                self._may_lift(actor, uid, by.get(perm), f"give {perm} back to {self._name(target)}")
            m["revoked"] = sorted(set(m["revoked"]) - set(permissions))
            for perm in permissions:
                by.pop(perm, None)
        self._save()
        self._log(actor, "grant", target=target, permissions=sorted(permissions))

    def revoke(self, actor, target, *permissions):
        """Take permissions away from a user or from one machine."""
        self._known(permissions)
        uid = self._actor_user(actor)
        if target in self.state["users"]:
            self._manages(actor, uid, target)
            u = self.state["users"][target]
            u["revoked"] = sorted(set(u["revoked"]) | set(permissions))
            u["granted"] = sorted(set(u["granted"]) - set(permissions))
        else:
            m = self._machine(target)
            if m["user"] != uid:
                self._manages(actor, uid, m["user"])
            m["revoked"] = sorted(set(m["revoked"]) | set(permissions))
            by = m.setdefault("revoked_by", {})
            for perm in permissions:
                by[perm] = self._higher(by.get(perm), uid)
        self._save()
        self._log(actor, "revoke", target=target, permissions=sorted(permissions))

    def set_role(self, actor, user, role):
        uid = self._actor_user(actor)
        self._manages(actor, uid, user)
        if role not in RANK or role == "owner" or RANK[role] >= self._rank(uid):
            raise CollabError(f"{self._name(actor)} can't make anyone a {role}: only roles below their own")
        self.state["users"][user]["role"] = role
        self._save()
        self._log(actor, "set_role", user=user, role=role)

    def suspend(self, actor, machine, suspended=True):
        """Stop a machine for now without removing it, or let it back with `suspended=False`."""
        uid = self._actor_user(actor)
        m = self._machine(machine)
        if m["user"] != uid:
            self._manages(actor, uid, m["user"])
        if suspended:
            m["suspended_by"] = self._higher(m.get("suspended_by") if m["suspended"] else None, uid)
        else:
            self._may_lift(actor, uid, m.get("suspended_by") if m["suspended"] else None, f"resume {self._name(machine)}")
            m["suspended_by"] = None
        m["suspended"] = bool(suspended)
        self._save()
        self._log(actor, "suspend" if suspended else "resume", machine=machine)

    def rekey(self, machine, key):
        """A machine replaces its own key (the hash of a new secret), so a secret that leaked stops working."""
        m = self._machine(machine)
        if not self.permissions(machine):
            raise CollabError(f"{self._name(machine)} was removed or suspended")
        if not isinstance(key, str) or not key or self.machine_by_key(key) is not None:
            raise CollabError("a new key must be new")
        if self.clock() - m.get("rekeyed", 0) < 60:  # each change is a save and a log line: not a loop
            raise CollabError("this machine changed its key less than a minute ago")
        m["key"], m["rekeyed"] = key, self.clock()
        self._save()
        self._log(machine, "rekey", machine=machine)

    def auto_suspend(self, machine, reason):
        """The run suspends a machine on its owner's authority (for results that keep failing their check); only the
        owner, or whoever the owner lets, lifts it."""
        m = self._machine(machine)
        m["suspended"], m["suspended_by"] = True, self.owner
        self._save()
        self._log(None, "auto_suspend", machine=machine, reason=reason)

    def remove(self, actor, target):
        """Remove a machine, or a user with all their machines. Their keys stop working; the record stays."""
        uid = self._actor_user(actor)
        if target in self.state["users"]:
            self._manages(actor, uid, target)
            self.state["users"][target]["removed"] = True
            for m in self.state["machines"].values():
                if m["user"] == target:
                    m["removed"] = True
        else:
            m = self._machine(target)
            if m["user"] != uid:
                self._manages(actor, uid, m["user"])
            m["removed"] = True
        self._save()
        self._log(actor, "remove", target=target)

    def transfer_ownership(self, actor, user):
        """Make `user` the owner. The old owner becomes an admin."""
        uid = self._actor_user(actor)
        if uid != self.owner:
            raise CollabError("only the owner can hand over the run")
        u = self._user(user)
        if u["removed"] or user == uid:
            raise CollabError(f"{self._name(user)} can't become the owner")
        self.state["users"][uid]["role"] = "admin"
        u["role"], u["revoked"] = "owner", []
        self._save()
        self._log(actor, "transfer_ownership", user=user)

    def set_contribution(self, actor, target=None, minimum=None, maximum=None):
        """The least a machine must be able to give and the most it may, as shares {"cpu", "gpu", "ram"} of the
        machine, for the whole run (`target` None), one user's machines or one machine. The narrowest setting wins,
        per resource; a machine that can't give its minimum pauses (see `kansai.resources`)."""
        from .resources import Contribution
        self._actor(actor, "manage_run")
        if target is not None and target not in self.state["users"]:
            self._machine(target)
        Contribution(dict(minimum or {}), dict(maximum or {}))  # validates
        self.state.setdefault("contribution", {})[target or "default"] = dict(minimum=dict(minimum or {}), maximum=dict(maximum or {}))
        self._save()
        self._log(actor, "set_contribution", target=target, minimum=minimum or {}, maximum=maximum or {})

    def contribution(self, machine):
        """The `kansai.resources.Contribution` that applies to a machine."""
        from .resources import Contribution
        m = self._machine(machine)
        rules = self.state.get("contribution", {})
        minimum, maximum = {}, {}
        for key in ("default", m["user"], machine):
            minimum.update(rules.get(key, {}).get("minimum", {}))
            maximum.update(rules.get(key, {}).get("maximum", {}))
        return Contribution(minimum, maximum)

    def set_server(self, actor, address, fingerprint=None):
        """Point members at a server elsewhere, or back at the owner's machine with None. `fingerprint` is the SHA-256
        of the new server's TLS certificate: machines take it from their current host and check the new one by it."""
        self._actor(actor, "manage_run")
        self.state["server"] = address
        self.state["server_fingerprint"] = fingerprint if address else None
        self._save()
        self._log(actor, "set_server", address=address, fingerprint=fingerprint)

    @property
    def server_fingerprint(self):
        return self.state.get("server_fingerprint")

    # The audit log.

    # Addresses. The audit log can't be edited (each entry holds the hash of the one before), so it never holds an
    # address: it holds a pseudonym, an HMAC of the address under a key kept in state.json. The addresses themselves are
    # in sources.jsonl, readable by the owner only, and dropped after `ip_retention_days` (90 unless changed).

    def _pseudo(self, source):
        key = bytes.fromhex(self.state.setdefault("source_key", secrets.token_hex(16)))
        return "src-" + hmac.new(key, str(source).encode(), hashlib.sha256).hexdigest()[:12]

    def _remember(self, source):
        if source in (None, "?"):
            return source
        pseudo = self._pseudo(source)
        p = os.path.join(self.path, "sources.jsonl")
        with os.fdopen(os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a") as f:
            f.write(json.dumps(dict(source=pseudo, address=str(source), t=self.clock())) + "\n")
        self._prune_sources()
        return pseudo

    def addresses(self):
        """{pseudonym: address} for the addresses still kept."""
        p = os.path.join(self.path, "sources.jsonl")
        if not os.path.exists(p):
            return {}
        with open(p, encoding="utf-8") as f:
            return {e["source"]: e["address"] for e in map(json.loads, filter(str.strip, f))}

    def _prune_sources(self, drop=()):
        p = os.path.join(self.path, "sources.jsonl")
        if not os.path.exists(p):
            return
        keep_after = self.clock() - self.state.get("ip_retention_days", 90) * 86400
        with open(p, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        kept = [e for e in entries if e["t"] >= keep_after and e["source"] not in drop]
        if len(kept) != len(entries):
            tmp = p + ".tmp"
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                f.writelines(json.dumps(e) + "\n" for e in kept)
            os.replace(tmp, p)

    def ban(self, actor, target):
        """Keep an address, or every address a user joined from, out of the run: a banned address can't join again (an
        IPv6 address counts as its /64). Banning a user also removes them. The ban list holds pseudonyms, like the log."""
        uid = self._actor_user(actor)
        self.require(actor, "manage_members")
        if target in self.state["users"]:
            self._manages(actor, uid, target)
            mids = [m for m, v in self.state["machines"].items() if v["user"] == target]
            pseudos = {e["detail"].get("source") for e in self.log() if e["action"] == "join" and e["detail"].get("machine") in mids} - {None, "?"}
            if not self.state["users"][target]["removed"]:
                self.remove(actor, target)
        else:
            from .net import _source_key
            pseudos = {self._pseudo(_source_key(target))}
        bans = self.state.setdefault("bans", [])
        bans.extend(sorted(p for p in pseudos if p not in bans))
        self._save()
        self._log(actor, "ban", target=target if target in self.state["users"] else self._pseudo(_source_key(target)), count=len(pseudos))
        return len(pseudos)

    def unban(self, actor, address):
        self._actor(actor, "manage_members")
        from .net import _source_key
        p = self._pseudo(_source_key(address))
        if p not in self.state.get("bans", []):
            raise CollabError("that address isn't banned")
        self.state["bans"].remove(p)
        self._save()
        self._log(actor, "unban", target=p)

    def set_retention(self, actor, days):
        """How many days addresses are kept (the owner's run settings)."""
        self._actor(actor, "manage_run")
        if not (isinstance(days, int) and 1 <= days <= 3650):
            raise CollabError("keep addresses for 1 to 3,650 days")
        self.state["ip_retention_days"] = days
        self._save()
        self._prune_sources()
        self._log(actor, "set_retention", days=days)

    def forget(self, actor, user):
        """Erase a removed user's personal data: their name and their machines' names become "forgotten", their keys
        go, and the addresses they joined from are dropped. The audit log keeps only random ids, so it stays whole."""
        uid = self._actor_user(actor)
        self._manages(actor, uid, user)
        u = self._user(user)
        if not u["removed"]:
            raise CollabError(f"remove {self._name(user)} before forgetting them")
        mids = [m for m, v in self.state["machines"].items() if v["user"] == user]
        sources = {e["detail"].get("source") for e in self.log() if e["action"] == "join" and e["detail"].get("machine") in mids}
        u["name"] = "forgotten"
        for m in mids:
            self.state["machines"][m].update(name="forgotten", key=f"forgotten-{m}")
        self._save()
        self._prune_sources(drop=sources)
        self._log(actor, "forget", user=user)

    def log(self):
        p = os.path.join(self.path, "audit.jsonl")
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def verify_log(self):
        """True if every entry's hash link holds and the entries are numbered without gaps."""
        p = os.path.join(self.path, "audit.jsonl")
        prev = _NO_HASH
        with open(p, "rb") as f:
            for n, line in enumerate(f.read().splitlines()):
                try:
                    e = json.loads(line)
                except ValueError:
                    return False
                if e.get("prev") != prev or e.get("seq") != n:
                    return False
                prev = hashlib.sha256(line).hexdigest()
        return True

    # Internals.

    def _log(self, actor, action, **detail):
        p = os.path.join(self.path, "audit.jsonl")
        line = json.dumps(dict(seq=self._seq, t=self.clock(), actor=actor, action=action, detail=detail, prev=self._last),
                          sort_keys=True, ensure_ascii=False).encode()
        with os.fdopen(os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "ab") as f:
            f.write(line + b"\n")
            f.flush()
            os.fsync(f.fileno())
        self._last, self._seq = hashlib.sha256(line).hexdigest(), self._seq + 1

    def _save(self):
        try:
            self._write_state()
        except OSError:
            # out of file descriptors or disk: forget the change, so what's in memory is what's on disk
            with open(os.path.join(self.path, "state.json"), encoding="utf-8") as f:
                self.state = json.load(f)
            raise

    def _write_state(self):
        p = os.path.join(self.path, "state.json")
        tmp = p + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=1)  # insertion order: members and invites oldest first
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    def _user(self, uid):
        if uid not in self.state["users"]:
            raise CollabError(f"no user {uid}")
        return self.state["users"][uid]

    def _machine(self, mid):
        if mid not in self.state["machines"]:
            raise CollabError(f"no user or machine {mid}")
        return self.state["machines"][mid]

    def _name(self, who):
        v = self.state["users"].get(who) or self.state["machines"].get(who)
        return f"{v['name']} ({who})" if v else str(who)

    def _actor_user(self, actor):
        """The user behind an actor, which must still be able to act."""
        if not self.permissions(actor):
            raise CollabError(f"{self._name(actor)} was removed or suspended")
        return actor if actor in self.state["users"] else self._machine(actor)["user"]

    def _actor(self, actor, permission):
        uid = self._actor_user(actor)
        self.require(actor, permission)
        return uid

    def _rank(self, uid):
        return RANK[self._user(uid)["role"]]

    def _higher(self, a, b):
        """Of two users who placed the same restriction, the one whose say counts: the higher role."""
        if a is None or a not in self.state["users"]:
            return b
        return a if self._rank(a) >= self._rank(b) else b

    def _may_lift(self, actor, uid, placed_by, what):
        """A restriction comes off only by whoever placed it, or someone who outranks them and manages members."""
        if placed_by is None or placed_by == uid or placed_by not in self.state["users"]:
            return
        if not (self.can(actor, "manage_members") and self._rank(uid) > self._rank(placed_by)):
            raise CollabError(f"{self._name(actor)} can't {what}: {self._name(placed_by)} placed that restriction")

    def _outranks(self, uid, target_user):
        if self._rank(uid) <= self._rank(target_user):
            raise CollabError(f"{self._name(uid)} can't change {self._name(target_user)}: same role or higher")

    def _manages(self, actor, uid, target_user):
        self._user(target_user)
        self.require(actor, "manage_members")
        self._outranks(uid, target_user)

    @staticmethod
    def _known(permissions):
        unknown = set(permissions) - set(PERMISSIONS)
        if unknown or not permissions:
            raise CollabError(f"unknown permissions: {', '.join(sorted(unknown)) or 'none given'}")
