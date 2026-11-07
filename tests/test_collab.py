"""Collaboration membership (python/kansai/collab.py): invite codes and their typo check, joining, expiry and single use,
lockout of guessing, roles and permissions with the rank rules, persistence, and the audit log's hash chain."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.collab import KDF_ROUNDS, LOCKOUT, MAX_FAILURES, ROLES, Collab, CollabError, check_digit, normalize_code

tmp = tempfile.TemporaryDirectory()
now = [1_000_000.0]
clock = lambda: now[0]
path = os.path.join(tmp.name, "run")


def refused(fn, *args, has=""):
    try:
        fn(*args)
    except CollabError as e:
        assert has in str(e), (has, str(e))
        return
    raise AssertionError(f"{fn.__name__}{args} was not refused")


# Codes: the standard Luhn example, the format, and every one-digit typo caught.
assert check_digit("7992739871") == "3"
c = Collab.create(path, run="tiny", owner="Ava", machine="ava-mac", key="key-ava", kdf_rounds=1000, clock=clock)
owner, ava_m = c.owner, c.machine_by_key("key-ava")
assert c.permissions(owner) == ROLES["owner"] and c.permissions(ava_m) == ROLES["owner"]
codes = [c.invite(owner, "viewer", expires=10) for _ in range(40)]
assert len(set(codes)) == 40
for code in codes:
    assert len(code) == 19 and [len(g) for g in code.split("-")] == [4, 4, 4, 4]
    d = normalize_code(code)
    assert normalize_code(d) == normalize_code(code.replace("-", " ")) == d
    for i in range(16):
        for v in "0123456789":
            if v != d[i]:
                refused(normalize_code, d[:i] + v + d[i + 1:], has="typo")
refused(normalize_code, "1234-5678", has="16 digits")
refused(normalize_code, "١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦", has="16 digits")
now[0] += 11  # those 40 expire

# Joining: single use, expiry, cancelling; the code is never stored.
code = c.invite(owner, "worker")
bob, bob_m1 = c.join(code, "bob-laptop", "key-bob1", "Bob", "10.0.0.2")
assert c.permissions(bob_m1) == {"view", "train"} and c.machine_by_key("key-bob1") == bob_m1
refused(c.join, code, "again", "key-again", None, "10.0.0.2", has="isn't a valid")
late = c.invite(owner, "viewer", expires=60)
now[0] += 61
refused(c.join, late, "late", "key-late", None, "10.0.0.3", has="isn't a valid")
gone = c.invite(owner)
c.cancel_invite(owner, c.invites()[-1]["id"])
refused(c.join, gone, "gone", "key-gone", None, "10.0.0.4", has="isn't a valid")
twice = c.invite(owner, "viewer", uses=2)
c.join(twice, "v1", "key-v1", None, "10.0.0.5")
c.join(twice, "v2", "key-v2", None, "10.0.0.5")
refused(c.join, twice, "v3", "key-v3", None, "10.0.0.5", has="isn't a valid")
dup = c.invite(owner)
refused(c.join, dup, "copy", "key-bob1", None, "10.0.0.6", has="already joined")
text = open(os.path.join(path, "state.json")).read() + open(os.path.join(path, "audit.jsonl")).read()
for k in codes + [code, late, gone, twice, dup]:
    assert normalize_code(k) not in text and k not in text

# Lockout: wrong codes and typos both count, per source, and it ends.
good = c.invite(owner)
for i in range(MAX_FAILURES - 1):
    refused(c.join, "0000-0000-0000-0000", "x", "key-x", None, "6.6.6.6", has="isn't a valid")
refused(c.join, "0000-0000-0000-0001", "x", "key-x", None, "6.6.6.6", has="typo")
refused(c.join, good, "x", "key-x", None, "6.6.6.6", has="too many")
now[0] += LOCKOUT + 1
_, eve_m = c.join(good, "eve", "key-eve", None, "6.6.6.6")
assert any(e["action"] == "lockout" for e in c.log())

# Grants, revokes and machines: a machine is narrowed alone and can't exceed its user.
_, bob_m2 = c.join(c.invite(owner, for_user=bob), "bob-desktop", "key-bob2", None, "10.0.0.2")
assert c.state["users"][bob]["role"] == "worker" and c.permissions(bob_m2) == {"view", "train"}
c.grant(owner, bob, "download_model")
assert c.can(bob_m1, "download_model") and c.can(bob_m2, "download_model")
c.revoke(owner, bob_m1, "train")
assert not c.can(bob_m1, "train") and c.can(bob_m2, "train") and c.can(bob, "train")
refused(c.grant, owner, bob_m1, "invite", has="its user doesn't")
c.grant(owner, bob_m1, "train")
assert c.can(bob_m1, "train")
c.revoke(bob, bob_m2, "download_model")  # anyone may narrow their own machine
c.suspend(bob_m1, bob_m2)  # a machine acting for its user
assert c.permissions(bob_m2) == frozenset() and c.can(bob, "train")
refused(c.revoke, bob_m2, bob_m1, "train", has="removed or suspended")
c.suspend(bob, bob_m2, False)
assert c.permissions(bob_m2) == {"view", "train"}
refused(c.revoke, bob, ava_m, "train", has="may not manage_members")
refused(c.invite, bob, "viewer", has="may not invite")
refused(c.grant, owner, bob, "fly", has="unknown")

# Rank rules.
ann, ann_m = c.join(c.invite(owner, "admin"), "ann-pc", "key-ann", "Ann", "10.0.0.7")
dan, dan_m = c.join(c.invite(owner, "admin"), "dan-pc", "key-dan", "Dan", "10.0.0.8")
refused(c.revoke, ann, owner, "view", has="same role or higher")
refused(c.revoke, ann, ava_m, "train", has="same role or higher")
refused(c.revoke, ann, dan, "train", has="same role or higher")
refused(c.grant, ann, bob, "manage_run", has="may not manage_run")
refused(c.invite, ann, "admin", has="only roles below")
refused(c.set_role, ann, bob, "admin", has="only roles below")
refused(c.set_server, ann, "relay:7433", has="may not manage_run")
c.set_role(ann, bob, "trusted")
assert c.can(bob, "trusted_updates") and c.can(bob_m2, "trusted_updates")
c.revoke(ann, bob, "trusted_updates")
assert not c.can(bob_m1, "trusted_updates")
cid = c.invite(ann, "viewer")
c.cancel_invite(owner, c.invites()[-1]["id"])  # the owner may cancel an admin's invite
refused(c.join, cid, "w", "key-w", None, "10.0.0.9", has="isn't a valid")
c.set_server(owner, "relay.example.org:7433")
assert c.server == "relay.example.org:7433"

# Removing: keys stop working, the owner can't be removed, a removed user's invite is dead.
pending = c.invite(owner, for_user=bob)
c.remove(ann, bob)
assert c.permissions(bob) == c.permissions(bob_m1) == c.permissions(bob_m2) == frozenset()
assert c.machine_by_key("key-bob1") is None and c.machine_by_key("key-bob2") is None
refused(c.join, pending, "bob-new", "key-bob3", None, "10.0.0.2", has="isn't a valid")
refused(c.remove, ann, owner, has="same role or higher")
refused(c.remove, owner, owner, has="same role or higher")
c.remove(dan, dan_m)
assert c.permissions(dan_m) == frozenset() and c.can(dan, "invite")

# Ownership.
refused(c.transfer_ownership, ann, dan, has="only the owner")
c.transfer_ownership(owner, ann)
assert c.owner == ann and c.state["users"][owner]["role"] == "admin" and c.can(ann_m, "manage_run") and not c.can(ava_m, "manage_run")
refused(c.revoke, owner, ann, "view", has="same role or higher")

# Persistence and the log.
d = Collab(path, clock=clock)
for who in list(c.state["users"]) + list(c.state["machines"]):
    assert d.permissions(who) == c.permissions(who), who
assert d.server == c.server and d.owner == ann and d.members() == c.members()
d.invite(ann, "viewer")  # appending after a reload keeps the chain
assert d.verify_log()
actions = [e["action"] for e in d.log()]
assert actions[0] == "create" and {"join", "grant", "revoke", "set_role", "suspend", "resume", "remove", "transfer_ownership", "set_server"} <= set(actions)
log_path = os.path.join(path, "audit.jsonl")
lines = open(log_path, "rb").read().splitlines()
edited = json.loads(lines[5])
edited["detail"]["note"] = "changed"
open(log_path, "wb").write(b"\n".join(lines[:5] + [json.dumps(edited, sort_keys=True).encode()] + lines[6:]) + b"\n")
assert not Collab(path).verify_log()
open(log_path, "wb").write(b"\n".join(lines[:5] + lines[6:]) + b"\n")
assert not Collab(path).verify_log()
open(log_path, "wb").write(b"\n".join(lines) + b"\n")
assert Collab(path).verify_log()
assert oct(os.stat(os.path.join(path, "state.json")).st_mode & 0o777) == "0o600"

# Refusals of the wrong files, and the default key-stretching.
refused(Collab.create, path, "again", "x", "y", "k", has="already holds")
other = os.path.join(tmp.name, "other")
os.makedirs(other)
open(os.path.join(other, "state.json"), "w").write('{"format": "something-else"}')
refused(Collab, other, has="not a Kansai collaboration")
refused(Collab, os.path.join(tmp.name, "missing"), has="not a Kansai collaboration")
e = Collab.create(os.path.join(tmp.name, "default"), run="r", owner="O", machine="m", key="k")
assert e.state["kdf_rounds"] == KDF_ROUNDS
e.join(e.invite(e.owner), "w", "kw")
# Security review, 2026-11-03: restrictions stick, invites die with their maker's authority, names are printable,
# files are private.
p2 = os.path.join(tmp.name, "run2")
d = Collab.create(p2, run="r2", owner="Olga", machine="olga-mac", key="k-o", kdf_rounds=1000, clock=clock)
o = d.owner
wu, wm1 = d.join(d.invite(o, "worker"), "w-mac", "k-w1", "Wes", source="w")
_, wm2 = d.join(d.invite(o, for_user=wu), "w-pc", "k-w2", source="w")
d.suspend(o, wm1)                                                   # the owner suspends one of Wes's machines
refused(d.suspend, wm2, wm1, False, has="placed that restriction")  # Wes can't lift it from his other machine
refused(d.suspend, wu, wm1, False, has="placed that restriction")
d.suspend(wm2, wm2)                                                 # he may still suspend his own machine...
assert not d.permissions(wm2)
d.suspend(wu, wm2, False)                                           # ...and lift what he placed himself
d.suspend(o, wm1, False)                                            # the owner lifts hers
assert d.permissions(wm1) and d.permissions(wm2)
d.suspend(wu, wm1)                                                  # Wes suspends his machine himself...
d.suspend(wu, wm1, False)                                           # ...and may resume it
d.revoke(o, wm1, "train")
refused(d.grant, wu, wm1, "train", has="placed that restriction")    # nor give back what the owner took
d.revoke(wu, wm2, "train")
d.grant(wu, wm2, "train")                                           # what he took himself he may give back
d.grant(o, wm1, "train")
assert d.can(wm1, "train") and d.can(wm2, "train")
au, _ = d.join(d.invite(o, "admin"), "a-mac", "k-a", "Ada", source="a")
codes = [d.invite(au, "trusted"), d.invite(au, "worker")]
d.remove(o, au)                                                     # removing the admin kills her invites
assert d.invites() == []
for i, code in enumerate(codes):
    refused(d.join, code, f"x{i}", f"k-x{i}", None, f"x{i}", has="isn't a valid")
bu, _ = d.join(d.invite(o, "admin"), "b-mac", "k-b", "Ben", source="b")
code = d.invite(bu, "trusted")
d.set_role(o, bu, "worker")                                         # demoted below what he invited: dead too
refused(d.join, code, "y", "k-y", None, "y", has="isn't a valid")
for bad in ("pc\x1b[31mowner", "a\rb", "", " pad", "x" * 65):
    refused(d.join, d.invite(o, "viewer"), bad, "k-" + bad, None, "z" + str(len(bad)), has="printable")
refused(Collab.create, os.path.join(tmp.name, "r3"), "r\x07", "Olga", "m", "k", has="printable")
assert oct(os.stat(p2).st_mode)[-3:] == "700" and oct(os.stat(os.path.join(p2, "audit.jsonl")).st_mode)[-3:] == "600"
assert d.verify_log()

# Invites don't pile up in state.json, and a save that fails leaves memory as the disk has it.
from kansai.collab import MAX_OPEN_INVITES
p4 = os.path.join(tmp.name, "run4")
e = Collab.create(p4, run="r4", owner="Ola", machine="o-mac", key="k-o4", kdf_rounds=1000, clock=clock)
for _ in range(MAX_OPEN_INVITES):
    e.invite(e.owner, "viewer", expires=60)
refused(e.invite, e.owner, "viewer", has="open invites")
now[0] += 61
e.invite(e.owner, "viewer")                                 # the expired ones were dropped from the state file
assert len(e.state["invites"]) == 1
size = os.path.getsize(os.path.join(p4, "state.json"))
os.chmod(p4, 0o500)                                         # saving now fails
try:
    e.invite(e.owner, "viewer")
    raise AssertionError("an invite was saved into a read-only folder")
except PermissionError:
    pass
finally:
    os.chmod(p4, 0o700)
assert len(e.state["invites"]) == 1 and os.path.getsize(os.path.join(p4, "state.json")) == size

# Addresses: the log holds pseudonyms, sources.jsonl the addresses, kept for the retention period only; forgetting a
# member erases their names, keys and addresses while the log stays whole.
p5 = os.path.join(tmp.name, "run5")
f5 = Collab.create(p5, run="r5", owner="Oli", machine="o-mac", key="k-o5", kdf_rounds=1000, clock=clock)
gu, gm = f5.join(f5.invite(f5.owner, "worker"), "greta-pc", "k-g", "Greta", source="203.0.113.7")
raw = open(os.path.join(p5, "audit.jsonl")).read()
assert "203.0.113.7" not in raw and "src-" in raw
assert list(f5.addresses().values()) == ["203.0.113.7"]
assert oct(os.stat(os.path.join(p5, "sources.jsonl")).st_mode)[-3:] == "600"
f5.set_retention(f5.owner, 7)
now[0] += 8 * 86400
f5.join(f5.invite(f5.owner, "viewer"), "h-pc", "k-h", "Hal", source="198.51.100.9")
assert list(f5.addresses().values()) == ["198.51.100.9"]                 # Greta's, 8 days old, is gone
refused(f5.forget, f5.owner, gu, has="remove")
f5.remove(f5.owner, gu)
f5.forget(f5.owner, gu)
state = open(os.path.join(p5, "state.json")).read()
assert "Greta" not in state and "greta-pc" not in state and "k-g" not in state
assert f5.verify_log() and "Greta" not in open(os.path.join(p5, "audit.jsonl")).read()
refused(f5.set_retention, gm, 30, has="")

print("collab: all checks passed")
