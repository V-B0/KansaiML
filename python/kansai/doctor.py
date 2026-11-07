"""Is this machine set up safely to take part in a run? `kansai doctor` reports it, and `join`, `host` and `work`
refuse to start while anything critical is found (`--unsafe` overrides, after saying why that's a bad idea).

It looks only at KansaiML's own files and process, never at anything else on the computer:

- **critical:**
  - running as root
  - `~/.kansai` or a secret in it (credentials, host key, run state, addresses) readable by other users
  - a symlink anywhere in `~/.kansai`, which could send its writes elsewhere
  - KansaiML's code, or the Python running it, writable by other users or owned by another user
  - DYLD_INSERT_LIBRARIES set, which loads foreign code into the process
  - a folder on PYTHONPATH that other users can write to
- **warning:** PYTHONSTARTUP or PYTHONINSPECT set, which run code or open a prompt at start; a credentials file whose
  pinned certificate isn't a well-formed SHA-256.

`fix` makes the safe repairs: permissions on `~/.kansai` (folders 0700, files 0600). It never deletes anything.
"""

import json
import os
import re
import stat
import sys

SECRETS = ("owner.json", "state.json", "host-key.pem", "sources.jsonl", "audit.jsonl", "models.json")


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def _writable_by_others(path):
    st = os.stat(path)
    return bool(st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)) and not (st.st_mode & stat.S_ISVTX)


def _foreign_owner(path):
    owner = os.stat(path).st_uid
    return owner not in (os.getuid(), 0)


def check(home):
    """[(level, what, how to fix)] for KansaiML's home folder `home`, its code and this process."""
    found = []
    add = lambda level, what, fix: found.append(dict(level=level, what=what, fix=fix))
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        add("critical", "running as root", "run kansai as your own user; it never needs root")
    if os.path.isdir(home):
        if _mode(home) & 0o077:
            add("critical", f"{home} can be read or entered by other users", "kansai doctor --fix")
        for root, dirs, files in os.walk(home):
            for name in dirs + files:
                p = os.path.join(root, name)
                if os.path.islink(p):
                    add("critical", f"{p} is a symlink; KansaiML's files are never links", "look at where it points, then delete it")
                    continue
                if name in dirs and _mode(p) & 0o077:
                    add("critical", f"{p} can be read or entered by other users", "kansai doctor --fix")
                elif name in files and (name.endswith(".json") or name in SECRETS) and _mode(p) & 0o077:
                    add("critical", f"{p} holds secrets and other users can read it", "kansai doctor --fix")
            for name in files:
                if root.endswith(os.sep + "joined") and name.endswith(".json") and not os.path.islink(os.path.join(root, name)):
                    try:
                        with open(os.path.join(root, name), encoding="utf-8") as f:
                            fp = json.load(f).get("fingerprint", "")
                    except (OSError, ValueError):
                        add("warning", f"{os.path.join(root, name)} can't be read", "rejoin that run")
                        continue
                    if not re.fullmatch(r"[0-9a-f]{64}", str(fp)):
                        add("warning", f"{os.path.join(root, name)} has no well-formed pinned certificate", "rejoin that run")
    code = os.path.dirname(os.path.abspath(__file__))
    for p in [code] + [os.path.join(code, n) for n in os.listdir(code) if n.endswith((".py", ".so"))]:
        if _writable_by_others(p) or _foreign_owner(p):
            add("critical", f"KansaiML's code at {p} can be changed by another user", "reinstall KansaiML into a folder only you own")
            break
    exe = os.path.realpath(sys.executable)
    if os.path.exists(exe) and (_writable_by_others(exe) or _foreign_owner(exe)):
        add("critical", f"the Python running KansaiML ({exe}) can be changed by another user", "use a Python only you or the system own")
    if os.environ.get("DYLD_INSERT_LIBRARIES"):
        add("critical", "DYLD_INSERT_LIBRARIES is set, which loads other code into this process", "unset DYLD_INSERT_LIBRARIES")
    for d in filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)):
        if os.path.isdir(d) and (_writable_by_others(d) or _foreign_owner(d)):
            add("critical", f"PYTHONPATH includes {d}, which another user can write to", "remove it from PYTHONPATH")
    for var in ("PYTHONSTARTUP", "PYTHONINSPECT"):
        if os.environ.get(var):
            add("warning", f"{var} is set, which runs code or opens a prompt when Python starts", f"unset {var}")
    return found


def fix(home):
    """Make `home`'s folders 0700 and its files 0600; returns how many were changed. Symlinks are left alone."""
    changed = 0
    for root, dirs, files in os.walk(home):
        for name, want in [(d, 0o700) for d in dirs] + [(f, 0o600) for f in files]:
            p = os.path.join(root, name)
            if not os.path.islink(p) and _mode(p) & 0o077:
                os.chmod(p, _mode(p) & 0o700 | (want & 0o700))
                changed += 1
    if os.path.isdir(home) and _mode(home) & 0o077:
        os.chmod(home, 0o700)
        changed += 1
    return changed
