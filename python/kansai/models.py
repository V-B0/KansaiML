"""Models a run shares with its machines, so a volunteer can fetch the teacher its jobs need from the host.

The host publishes a model under a name (`Catalog.add`): a single file or a folder, named by the same SHA-256 that
`kansai.jobs.hash_model` gives, with every file's size and SHA-256 listed. Only data formats Kansai reads without running
anything are allowed: GGUF, safetensors and the JSON and text files that go with them. Pickled weights (`.bin`, `.pt`)
can run code when loaded, so a run can't publish them. Paths are plain relative names, never `..`, absolute or symlinks.

A machine with `download_model` reads a model in chunks of at most 512 KiB over its session (`kansai.net`), into
`~/.kansai/models/<hash>.part`, and resumes there after an interruption. It checks the host's list again before
writing anything, never writes outside that folder, never writes past a file's listed size, checks each file's
SHA-256 when it's complete and the whole model's hash at the end, checks every file is a sound example of its kind
(`kansai.scan`), and only then moves it to `~/.kansai/models/<hash>`.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import time


CHUNK = 512 * 1024
ALLOWED = (".gguf", ".safetensors", ".json", ".txt", ".model", ".tiktoken", ".md")
MAX_FILES, MAX_DEPTH = 256, 3
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")


def _file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.digest()


def hash_model(path):
    """The SHA-256 that names a model, tagged with what it is, so a file and a folder can never share a name: of
    "kansai-file" and the file's bytes, or of "kansai-dir" and each file's relative path and digest in sorted order.
    Hidden files and folders (".DS_Store", ".git") are left out, as `manifest` leaves them out, so a model downloaded
    from a host hashes the same as the host's copy."""
    if os.path.isfile(path):
        return hashlib.sha256(b"kansai-file\0" + _file_digest(path)).digest()
    h = hashlib.sha256(b"kansai-dir\0")
    for root, dirs, files in sorted(os.walk(path)):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(part.startswith(".") for part in os.path.relpath(root, path).split(os.sep) if part != "."):
            continue
        for name in sorted(files):
            if name.startswith("."):
                continue
            p = os.path.join(root, name)
            h.update(os.path.relpath(p, path).replace(os.sep, "/").encode() + b"\0" + _file_digest(p))
    return h.digest()


class ModelError(Exception):
    """A refused, unsafe or failed model operation; the message says why."""


def safe_path(rel):
    """A relative path inside a model: plain names joined by "/", no "..", no leading dot, at most 3 deep, an allowed
    extension. Raises ModelError otherwise."""
    if not isinstance(rel, str) or not rel or len(rel) > 512:
        raise ModelError("a model file's path is a short relative name")
    parts = rel.split("/")
    if len(parts) > MAX_DEPTH or not all(_PART.fullmatch(p) and p not in (".", "..") for p in parts):
        raise ModelError(f"{rel!r} isn't a plain relative path")
    if not rel.lower().endswith(ALLOWED):
        raise ModelError(f"{rel!r}: a run shares only {', '.join(ALLOWED)} files (pickled weights can run code)")
    return rel


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def manifest(path):
    """The listing of a model on disk: {hash, size, files: [{path, size, sha256}]} (a single file's path is its name)."""
    if os.path.islink(path):
        raise ModelError(f"{path} is a symlink")
    if os.path.isfile(path):
        files = [(os.path.basename(path), path)]
    elif os.path.isdir(path):
        files = []
        for root, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for n in sorted(names):
                if n.startswith("."):
                    continue
                full = os.path.join(root, n)
                if os.path.islink(full):
                    raise ModelError(f"{full} is a symlink; a shared model holds plain files only")
                files.append((os.path.relpath(full, path).replace(os.sep, "/"), full))
    else:
        raise ModelError(f"no model at {path}")
    if not files or len(files) > MAX_FILES:
        raise ModelError(f"a shared model holds 1 to {MAX_FILES} files")
    out = [dict(path=safe_path(rel), size=os.path.getsize(full), sha256=_sha(full)) for rel, full in files]
    return dict(kind="file" if os.path.isfile(path) else "dir", hash=hash_model(path).hex(), size=sum(f["size"] for f in out), files=out)


class Catalog:
    """The models a run publishes, in `<run>/models.json` (readable by the run's owner only). Host side."""

    def __init__(self, run_path):
        self.path = os.path.join(run_path, "models.json")

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def _save(self, d):
        tmp = self.path + ".tmp"
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, self.path)

    def add(self, name, path):
        if not _NAME.fullmatch(str(name)):
            raise ModelError("a model's name is letters, digits, '.', '_' or '-', up to 64")
        m = manifest(path)
        d = self._load()
        d[name] = dict(m, source=os.path.abspath(path))
        self._save(d)
        return dict(name=name, **{k: m[k] for k in ("kind", "hash", "size")}, files=len(m["files"]))

    def remove(self, name):
        d = self._load()
        if d.pop(name, None) is None:
            raise ModelError(f"no model called {name}")
        self._save(d)

    def listing(self):
        """What machines see: names, hashes, sizes and files; never where the host keeps them."""
        return [dict(name=n, kind=m["kind"], hash=m["hash"], size=m["size"], files=m["files"]) for n, m in self._load().items()]

    def read(self, name, index, offset, length):
        """Bytes of one listed file, refusing anything outside it."""
        m = self._load().get(name)
        if m is None:
            raise ModelError(f"no model called {name}")
        if not (isinstance(index, int) and 0 <= index < len(m["files"])):
            raise ModelError("no such file in that model")
        f = m["files"][index]
        if not (isinstance(offset, int) and isinstance(length, int) and 0 <= offset <= f["size"] and 0 < length <= CHUNK):
            raise ModelError(f"read at most {CHUNK} bytes inside the file")
        full = m["source"] if m["kind"] == "file" else os.path.join(m["source"], *f["path"].split("/"))
        if os.path.getsize(full) != f["size"]:
            raise ModelError("the model changed on the host since it was published; publish it again")
        with open(full, "rb") as fh:
            fh.seek(offset)
            return fh.read(min(length, f["size"] - offset))


def check_listing(entry):
    """A host's listing of one model, checked on the machine before anything is written."""
    if not isinstance(entry, dict) or entry.get("kind") not in ("file", "dir") or not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("hash"))):
        raise ModelError("the host's model listing is malformed")
    files = entry.get("files")
    if not isinstance(files, list) or not 0 < len(files) <= MAX_FILES or (entry["kind"] == "file" and len(files) != 1):
        raise ModelError("the host's model listing is malformed")
    seen = set()
    for f in files:
        if not (isinstance(f, dict) and isinstance(f.get("size"), int) and f["size"] >= 0 and re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256")))):
            raise ModelError("the host's model listing is malformed")
        p = safe_path(f.get("path"))
        if p.lower() in seen:
            raise ModelError("the host's model listing names a file twice")
        seen.add(p.lower())
    return entry


MAX_SIZE = 100 * 10 ** 9


def fetch(read, entry, root, rate=None, progress=None, clock=time.monotonic, sleep=time.sleep, max_size=MAX_SIZE):
    """Download a model listed by a host into `root/<hash>` and return that path. `read(index, offset, length)` returns
    bytes from the host. `rate` caps bytes per second, `max_size` the model's size (a host can't fill the disk unasked).
    Resumes a `.part` folder left by an earlier try. A copy already here is checked again before it's used."""
    entry = check_listing(entry)
    final = os.path.join(root, entry["hash"])
    total = sum(f["size"] for f in entry["files"])
    if os.path.exists(final):
        path = _model_path(final, entry)
        if os.path.exists(path) and hash_model(path).hex() == entry["hash"]:
            return path
        shutil.rmtree(final)  # not what its name says: fetch it again
    if total > max_size:
        raise ModelError(f"the model is {total / 1e9:.1f} GB, more than this machine accepts ({max_size / 1e9:.0f} GB; raise it with --max-size)")
    os.makedirs(root, mode=0o700, exist_ok=True)
    if shutil.disk_usage(root).free < total * 1.05:
        raise ModelError(f"not enough free disk space for {total / 1e9:.1f} GB")
    part = final + ".part"
    os.makedirs(part, mode=0o700, exist_ok=True)
    done, fresh, t0 = 0, 0, clock()  # bytes in place for progress; bytes read this time, for the rate
    for i, f in enumerate(entry["files"]):
        dest = os.path.join(part, *f["path"].split("/"))
        if not os.path.realpath(dest).startswith(os.path.realpath(part) + os.sep):
            raise ModelError("refusing a path outside the download folder")
        os.makedirs(os.path.dirname(dest), mode=0o700, exist_ok=True)
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have > f["size"]:
            os.remove(dest)
            have = 0
        done += have
        with os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600), "ab") as out:
            while have < f["size"]:
                data = read(i, have, min(CHUNK, f["size"] - have))
                if not data or have + len(data) > f["size"]:
                    raise ModelError("the host sent more or less than the file's listed size")
                out.write(data)
                have += len(data)
                done += len(data)
                fresh += len(data)
                if progress:
                    progress(done, total)
                if rate:
                    ahead = fresh / rate - (clock() - t0)
                    if ahead > 0:
                        sleep(ahead)
        if _sha(dest) != f["sha256"]:
            os.remove(dest)
            raise ModelError(f"{f['path']} doesn't match the host's checksum; deleted it, try again")
    model = part if entry["kind"] == "dir" else os.path.join(part, entry["files"][0]["path"])
    if hash_model(model).hex() != entry["hash"]:
        raise ModelError("the model as a whole doesn't match its hash")
    from .scan import ScanError, check_file
    for f in entry["files"]:  # what it says it is, and nothing built to cause trouble (kansai.scan)
        try:
            check_file(os.path.join(part, *f["path"].split("/")))
        except ScanError as e:
            shutil.rmtree(part)
            raise ModelError(f"refused the model and deleted the download: {e}") from None
    for d, _, _ in os.walk(part):  # makedirs gave the folders in between its default mode, readable by others
        os.chmod(d, 0o700)
    os.replace(part, final)
    return _model_path(final, entry)


def _model_path(final, entry):
    return final if entry["kind"] == "dir" else os.path.join(final, entry["files"][0]["path"])


def chunk_reader(session, name):
    """`read` for `fetch` over a `kansai.net.Session`."""
    def read(index, offset, length):
        return base64.b64decode(session.call("model_read", name=name, file=index, offset=offset, length=length)["data"], validate=True)
    return read
