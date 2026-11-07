"""The Kansai Protocol's slot store, reference implementation (KANSAI_PROTOCOL.md sections 3.1-3.4, 8.1 level 1).

A store holds a parameter space of `n_slots` rows of `dim` floats -- the declared size can be 10^12 -- but only
the slots that have been *written* occupy disk. An unwritten slot has a value that is a pure function of
(master seed, slot address): `seeded_normal`. So the whole space "exists" from the first byte, costs nothing
until trained, and is bit-reproducible on any machine.

Several named *fields* live in each slot (default `w` the weights, `m` and `v` Adam's moments); a field is either
seeded (`w`) or starts at zero (`m`, `v`). Optimizer state therefore exists only for slots that were ever touched.

Layout: slots are grouped into pages of `page_slots` rows (at most 65,536). The store is a log: writing a slot
appends a new record for its page to `pages.log` (records are never modified in place, which is friendly to SSD
wear), and an in-memory index maps page -> (offset, size) of its newest record. A record holds only the slots of its
page that have ever been written (their local ids and all their fields); every other slot of the page is still its
seed. So disk use is proportional to the slots written, not to the pages touched, which matters when addresses are
scattered over 10^12 slots. `commit()` makes everything written so far durable and
atomically publishes the log length in `commit.json`; on opening, anything after the committed length (a crash
mid-write) is discarded, and a record inside the committed length with a bad checksum is an error. `snapshot` /
`restore` name and return to a committed state; `compact` rewrites only the newest version of every page.

Everything is deterministic: pages in a write batch are appended in sorted order, so the same operations produce the
same bytes. This module is NumPy only (no compiled extension); it is the executable specification and the
conformance target, and is not tuned for speed.
"""

import json
import os
import struct
import zlib

import numpy as np

_REC = struct.Struct("<4sQII")       # magic, page id, number of slots present, CRC-32 of the payload
_MAGIC = b"SLOT"
_GOLD = 0x9E3779B97F4A7C15
_U64 = 0xFFFFFFFFFFFFFFFF
VERSION = 2


class SlotStoreError(Exception):
    pass


class SlotStoreCorrupt(SlotStoreError):
    pass


# ----------------------------------------------------------------------------------------- the lazy seed


def _mix(x):
    """The splitmix64 finalizer on a uint64 array (wraps modulo 2**64)."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def seeded_normal(seed, slot_ids, dim, std):
    """The initial value of slots `slot_ids`: shape (len, dim) float32, approximately N(0, std^2).

    Element (slot, j) is the sum of twelve 16-bit uniform draws, centred, from three counter-based splitmix64 hashes
    of (seed, (slot * dim + j) * 3 + k). Only integer arithmetic and exact power-of-two divisions are used before the
    final float64 multiply and float32 cast, so the result is bit-identical on every IEEE machine and independent
    of how many slots are requested at once. The sum of twelve uniforms has variance 1 and tails truncated at +-6
    (a deliberate trade for exactness; it is an initialiser, not a sampler)."""
    ids = np.asarray(slot_ids, dtype=np.uint64).reshape(-1)
    with np.errstate(over="ignore"):
        key = _mix(np.array([(int(seed) * 2 + 1) & _U64], dtype=np.uint64) + np.uint64(_GOLD))[0]
        counter = (ids[:, None] * np.uint64(dim) + np.arange(dim, dtype=np.uint64)[None, :]) * np.uint64(3)
        total = np.zeros(counter.shape, dtype=np.uint64)
        for k in range(3):
            h = _mix(key + (counter + np.uint64(k) + np.uint64(1)) * np.uint64(_GOLD))
            for shift in (0, 16, 32, 48):
                total += (h >> np.uint64(shift)) & np.uint64(0xFFFF)
    value = (total.astype(np.float64) + 6.0) / 65536.0 - 6.0
    return (value * float(std)).astype(np.float32)


# ----------------------------------------------------------------------------------------- the store


class SlotStore:
    def __init__(self, path, meta):
        self.path = os.fspath(path)
        self.meta = meta
        self.n_slots = meta["n_slots"]
        self.dim = meta["dim"]
        self.fields = list(meta["fields"])
        self.seeded = set(meta["seeded_fields"])
        self.seed = meta["seed"]
        self.init_std = meta["init_std"]
        self.page_slots = meta["page_slots"]
        self._index = {}                   # page id -> (offset, size) of its newest record
        self._fd = None
        self.committed = 0                 # bytes of log that are durable and published
        self.bytes_written = 0             # since open, for write-amplification statistics
        self.rows_written = 0

    # -- creation and opening ------------------------------------------------------------------------

    @classmethod
    def create(cls, path, n_slots, dim, fields=("w", "m", "v"), seeded_fields=("w",), seed=0, init_std=0.02,
               page_slots=64):
        if n_slots < 1 or dim < 1 or page_slots < 1:
            raise ValueError("n_slots, dim and page_slots must be positive")
        if n_slots * dim * 3 >= 1 << 63:
            raise ValueError("address space too large for the seed counter")
        if page_slots > 65536:
            raise ValueError("page_slots is at most 65,536")
        if not set(seeded_fields) <= set(fields):
            raise ValueError("seeded_fields must be a subset of fields")
        os.makedirs(path)
        meta = dict(version=VERSION, n_slots=int(n_slots), dim=int(dim), fields=list(fields),
                    seeded_fields=list(seeded_fields), seed=int(seed), init_std=float(init_std), page_slots=int(page_slots))
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)
        open(os.path.join(path, "pages.log"), "wb").close()
        s = cls(path, meta)
        s._open_log()
        s._publish()
        return s

    @classmethod
    def open(cls, path):
        try:
            meta = json.load(open(os.path.join(path, "meta.json")))
        except (OSError, ValueError) as e:
            raise SlotStoreError(f"not a slot store: {e}") from None
        if meta.get("version") != VERSION:
            raise SlotStoreError(f"unsupported store version {meta.get('version')}")
        s = cls(path, meta)
        try:
            commit = json.load(open(os.path.join(path, "commit.json")))
        except (OSError, ValueError) as e:
            raise SlotStoreCorrupt(f"missing or unreadable commit record: {e}") from None
        s._open_log()
        s._recover(int(commit["log_bytes"]))
        return s

    def _open_log(self):
        self._fd = os.open(os.path.join(self.path, "pages.log"), os.O_RDWR | os.O_APPEND)

    def _recover(self, committed):
        size = os.fstat(self._fd).st_size
        if size < committed:
            raise SlotStoreCorrupt(f"log is {size} bytes but {committed} were committed")
        self._index = {}
        off = 0
        while off < committed:
            page, _lids, _data, rec_size = self._read_record(off, committed)
            self._index[page] = (off, rec_size)
            off += rec_size
        if off != committed:
            raise SlotStoreCorrupt("committed length does not end on a record boundary")
        if size > committed:                # an interrupted write: forget it
            os.ftruncate(self._fd, committed)
        self.committed = committed

    def _read_record(self, off, limit=None):
        head = os.pread(self._fd, _REC.size, off)
        if len(head) != _REC.size:
            raise SlotStoreCorrupt(f"short record header at offset {off}")
        magic, page, n, crc = _REC.unpack(head)
        if magic != _MAGIC or n < 1 or n > self.page_slots:
            raise SlotStoreCorrupt(f"bad record header at offset {off}")
        body = n * 2 + len(self.fields) * n * self.dim * 4
        size = _REC.size + body
        if limit is not None and off + size > limit:
            raise SlotStoreCorrupt(f"record at offset {off} runs past the committed length")
        payload = os.pread(self._fd, body, off + _REC.size)
        if len(payload) != body or zlib.crc32(payload) & 0xFFFFFFFF != crc:
            raise SlotStoreCorrupt(f"bad record at offset {off}")
        lids = np.frombuffer(payload[:n * 2], dtype="<u2").astype(np.int64)
        if n > 1 and not np.all(np.diff(lids) > 0) or lids[-1] >= self.page_slots:
            raise SlotStoreCorrupt(f"record at offset {off} has unsorted or out-of-page slot ids")
        data = np.frombuffer(payload[n * 2:], dtype="<f4").reshape(len(self.fields), n, self.dim)
        return page, lids, data, size

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # -- pages -----------------------------------------------------------------------------------------

    def _defaults(self, slot_ids):
        """Values of never-written slots: seeded fields from the hash, the others zero. -> (F, n, dim) float32."""
        out = np.zeros((len(self.fields), len(slot_ids), self.dim), dtype=np.float32)
        for fi, name in enumerate(self.fields):
            if name in self.seeded and len(slot_ids):
                out[fi] = seeded_normal(self.seed, slot_ids, self.dim, self.init_std)
        return out

    def _page_present(self, page):
        """(local ids sorted, data (F, n, dim)) of the slots of `page` that have been written."""
        loc = self._index.get(page)
        if loc is None:
            return np.zeros(0, dtype=np.int64), np.zeros((len(self.fields), 0, self.dim), dtype=np.float32)
        _p, lids, data, _size = self._read_record(loc[0])
        return lids, data

    def _check_ids(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError("slot ids must be a 1-D array")
        if len(ids) and (ids.min() < 0 or ids.max() >= self.n_slots):
            raise IndexError(f"slot id outside [0, {self.n_slots})")
        return ids

    # -- reading and writing -------------------------------------------------------------------------------

    def read(self, ids, fields=None):
        """Rows for slot ids (any order, repeats allowed): {field: (len(ids), dim) float32}."""
        ids = self._check_ids(ids)
        names = list(fields) if fields is not None else self.fields
        for n in names:
            if n not in self.fields:
                raise KeyError(n)
        out = {n: np.empty((len(ids), self.dim), dtype=np.float32) for n in names}
        if not len(ids):
            return out
        pages = ids // self.page_slots
        order = np.argsort(pages, kind="stable")
        sorted_pages = pages[order]
        cuts = np.flatnonzero(np.diff(sorted_pages)) + 1
        for grp in np.split(order, cuts):
            page = int(pages[grp[0]])
            lids, data = self._page_present(page)
            local = ids[grp] % self.page_slots
            if len(lids):
                pos = np.minimum(np.searchsorted(lids, local), len(lids) - 1)
                hit = lids[pos] == local
            else:
                pos = np.zeros(len(local), dtype=np.int64)
                hit = np.zeros(len(local), dtype=bool)
            miss = ~hit
            defaults = self._defaults(ids[grp][miss]) if miss.any() else None
            for n in names:
                fi = self.fields.index(n)
                rows_n = np.empty((len(grp), self.dim), dtype=np.float32)
                if hit.any():
                    rows_n[hit] = data[fi][pos[hit]]
                if miss.any():
                    rows_n[miss] = defaults[fi]
                out[n][grp] = rows_n
        return out

    def write(self, ids, rows):
        """Set the rows of slots `ids` (must be unique). `rows` maps field -> (len(ids), dim); fields not given keep
        their current values. Each touched page is appended to the log as a new record; call `commit()` to make the
        writes durable."""
        ids = self._check_ids(ids)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("write() needs unique slot ids; combine repeated updates first")
        for n, r in rows.items():
            if n not in self.fields:
                raise KeyError(n)
            if r.shape != (len(ids), self.dim):
                raise ValueError(f"rows for field '{n}' must have shape ({len(ids)}, {self.dim})")
        if not len(ids):
            return
        pages = ids // self.page_slots
        order = np.argsort(pages, kind="stable")
        sorted_pages = pages[order]
        cuts = np.flatnonzero(np.diff(sorted_pages)) + 1
        for grp in np.split(order, cuts):                       # ascending page order: deterministic log bytes
            page = int(pages[grp[0]])
            old_l, old_d = self._page_present(page)
            new_l = ids[grp] % self.page_slots
            all_l = np.union1d(old_l, new_l)                    # sorted
            data = np.empty((len(self.fields), len(all_l), self.dim), dtype=np.float32)
            was_present = np.isin(all_l, old_l)
            if (~was_present).any():
                data[:, ~was_present] = self._defaults(page * self.page_slots + all_l[~was_present])
            if len(old_l):
                data[:, np.searchsorted(all_l, old_l)] = old_d
            pos_new = np.searchsorted(all_l, new_l)
            for n, r in rows.items():
                data[self.fields.index(n)][pos_new] = r[grp]
            payload = all_l.astype("<u2").tobytes() + data.astype("<f4").tobytes()
            rec = _REC.pack(_MAGIC, page, len(all_l), zlib.crc32(payload) & 0xFFFFFFFF) + payload
            off = os.fstat(self._fd).st_size
            if os.write(self._fd, rec) != len(rec):
                raise SlotStoreError("short write")
            self._index[page] = (off, len(rec))
            self.bytes_written += len(rec)
        self.rows_written += len(ids)

    def commit(self):
        """Make every write so far durable and publish it."""
        os.fsync(self._fd)
        self.committed = os.fstat(self._fd).st_size
        self._publish()

    def _publish(self):
        tmp = os.path.join(self.path, "commit.json.tmp")
        with open(tmp, "w") as f:
            json.dump({"log_bytes": os.fstat(self._fd).st_size}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.path, "commit.json"))
        self.committed = os.fstat(self._fd).st_size

    # -- snapshots, compaction, statistics ------------------------------------------------------------------------

    def snapshot(self, name):
        """Name the current committed state. Because the log is append-only, a snapshot is just its length."""
        self.commit()
        snaps = self._snapshots()
        snaps[name] = self.committed
        self._save_snapshots(snaps)

    def restore(self, name):
        """Return to a named snapshot, discarding everything written after it."""
        snaps = self._snapshots()
        if name not in snaps:
            raise KeyError(name)
        length = snaps[name]
        os.ftruncate(self._fd, length)
        self._publish()
        self._recover(length)
        for k in [k for k, v in snaps.items() if v > length]:
            del snaps[k]
        self._save_snapshots(snaps)

    def _snapshots(self):
        p = os.path.join(self.path, "snapshots.json")
        return json.load(open(p)) if os.path.exists(p) else {}

    def _save_snapshots(self, snaps):
        tmp = os.path.join(self.path, "snapshots.json.tmp")
        with open(tmp, "w") as f:
            json.dump(snaps, f)
        os.replace(tmp, os.path.join(self.path, "snapshots.json"))

    def compact(self):
        """Rewrite only the newest version of every page. Snapshots older than this are dropped (their pages may be
        gone). Returns (bytes before, bytes after)."""
        self.commit()
        before = self.committed
        new_path = os.path.join(self.path, "pages.log.new")
        with open(new_path, "wb") as out:
            for page in sorted(self._index):
                off, size = self._index[page]
                out.write(os.pread(self._fd, size, off))
            out.flush()
            os.fsync(out.fileno())
        os.close(self._fd)
        os.replace(new_path, os.path.join(self.path, "pages.log"))
        self._open_log()
        self._publish()
        self._recover(self.committed)
        self._save_snapshots({})
        return before, self.committed

    def stats(self):
        log_bytes = os.fstat(self._fd).st_size
        live = sum(size for _off, size in self._index.values())
        return dict(declared_slots=self.n_slots, pages_touched=len(self._index), log_bytes=log_bytes, live_bytes=live,
                    log_bytes_per_declared_slot=log_bytes / self.n_slots,
                    write_amplification=(self.bytes_written / (self.rows_written * len(self.fields) * self.dim * 4)
                                          if self.rows_written else None))
