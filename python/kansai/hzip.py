"""hyperzip (`.hzip`): a safe, seekable container for training data.

v0 is a container, not a new compression algorithm. The ratio comes from established codecs (zlib, xz) and
from selection; what hyperzip adds is that reading it is safe and reproducible:

* **Budgeted decoding.** The file declares caps (total output, expansion ratio, bytes per chunk) and the reader
  can only tighten them. A chunk is decoded with an output limit equal to its declared size, so a file that
  lies about its size, or a bomb, is refused (`HzipLimitError` / `HzipCorruptError`) and never expands.
  Nothing is truncated silently and containers do not nest, so there is no recursion to cap.
* **Independent chunks** with a checksum of the decoded bytes, an index, and per-chunk selection metadata
  (quality, duplicate-cluster id, difficulty), so a recipe can pull only the chunks it wants.
* **Deterministic batches.** `batches(...)` is a pure function of (file, recipe, seed, step): a run resumes
  exactly from any step without replaying, and training from a `.hzip` sees the same tokens as training from
  a raw array.

Tools on top of the same reader. Every path that reads a file goes through its checks, so each of them refuses a
corrupt, lying or oversized input:

* **Getting data out:** `unpack` (the bytes as packed: text, or little-endian uint16 token ids), `read_range` /
  `tokens` (a slice by position across chunk boundaries, decoding only the chunks it touches).
* **Parallel packing:** `HzipWriter.add_chunks(..., workers=N)` compresses N chunks at a time in threads (zlib and
  xz release the GIL). A chunk's encoding depends only on its bytes and codec, so the file is byte-identical for
  any N.
* **Merging:** `merge` concatenates files by copying each stored payload and table entry, after decoding it to
  check its checksum; nothing is recompressed.
* **Content identity:** `digest` is a SHA-256 of what a reader can see (payload kind, tokenizer hash, each chunk's
  bytes and selection metadata, in order) and of nothing else: not the codec, the caps, or how chunks are spread
  over files. With (recipe, seed, seq_len, batch_size) it fixes the token stream a model was trained on.
  Computed by decoding; it is not stored, so the format is unchanged.
* **Datasets:** `HzipDataset` reads several files (or a directory of them) as one: recipes, batches, slices and
  the digest are those of one file holding the same chunks in the same order.
* **Text:** `pack_text` packs a folder of .txt files or a .jsonl file with each document whole within one chunk,
  ended by a separator byte; `iter_documents` gives the documents back.

File layout (little-endian)::

    header  72 bytes   magic "HZIP", version, payload kind, tokenizer hash, caps, chunk count,
                       table offset, CRC-32 of the preceding 68 bytes
    chunks             compressed payloads, back to back
    table   36 bytes per chunk, then a CRC-32 of the table
            (offset, compressed size, raw size, codec, flags, CRC-32 of raw bytes, quality, cluster, difficulty)

Command line: `python3 -m kansai.hzip pack|pack-text|unpack|cat|ls|info|verify|merge|digest` (see `--help`).
See KANSAI_PROTOCOL.md section 9.5.
"""

import bisect
import collections
import hashlib
import itertools
import lzma
import math
import os
import struct
import sys
import zlib
from array import array

MAGIC = b"HZIP"
VERSION = 1

KIND_BYTES = 0   # arbitrary bytes / UTF-8 text
KIND_TOKENS = 1  # little-endian uint16 token ids (the tokenizer hash says which tokenizer)

CODEC_RAW = 0
CODEC_ZLIB = 1
CODEC_XZ = 2
CODEC_IDS = {"raw": CODEC_RAW, "zlib": CODEC_ZLIB, "xz": CODEC_XZ}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}

_HEADER_BODY = struct.Struct("<4sHBB32sQIIIQ")   # 68 bytes
_HEADER_SIZE = _HEADER_BODY.size + 4              # + CRC-32
_ENTRY = struct.Struct("<QIIBBHIfIf")             # 36 bytes
_MAX_CHUNKS = 1 << 24
_XZ_MEMLIMIT = 256 << 20   # an xz stream may ask for a dictionary of up to ~1.5 GB; refuse beyond this
_U32 = 0xFFFFFFFF
_U64 = 0xFFFFFFFFFFFFFFFF

_DIGEST_TAG = b"hzip-digest-1\0"
_DIGEST_HEAD = struct.Struct("<B32s")    # payload kind, tokenizer hash
_DIGEST_CHUNK = struct.Struct("<QfIf")   # raw size, quality, cluster, difficulty; the chunk's bytes follow


class HzipError(Exception):
    """Base class: anything wrong with a .hzip file or its use."""


class HzipCorruptError(HzipError):
    """The file is malformed, truncated, or its checksums do not match."""


class HzipLimitError(HzipError):
    """The file (or a request) exceeds a cap; nothing was decoded past the cap."""


class Limits:
    """Caps a reader enforces on top of the file's own. 0 means "no cap" for that field. The effective cap is
    the smaller of the file's and the caller's."""

    def __init__(self, max_output=1 << 40, max_ratio=200, max_chunk=256 << 20):
        self.max_output = max_output
        self.max_ratio = max_ratio
        self.max_chunk = max_chunk


ChunkInfo = collections.namedtuple("ChunkInfo", "index offset comp_size raw_size codec crc quality cluster difficulty")


def _crc(data):
    return zlib.crc32(data) & _U32


def _min_cap(a, b):
    if a == 0:
        return b
    if b == 0:
        return a
    return min(a, b)


def _encode(codec, data):
    if codec == CODEC_RAW:
        return bytes(data)
    if codec == CODEC_ZLIB:
        return zlib.compress(bytes(data), 9)
    if codec == CODEC_XZ:
        return lzma.compress(bytes(data), format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=6)
    raise HzipError(f"unknown codec {codec}")


def _encode_chunk(codec, data):
    """(codec, stored payload, CRC-32 of `data`). A pure function of its arguments, which is what makes packing
    with several workers byte-identical to packing with one."""
    blob = _encode(codec, data)
    if codec != CODEC_RAW and len(blob) >= len(data):   # incompressible: store it plainly
        codec, blob = CODEC_RAW, data
    return codec, blob, _crc(data)


def _decode(codec, blob, raw_size):
    """Decode `blob` into exactly `raw_size` bytes, producing at most raw_size + 1 bytes of output however
    large the stream claims to be."""
    try:
        if codec == CODEC_RAW:
            out = blob
        elif codec == CODEC_ZLIB:
            d = zlib.decompressobj()
            out = d.decompress(blob, raw_size + 1)
            if not d.eof or d.unconsumed_tail or d.unused_data:
                raise HzipCorruptError("zlib stream does not end where the table says it does")
        elif codec == CODEC_XZ:
            d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=_XZ_MEMLIMIT)
            out = d.decompress(blob, raw_size + 1)
            if not d.eof or d.unused_data:
                raise HzipCorruptError("xz stream does not end where the table says it does")
        else:
            raise HzipCorruptError(f"unknown codec {codec}")
    except lzma.LZMAError as e:
        if "memory" in str(e).lower():
            raise HzipLimitError(f"xz stream needs more than {_XZ_MEMLIMIT >> 20} MiB of decoder memory") from None
        raise HzipCorruptError(f"codec error: {e}") from None
    except (zlib.error, EOFError) as e:
        raise HzipCorruptError(f"codec error: {e}") from None
    if len(out) != raw_size:
        raise HzipCorruptError(f"decoded {len(out)} bytes (more than declared)" if len(out) > raw_size
                               else f"decoded {len(out)} bytes, table says {raw_size}")
    return out


# --------------------------------------------------------------------------------------------------- writer


class HzipWriter:
    """Write a `.hzip`. Chunks are added one by one (or many at once, compressed in parallel); the file appears
    under its final name only on `close()`.

        with HzipWriter("train.hzip", kind="tokens", tokenizer_hash=h, codec="xz") as w:
            w.add_tokens(chunk_of_uint16, quality=0.7, cluster=12, difficulty=3.1)
            w.add_chunks(more_chunks, workers=8)
    """

    def __init__(self, path, kind="tokens", tokenizer_hash=b"\0" * 32, codec="xz",
                 max_output=1 << 40, max_ratio=200, max_chunk=64 << 20):
        if kind not in ("tokens", "bytes"):
            raise ValueError("kind must be 'tokens' or 'bytes'")
        if codec not in CODEC_IDS:
            raise ValueError(f"codec must be one of {sorted(CODEC_IDS)}")
        if isinstance(tokenizer_hash, str):
            tokenizer_hash = bytes.fromhex(tokenizer_hash)
        if len(tokenizer_hash) != 32:
            raise ValueError("tokenizer_hash must be 32 bytes (or 64 hex characters)")
        if not (0 < max_chunk <= _U32):
            raise ValueError("max_chunk out of range")
        self.path = os.fspath(path)
        self._tmp = self.path + ".tmp"
        self.kind = KIND_TOKENS if kind == "tokens" else KIND_BYTES
        self.tokenizer_hash = bytes(tokenizer_hash)
        self.codec = CODEC_IDS[codec]
        self.max_output, self.max_ratio, self.max_chunk = max_output, max_ratio, max_chunk
        self._f = open(self._tmp, "wb")
        self._f.write(b"\0" * _HEADER_SIZE)
        self._entries = []
        self._pos = _HEADER_SIZE
        self._raw_total = 0
        self._closed = False

    def _check(self, n, quality, cluster, difficulty, pending=0):
        """Refuse a chunk of `n` raw bytes before any work is done on it. `pending` counts bytes accepted but
        not yet written (parallel packing)."""
        if n > self.max_chunk:
            raise HzipLimitError(f"chunk of {n} bytes exceeds max_chunk {self.max_chunk}")
        if self.kind == KIND_TOKENS and n % 2:
            raise ValueError("a token chunk must hold a whole number of uint16 values")
        if self.max_output and self._raw_total + pending + n > self.max_output:
            raise HzipLimitError("total output would exceed max_output")
        if not (math.isfinite(quality) and math.isfinite(difficulty)):
            raise ValueError("quality and difficulty must be finite")
        if not (0 <= cluster <= _U32):
            raise ValueError("cluster must fit in 32 bits")

    def _append(self, n, codec, blob, crc, quality, cluster, difficulty):
        if self.max_ratio and len(blob) and n > self.max_ratio * len(blob):
            raise HzipLimitError(f"chunk would expand {n / len(blob):.0f}:1, above max_ratio {self.max_ratio}; "
                                 "raise max_ratio for this file if that is intended")
        self._f.write(blob)
        self._entries.append((self._pos, len(blob), n, codec, crc, float(quality), int(cluster), float(difficulty)))
        self._pos += len(blob)
        self._raw_total += n

    def add_chunk(self, data, quality=0.0, cluster=0, difficulty=0.0, codec=None):
        data = bytes(data)
        self._check(len(data), quality, cluster, difficulty)
        codec = self.codec if codec is None else CODEC_IDS[codec]
        self._append(len(data), *_encode_chunk(codec, data), quality, cluster, difficulty)

    def _meta(self, quality=0.0, cluster=0, difficulty=0.0, codec=None):
        return quality, cluster, difficulty, self.codec if codec is None else CODEC_IDS[codec]

    def add_chunks(self, chunks, workers=1):
        """Add every chunk of an iterable, compressing up to `workers` of them at a time. An item is the chunk's
        bytes or a (bytes, meta) pair, meta being a dict of add_chunk's keyword arguments. The file is
        byte-identical for any number of workers: chunks are checked and written in input order and each one's
        encoding depends only on its bytes and codec. Workers are threads, since zlib and xz release the GIL
        while they work (no process pool: nothing to pickle, nothing a calling script must guard). At most
        2 x workers chunks are held at once; xz needs about 100 MB of memory per worker."""
        if workers < 1:
            raise ValueError("workers must be at least 1")
        items = (item if isinstance(item, tuple) else (item, {}) for item in chunks)
        if workers == 1:
            for data, meta in items:
                self.add_chunk(data, **meta)
            return
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=workers)
        window = collections.deque()   # (raw size, (quality, cluster, difficulty), future) in input order
        pending = 0

        def write_oldest():
            nonlocal pending
            n, meta, fut = window.popleft()
            pending -= n
            self._append(n, *fut.result(), *meta)

        try:
            for data, meta in items:
                data = bytes(data)   # a private copy: the caller may reuse a bytearray while a worker reads it
                quality, cluster, difficulty, codec = self._meta(**meta)
                try:
                    self._check(len(data), quality, cluster, difficulty, pending)
                except Exception:
                    while window:     # an earlier chunk's error comes first, as in serial packing
                        write_oldest()
                    raise
                window.append((len(data), (quality, cluster, difficulty), pool.submit(_encode_chunk, codec, data)))
                pending += len(data)
                if len(window) >= 2 * workers:
                    write_oldest()
            while window:
                write_oldest()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _copy(self, e, blob):
        """Append an already-encoded chunk (merge): `blob` is the checked payload of the ChunkInfo `e`."""
        self._check(e.raw_size, e.quality, e.cluster, e.difficulty)
        self._append(e.raw_size, e.codec, blob, e.crc, e.quality, e.cluster, e.difficulty)

    def add_tokens(self, tokens, **meta):
        self.add_chunk(_token_bytes(tokens), **meta)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if len(self._entries) > _MAX_CHUNKS:
            self._f.close()
            os.remove(self._tmp)
            raise HzipLimitError("too many chunks")
        # entry = (offset, compressed size, raw size, codec, crc, quality, cluster, difficulty); flags and reserved are 0
        table = b"".join(_ENTRY.pack(e[0], e[1], e[2], e[3], 0, 0, e[4], e[5], e[6], e[7]) for e in self._entries)
        table_offset = self._pos
        self._f.write(table)
        self._f.write(struct.pack("<I", _crc(table)))
        body = _HEADER_BODY.pack(MAGIC, VERSION, self.kind, 0, self.tokenizer_hash, self.max_output,
                                 self.max_ratio, self.max_chunk, len(self._entries), table_offset)
        self._f.seek(0)
        self._f.write(body + struct.pack("<I", _crc(body)))
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        os.replace(self._tmp, self.path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            if not self._closed:
                self._closed = True
                self._f.close()
                try:
                    os.remove(self._tmp)
                except OSError:
                    pass
            return False
        self.close()
        return False


def _token_bytes(tokens):
    """uint16 token ids (array('H'), numpy uint16, list, or little-endian bytes) as little-endian bytes."""
    if isinstance(tokens, (bytes, bytearray, memoryview)):
        return bytes(tokens)
    a = array("H", tokens)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


def write_tokens(path, tokens, chunk_tokens=1 << 20, codec="xz", tokenizer_hash=b"\0" * 32,
                 quality=None, cluster=None, difficulty=None, workers=1, **caps):
    """Write a whole uint16 token array (array('H'), numpy uint16, list, or little-endian bytes) as chunks of
    `chunk_tokens`. `quality`, `cluster` and `difficulty` may be sequences with one value per chunk. `workers`
    as in `HzipWriter.add_chunks` (the file does not depend on it)."""
    raw = _token_bytes(tokens)
    step = 2 * chunk_tokens
    chunks = ((raw[off:off + step], {"quality": 0.0 if quality is None else quality[k],
                                     "cluster": 0 if cluster is None else cluster[k],
                                     "difficulty": 0.0 if difficulty is None else difficulty[k]})
              for k, off in enumerate(range(0, len(raw), step)))
    with HzipWriter(path, "tokens", tokenizer_hash, codec, **caps) as w:
        w.add_chunks(chunks, workers=workers)


# --------------------------------------------------------------------------------------------------- knowledge packs


def tokenizer_hash_of(path):
    """The 32-byte tokenizer hash to put in a pack's header: SHA-256 of the tokenizer file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).digest()


def write_pack(path, documents, tokenizer_hash, codec="zlib", difficulty=None, **caps):
    """Write a *knowledge pack*: a token `.hzip` whose chunks are documents. Document `i` is chunk `i`; its `cluster`
    field holds `i + 1` (0 would mean "no cluster" to selection recipes), so a count memory can add or remove exactly
    one document by reading that chunk. `documents` are uint16 token arrays; each must fit `max_chunk`."""
    with HzipWriter(path, "tokens", tokenizer_hash, codec, **caps) as w:
        for i, doc in enumerate(documents):
            w.add_tokens(doc, cluster=i + 1, difficulty=0.0 if difficulty is None else float(difficulty[i]))


def require_tokenizer(reader, expected_hash):
    """Refuse a pack written for another tokenizer (token ids would mean different things)."""
    if reader.kind != KIND_TOKENS:
        raise HzipError("not a token pack")
    if bytes(reader.tokenizer_hash) != bytes(expected_hash):
        raise HzipError("pack was written for a different tokenizer")


# --------------------------------------------------------------------------------------------------- selection


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _U64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64
    return x, z ^ (z >> 31)


def _shuffled(items, seed, epoch):
    """Fisher-Yates driven by splitmix64: identical on every Python version and platform."""
    items = list(items)
    state = ((seed & _U64) ^ (((epoch + 1) * 0xD1B54A32D192ED03) & _U64)) & _U64
    for i in range(len(items) - 1, 0, -1):
        state, r = _splitmix64(state)
        j = r % (i + 1)
        items[i], items[j] = items[j], items[i]
    return items


_RECIPE_KEYS = {"top_quality", "max_per_cluster", "order"}


def select_chunks(entries, recipe=None, seed=0, epoch=0):
    """Chunk indices a recipe selects, in training order. Recipe keys (all optional):

    * ``top_quality``: fraction in (0, 1] of chunks to keep, highest ``quality`` first (ties by index).
    * ``max_per_cluster``: keep at most this many chunks per duplicate-cluster id (cluster 0 means "none" and
      is not limited), best quality first.
    * ``order``: ``"shuffle"`` (default; depends on seed and epoch), ``"stored"``, or ``"easy_to_hard"``
      (ascending ``difficulty``, ties by index).
    """
    recipe = dict(recipe or {})
    unknown = set(recipe) - _RECIPE_KEYS
    if unknown:
        raise ValueError(f"unknown recipe keys {sorted(unknown)}; expected {sorted(_RECIPE_KEYS)}")
    idx = list(range(len(entries)))
    q = recipe.get("top_quality", 1.0)
    cap = recipe.get("max_per_cluster")
    order = recipe.get("order", "shuffle")
    if order not in ("shuffle", "stored", "easy_to_hard"):
        raise ValueError("order must be 'shuffle', 'stored' or 'easy_to_hard'")
    if not (0 < q <= 1):
        raise ValueError("top_quality must be in (0, 1]")
    if cap is not None and cap < 1:
        raise ValueError("max_per_cluster must be at least 1")
    by_quality = sorted(idx, key=lambda i: (-entries[i].quality, i))
    if cap is not None:
        seen = collections.Counter()
        kept = []
        for i in by_quality:
            c = entries[i].cluster
            if c != 0:
                if seen[c] >= cap:
                    continue
                seen[c] += 1
            kept.append(i)
        by_quality = kept
    if q < 1.0 and by_quality:
        by_quality = by_quality[:max(1, math.ceil(q * len(by_quality)))]
    chosen = sorted(by_quality)
    if order == "stored":
        return chosen
    if order == "easy_to_hard":
        return sorted(chosen, key=lambda i: (entries[i].difficulty, i))
    return _shuffled(chosen, seed, epoch)


# --------------------------------------------------------------------------------------------------- reading


class _ChunkSource:
    """What one file (`HzipReader`) and several (`HzipDataset`) share: cached chunk reads, slices by position,
    recipes, batches and the digest. Everything here sees only `entries` (in order), `kind`, `tokenizer_hash`
    and the decoded chunks, so a dataset behaves exactly like one file holding the same chunks. A subclass sets
    `entries`, `n_chunks`, `kind`, `tokenizer_hash`, `total_raw`, `total_comp`, provides `_read(i)` (stored
    payload and decoded bytes of chunk `i`, checked by the budgeted decoder) and calls `_init_chunks`."""

    def _init_chunks(self, cache_chunks):
        self._cache = collections.OrderedDict()   # decoded chunks, least recently used first
        self._cache_chunks = max(1, cache_chunks)
        self._starts = None
        self._epoch_state = None
        self._totals = {}

    def _load(self, i):
        return self._read(i)[1]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __len__(self):
        return self.n_chunks

    # -- chunks --------------------------------------------------------------------------------------

    def read_chunk(self, i):
        """The decoded bytes of chunk `i` (checksum-verified)."""
        if not 0 <= i < self.n_chunks:
            raise IndexError(i)
        hit = self._cache.get(i)
        if hit is not None:
            self._cache.move_to_end(i)
            return hit
        out = self._load(i)
        self._cache[i] = out
        while len(self._cache) > self._cache_chunks:
            self._cache.popitem(last=False)
        return out

    def read_tokens(self, i):
        """Chunk `i` as `array('H')` (token file only)."""
        if self.kind != KIND_TOKENS:
            raise HzipError("this file holds bytes, not tokens")
        a = array("H")
        a.frombytes(self.read_chunk(i))
        if sys.byteorder == "big":
            a.byteswap()
        return a

    def verify(self):
        """Decode every chunk, checking sizes and checksums. Returns (raw_bytes, compressed_bytes)."""
        for i in range(self.n_chunks):
            self._load(i)
        return self.total_raw, self.total_comp

    # -- slices by position ------------------------------------------------------------------------

    def read_range(self, start, stop):
        """Bytes [start, stop) of all chunks concatenated in stored order. Decodes only the chunks the range
        touches, through the cache of decoded chunks. A range outside the data is refused, not clipped."""
        if not 0 <= start <= stop <= self.total_raw:
            raise ValueError(f"byte range [{start}, {stop}) is outside the data (0 to {self.total_raw})")
        if self._starts is None:
            self._starts = list(itertools.accumulate((e.raw_size for e in self.entries), initial=0))
        starts, parts = self._starts, []
        k = bisect.bisect_right(starts, start) - 1   # skips empty chunks: chunk k holds byte `start`
        while start < stop:
            end = min(stop, starts[k + 1])
            if end > start:
                parts.append(self.read_chunk(k)[start - starts[k]:end - starts[k]])
                start = end
            k += 1
        return b"".join(parts)

    def tokens(self, start, stop):
        """Tokens [start, stop) of all chunks concatenated in stored order, as `array('H')` (token file only)."""
        if self.kind != KIND_TOKENS:
            raise HzipError("this file holds bytes, not tokens")
        if not 0 <= start <= stop <= self.total_raw // 2:
            raise ValueError(f"token range [{start}, {stop}) is outside the data (0 to {self.total_raw // 2})")
        a = array("H")
        a.frombytes(self.read_range(2 * start, 2 * stop))
        if sys.byteorder == "big":
            a.byteswap()
        return a

    # -- content identity ----------------------------------------------------------------------------

    def digest(self):
        """The content identity defined in `digest`; decodes and checks every chunk."""
        h = hashlib.sha256(_DIGEST_TAG + _DIGEST_HEAD.pack(self.kind, bytes(self.tokenizer_hash)))
        for i, e in enumerate(self.entries):
            h.update(_DIGEST_CHUNK.pack(e.raw_size, e.quality, e.cluster, e.difficulty))
            h.update(self._load(i))
        return h.hexdigest()

    # -- recipes and batches ---------------------------------------------------------------------------

    def select(self, recipe=None, seed=0, epoch=0):
        return select_chunks(self.entries, recipe, seed, epoch)

    def _epoch(self, recipe, seed, epoch, seq_len):
        key = (repr(sorted((recipe or {}).items())), seed, epoch, seq_len)
        if self._epoch_state is not None and self._epoch_state[0] == key:
            return self._epoch_state[1]
        order = self.select(recipe, seed, epoch)
        prefix = [0]
        for i in order:
            prefix.append(prefix[-1] + self.entries[i].raw_size // 2)
        state = (order, prefix)
        self._epoch_state = (key, state)
        return state

    def steps_per_epoch(self, seq_len, batch_size, recipe=None, seed=0):
        """Whole batches per epoch for this recipe. The remainder of each epoch is dropped (the next epoch
        reshuffles). The selected set, hence this number, does not depend on the epoch."""
        key = (repr(sorted((recipe or {}).items())), seed, seq_len)
        total = self._totals.get(key)
        if total is None:
            total = self._totals[key] = self._epoch(recipe, seed, 0, seq_len)[1][-1]
        return (total // seq_len) // batch_size

    def _read_span(self, order, prefix, start, n):
        out = array("H")
        k = bisect.bisect_right(prefix, start) - 1
        while len(out) < n:
            toks = self.read_tokens(order[k])
            lo = start + len(out) - prefix[k]
            out.extend(toks[lo:lo + (n - len(out))])
            k += 1
        return out

    def batch(self, step, seq_len, batch_size, recipe=None, seed=0):
        """The batch for global step `step`: a list of `batch_size` sequences (each `array('H')` of `seq_len`
        tokens). A pure function of (file, recipe, seed, step)."""
        if self.kind != KIND_TOKENS:
            raise HzipError("batches need a token file")
        if step < 0:
            raise ValueError("step must be non-negative")
        per_epoch = self.steps_per_epoch(seq_len, batch_size, recipe, seed)
        if per_epoch == 0:
            raise HzipError("the selected data is smaller than one batch")
        epoch, local = divmod(step, per_epoch)
        order, prefix = self._epoch(recipe, seed, epoch, seq_len)
        base = local * batch_size * seq_len
        return [self._read_span(order, prefix, base + b * seq_len, seq_len) for b in range(batch_size)]

    def batches(self, seq_len, batch_size, recipe=None, seed=0, start_step=0):
        """Endless iterator of (step, batch) from `start_step` on."""
        step = start_step
        while True:
            yield step, self.batch(step, seq_len, batch_size, recipe, seed)
            step += 1


class HzipReader(_ChunkSource):
    """Open a `.hzip` for reading. Everything in the header and table is validated against the file size and
    the caps before any chunk is decoded."""

    def __init__(self, path, limits=None, cache_chunks=4):
        self.path = os.fspath(path)
        lim = limits or Limits()
        self._f = open(self.path, "rb")
        try:
            self._open(lim)
        except BaseException:
            self._f.close()
            raise
        self._init_chunks(cache_chunks)

    def _open(self, lim):
        f = self._f
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(0)
        head = f.read(_HEADER_SIZE)
        if len(head) != _HEADER_SIZE:
            raise HzipCorruptError("file is shorter than a header")
        body, (crc,) = head[:-4], struct.unpack("<I", head[-4:])
        if _crc(body) != crc:
            raise HzipCorruptError("header checksum mismatch")
        (magic, version, kind, reserved, thash, file_out, file_ratio, file_chunk, n, table_off) = _HEADER_BODY.unpack(body)
        if magic != MAGIC:
            raise HzipCorruptError("not a .hzip file (bad magic)")
        if version != VERSION:
            raise HzipCorruptError(f"unsupported .hzip version {version}")
        if kind not in (KIND_BYTES, KIND_TOKENS) or reserved != 0:
            raise HzipCorruptError("bad payload kind")
        if n > _MAX_CHUNKS:
            raise HzipLimitError(f"{n} chunks is above the limit of {_MAX_CHUNKS}")
        if table_off < _HEADER_SIZE or table_off + n * _ENTRY.size + 4 != size:
            raise HzipCorruptError("chunk table does not end the file where the header says it does")
        f.seek(table_off)
        table = f.read(n * _ENTRY.size)
        tail = f.read(4)
        if len(table) != n * _ENTRY.size or len(tail) != 4 or _crc(table) != struct.unpack("<I", tail)[0]:
            raise HzipCorruptError("chunk table checksum mismatch")

        self.kind = kind
        self.tokenizer_hash = thash
        self.max_output = _min_cap(file_out, lim.max_output)
        self.max_ratio = _min_cap(file_ratio, lim.max_ratio)
        self.max_chunk = _min_cap(file_chunk, lim.max_chunk)

        entries, total_raw, total_comp = [], 0, 0
        for i in range(n):
            off, comp, raw, codec, flags, _res, crc32, quality, cluster, difficulty = _ENTRY.unpack_from(table, i * _ENTRY.size)
            if codec not in CODEC_NAMES or flags != 0 or _res != 0:
                raise HzipCorruptError(f"chunk {i}: unknown codec or flags")
            if not (math.isfinite(quality) and math.isfinite(difficulty)):
                raise HzipCorruptError(f"chunk {i}: non-finite metadata")
            if off < _HEADER_SIZE or off + comp > table_off:
                raise HzipCorruptError(f"chunk {i}: lies outside the payload area")
            if kind == KIND_TOKENS and raw % 2:
                raise HzipCorruptError(f"chunk {i}: odd size in a token file")
            if codec == CODEC_RAW and comp != raw:
                raise HzipCorruptError(f"chunk {i}: raw chunk with different sizes")
            if comp == 0 and raw != 0:
                raise HzipCorruptError(f"chunk {i}: empty payload for a non-empty chunk")
            if self.max_chunk and raw > self.max_chunk:
                raise HzipLimitError(f"chunk {i}: {raw} bytes exceeds max_chunk {self.max_chunk}")
            if self.max_ratio and comp and raw > self.max_ratio * comp:
                raise HzipLimitError(f"chunk {i}: expansion {raw / comp:.0f}:1 exceeds max_ratio {self.max_ratio}")
            total_raw += raw
            total_comp += comp
            if self.max_output and total_raw > self.max_output:
                raise HzipLimitError(f"total output exceeds max_output {self.max_output}")
            entries.append(ChunkInfo(i, off, comp, raw, codec, crc32, quality, cluster, difficulty))
        spans = sorted((e.offset, e.offset + e.comp_size) for e in entries if e.comp_size)
        for (a0, a1), (b0, _b1) in zip(spans, spans[1:]):
            if b0 < a1:
                raise HzipCorruptError("chunk payloads overlap")
        self.entries = entries
        self.n_chunks = n
        self.total_raw = total_raw
        self.total_comp = total_comp

    def close(self):
        self._f.close()
        self._cache.clear()

    def _read(self, i):
        """(stored payload, decoded bytes) of chunk `i`, size- and checksum-checked; not cached."""
        e = self.entries[i]
        self._f.seek(e.offset)
        blob = self._f.read(e.comp_size)
        if len(blob) != e.comp_size:
            raise HzipCorruptError(f"chunk {i}: file ended early")
        out = _decode(e.codec, blob, e.raw_size)
        if _crc(out) != e.crc:
            raise HzipCorruptError(f"chunk {i}: checksum mismatch")
        return blob, out


def _shards_in(path):
    """The `.hzip` files directly inside directory `path`, in name order (not recursive), or [path] for a file."""
    path = os.fspath(path)
    if not os.path.isdir(path):
        return [path]
    names = sorted(n for n in os.listdir(path) if n.endswith(".hzip") and os.path.isfile(os.path.join(path, n)))
    if not names:
        raise HzipError(f"{path}: no .hzip files in this directory")
    return [os.path.join(path, n) for n in names]


class HzipDataset(_ChunkSource):
    """Several `.hzip` files read as one dataset. `paths` is a list of files, in dataset order, or a directory
    (its `*.hzip` files in name order, so name shards with zero-padded numbers). Chunk `i` of the dataset is
    chunk `i` of the files' tables laid end to end; recipes, `batch(step)`, slices and the digest are therefore
    a pure function of (files in this order, recipe, seed, step) and equal to those of one file holding the
    same chunks in the same order. Selection compares cluster ids across files, so shards must share one
    cluster-id space for `max_per_cluster` to mean what it means within a file.

    Every file is validated at open, and all must have the same payload kind and tokenizer hash. Each file's own
    caps apply to it, the reader's `limits` to each file and its `max_output` to the dataset's total. At most
    `max_open` files are kept open; one reopened later is validated again and refused if its table changed."""

    def __init__(self, paths, limits=None, cache_chunks=4, max_open=64):
        if isinstance(paths, (str, os.PathLike)):
            paths = _shards_in(paths)
        self.paths = [os.fspath(p) for p in paths]
        self._limits = limits or Limits()
        self._max_open = max(1, max_open)
        self._open = collections.OrderedDict()   # shard number -> HzipReader, least recently used first
        self._init_chunks(cache_chunks)
        self.entries, self._first, self._caps = [], [0], []
        try:
            if not self.paths:
                raise HzipError("a dataset needs at least one .hzip file")
            total = 0
            for k, path in enumerate(self.paths):
                try:
                    r = HzipReader(path, self._limits, cache_chunks=1)
                except HzipError as e:
                    raise type(e)(f"{path}: {e}") from None
                self._keep(k, r)
                if k == 0:
                    self.kind, self.tokenizer_hash = r.kind, r.tokenizer_hash
                elif r.kind != self.kind:
                    raise HzipError(f"{path}: payload kind differs from {self.paths[0]}")
                elif r.tokenizer_hash != self.tokenizer_hash:
                    raise HzipError(f"{path}: tokenizer hash differs from {self.paths[0]}")
                total += r.total_raw
                if self._limits.max_output and total > self._limits.max_output:
                    raise HzipLimitError(f"{path}: the dataset's total output exceeds max_output {self._limits.max_output}")
                base = len(self.entries)
                self.entries.extend(e._replace(index=base + e.index) for e in r.entries)
                self._first.append(len(self.entries))
                self._caps.append((r.max_output, r.max_ratio, r.max_chunk, r.total_raw))   # caps in force
        except BaseException:
            self.close()
            raise
        self.n_chunks = len(self.entries)
        self.total_raw = total
        self.total_comp = sum(e.comp_size for e in self.entries)

    def _keep(self, k, r):
        self._open[k] = r
        while len(self._open) > self._max_open:
            self._open.popitem(last=False)[1].close()

    def _shard(self, k):
        r = self._open.get(k)
        if r is not None:
            self._open.move_to_end(k)
            return r
        r = HzipReader(self.paths[k], self._limits, cache_chunks=1)
        base, end = self._first[k], self._first[k + 1]
        if (r.kind != self.kind or r.tokenizer_hash != self.tokenizer_hash or r.n_chunks != end - base
                or any(e._replace(index=base + e.index) != g for e, g in zip(r.entries, self.entries[base:end]))):
            r.close()
            raise HzipCorruptError("changed since the dataset was opened")
        self._keep(k, r)
        return r

    def _read(self, i):
        k = bisect.bisect_right(self._first, i) - 1   # skips empty files: file k holds chunk i
        try:
            return self._shard(k)._read(i - self._first[k])
        except HzipError as e:
            raise type(e)(f"{self.paths[k]}: {e}") from None

    def close(self):
        while self._open:
            self._open.popitem()[1].close()
        self._cache.clear()


def _open_source(source, limits=None, cache_chunks=1):
    """A reader for one file, or a dataset for a directory or a list of files."""
    if isinstance(source, (str, os.PathLike)) and not os.path.isdir(source):
        return HzipReader(source, limits, cache_chunks)
    return HzipDataset(source, limits, cache_chunks)


# --------------------------------------------------------------------------------------------------- tools


def digest(source, limits=None):
    """Content identity of a `.hzip` file, a list of files or a directory (read as an `HzipDataset`): the
    SHA-256, as 64 hex characters, of

        b"hzip-digest-1\\0"
        payload kind (1 byte: 0 bytes, 1 tokens), tokenizer hash (32 bytes)
        for each chunk in order: raw size (u64), quality (f32), cluster (u32), difficulty (f32), little-endian,
                                 then the chunk's decoded bytes

    It covers what a reader can see and what recipes and batches depend on: the data, how it is divided into
    chunks, each chunk's selection metadata (as stored, float32) and the order. It does not cover the codecs,
    stored sizes, caps, file offsets, file names, or how the chunks are spread over files: the same chunks
    packed with xz or zlib, merged into one file or read as shards, have the same digest; the same bytes cut
    into different chunks do not. Every chunk is decoded and checked through the budgeted reader, so a
    corrupt or oversized input is refused rather than given a digest."""
    with _open_source(source, limits) as r:
        return r.digest()


def merge(paths, out, limits=None):
    """Concatenate `.hzip` files (a list in order, or a directory) into `out` without recompressing: each
    chunk's stored payload and table entry are copied unchanged, after the payload has been decoded through the
    budgeted reader and its checksum checked. Refuses inputs whose payload kind or tokenizer hash differ.

    The output's caps are never looser than the inputs': `max_ratio` and `max_chunk` are the tightest in force
    on any input (so a chunk that met a looser input's cap but not a tighter one's is refused), and
    `max_output`, which caps the whole file, is the sum of the inputs' (an input without one counts as its
    size). Metadata is copied as is: cluster ids must already share one space across the inputs. The output's
    `digest` equals the inputs' as a dataset. Returns the number of chunks written."""
    with HzipDataset(paths, limits, cache_chunks=1) as d:
        ratio, chunk = d._caps[0][1], d._caps[0][2]
        for _o, r, c, _n in d._caps[1:]:
            ratio, chunk = _min_cap(ratio, r), _min_cap(chunk, c)
        total = max(1, min(_U64, sum(o or n for o, _r, _c, n in d._caps)))   # at least 1: 0 would mean "no cap"
        with HzipWriter(out, "tokens" if d.kind == KIND_TOKENS else "bytes", d.tokenizer_hash, "raw",
                        max_output=total, max_ratio=ratio, max_chunk=chunk or _U32) as w:
            for i, e in enumerate(d.entries):
                w._copy(e, d._read(i)[0])
        return d.n_chunks


def unpack(source, out, limits=None):
    """Write the decoded data (bytes as packed; a token file gives its little-endian uint16 ids) of a `.hzip`
    file, list of files or directory to `out`. A path is written under a temporary name and appears only once
    every chunk has passed its checks; a binary file object receives each chunk as soon as it has passed, so
    a refusal can leave it a prefix of checked data, never unchecked data. Returns the number of bytes."""
    if isinstance(out, (str, os.PathLike)):
        out = os.fspath(out)
        tmp = out + ".tmp"
        try:
            with open(tmp, "wb") as f:
                n = unpack(source, f, limits)
            os.replace(tmp, out)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return n
    with _open_source(source, limits) as r:
        for i in range(r.n_chunks):
            out.write(r._load(i))
        return r.total_raw


def _text_documents(source, field, max_bytes):
    """(where, bytes) of each document: every `*.txt` file below a directory, by relative path, as is; or
    the string `field` of each line of a .jsonl file, UTF-8 (blank lines are skipped)."""
    source = os.fspath(source)
    if os.path.isdir(source):
        names = []
        for root, _dirs, files in os.walk(source):
            names.extend(os.path.relpath(os.path.join(root, f), source) for f in files if f.endswith(".txt"))
        for name in sorted(names):
            path = os.path.join(source, name)
            if os.path.getsize(path) >= max_bytes:   # refused before it is read in
                raise HzipLimitError(f"{path}: document of {os.path.getsize(path)} bytes does not fit max_chunk")
            with open(path, "rb") as f:
                yield path, f.read()
        return
    import json
    with open(source, "rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{source}:{n}"
            try:
                doc = json.loads(line)[field]
                if not isinstance(doc, str):
                    raise TypeError
                doc = doc.encode("utf-8")
            except UnicodeError as e:
                raise ValueError(f"{where}: not valid Unicode ({e})") from None
            except ValueError as e:
                raise ValueError(f"{where}: not JSON ({e})") from None
            except (KeyError, TypeError):
                raise ValueError(f"{where}: no string field {field!r}") from None
            yield where, doc


def pack_text(source, out, field="text", sep=0, chunk_bytes=4 << 20, codec="xz", workers=1, **caps):
    """Pack documents into a bytes `.hzip`, each one whole within a chunk and ended by the byte `sep` (default
    NUL). `source` is a directory (every `*.txt` file below it, in relative-path order, one document per file,
    bytes as is) or a .jsonl file (one JSON object per line; the document is its string `field`, UTF-8).
    Documents fill a chunk until the next would take it past `chunk_bytes`; a longer document gets a chunk of
    its own, and one above `max_chunk` is refused. A document that contains `sep` is refused, so
    `iter_documents` splits exactly. Returns (documents, chunks)."""
    if not 0 <= sep <= 255:
        raise ValueError("sep must be a byte value, 0 to 255")
    end, docs = bytes([sep]), 0
    with HzipWriter(out, "bytes", codec=codec, **caps) as w:
        chunk_bytes = min(chunk_bytes, w.max_chunk)

        def chunks():
            nonlocal docs
            buf, size = [], 0
            for where, doc in _text_documents(source, field, w.max_chunk):
                if end in doc:
                    raise ValueError(f"{where}: contains the separator byte {sep}; pick another separator")
                if buf and size + len(doc) + 1 > chunk_bytes:
                    yield b"".join(buf)
                    buf, size = [], 0
                buf += (doc, end)
                size += len(doc) + 1
                docs += 1
            if buf:
                yield b"".join(buf)
        w.add_chunks(chunks(), workers=workers)
    return docs, len(w._entries)


def iter_documents(source, sep=0, limits=None):
    """The documents of a `pack_text` file (a path, list of files, directory, or open reader), in order, as
    bytes. A non-empty chunk that does not end with `sep` is refused (not a pack_text file, or another `sep`)."""
    end = bytes([sep])
    own = not isinstance(source, _ChunkSource)
    r = _open_source(source, limits) if own else source
    try:
        if r.kind != KIND_BYTES:
            raise HzipError("documents need a bytes file")
        for i in range(r.n_chunks):
            data = r.read_chunk(i)
            if not data:
                continue
            if data[-1:] != end:
                raise HzipError(f"chunk {i} does not end with the separator byte {sep}")
            yield from data[:-1].split(end)
    finally:
        if own:
            r.close()


# --------------------------------------------------------------------------------------------------- command line


def _info(path):
    with HzipReader(path) as r:
        kind = "tokens (uint16)" if r.kind == KIND_TOKENS else "bytes"
        print(f"{path}: {kind}, {r.n_chunks} chunks")
        print(f"  tokenizer hash  {r.tokenizer_hash.hex()}")
        print(f"  caps in force   output {r.max_output or 'none'}, ratio {r.max_ratio or 'none'}:1, chunk {r.max_chunk or 'none'} bytes")
        ratio = r.total_raw / r.total_comp if r.total_comp else float("nan")
        print(f"  raw {r.total_raw:,} bytes -> stored {r.total_comp:,} bytes ({ratio:.2f}:1)")
        codecs = collections.Counter(CODEC_NAMES[e.codec] for e in r.entries)
        print("  codecs          " + ", ".join(f"{k} x{v}" for k, v in sorted(codecs.items())))


def _ls(path):
    with HzipReader(path) as r:
        print(f"{'chunk':>7} {'raw':>12} {'stored':>12} {'codec':5} {'quality':>10} {'cluster':>10} {'difficulty':>10}")
        for e in r.entries:
            print(f"{e.index:>7} {e.raw_size:>12} {e.comp_size:>12} {CODEC_NAMES[e.codec]:5} "
                  f"{e.quality:>10.6g} {e.cluster:>10} {e.difficulty:>10.6g}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m kansai.hzip", description="hyperzip (.hzip) tool. Every command that reads a .hzip goes "
        "through the budgeted reader: a corrupt, lying or oversized file is refused (exit status 1), never "
        "silently truncated.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cpus = os.cpu_count() or 1
    workers_help = (f"chunks compressed at once, in threads (default {cpus}, the CPU count); the file is "
                    "byte-identical for any number; xz needs about 100 MB per worker")
    p = sub.add_parser("pack", help="pack a file into a .hzip")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--tokens", action="store_true", help="input is raw little-endian uint16 token ids")
    p.add_argument("--codec", default="xz", choices=sorted(CODEC_IDS))
    p.add_argument("--chunk-mb", type=float, default=4.0, help="chunk size in MiB of input")
    p.add_argument("--tokenizer-hash", default="00" * 32, help="64 hex characters")
    p.add_argument("--workers", type=int, default=cpus, help=workers_help)
    t = sub.add_parser("pack-text", help="pack a folder of .txt files or a .jsonl file as whole documents (bytes)",
                       description="Each document is kept whole within one chunk and ended by the separator byte.")
    t.add_argument("input", help="a directory (every *.txt file below it, by relative path) or a .jsonl file")
    t.add_argument("output")
    t.add_argument("--field", default="text", help="the .jsonl field holding the document (default: text)")
    t.add_argument("--sep", type=lambda s: int(s, 0), default=0,
                   help="byte that ends each document, e.g. 0, 10 or 0x1e (default 0, NUL); a document containing it is refused")
    t.add_argument("--codec", default="xz", choices=sorted(CODEC_IDS))
    t.add_argument("--chunk-mb", type=float, default=4.0, help="target chunk size in MiB (a longer document gets its own chunk)")
    t.add_argument("--workers", type=int, default=cpus, help=workers_help)
    u = sub.add_parser("unpack", help="write the data back out, byte-identical to what was packed")
    u.add_argument("file")
    u.add_argument("output", help="output file (appears only once every chunk has passed), or - for stdout")
    c = sub.add_parser("cat", help="write the data to stdout")
    c.add_argument("file")
    s = sub.add_parser("ls", help="one line per chunk: index, raw and stored size, codec, quality, cluster, difficulty")
    s.add_argument("file")
    i = sub.add_parser("info", help="print header, caps and ratio")
    i.add_argument("file")
    v = sub.add_parser("verify", help="decode everything and check every checksum")
    v.add_argument("file")
    m = sub.add_parser("merge", help="concatenate .hzip files without recompressing (each chunk is checked on the way)",
                       description="Kinds and tokenizer hashes must match. The output's caps are the tightest of "
                       "the inputs' (its total-output cap is the sum of theirs).")
    m.add_argument("inputs", nargs="+")
    m.add_argument("-o", "--output", required=True)
    d = sub.add_parser("digest", help="SHA-256 of the content, the same whatever the codec or split into files",
                       description="Covers the payload kind, tokenizer hash, and each chunk's bytes and selection "
                       "metadata, in order; not codecs, caps or file layout. A directory is read as one dataset "
                       "(its .hzip files in name order).")
    d.add_argument("paths", nargs="+")
    d.add_argument("--as-one", action="store_true", help="one digest for all the files, in the order given")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "pack":
            step = max(2, int(args.chunk_mb * (1 << 20)) // 2 * 2)
            with open(args.input, "rb") as src, HzipWriter(args.output, "tokens" if args.tokens else "bytes",
                                                           args.tokenizer_hash, args.codec) as w:
                w.add_chunks(iter(lambda: src.read(step), b""), workers=args.workers)
            _info(args.output)
        elif args.cmd == "pack-text":
            docs, _ = pack_text(args.input, args.output, args.field, args.sep, max(1, int(args.chunk_mb * (1 << 20))),
                                args.codec, args.workers)
            print(f"{docs} documents")
            _info(args.output)
        elif args.cmd in ("unpack", "cat"):
            if args.cmd == "cat" or args.output == "-":
                unpack(args.file, sys.stdout.buffer)
                sys.stdout.buffer.flush()
            else:
                n = unpack(args.file, args.output)
                print(f"{args.output}: {n:,} bytes")
        elif args.cmd == "ls":
            _ls(args.file)
        elif args.cmd == "info":
            _info(args.file)
        elif args.cmd == "verify":
            with HzipReader(args.file) as r:
                raw, comp = r.verify()
            print(f"{args.file}: OK ({r.n_chunks} chunks, {raw:,} bytes, all checksums match)")
        elif args.cmd == "merge":
            n = merge(args.inputs, args.output)
            print(f"merged {len(args.inputs)} files, {n} chunks")
            _info(args.output)
        elif args.as_one:   # digest
            print(f"{digest(args.paths)}  {' '.join(args.paths)}")
        else:               # digest, one line per path
            for path in args.paths:
                print(f"{digest(path)}  {path}")
    except BrokenPipeError:   # `cat FILE | head`: the reader went away
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        ap.exit(1)
    except (HzipError, OSError, ValueError) as e:
        where = f"{args.file}: " if getattr(args, "file", None) else ""
        ap.exit(1, f"{ap.prog}: error: {where}{e}\n")


if __name__ == "__main__":
    main()
