"""Reading GGUF files (the llama.cpp / Ollama model container) in place.

A GGUF file is a header of key/value metadata (architecture
hyper-parameters, the tokenizer's vocabulary and merges, the chat
template ...), a table of tensor descriptors, then the tensor data
itself, aligned. Like safetensors, the data section is memory-mapped
rather than read: opening a 20 GB model costs only the header parse.
Quantized tensors stay in their on-disk block format -- the packed
kernels read GGUF's own K-quant blocks directly, so nothing is converted
and nothing is lost.
"""

import os
import re
import struct

from .. import _core as core

# ggml tensor types -> (kansai dtype name | packed format name | None, block size in weights, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}

_FLOAT_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "F64": "float64",
                 "I8": "int8", "I32": "int32", "I64": "int64"}

# GGUF quantized types the packed kernels understand, by kansai format name
PACKED_FORMATS = {"Q4_0": "gguf_q4_0", "Q8_0": "gguf_q8_0", "Q2_K": "gguf_q2_k", "Q3_K": "gguf_q3_k", "Q4_K": "gguf_q4_k",
                  "Q5_K": "gguf_q5_k", "Q6_K": "gguf_q6_k"}

_SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4),
           7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


# What a real GGUF header needs, with room to spare; past these a file is refused, not parsed. A hostile header could
# otherwise claim billions of entries (the parser re-read ever larger slices, up to a whole 382 GB file) or nest arrays
# until the parser's recursion gave out.
MAX_HEADER = 1 << 30          # bytes of header read before giving up
MAX_KV, MAX_TENSORS = 1 << 20, 1 << 22
MAX_ARRAY, MAX_STRING, MAX_DEPTH = 1 << 24, 1 << 24, 2


class _Reader:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def scalar(self, t):
        fmt, n = _SCALAR[t]
        (v,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += n
        return v

    def string(self):
        (n,) = struct.unpack_from("<Q", self.buf, self.pos)
        self.pos += 8
        if n > MAX_STRING:
            raise ValueError(f"a GGUF string of {n} bytes is past the limit")
        if self.pos + n > len(self.buf):
            raise IndexError("string runs past the buffer")
        s = bytes(self.buf[self.pos:self.pos + n]).decode("utf-8", errors="replace")
        self.pos += n
        return s

    def value(self, t, depth=0):
        if t == 8:
            return self.string()
        if t == 9:
            (et,) = struct.unpack_from("<I", self.buf, self.pos)
            (n,) = struct.unpack_from("<Q", self.buf, self.pos + 4)
            self.pos += 12
            if n > MAX_ARRAY or depth >= MAX_DEPTH:
                raise ValueError("a GGUF array is too long or nested too deep")
            if et == 8:
                return [self.string() for _ in range(n)]
            if et in _SCALAR:
                fmt, sz = _SCALAR[et]
                if self.pos + n * sz > len(self.buf):
                    raise IndexError("array runs past the buffer")
                vals = list(struct.unpack_from("<" + str(n) + fmt[1], self.buf, self.pos))
                self.pos += n * sz
                return vals
            return [self.value(et, depth + 1) for _ in range(n)]
        if t in _SCALAR:
            return self.scalar(t)
        raise ValueError(f"unknown GGUF value type {t}")


class GGUFTensor:
    def __init__(self, name, shape, ggml_type, offset):
        self.name, self.shape, self.ggml_type, self.offset = name, shape, ggml_type, offset
        if ggml_type not in GGML_TYPES:
            self.type_name, self.block, self.block_bytes = f"type{ggml_type}", 0, 0
        else:
            self.type_name, self.block, self.block_bytes = GGML_TYPES[ggml_type]
        n = 1
        for d in shape:
            n *= d
        self.numel = n
        self.nbytes = (n // self.block) * self.block_bytes if self.block else 0

    def __repr__(self):
        return f"GGUFTensor({self.name!r}, shape={self.shape}, {self.type_name})"


class GGUFFile:
    def __init__(self, path):
        self.path = path
        self._file = core.map_file(path)
        self._open(self._file, path)
        count = self.metadata.get("split.count", 1)
        if count > 1:
            self._open_shards(path, count)

    def _open(self, mapped, path):
        """Parse one file's header and point its tensors at its own mapping."""
        size = mapped.size
        want = 16 << 20
        while True:
            buf = mapped.read(0, min(size, want))
            try:
                self._parse(buf)
                break
            except (IndexError, struct.error):
                if want >= size or want >= MAX_HEADER:
                    raise ValueError(f"{path}: truncated or corrupt GGUF header")
                want *= 4
        # tensor data section: start of the aligned region after the header
        align = self.metadata.get("general.alignment", 32)
        if not (isinstance(align, int) and 0 < align <= 1 << 20 and align & (align - 1) == 0):
            raise ValueError(f"{path}: alignment {align!r} isn't a power of two")
        self.data_start = (self._header_end + align - 1) // align * align
        for t in self.tensors.values():
            t.offset += self.data_start
            t.file = mapped
            if t.nbytes and t.offset + t.nbytes > size:
                raise ValueError(f"{path}: tensor {t.name!r} extends past the end of the file")

    def _open_shards(self, path, count):
        """A model split into NAME-0000i-of-0000n.gguf: the first shard holds the metadata, and every shard its own
        tensors. `path` must be the first shard."""
        m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", path)
        if not m or int(m.group(2)) != count:
            raise ValueError(f"{path}: split into {count} files; pass the first, named NAME-00001-of-{count:05d}.gguf")
        meta, tensors = self.metadata, dict(self.tensors)
        self._shards = []
        for i in range(2, count + 1):
            shard = f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf"
            if not os.path.exists(shard):
                raise FileNotFoundError(f"missing shard {shard}")
            mapped = core.map_file(shard)
            self._shards.append(mapped)
            self._open(mapped, shard)
            tensors.update(self.tensors)
        want = meta.get("split.tensors.count", len(tensors))
        if len(tensors) != want:
            raise ValueError(f"{path}: the shards hold {len(tensors)} tensors, the metadata says {want}")
        self.metadata, self.tensors = meta, tensors

    def _parse(self, buf):
        if bytes(buf[:4]) != b"GGUF":
            raise ValueError(f"{self.path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        if n_kv > MAX_KV or n_tensors > MAX_TENSORS:
            raise ValueError(f"{self.path}: claims {n_kv} metadata entries and {n_tensors} tensors, past the limits")
        r = _Reader(buf)
        r.pos = 24
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            (t,) = struct.unpack_from("<I", buf, r.pos)
            r.pos += 4
            meta[key] = r.value(t)
        tensors = {}
        for _ in range(n_tensors):
            name = r.string()
            (nd,) = struct.unpack_from("<I", buf, r.pos)
            if nd > 8:  # GGUF has at most 4; a hostile count would build a format string of billions of characters
                raise ValueError(f"{self.path}: tensor {name!r} claims {nd} dimensions")
            dims = list(struct.unpack_from("<" + "Q" * nd, buf, r.pos + 4))
            r.pos += 4 + 8 * nd
            ggml_type, offset = struct.unpack_from("<IQ", buf, r.pos)
            r.pos += 12
            # GGUF lists the innermost (contiguous) dimension first; Kansai shapes are row-major
            tensors[name] = GGUFTensor(name, dims[::-1], ggml_type, offset)
        self.version, self.metadata, self.tensors, self._header_end = version, meta, tensors, r.pos

    def keys(self):
        return list(self.tensors)

    def __contains__(self, name):
        return name in self.tensors

    @property
    def architecture(self):
        return self.metadata["general.architecture"]

    def arch_key(self, suffix, default=None):
        return self.metadata.get(f"{self.architecture}.{suffix}", default)

    def tensor(self, name):
        """A float tensor (zero-copy from the mapping) -- only for F32/F16/BF16/F64/int tensors."""
        t = self.tensors[name]
        if t.type_name not in _FLOAT_DTYPES:
            raise TypeError(f"{name} is stored as {t.type_name}; use packed() for quantized tensors")
        return t.file.tensor(t.offset, _FLOAT_DTYPES[t.type_name], t.shape)

    def is_quantized(self, name):
        return self.tensors[name].type_name in PACKED_FORMATS

    def packed(self, name):
        """A PackedWeight over the tensor's own on-disk blocks (zero-copy)."""
        t = self.tensors[name]
        if t.type_name not in PACKED_FORMATS:
            raise TypeError(f"{name}: GGUF type {t.type_name} has no packed kernel")
        if len(t.shape) != 2:
            raise ValueError(f"{name}: expected a matrix, got shape {t.shape}")
        data = t.file.tensor(t.offset, "uint8", [t.nbytes])
        return core.PackedWeight.from_tensors(PACKED_FORMATS[t.type_name], t.shape[0], t.shape[1], 0, data, None)

    def packed_slices(self, name):
        """A 3-D tensor (n, rows, cols) as n PackedWeights over its own blocks: the slices sit one after another
        on disk (GGUF packs a mixture-of-experts layer's experts into one tensor this way)."""
        t = self.tensors[name]
        if t.type_name not in PACKED_FORMATS:
            raise TypeError(f"{name}: GGUF type {t.type_name} has no packed kernel")
        if len(t.shape) != 3:
            raise ValueError(f"{name}: expected (n, rows, cols), got shape {t.shape}")
        n, rows, cols = t.shape
        each = t.nbytes // n
        return [core.PackedWeight.from_tensors(PACKED_FORMATS[t.type_name], rows, cols, 0,
                                               t.file.tensor(t.offset + i * each, "uint8", [each]), None) for i in range(n)]

    def will_need(self, name):
        t = self.tensors[name]
        t.file.will_need(t.offset, t.nbytes)

    def dont_need(self, name):
        t = self.tensors[name]
        t.file.dont_need(t.offset, t.nbytes)

    def raw(self, name):
        """The tensor's raw bytes as a uint8 tensor view (for tests)."""
        t = self.tensors[name]
        return t.file.tensor(t.offset, "uint8", [t.nbytes])
