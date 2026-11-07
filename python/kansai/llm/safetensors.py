"""Reading and writing the safetensors format (the Hugging Face weights
container), with no dependencies beyond the standard library.

A safetensors file is an 8-byte little-endian header length N, N bytes
of JSON describing every tensor (dtype, shape, [begin, end) byte
offsets into the data section), then the raw tensor bytes. Because the
layout is just "header + flat bytes", a reader can memory-map the file
and hand out tensors that ALIAS the mapping -- opening a 3 GB checkpoint
costs microseconds and no RAM until a weight is actually used. That is
how Kansai loads a model that is bigger than it intends to keep
resident: it quantizes straight out of the mapping, one matrix at a
time.
"""

import json
import os
import struct

from .. import _core as core

_ST_TO_KANSAI = {
    "F32": "float32", "F16": "float16", "BF16": "bfloat16", "F64": "float64",
    "F8_E4M3": "float8_e4m3", "F8_E5M2": "float8_e5m2",
    "I8": "int8", "U8": "uint8", "I32": "int32", "I64": "int64",
}
_KANSAI_TO_ST = {v: k for k, v in _ST_TO_KANSAI.items()}


class SafeTensorsFile:
    """One memory-mapped .safetensors file."""

    def __init__(self, path):
        self.path = path
        self._file = core.map_file(path)
        size = self._file.size
        if size < 8:
            raise ValueError(f"{path}: too small to be a safetensors file")
        (hlen,) = struct.unpack("<Q", self._file.read(0, 8))
        if hlen > size - 8 or hlen > 100 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {hlen}")
        header = json.loads(self._file.read(8, hlen).decode("utf-8"))
        self.metadata = header.pop("__metadata__", {})
        self._base = 8 + hlen
        self._entries = {}
        for name, e in header.items():
            if e["dtype"] not in _ST_TO_KANSAI:
                raise ValueError(f"{path}: tensor {name!r} has unsupported dtype {e['dtype']!r}")
            begin, end = e["data_offsets"]
            if not (0 <= begin <= end <= size - self._base):
                raise ValueError(f"{path}: tensor {name!r} data offsets [{begin}, {end}) lie outside the file")
            shape = list(e["shape"])
            n = 1
            for d in shape:
                n *= d
            if n * core.dtype_size(_ST_TO_KANSAI[e["dtype"]]) != end - begin:
                raise ValueError(f"{path}: tensor {name!r} shape {shape} does not match its {end - begin} bytes")
            self._entries[name] = (_ST_TO_KANSAI[e["dtype"]], shape, self._base + begin, end - begin)

    def keys(self):
        return list(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def info(self, name):
        """(dtype name, shape) without touching the data."""
        dt, shape, _, _ = self._entries[name]
        return dt, list(shape)

    def tensor(self, name):
        """A zero-copy tensor aliasing the mapping (read-only by contract)."""
        dt, shape, offset, _ = self._entries[name]
        return self._file.tensor(offset, dt, shape)

    def will_need(self, name):
        _, _, offset, nbytes = self._entries[name]
        self._file.will_need(offset, nbytes)

    def dont_need(self, name):
        _, _, offset, nbytes = self._entries[name]
        self._file.dont_need(offset, nbytes)


class SafeTensors:
    """A checkpoint directory (or single file): one or several shards,
    presented as one name -> tensor mapping. A sharded checkpoint is
    described by `model.safetensors.index.json`'s weight_map."""

    def __init__(self, path):
        if os.path.isdir(path):
            index = os.path.join(path, "model.safetensors.index.json")
            single = os.path.join(path, "model.safetensors")
            if os.path.exists(index):
                with open(index) as f:
                    weight_map = json.load(f)["weight_map"]
                files = sorted(set(weight_map.values()))
                self._files = {fn: SafeTensorsFile(os.path.join(path, fn)) for fn in files}
                self._where = {name: self._files[fn] for name, fn in weight_map.items()}
                for name, fobj in self._where.items():
                    if name not in fobj:
                        raise ValueError(f"index lists {name!r} in {fobj.path} but the shard doesn't contain it")
            elif os.path.exists(single):
                f = SafeTensorsFile(single)
                self._files = {"model.safetensors": f}
                self._where = {k: f for k in f.keys()}
            else:
                raise FileNotFoundError(f"{path}: no model.safetensors or model.safetensors.index.json")
        else:
            f = SafeTensorsFile(path)
            self._files = {os.path.basename(path): f}
            self._where = {k: f for k in f.keys()}

    def keys(self):
        return list(self._where)

    def __contains__(self, name):
        return name in self._where

    def info(self, name):
        return self._where[name].info(name)

    def tensor(self, name):
        if name not in self._where:
            raise KeyError(f"tensor {name!r} not found in checkpoint")
        return self._where[name].tensor(name)

    def release(self, name):
        """Tell the OS this tensor's pages can be dropped from the page
        cache (used after a weight has been quantized out of the mapping)."""
        self._where[name].dont_need(name)


def save_file(tensors, path, metadata=None, order=None):
    """Write {name: Tensor} to `path`. Tensors keep their dtype and are
    streamed to disk one at a time (no second copy of the model in memory).
    `order` lists the names in file order (default: sorted); data sits
    back-to-back, the header padded to 8 bytes (the format's alignment
    convention)."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    names = list(order) if order is not None else sorted(tensors)
    if sorted(names) != sorted(tensors):
        raise ValueError("save_file: `order` must list exactly the tensors' names")
    offset = 0
    for name in names:
        t = tensors[name]
        dt = str(t.dtype).split(".")[-1]
        if dt not in _KANSAI_TO_ST:
            raise ValueError(f"cannot save {name!r}: dtype {dt}")
        header[name] = {"dtype": _KANSAI_TO_ST[dt], "shape": list(t.shape), "data_offsets": [offset, offset + t.nbytes]}
        offset += t.nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * (-len(hbytes) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for name in names:
            raw = tensors[name].tobytes()
            if len(raw) != header[name]["data_offsets"][1] - header[name]["data_offsets"][0]:
                raise RuntimeError(f"{name}: serialized size disagrees with nbytes")
            f.write(raw)
    os.replace(tmp, path)
