"""A small GGUF writer for the tests, written from the format description."""

import struct


class U16(int):
    """An int the file must store as uint16 (llama.cpp checks split.no and split.count strictly)."""


class I32(int):
    """An int the file must store as int32."""


def w_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def w_val(v):
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, U16):
        return struct.pack("<IH", 2, v)
    if isinstance(v, I32):
        return struct.pack("<Ii", 5, v)
    if isinstance(v, int):
        return struct.pack("<II", 4, v) if v < 2**32 else struct.pack("<IQ", 10, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + w_str(v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(w_str(x) for x in v)
        if all(isinstance(x, float) for x in v):
            return struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        return struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    raise TypeError(v)


def write_gguf(path, meta, tensors, alignment=32):
    """tensors: list of (name, row-major shape, ggml type id, raw bytes)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta) + 1)
    kv = w_str("general.alignment") + w_val(alignment)
    for k, v in meta.items():
        kv += w_str(k) + w_val(v)
    infos, blobs, off = b"", [], 0
    for name, shape, ty, raw in tensors:
        infos += w_str(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape[::-1]) + struct.pack("<IQ", ty, off)
        pad = -len(raw) % alignment
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    header = head + kv + infos
    header += b"\0" * (-len(header) % alignment)
    with open(path, "wb") as f:
        f.write(header)
        for b in blobs:
            f.write(b)
