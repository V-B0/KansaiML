"""Checks on files from someone else, before Kansai uses them: what a run's host sends a volunteer (`kansai.models`).

KansaiML doesn't scan computers for malware: a dishonest volunteer could fake any such report, scanning people's files
would break the privacy promise, and antivirus is its own craft. What it does check is everything that arrives:

- **GGUF:** the header parsed with hard limits (`kansai.llm.gguf`). Every tensor must have a known type, a sane shape
  and its data inside the file, and the alignment must be a power of two.
- **safetensors:** the header length, every dtype and every tensor's offsets and size against the file
  (`kansai.llm.safetensors`).
- **JSON:** at most 64 MiB, nested at most 64 deep, no NaN or Infinity, and an object or array at the top.
- **Text, tokenizer and model-card files:** at most 64 MiB.

A file that fails is refused with the reason, and `kansai.models.fetch` deletes it rather than keeping it.
"""

import json
import os

MAX_SIDE_FILE = 64 << 20
MAX_JSON_DEPTH = 64


class ScanError(Exception):
    """A file that isn't what it claims to be, or is built to cause trouble; the message says why."""


def _json(path):
    if os.path.getsize(path) > MAX_SIDE_FILE:
        raise ScanError(f"{os.path.basename(path)} is larger than a JSON file next to a model should be")
    with open(path, "rb") as f:
        text = f.read()
    depth = deepest = 0
    in_string = escaped = False
    for b in text:  # nesting is measured before parsing, so a deep file can't exhaust the parser's stack
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:
                escaped = True
            elif b == 0x22:
                in_string = False
        elif b == 0x22:
            in_string = True
        elif b in (0x5B, 0x7B):
            depth += 1
            deepest = max(deepest, depth)
        elif b in (0x5D, 0x7D):
            depth -= 1
    if deepest > MAX_JSON_DEPTH:
        raise ScanError(f"{os.path.basename(path)} is nested {deepest} deep")

    def no_constant(name):
        raise ScanError(f"{os.path.basename(path)} holds {name}, which isn't JSON")
    try:
        value = json.loads(text.decode("utf-8"), parse_constant=no_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise ScanError(f"{os.path.basename(path)} isn't valid JSON: {e}") from None
    if not isinstance(value, (dict, list)):
        raise ScanError(f"{os.path.basename(path)} isn't a JSON object or list")


def _gguf(path):
    from .llm.gguf import GGML_TYPES, GGUFFile
    try:
        g = GGUFFile(path)
    except (ValueError, OSError, RecursionError, MemoryError, OverflowError) as e:
        raise ScanError(f"{os.path.basename(path)} isn't a sound GGUF file: {e}") from None
    if g.metadata.get("split.count", 1) > 1 and not path.endswith("-00001-of-%05d.gguf" % g.metadata["split.count"]):
        return  # a later shard: checked with its first shard, which maps them all
    for t in g.tensors.values():
        if t.ggml_type not in GGML_TYPES:
            raise ScanError(f"{os.path.basename(path)}: tensor {t.name!r} has unknown type {t.ggml_type}")
        if not (1 <= len(t.shape) <= 4) or any(d <= 0 for d in t.shape) or t.numel % t.block:
            raise ScanError(f"{os.path.basename(path)}: tensor {t.name!r} has an impossible shape {t.shape}")


def _safetensors(path):
    from .llm.safetensors import SafeTensorsFile
    try:
        SafeTensorsFile(path)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as e:
        raise ScanError(f"{os.path.basename(path)} isn't a sound safetensors file: {e}") from None


def check_file(path):
    """Refuse a file that isn't a sound example of its kind (by its extension). Returns the kind it was checked as."""
    if os.path.islink(path) or not os.path.isfile(path):
        raise ScanError(f"{os.path.basename(path)} isn't a plain file")
    name = path.lower()
    if name.endswith(".gguf"):
        _gguf(path)
        return "gguf"
    if name.endswith(".safetensors"):
        _safetensors(path)
        return "safetensors"
    if name.endswith(".json"):
        _json(path)
        return "json"
    if name.endswith((".txt", ".md", ".model", ".tiktoken")):
        if os.path.getsize(path) > MAX_SIDE_FILE:
            raise ScanError(f"{os.path.basename(path)} is larger than a file next to a model should be")
        return "text"
    raise ScanError(f"{os.path.basename(path)}: Kansai doesn't take files of this kind from a host")
