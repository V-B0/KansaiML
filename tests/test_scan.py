"""Files from a host, checked before use (python/kansai/scan.py, and the GGUF parser's limits): sound files pass;
hostile GGUF headers (huge counts, deep nesting, a dimension count in the billions, unknown types, a bad alignment,
data past the end), broken safetensors and JSON built to cause trouble are refused quickly and without crashing; a
model download that fails the check is deleted."""

import json
import os
import struct
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))
from _gguf_writer import write_gguf
from _llm_fixtures import make_checkpoint
from kansai.models import Catalog, ModelError, fetch
from kansai.scan import ScanError, check_file

tmp = tempfile.TemporaryDirectory()


def refused(path, has=""):
    t0 = time.perf_counter()
    try:
        check_file(path)
    except ScanError as e:
        assert has in str(e), (has, str(e))
        assert time.perf_counter() - t0 < 2, f"{path} took {time.perf_counter() - t0:.1f} s to refuse"
        return
    raise AssertionError(f"{path} was not refused")


def raw(name, data):
    p = os.path.join(tmp.name, name)
    open(p, "wb").write(data)
    return p


# Sound files pass.
good = os.path.join(tmp.name, "good")
os.makedirs(good)
make_checkpoint(good, dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=1, num_attention_heads=8,
                           num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0,
                           max_position_embeddings=64, tie_word_embeddings=False, hidden_act="silu"), seed=1)
for f in sorted(os.listdir(good)):
    assert check_file(os.path.join(good, f)) in ("json", "safetensors"), f
import numpy as np
gg = os.path.join(tmp.name, "ok.gguf")
write_gguf(gg, {"general.architecture": "llama"}, [("w", (4, 32), 0, np.ones((4, 32), np.float32).tobytes())])
assert check_file(gg) == "gguf"

# Hostile GGUF headers.
hdr = lambda version, n_tensors, n_kv: b"GGUF" + struct.pack("<IQQ", version, n_tensors, n_kv)
refused(raw("kv.gguf", hdr(3, 0, 1 << 62) + b"\0" * 64), has="limits")
refused(raw("tensors.gguf", hdr(3, 1 << 40, 0) + b"\0" * 64), has="limits")
s = lambda text: struct.pack("<Q", len(text)) + text
nested = s(b"k") + struct.pack("<I", 9) + (struct.pack("<IQ", 9, 1)) * 50 + struct.pack("<IQ", 4, 1) + struct.pack("<I", 1)
refused(raw("nested.gguf", hdr(3, 0, 1) + nested + b"\0" * 64), has="nested")
dims = s(b"t") + struct.pack("<I", 0xFFFFFFFF)
refused(raw("dims.gguf", hdr(3, 1, 0) + dims + b"\0" * 64), has="dimensions")
bigstr = struct.pack("<Q", 1 << 40)
refused(raw("string.gguf", hdr(3, 0, 1) + bigstr + b"\0" * 64), has="string")
align = s(b"general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 3)
refused(raw("align.gguf", hdr(3, 0, 1) + align + b"\0" * 64), has="alignment")
unknown = s(b"t") + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<IQ", 999, 0)
refused(raw("type.gguf", hdr(3, 1, 0) + unknown + b"\0" * 256), has="unknown type")
past = s(b"t") + struct.pack("<I", 2) + struct.pack("<QQ", 1 << 20, 1 << 20) + struct.pack("<IQ", 0, 0)
refused(raw("past.gguf", hdr(3, 1, 0) + past + b"\0" * 256), has="past the end")
refused(raw("notgguf.gguf", b"GGXX" + b"\0" * 64), has="not a GGUF")

# Broken safetensors and hostile JSON.
refused(raw("short.safetensors", b"\x00\x01"), has="safetensors")
refused(raw("huge.safetensors", struct.pack("<Q", 1 << 50) + b"{}"), has="safetensors")
h = json.dumps({"w": {"dtype": "F32", "shape": [1000, 1000], "data_offsets": [0, 4000000]}}).encode()
refused(raw("lying.safetensors", struct.pack("<Q", len(h)) + h + b"\0" * 16), has="safetensors")
refused(raw("deep.json", b"[" * 100000 + b"]" * 100000), has="nested")
refused(raw("nan.json", b'{"x": NaN}'), has="NaN")
refused(raw("scalar.json", b"42"), has="object or list")
refused(raw("bad.json", b"{not json"), has="valid JSON")
refused(raw("script.py", b"print(1)"), has="doesn't take")
os.symlink(gg, os.path.join(tmp.name, "link.gguf"))
refused(os.path.join(tmp.name, "link.gguf"), has="plain file")

# A model whose files pass their checksums but not the scan is refused and deleted.
evil = os.path.join(tmp.name, "evil")
os.makedirs(evil)
open(os.path.join(evil, "config.json"), "wb").write(b"[" * 1000 + b"]" * 1000)
run = os.path.join(tmp.name, "run")
os.makedirs(run)
cat = Catalog(run)
cat.add("evil", evil)
entry = cat.listing()[0]
dest = os.path.join(tmp.name, "dl")
try:
    fetch(lambda i, o, n: cat.read("evil", i, o, n), entry, dest)
    raise AssertionError("an unsound model was kept")
except ModelError as e:
    assert "refused" in str(e) and "nested" in str(e), str(e)
assert not os.path.exists(os.path.join(dest, entry["hash"] + ".part")) and not os.path.exists(os.path.join(dest, entry["hash"]))
print("test_scan: all passed")
