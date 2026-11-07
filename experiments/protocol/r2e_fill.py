"""R2e (KANSAI_PROTOCOL.md 12.2, frozen): fill experts 8-15 of each layer of R2d's K2 file with random blocks in each tensor's own format.   python r2e_fill.py --dir DIR"""
import argparse, fcntl, glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
from kansai.llm.gguf import GGUFFile

F_NOCACHE, CHUNK = 48, 1 << 26
F16 = {"Q2_K": ((80, 1e-3, 4e-3), (82, 1e-3, 4e-3)), "Q3_K": ((108, 1e-3, 4e-3),), "Q4_K": ((0, 1e-4, 4e-4), (2, 1e-4, 4e-4))}
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
shards = sorted(glob.glob(os.path.join(a.dir, "*.gguf")))
g = GGUFFile(shards[0])
paths = {id(g._file): shards[0], **{id(m): p for m, p in zip(g._shards, shards[1:])}}
fds = {p: os.open(p, os.O_RDWR) for p in shards}
for fd in fds.values():
    fcntl.fcntl(fd, F_NOCACHE, 1)
rng = np.random.default_rng(2032)
t0 = time.time(); total = 0
for name, t in g.tensors.items():
    if not name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
        continue
    each = t.nbytes // t.shape[0]; bb = t.block_bytes; fd = fds[paths[id(t.file)]]
    start, nbytes = t.offset + 8 * each, 8 * each
    done = 0
    while done < nbytes:
        n = min(CHUNK // bb, (nbytes - done) // bb)
        raw = rng.integers(0, 256, size=(n, bb), dtype=np.uint8)
        for off, lo, hi in F16[t.type_name]:
            raw[:, off:off + 2] = rng.uniform(lo, hi, size=n).astype(np.float16).view(np.uint8).reshape(n, 2)
        os.pwrite(fd, raw.tobytes(), start + done)
        done += n * bb
    total += nbytes
for fd in fds.values():
    os.fsync(fd); os.close(fd)
print(f"wrote {total / 1e9:.2f} GB in {time.time() - t0:.0f}s; on disk {sum(os.stat(p).st_blocks * 512 for p in shards) / 1e9:.2f} GB")
