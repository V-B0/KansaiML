"""R2d (KANSAI_PROTOCOL.md 12.2, frozen): clone the sparse K2-Instruct copy (real headers, holes for weights) and fill what a token reads with random
blocks in each tensor's own format: every always-read tensor and experts 0-7 of each layer.   python r2d_fill.py --sparse DIR --dir DIR"""
import argparse, fcntl, glob, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", ".."); sys.path.insert(0, os.path.join(R, "python")); sys.path.insert(0, os.path.join(R, "tests"))
import numpy as np
from kansai.llm.gguf import GGUFFile

F_NOCACHE, CHUNK, EXPERTS = 48, 1 << 26, 8
F16 = {"Q2_K": ((80, 1e-3, 4e-3), (82, 1e-3, 4e-3)), "Q3_K": ((108, 1e-3, 4e-3),), "Q4_K": ((0, 1e-4, 4e-4), (2, 1e-4, 4e-4)), "Q5_K": ((0, 5e-5, 2e-4), (2, 5e-5, 2e-4)), "Q6_K": ((208, 4e-5, 1.2e-4),), "Q8_0": ((0, 4e-4, 2e-3),)}
ap = argparse.ArgumentParser(); ap.add_argument("--sparse", required=True); ap.add_argument("--dir", required=True); a = ap.parse_args()
os.makedirs(a.dir, exist_ok=True)
for f in sorted(glob.glob(os.path.join(a.sparse, "*.gguf"))):
    d = os.path.join(a.dir, os.path.basename(f))
    if not os.path.exists(d):
        subprocess.check_call(["cp", "-c", f, d])      # an APFS clone keeps the holes
shards = sorted(glob.glob(os.path.join(a.dir, "*.gguf")))
g = GGUFFile(shards[0])
paths = {id(g._file): shards[0], **{id(m): p for m, p in zip(g._shards, shards[1:])}}
fds = {p: os.open(p, os.O_RDWR) for p in shards}
for fd in fds.values():
    fcntl.fcntl(fd, F_NOCACHE, 1)
rng = np.random.default_rng(2031)


def write_blocks(t, offset, nbytes):
    """Random blocks with sane scale fields, written straight through so that nothing stays cached."""
    fd = fds[paths[id(t.file)]]; bb = t.block_bytes
    per = max(1, CHUNK // bb)
    done = 0
    while done < nbytes:
        n = min(per, (nbytes - done) // bb)
        raw = rng.integers(0, 256, size=(n, bb), dtype=np.uint8)
        for off, lo, hi in F16[t.type_name]:
            raw[:, off:off + 2] = rng.uniform(lo, hi, size=n).astype(np.float16).view(np.uint8).reshape(n, 2)
        os.pwrite(fd, raw.tobytes(), offset + done)
        done += n * bb


def write_floats(t, values):
    os.pwrite(fds[paths[id(t.file)]], values.astype(np.float32).tobytes(), t.offset)


t0 = time.time(); total = 0
for name, t in g.tensors.items():
    if t.type_name == "F32":
        n = int(np.prod(t.shape))
        if name.endswith("ffn_gate_inp.weight"):
            v = rng.normal(0, 0.12, size=n)
        elif name.endswith("exp_probs_b.bias"):
            v = np.zeros(n)
        else:
            v = 1 + 0.2 * rng.normal(size=n)
        write_floats(t, v); total += n * 4
    elif name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
        write_blocks(t, t.offset, EXPERTS * (t.nbytes // t.shape[0])); total += EXPERTS * (t.nbytes // t.shape[0])
    else:
        write_blocks(t, t.offset, t.nbytes); total += t.nbytes
for fd in fds.values():
    os.fsync(fd); os.close(fd)
disk = sum(os.stat(p).st_blocks * 512 for p in shards)
print(f"wrote {total / 1e9:.2f} GB in {time.time() - t0:.0f}s; on disk {disk / 1e9:.2f} GB for {sum(os.path.getsize(p) for p in shards) / 1e9:.1f} GB of files")
