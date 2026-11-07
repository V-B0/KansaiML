"""The float64 reader R2's exact reference uses: GGUF tensors decoded from their own blocks by the reference
dequantizers (tests/_kquant_ref.py), shared with nothing in Kansai. The classes are r2c_exact.py's, which stays as it
ran for R2c and R2g, plus `ExpertPool`, which computes routed experts on several processes."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(R, "python")); sys.path.insert(0, os.path.join(R, "tests"))
import numpy as np
from _k2_fixture import expert_mlp, q80_value
from _kquant_ref import ref_dequant
from kansai.llm.gguf import GGUFFile


def decode(t, offset, rows, cols):
    raw = np.frombuffer(t.file.read(offset, rows * (cols // t.block) * t.block_bytes), np.uint8).reshape(rows, cols // t.block, t.block_bytes)
    if t.type_name == "F16":
        return raw.reshape(-1).view(np.float16).reshape(rows, cols).astype(np.float64)
    if t.type_name == "Q8_0":
        return q80_value(raw)
    return ref_dequant("gguf_" + t.type_name.lower(), raw).reshape(rows, cols)


class Cube:
    """A 3-D tensor decoded one slice at a time: experts are read only when picked."""
    def __init__(self, t):
        self.t = t

    def __getitem__(self, i):
        n, rows, cols = self.t.shape
        return decode(self.t, self.t.offset + i * (self.t.nbytes // n), rows, cols)


class Rows:
    """A vocabulary-sized matrix decoded a slice of rows at a time."""
    __array_ufunc__ = None  # makes `x @ Rows.T` reach __rmatmul__
    CHUNK = 8192

    def __init__(self, t, transposed=False):
        self.t, self.transposed = t, transposed
        self.row_bytes = (t.shape[1] // t.block) * t.block_bytes

    @property
    def T(self):
        return Rows(self.t, not self.transposed)

    def rows(self, r0, n):
        return decode(self.t, self.t.offset + r0 * self.row_bytes, n, self.t.shape[1])

    def __getitem__(self, idx):
        return np.stack([self.rows(int(r), 1)[0] for r in np.asarray(idx).reshape(-1)])

    def __rmatmul__(self, x):
        assert self.transposed
        n = self.t.shape[0]
        return np.concatenate([x @ self.rows(r0, min(self.CHUNK, n - r0)).T for r0 in range(0, n, self.CHUNK)], axis=-1)


class Weights:
    """GGUF tensors by name as float64, decoded on each read."""
    def __init__(self, g):
        self.g = g

    def __contains__(self, name):
        return name in self.g.tensors

    def __getitem__(self, name):
        t = self.g.tensors[name]
        if t.type_name == "F32":
            return np.frombuffer(t.file.read(t.offset, t.nbytes), np.float32).reshape(t.shape).astype(np.float64)
        if len(t.shape) == 3:
            return Cube(t)
        if name in ("token_embd.weight", "output.weight"):
            return Rows(t)
        return decode(t, t.offset, *t.shape)


def config(g):
    k = g.arch_key
    return dict(H=k("embedding_length"), L=k("block_count"), NH=k("attention.head_count"), K=k("attention.key_length_mla") or k("attention.key_length"),
                R=k("rope.dimension_count"), VM=k("attention.value_length_mla") or k("attention.value_length"), KV=k("attention.kv_lora_rank"),
                E=k("expert_count"), TOP=k("expert_used_count"), FACTOR=float(k("rope.scaling.factor") or 1.0),
                ORIG=k("rope.scaling.original_context_length") or k("context_length"), BASE=float(k("rope.freq_base")),
                LOGMUL=float(k("rope.scaling.yarn_log_multiplier") or 0.0), SCALE=float(k("expert_weights_scale")), EPS=float(k("attention.layer_norm_rms_epsilon")))


_W = None


def _open(path):
    global _W
    np.seterr(all="ignore")
    _W = Weights(GGUFFile(path))


def _one(job):
    b, e, hs = job
    return expert_mlp(_W, b, e, hs)


class ExpertPool:
    """`k2_forward(..., experts=pool)`: each routed expert decoded and applied on one of `workers` processes, each with
    its own reader of the file. Results come back in the order asked, so sums run in the same order as without it."""
    def __init__(self, path, workers):
        self.ex = ProcessPoolExecutor(workers, initializer=_open, initargs=(path,))

    def __call__(self, jobs):
        return list(self.ex.map(_one, jobs))

    def close(self):
        self.ex.shutdown()
