"""Automatic fine-tuning of a large GGUF model on one machine: small adapters on the top layers, the rest computed once.

    from kansai.llm import finetune
    finetune.run("model.gguf", ["notes/"], "runs/notes")      # plan, prepare, train, evaluate, stop; rerun to resume
    python -m kansai.llm.finetune --model model.gguf --data notes/ --out runs/notes [--hours 8]

What it does on its own:
  * plans the run for this machine: how many top layers get adapters, the window and batch, the steps for a time budget;
  * splits the text into training and held-out windows by a hash of each document, so the split never changes;
  * runs the frozen layers below the adapted ones once, layer by layer over every window, so each of their weights
    is read from disk once for the whole run, and keeps their output (the input of the first adapted layer) on disk;
  * trains low-rank adapters (LoRA) on the attention and shared-expert projections of the top layers, with the routed
    experts and everything else frozen but differentiated through exactly (Kansai's packed products have a backward);
  * evaluates on the held-out windows before training and every few steps, keeps the best adapters, and stops when the
    held-out loss stops improving, at the step limit or at the time budget;
  * checkpoints every few steps; a rerun continues from the last checkpoint and gives the same bits as a run that was
    never stopped, because the batches come from (seed, step) and every kernel runs in a fixed order;
  * pauses when the machine runs short of memory, and carries on when it recovers.

The frozen layers run as the model runs in normal use, batch-invariant with int8 activations
(kansai.use_batch_invariant()), so their output is exactly what the model computes for that window, whatever else is
in the batch. The trained layers run with float activations (Kansai's exact mode) and fixed-order float products, so
their forward is smooth and the gradients are exact, not straight-through estimates of a rounded forward. As
everywhere in Kansai, bits repeat on the same kind of machine; whether different Macs agree is KANSAI_PROTOCOL.md's
VC1 bar B.

`attach(model, adapters)` puts trained adapters into a model for generation.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib

import numpy as np

import kansai
from kansai import _core as core
from kansai import optim
from kansai.diloco import put
from kansai.verify import restore, snapshot, snapshot_hash


# ---------------------------------------------------------------------------------------------------- adapters

class Adapter:
    """base(x) + (alpha / r) * B(A(x)), with `base` a frozen packed (or adapted) weight and A (r, in), B (out, r) trained.
    B starts at zero, so a fresh adapter changes nothing; A starts uniform in +-1/sqrt(in) from (seed, name)."""

    def __init__(self, base, name, r, alpha, seed):
        self.base, self.name, self.r, self.alpha = base, name, r, alpha
        out_f, in_f = base.shape
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        a = rng.uniform(-1.0 / math.sqrt(in_f), 1.0 / math.sqrt(in_f), (r, in_f)).astype(np.float32)
        self.A = _param(a)
        self.B = _param(np.zeros((out_f, r), np.float32))
        self.shape, self.nbytes = base.shape, base.nbytes
        self._scale = core.from_flat([alpha / r], [1])

    def params(self):
        return [self.A, self.B]

    def matmul(self, x):
        y = self.base.matmul(x)
        n_in = self.shape[1]
        flat = x.reshape([int(np.prod(x.shape)) // n_in, n_in])
        up = flat.matmul(self.A.transpose(0, 1)).matmul(self.B.transpose(0, 1)).mul(self._scale)
        return y.add(up.reshape(list(y.shape)))


def _param(a):
    t = core.from_bytes(np.ascontiguousarray(a, np.float32), core.DType.float32, list(a.shape))
    t._set_requires_grad(True)
    return t


def _targets(model, layers):
    """(owner, attribute, name) of every projection that gets an adapter in `layers`."""
    out = []
    for li in layers:
        L = model.layers[li]
        if L.mla is not None:
            m = L.mla
            for a in ("q_a", "q_b", "kv_a"):
                if getattr(m, a) is not None:
                    out.append((m, a, f"layers.{li}.{a}"))
        else:
            out.append((L, "qkv", f"layers.{li}.qkv"))
        out.append((L, "o", f"layers.{li}.o"))
        if L.moe is not None and L.moe.shared is not None:
            out.append((L.moe, "shared", f"layers.{li}.shared"))
        elif L.moe is None:
            out += [(L, "gate_up", f"layers.{li}.gate_up"), (L, "down", f"layers.{li}.down")]
    return out


def add_adapters(model, layers, r=16, alpha=32, seed=1):
    """Wrap the targets in `layers` with fresh adapters; returns {name: Adapter} in a fixed order."""
    ad = {}
    for owner, attr, name in _targets(model, layers):
        if attr == "shared":
            gu, down = owner.shared
            ad[name + ".gate_up"] = Adapter(gu, name + ".gate_up", r, alpha, seed)
            ad[name + ".down"] = Adapter(down, name + ".down", r, alpha, seed)
            owner.shared = (ad[name + ".gate_up"], ad[name + ".down"])
        else:
            ad[name] = Adapter(getattr(owner, attr), name, r, alpha, seed)
            setattr(owner, attr, ad[name])
    return ad


def remove_adapters(model):
    """Put every adapted projection back to its frozen weight."""
    for L in model.layers:
        for owner in (L, L.mla, L.moe):
            if owner is None:
                continue
            for attr in ("q_a", "q_b", "kv_a", "qkv", "o", "gate_up", "down"):
                w = getattr(owner, attr, None)
                if isinstance(w, Adapter):
                    setattr(owner, attr, w.base)
            if owner is L.moe and owner.shared is not None and isinstance(owner.shared[0], Adapter):
                owner.shared = (owner.shared[0].base, owner.shared[1].base)


def save_adapters(ad, path, meta):
    np.savez(path + ".npz", **{f"{n}.A": _np(a.A) for n, a in ad.items()}, **{f"{n}.B": _np(a.B) for n, a in ad.items()})
    json.dump(meta, open(path + ".json", "w"), indent=1)


def attach(model, path):
    """Load adapters saved by a run (path without extension) into `model`, for generation."""
    meta = json.load(open(path + ".json"))
    ad = add_adapters(model, meta["layers"], meta["rank"], meta["alpha"], meta["seed"])
    z = np.load(path + ".npz")
    for n, a in ad.items():
        put([a.A, a.B], [z[f"{n}.A"], z[f"{n}.B"]])
    return ad


def _np(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(list(t.shape)).copy()


# ---------------------------------------------------------------------------------------------------- the trained part

def _mla_train(m, h, cos, sin, cfg):
    """Latent attention over one window from position 0, as LatentAttention.forward computes it, without a cache."""
    B, S, nh, K, R, L = h.shape[0], h.shape[1], cfg.num_attention_heads, cfg.head_dim_mla, cfg.rope_dim, cfg.kv_lora_rank
    low = h if m.q_a is None else m.q_a.matmul(h).rms_norm(m.q_a_norm, cfg.rms_norm_eps)
    q = m.q_b.matmul(low).reshape([B, S, nh, K]).transpose(1, 2)
    kv = m.kv_a.matmul(h)
    latent = kv.slice(2, 0, L).rms_norm(m.kv_a_norm, cfg.rms_norm_eps).reshape([B, 1, S, L])
    key_rope = kv.slice(2, L, L + R).reshape([B, 1, S, R]).index_select(3, m.pairs).rope(cos, sin, 0)
    query_rope = q.slice(3, K - R, K).index_select(3, m.pairs).rope(cos, sin, 0)
    absorbed = m._per_head(q.slice(3, 0, K - R), m.k_b, S).reshape([B, S, nh, L]).transpose(1, 2)
    keys = core.cat([latent, key_rope], 3)
    query = core.cat([absorbed, query_rope], 3).reshape([B, 1, nh * S, L + R]).mul(core.from_flat([cfg.attn_scale], [1]))
    ctx = query.matmul(keys.transpose(2, 3)).causal_softmax(S, 0).matmul(latent).reshape([B, nh, S, L])
    return m._per_head(ctx, m.v_b, S).reshape([B, S, nh * cfg.value_dim_mla])


def _gqa_train(L, h, qcos, qsin, kcos, ksin, cfg):
    """Grouped-query attention over one window from position 0, as the model's unfused path computes it."""
    B, S = h.shape[0], h.shape[1]
    nh, nkv, hd, g = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.group
    qkv = L.qkv.matmul(h)
    if L.qkv_bias is not None:
        qkv = qkv.add(L.qkv_bias)
    q = qkv.slice(2, 0, nh * hd).reshape([B, S, nh, hd])
    k = qkv.slice(2, nh * hd, (nh + nkv) * hd).reshape([B, S, nkv, hd])
    v = qkv.slice(2, (nh + nkv) * hd, (nh + 2 * nkv) * hd).reshape([B, S, nkv, hd])
    if L.q_norm is not None:
        q, k = q.rms_norm(L.q_norm, cfg.rms_norm_eps), k.rms_norm(L.k_norm, cfg.rms_norm_eps)
    q = q.transpose(1, 2).rope(qcos, qsin, 0)
    k = k.transpose(1, 2).rope(kcos, ksin, 0)
    v = v.transpose(1, 2)
    ctx = q.reshape([B, nkv, g * S, hd]).matmul(k.transpose(2, 3)).causal_softmax(S, 0).matmul(v)
    return ctx.reshape([B, nh, S, hd]).transpose(1, 2).reshape([B, S, nh * hd])


def _swiglu(gu, down, x):
    a = gu.matmul(x)
    n = a.shape[-1] // 2
    return down.matmul(a.slice(len(a.shape) - 1, 0, n).swiglu(a.slice(len(a.shape) - 1, n, 2 * n)))


def _moe_train(moe, h, top, I):
    """The mixture of experts on h (n, hidden), differentiable in h and through the routing weights; the experts it
    picks are the ones MoEFeedForward.picks picks (the choice itself has no gradient, as in training any MoE)."""
    n, D = h.shape
    E = moe.router.shape[1]
    logits = h.matmul(moe.router)
    s = logits.sigmoid() if moe.gating == "sigmoid" else logits.softmax(1)
    p = s.tolist()
    chosen, flat = [], []
    for i in range(n):
        row = p[i * E:(i + 1) * E]
        score = row if moe.bias is None else [a + b for a, b in zip(row, moe.bias)]
        best = sorted(range(E), key=lambda e: (-score[e], e))[:top]
        chosen.append(best)
        flat += [i * E + e for e in best]
    sel = s.reshape([n * E]).index_select(0, flat).reshape([n, top])
    if moe.normalize:
        total = sel.sum(1, True)
        short = [max(0.0, 6.103515625e-5 - sum(p[i * E + e] for e in chosen[i])) for i in range(n)]   # llama.cpp's clamp
        if any(short):
            total = total.add(core.from_flat(short, [n, 1]))
        w = sel.mul(total.reciprocal())
    else:
        w = sel
    w = w.mul(core.from_flat([moe.scale], [1]))
    by_expert = {}
    for i, best in enumerate(chosen):
        for e in best:
            by_expert.setdefault(e, []).append(i)
    pending = (moe.on_experts({e: (r, None) for e, r in by_expert.items()}, h) if moe.on_experts is not None else None) or {}
    ys, offset, at = [], {}, 0
    for e in sorted(by_expert):
        if e in pending:
            pending[e]()
        x = h.index_select(0, by_expert[e])
        gu = moe.gate_up[e].matmul(x)
        ys.append(moe.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I))))
        offset[e] = at
        at += len(by_expert[e])
    where = {e: {r: j for j, r in enumerate(rows)} for e, rows in by_expert.items()}
    perm = [offset[e] + where[e][i] for i, best in enumerate(chosen) for e in best]
    out = core.cat(ys, 0).index_select(0, perm).mul(w.reshape([n * top, 1])).reshape([n, top, D]).sum(1, False)
    if moe.shared is not None:
        out = out.add(_swiglu(moe.shared[0], moe.shared[1], h))
    return out


def _layer_train(model, li, x, tables):
    cfg, L = model.cfg, model.layers[li]
    (qcos, qsin), (kcos, ksin) = tables
    B, S, D = x.shape
    h = x.rms_norm(L.attn_norm, cfg.rms_norm_eps)
    ctx = _mla_train(L.mla, h, kcos, ksin, cfg) if L.mla is not None else _gqa_train(L, h, qcos, qsin, kcos, ksin, cfg)
    x = x.add(L.o.matmul(ctx))
    h = x.rms_norm(L.mlp_norm, cfg.rms_norm_eps)
    if L.moe is not None:
        return x.add(_moe_train(L.moe, h.reshape([B * S, D]), cfg.num_experts_per_tok, cfg.intermediate_size).reshape([B, S, D]))
    return x.add(_swiglu(L.gate_up, L.down, h))


def train_mode():
    """How the trained layers run: float activations, fixed-order float products, not batch-invariant (which is for
    matching the model's own rows; the training forward has its own arithmetic either way)."""
    kansai.use_batch_invariant(False)
    kansai.use_fixed_order(True)
    core.set_packed_int8_activations(False)


def window_loss(model, layers, state, targets):
    """Mean next-token loss of one window, from the frozen layers' output `state` (S, hidden) through `layers`."""
    S, D = state.shape
    x = core.from_bytes(np.ascontiguousarray(state, np.float32), core.DType.float32, [1, S, D])
    tables = model._tables(S)
    for li in layers:
        x = _layer_train(model, li, x, tables)
    x = x.rms_norm(model.final_norm, model.cfg.rms_norm_eps).reshape([S, D])
    return model.lm_head.matmul(x).cross_entropy_index([int(t) for t in targets])


# ---------------------------------------------------------------------------------------------------- data

def documents(paths, split_markdown=True):
    """Text documents from files and folders (.md, .txt; folders searched in sorted order). A markdown file is split
    at its level-2 headings, so one long file gives many documents."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in sorted(os.walk(p)):
                files += [os.path.join(root, n) for n in sorted(names) if n.endswith((".md", ".txt"))]
        else:
            files.append(p)
    docs = []
    for f in files:
        text = open(f, encoding="utf-8", errors="replace").read()
        if split_markdown and f.endswith(".md"):
            parts, cur = [], []
            for line in text.split("\n"):
                if line.startswith("## ") and cur:
                    parts.append("\n".join(cur))
                    cur = []
                cur.append(line)
            parts.append("\n".join(cur))
            docs += [d for d in parts if d.strip()]
        elif text.strip():
            docs.append(text)
    return docs


def windows(tok, docs, S, held_percent, max_train, max_held, eos, test_percent=0, max_test=0):
    """(train, held) arrays of windows of S + 1 ids, or (train, held, test) with test_percent > 0. A document's side
    comes from SHA-256(text) mod 100: below held_percent it is held out (for early stopping), below held_percent +
    test_percent it is test (never seen until the end), otherwise training. Each side's documents are joined in their
    order with `eos` between them and cut into windows (no overlap)."""
    sides = {"train": [], "held": [], "test": []}
    for d in docs:
        b = int(hashlib.sha256(d.encode()).hexdigest(), 16) % 100
        side = "held" if b < held_percent else "test" if b < held_percent + test_percent else "train"
        try:
            ids = tok.encode(d, add_special_tokens=False)
        except TypeError:
            ids = tok.encode(d)
        sides[side] += list(ids) + [eos]
    out = []
    for side, cap in (("train", max_train), ("held", max_held)) + ((("test", max_test),) if test_percent > 0 else ()):
        ids = sides[side]
        n = min(len(ids) - 1, cap) // S
        out.append(np.array([ids[i * S:i * S + S + 1] for i in range(n)], np.int64).reshape(n, S + 1))
    return out


# ---------------------------------------------------------------------------------------------------- the frozen part

def frozen_prefix(model, stream, ids, first, path, log):
    """The input of layer `first` for every window in ids (W, S+1), computed layer by layer over all windows, so each
    frozen layer's experts are read once. Resumable: two files alternate, and a JSON records the last finished layer."""
    W, S, D = ids.shape[0], ids.shape[1] - 1, model.cfg.hidden_size
    files = [path + ".a.npy", path + ".b.npy"]
    prog_path = path + ".progress.json"
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else None
    if prog is not None and prog["done"] == first:
        return np.load(files[prog["in"]], mmap_mode="r")
    if prog is None:
        x = np.lib.format.open_memmap(files[0], "w+", np.float32, (W, S, D))
        for w in range(W):
            e = model.embed.gather_rows([int(t) for t in ids[w, :S]]) if isinstance(model.embed, core.PackedWeight) \
                else model.embed.index_select(0, [int(t) for t in ids[w, :S]]).to("float32")
            x[w] = np.frombuffer(e.tobytes(), np.float32).reshape(S, D)
        x.flush()
        prog = dict(done=0, **{"in": 0})
        json.dump(prog, open(prog_path, "w"))
    cache = model.new_cache(S)
    for li in range(prog["done"], first):
        _guard(log)
        t0 = time.perf_counter()
        src = np.load(files[prog["in"]], mmap_mode="r")
        dst = np.lib.format.open_memmap(files[1 - prog["in"]], "w+", np.float32, (W, S, D))
        for w in range(W):
            x = core.from_bytes(np.ascontiguousarray(src[w]), core.DType.float32, [1, S, D])
            dst[w] = np.frombuffer(model.forward_layer(li, x, cache, 0).tobytes(), np.float32).reshape(S, D)
        dst.flush()
        del src, dst
        if stream is not None and model.layers[li].moe is not None:
            _drop_layer(stream, model, li)
        prog = {"done": li + 1, "in": 1 - prog["in"]}
        json.dump(prog, open(prog_path, "w"))
        log(f"frozen layer {li}: {W} windows in {time.perf_counter() - t0:.1f}s")
    return np.load(files[prog["in"]], mmap_mode="r")


def _drop_layer(stream, model, li):
    for e in range(model.cfg.num_experts):
        stream.evict(stream.expert_ranges(li, e))
    stream.lru[li].clear()


# ---------------------------------------------------------------------------------------------------- planning

def _free_gb():
    pages = {}
    for line in subprocess.check_output(["vm_stat"], text=True).splitlines()[1:]:
        k, _, v = line.partition(":")
        pages[k.strip()] = int(v.strip().rstrip("."))
    size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True))
    return (pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)) * size / 1e9


def footprint():
    """(current, peak) physical footprint of this process in bytes (proc_pid_rusage, rusage_info_v4)."""
    import ctypes

    class Info(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    i = Info()
    if ctypes.CDLL("libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(i)):
        return 0, 0
    return i.f7, i.f28


class OverBudget(RuntimeError):
    pass


def _pressure():
    swap = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    return swap, level


def _guard(log, max_swap_mb=10000, wait=60, max_footprint_gb=None):
    """Stop (OverBudget) if this process's own footprint passes max_footprint_gb, which means a leak, not a busy
    machine. Otherwise wait while the machine is short of memory (pressure level 4 or swap above max_swap_mb), and
    carry on once pressure is below 2 and swap is 1 GB under the limit."""
    if max_footprint_gb is not None and footprint()[0] > max_footprint_gb * 1e9:
        raise OverBudget(f"this process's footprint is {footprint()[0] / 1e9:.1f} GB, over its {max_footprint_gb} GB budget")
    paused = False
    while True:
        swap, level = _pressure()
        if (not paused and swap <= max_swap_mb and level < 4) or (paused and swap <= max_swap_mb - 1000 and level < 2):
            if paused:
                log(f"memory recovered (swap {swap:.0f} MB), carrying on")
            return
        if not paused:
            log(f"pausing: swap {swap:.0f} MB, memory pressure level {level}")
            paused = True
        time.sleep(wait)


def expert_bytes(model, li):
    """Bytes of one layer's routed experts in the file."""
    g = model.gguf
    return sum(g.tensors[f"blk.{li}.{s}.weight"].nbytes for s in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
               if f"blk.{li}.{s}.weight" in g.tensors)


def plan(model, n_train, n_held, S, hours=None, top=None, read_gbps=0.62, free_gb=None, steps=None, per_step=2):
    """Choose what a run does on this machine. Adapted layers: as many of the top layers as keep their experts in the
    page cache with room to spare (half the free memory), at least 1 and at most 4, unless `top` is given. Steps: one
    pass over the training windows per epoch, up to 8 epochs, cut to fit `hours` with a rough cost model."""
    cfg = model.cfg
    free = _free_gb() if free_gb is None else free_gb
    n_layers = len(model.layers)
    if top is None:
        top, used = 0, 0.0
        for li in range(n_layers - 1, -1, -1):
            b = expert_bytes(model, li) / 1e9
            if top >= 1 and (used + b > free / 2 or top >= 4):
                break
            top, used = top + 1, used + b
    layers = list(range(n_layers - top, n_layers))
    epoch = max(1, n_train // per_step)
    want = steps if steps is not None else 8 * epoch
    p = dict(layers=layers, first=layers[0], window=S, windows_per_step=per_step, train_windows=n_train, held_windows=n_held,
             steps=want, eval_every=max(1, min(epoch // 2, 20)), ckpt_every=5, patience=3, rank=16, alpha=32, lr=2e-4,
             warmup=min(10, want // 10 + 1), clip=1.0, seed=1, free_gb_at_plan=round(free, 1), max_footprint_gb=6.0,
             frozen_read_gb=round(sum(expert_bytes(model, li) for li in range(layers[0])) / 1e9, 1),
             adapted_read_gb=round(sum(expert_bytes(model, li) for li in layers) / 1e9, 1))
    if hours is not None:
        p["budget_seconds"] = hours * 3600
    return p


# ---------------------------------------------------------------------------------------------------- the run

class _Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _eval(model, layers, states, ids):
    with kansai.no_grad():
        losses = [float(window_loss(model, layers, states[w], ids[w, 1:]).tolist()[0]) for w in range(len(ids))]
    return float(np.mean(losses))


def run(gguf, data, out, hours=None, top=None, window=512, held_percent=10, max_train_tokens=32768, max_held_tokens=4096,
        steps=None, windows_per_step=2, slots=None, model=None, tokenizer=None, plan_overrides=None, stop_after=None,
        test_percent=0, max_test_tokens=4096):
    """Plan, prepare and train; rerun with the same `out` to resume. Returns the run's summary (also out/summary.json).
    `model`/`tokenizer` may be given already loaded (tests); `stop_after` stops after that many steps (tests of resume)."""
    from kansai import llm
    os.makedirs(out, exist_ok=True)
    log = _Log(os.path.join(out, "log.txt"))
    kansai.use_batch_invariant(True)
    core.set_packed_int8_activations(True)
    model = model or llm.load(gguf)
    tok = tokenizer or llm.load_tokenizer(gguf)
    stream = None
    if model.cfg.num_experts and hasattr(model, "gguf"):
        stream = llm.WeightStream(model, slots or model.cfg.num_experts, threads=4)
        stream.warm()

    # data and plan, fixed at the first run and read back on every rerun
    pfile = os.path.join(out, "plan.json")
    if os.path.exists(pfile):
        p = json.load(open(pfile))
        z = np.load(os.path.join(out, "windows.npz"))
        train, held = z["train"], z["held"]
        test = z["test"] if "test" in z.files else None
        log(f"resuming {out}")
    else:
        eos = tok.eos_id if getattr(tok, "eos_id", None) is not None else 0
        sides = windows(tok, documents(data), window, held_percent, max_train_tokens, max_held_tokens, eos,
                        test_percent, max_test_tokens)
        train, held = sides[0], sides[1]
        test = sides[2] if test_percent > 0 else None
        if len(train) < 1 or len(held) < 1 or (test is not None and len(test) < 1):
            raise ValueError(f"not enough text: {len(train)} training and {len(held)} held-out windows of {window} tokens")
        np.savez(os.path.join(out, "windows.npz"), train=train, held=held, **({} if test is None else {"test": test}))
        p = plan(model, len(train), len(held), window, hours, top, steps=steps, per_step=windows_per_step)
        p.update(plan_overrides or {})
        p.update(model=gguf, data=[os.path.abspath(d) for d in data], started=time.strftime("%F %T"),
                 data_sha256=hashlib.sha256(train.tobytes() + held.tobytes()).hexdigest())
        json.dump(p, open(pfile, "w"), indent=1)
        log(f"plan: adapters on layers {p['layers']}, {p['train_windows']} training and {p['held_windows']} held-out windows "
            f"of {window} tokens, up to {p['steps']} steps of {p['windows_per_step']} windows")
    layers = p["layers"]

    # the frozen layers, once
    t0 = time.perf_counter()
    every = np.concatenate([train, held] + ([] if test is None else [test]))    # one pass: each frozen weight read once
    st_all = frozen_prefix(model, stream, every, p["first"], os.path.join(out, "frozen"), log)
    nt, nh = len(train), len(held)
    st_train, st_held = st_all[:nt], st_all[nt:nt + nh]
    st_test = None if test is None else st_all[nt + nh:]
    log(f"frozen layers ready ({time.perf_counter() - t0:.0f}s this session)")
    train_mode()

    ad = add_adapters(model, layers, p["rank"], p["alpha"], p["seed"])
    params = [t for a in ad.values() for t in a.params()]
    opt = optim.AdamW(params, lr=p["lr"], betas=(0.9, 0.999), weight_decay=0.0)
    meta = dict(layers=layers, rank=p["rank"], alpha=p["alpha"], seed=p["seed"], model=gguf,
                model_id=_model_id(model), targets=list(ad))

    # resume
    state_path = os.path.join(out, "state.json")
    st = json.load(open(state_path)) if os.path.exists(state_path) else None
    if st is not None:
        z = np.load(os.path.join(out, "checkpoint.npz"))
        n = len(params)
        restore(params, opt, dict(params=[z[f"p{i}"] for i in range(n)], m=[z[f"m{i}"] for i in range(n)],
                                  v=[z[f"v{i}"] for i in range(n)], t=int(z["t"])))
        assert snapshot_hash(snapshot(params, opt)) == st["hash"], "checkpoint doesn't match its hash"
        log(f"resumed at step {st['step']} (state {st['hash'][:16]})")
    else:
        base = _eval(model, layers, st_held, held)
        st = dict(step=0, hash=snapshot_hash(snapshot(params, opt)), baseline=base, best=base, best_step=0, bad_evals=0,
                  evals=[[0, base]], train_losses=[], hashes=[], seconds=0.0, done=None)
        save_adapters(ad, os.path.join(out, "best"), dict(meta, step=0, held_loss=base))
        json.dump(st, open(state_path, "w"), indent=1)
        log(f"held-out loss before training: {base:.4f}")

    # train
    session0, t_last = time.perf_counter(), time.perf_counter()
    W = len(train)
    while st["done"] is None:
        k = st["step"] + 1
        _guard(log, max_footprint_gb=p.get("max_footprint_gb"))
        epoch, pos = divmod((k - 1) * p["windows_per_step"], W)
        perm = np.random.default_rng([p["seed"], epoch]).permutation(W)
        batch = [int(perm[(pos + j) % W]) for j in range(p["windows_per_step"])]
        opt.zero_grad()
        total = 0.0
        scale = core.from_flat([1.0 / len(batch)], [1])
        for w in batch:
            loss = window_loss(model, layers, st_train[w], train[w, 1:])
            loss.mul(scale).backward()
            total += float(loss.tolist()[0]) / len(batch)
        optim.clip_grad_norm_(params, p["clip"])
        opt.lr = p["lr"] * min(1.0, k / p["warmup"])
        opt.step()
        st["step"] = k
        st["train_losses"].append([k, total])
        h = snapshot_hash(snapshot(params, opt))
        st["hashes"].append([k, h])
        now = time.perf_counter()
        st["seconds"] += now - t_last
        t_last = now
        st["peak_footprint"] = max(st.get("peak_footprint", 0), footprint()[1])
        log(f"step {k}: loss {total:.4f} (windows {batch}), {st['seconds'] / k:.1f}s a step, state {h[:12]}, "
            f"footprint {footprint()[0] / 1e9:.2f} GB")
        if k % p["eval_every"] == 0 or k == p["steps"]:
            e = _eval(model, layers, st_held, held)
            st["evals"].append([k, e])
            if e < st["best"]:
                st.update(best=e, best_step=k, bad_evals=0)
                save_adapters(ad, os.path.join(out, "best"), dict(meta, step=k, held_loss=e))
            else:
                st["bad_evals"] += 1
            log(f"held-out loss at step {k}: {e:.4f} (best {st['best']:.4f} at step {st['best_step']})")
            if st["bad_evals"] >= p["patience"]:
                st["done"] = "held-out loss stopped improving"
        if k >= p["steps"] and st["done"] is None:
            st["done"] = "step limit"
        if "budget_seconds" in p and st["seconds"] >= p["budget_seconds"] and st["done"] is None:
            st["done"] = "time budget"
        if k % p["ckpt_every"] == 0 or st["done"] is not None or (stop_after is not None and k >= stop_after):
            snap = snapshot(params, opt)
            np.savez(os.path.join(out, "checkpoint.npz"), t=snap["t"], **{f"p{i}": a for i, a in enumerate(snap["params"])},
                     **{f"m{i}": a for i, a in enumerate(snap["m"])}, **{f"v{i}": a for i, a in enumerate(snap["v"])})
            st["hash"] = h
            json.dump(st, open(state_path, "w"), indent=1)
        if stop_after is not None and k >= stop_after and st["done"] is None:
            log(f"stopping after step {k} as asked")
            break
    if st["done"] is not None and test is not None and "test_before" not in st:
        # the test windows, never used to choose anything: before training (adapters at zero) and with the best adapters
        best = np.load(os.path.join(out, "best.npz"))
        saved = [_np(t) for t in params]
        for t in params:
            put([t], [np.zeros(list(t.shape), np.float32)])
        st["test_before"] = _eval(model, layers, st_test, test)
        put([t for a in ad.values() for t in (a.A, a.B)], [best[f"{n}.{w}"] for n in ad for w in ("A", "B")])
        st["test_after"] = _eval(model, layers, st_test, test)
        put(params, saved)
        json.dump(st, open(state_path, "w"), indent=1)
        log(f"test windows: loss {st['test_before']:.4f} before, {st['test_after']:.4f} with the best adapters")
    remove_adapters(model)
    if stream is not None:
        stream.detach()
    core.set_packed_int8_activations(True)
    kansai.use_batch_invariant(False)
    summary = dict(out=out, steps=st["step"], done=st["done"], baseline_held_loss=st["baseline"], best_held_loss=st["best"],
                   best_step=st["best_step"], improvement=(st["baseline"] - st["best"]) / st["baseline"],
                   seconds_training=st["seconds"], last_hash=st["hashes"][-1][1] if st["hashes"] else st["hash"],
                   peak_footprint=max(st.get("peak_footprint", 0), footprint()[1]))
    if "test_before" in st:
        summary.update(test_before=st["test_before"], test_after=st["test_after"],
                       test_improvement=(st["test_before"] - st["test_after"]) / st["test_before"])
    if st["done"] is not None:
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        log(f"done ({st['done']}): held-out loss {st['baseline']:.4f} -> {st['best']:.4f} at step {st['best_step']}; "
            f"adapters in {os.path.join(out, 'best.npz')}")
    return summary


def _model_id(model):
    from .prompt_cache import model_id
    return model_id(model) if hasattr(model, "gguf") else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune a GGUF model on text, automatically; rerun to resume.")
    ap.add_argument("--model", required=True); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float); ap.add_argument("--top", type=int); ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max-train-tokens", type=int, default=32768); ap.add_argument("--max-held-tokens", type=int, default=4096)
    ap.add_argument("--steps", type=int); ap.add_argument("--windows-per-step", type=int, default=2)
    ap.add_argument("--stop-after", type=int, help="stop after this many steps (a rerun resumes)")
    ap.add_argument("--held-percent", type=int, default=10); ap.add_argument("--test-percent", type=int, default=0)
    ap.add_argument("--max-test-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    s = run(a.model, a.data, a.out, a.hours, a.top, a.window, a.held_percent, max_train_tokens=a.max_train_tokens,
            max_held_tokens=a.max_held_tokens, steps=a.steps, windows_per_step=a.windows_per_step, stop_after=a.stop_after,
            test_percent=a.test_percent, max_test_tokens=a.max_test_tokens)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
