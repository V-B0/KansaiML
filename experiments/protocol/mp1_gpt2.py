"""MP1a: GPT-2 small (124M) trained from scratch in Kansai, MLX and PyTorch-MPS, the same model, data and optimizer.

One run per process (memory peaks must not mix):

    python mp1_gpt2.py --framework {kansai,mlx,torch} --precision {fp32,bf16} --seed S --steps N --out run.json

Each framework runs its own Python environment: Kansai the system python3 with this repo, MLX ~/KansaiData/venv_mlx,
PyTorch ~/KansaiData/venv. The model is GPT-2 small's shape -- 12 pre-LN blocks of width 768, 12 heads, GELU MLP of
3072, learned positions, sequence 1024 -- with attention projections without biases (Kansai's MultiHeadAttention), MLP
and output layer with biases, and the vocabulary padded from 50,257 to 50,304 (nanoGPT's padding; the extra rows are
never a target). The initial weights come from numpy with the seed and are loaded into all three, so the runs start
from the same bits. AdamW (lr 3e-4, betas 0.9/0.95, eps 1e-8, weight decay 0.1 on every tensor), gradient clipping
to norm 1.0, batches of 4 x 1024 GPT-2 tokens of WikiText-103 at offsets drawn from the seed: identical in all three.

Each framework's attention is its own fused one: Kansai's core.attention (through nn.MultiHeadAttention), MLX's
mx.fast.scaled_dot_product_attention, PyTorch's F.scaled_dot_product_attention, all causal.

Precision: fp32 -- everything float32. bf16 -- each framework's standard recipe: Kansai bfloat16 parameters with a
float32 master copy (Module.to + AdamW precision="master"); MLX bfloat16 parameters and optimizer state
(model.set_dtype, as mlx-lm trains); PyTorch float32 parameters with torch.autocast(bfloat16) on MPS.

Measured: the loss of every step; the time of each step after the first 3 (each step ends by reading the loss, which
waits for the GPU); peak memory, each framework's own count of live allocations, its allocator's cache excluded --
Kansai storage_bytes()[1] with KANSAI_CACHE_MB=0, MLX get_peak_memory(), PyTorch current_allocated_memory() sampled
after every module's forward and every parameter's gradient (no peak API on MPS; a lower bound) -- and the process's
lifetime peak physical footprint, which counts MLX's and PyTorch's GPU memory but not the pages of Kansai's buffers only
the GPU has touched (so it is reported, not compared)."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/KansaiData/mp1"))
from footprint import footprint  # noqa: E402

CFG = dict(vocab=50304, d=768, heads=12, layers=12, d_ff=3072, seq=1024, batch=4)
LR, BETAS, EPS, WD, CLIP = 3e-4, (0.9, 0.95), 1e-8, 0.1, 1.0
DATA = os.path.expanduser("~/KansaiData/mp1/gpt2_train.u16")
VALID = os.path.expanduser("~/KansaiData/mp1/gpt2_valid.u16")
EVAL_BATCHES = 16   # 16 x 4 x 1024 = 65,536 validation tokens, the same windows in every run


def valid_batches(c=CFG):
    tokens = np.memmap(VALID, np.uint16, "r")
    rng = np.random.default_rng(424242)
    for _ in range(EVAL_BATCHES):
        off = rng.integers(0, len(tokens) - c["seq"] - 1, c["batch"])
        b = np.stack([tokens[o:o + c["seq"] + 1] for o in off]).astype(np.int64)
        yield b[:, :-1], b[:, 1:]


def swap_used_mb():
    import subprocess
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


def init_params(seed, c=CFG):
    """numpy float32 weights in a fixed order; matrices (in, out), std 1/sqrt(in); embeddings std 1/sqrt(d)"""
    rng = np.random.default_rng(seed)
    d, f, v = c["d"], c["d_ff"], c["vocab"]
    n = lambda *s, std: (rng.standard_normal(s) * std).astype(np.float32)
    p = {"tok": n(v, d, std=d ** -0.5), "pos": n(c["seq"], d, std=d ** -0.5)}
    for i in range(c["layers"]):
        p[f"{i}.ln1.w"], p[f"{i}.ln1.b"] = np.ones(d, np.float32), np.zeros(d, np.float32)
        for w in "qkvo":
            p[f"{i}.w{w}"] = n(d, d, std=d ** -0.5)
        p[f"{i}.ln2.w"], p[f"{i}.ln2.b"] = np.ones(d, np.float32), np.zeros(d, np.float32)
        p[f"{i}.fc1.w"], p[f"{i}.fc1.b"] = n(d, f, std=d ** -0.5), np.zeros(f, np.float32)
        p[f"{i}.fc2.w"], p[f"{i}.fc2.b"] = n(f, d, std=f ** -0.5), np.zeros(d, np.float32)
    p["lnf.w"], p["lnf.b"] = np.ones(d, np.float32), np.zeros(d, np.float32)
    p["head.w"], p["head.b"] = n(d, v, std=d ** -0.5), np.zeros(v, np.float32)
    return p


def batches(seed, steps, c=CFG):
    tokens = np.memmap(DATA, np.uint16, "r")
    rng = np.random.default_rng(10_000 + seed)
    for _ in range(steps):
        off = rng.integers(0, len(tokens) - c["seq"] - 1, c["batch"])
        b = np.stack([tokens[o:o + c["seq"] + 1] for o in off]).astype(np.int64)
        yield b[:, :-1], b[:, 1:]


# ---------------------------------------------------------------------------------------------------------- Kansai
def run_kansai(args, params):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
    import kansai
    from kansai import _core as core, nn, optim
    core.set_gpu_compute(True)
    c = CFG

    def t(a):   # a trainable float32 tensor of these values
        x = core.from_bytes(np.ascontiguousarray(a), "float32", list(a.shape))
        x._set_requires_grad(True)
        return x

    class GPT(nn.Module):
        def __init__(self):
            self.tok = nn.Embedding(c["vocab"], c["d"], seed=1)
            self.pos = nn.Embedding(c["seq"], c["d"], seed=2)
            self.blocks = [nn.TransformerBlock(c["d"], c["heads"], c["d_ff"], seed=10 + i) for i in range(c["layers"])]
            self.ln_f = nn.LayerNorm(c["d"])
            self.head = nn.Linear(c["d"], c["vocab"], seed=99)
            T = c["seq"]
            self.mask = core.from_bytes(np.triu(np.full((T, T), -1e9, np.float32), 1), "float32", [1, 1, T, T])

        def forward(self, ids):
            b, s = len(ids), len(ids[0])
            x = self.tok(ids).add(self.pos([list(range(s))] * b))
            for blk in self.blocks:
                x = blk(x, mask=self.mask)
            return self.head(self.ln_f(x))

    m = GPT()
    m.tok.weight, m.pos.weight = t(params["tok"]), t(params["pos"])
    for i, blk in enumerate(m.blocks):
        blk.ln1.weight, blk.ln1.bias = t(params[f"{i}.ln1.w"]), t(params[f"{i}.ln1.b"])
        blk.attn.w_q, blk.attn.w_k = t(params[f"{i}.wq"]), t(params[f"{i}.wk"])
        blk.attn.w_v, blk.attn.w_o = t(params[f"{i}.wv"]), t(params[f"{i}.wo"])
        blk.ln2.weight, blk.ln2.bias = t(params[f"{i}.ln2.w"]), t(params[f"{i}.ln2.b"])
        blk.fc1.weight, blk.fc1.bias = t(params[f"{i}.fc1.w"]), t(params[f"{i}.fc1.b"])
        blk.fc2.weight, blk.fc2.bias = t(params[f"{i}.fc2.w"]), t(params[f"{i}.fc2.b"])
    m.ln_f.weight, m.ln_f.bias = t(params["lnf.w"]), t(params["lnf.b"])
    m.head.weight, m.head.bias = t(params["head.w"]), t(params["head.b"])
    if args.precision == "bf16":
        m.to(kansai.bfloat16)
    ps = m.parameters()
    assert len(ps) == len(params), (len(ps), len(params))
    opt = optim.AdamW(ps, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD, precision="master")
    del params
    rows = c["batch"] * c["seq"]

    def step(x, y):
        loss = m(x.tolist()).reshape([rows, c["vocab"]]).cross_entropy_index(y.reshape(-1).tolist())
        loss.backward()
        value = loss.tolist()[0]   # waits for the GPU
        del loss
        optim.clip_grad_norm_(ps, CLIP)
        opt.step()
        opt.zero_grad()
        return value

    def peak():
        core.gpu_sync()
        return core.storage_bytes()[1]

    def reset():
        core.gpu_sync()
        core.reset_storage_peak()

    def evaluate(x, y):
        with kansai.no_grad():
            loss = m(x.tolist()).reshape([rows, c["vocab"]]).cross_entropy_index(y.reshape(-1).tolist())
            return loss.tolist()[0]

    return step, peak, reset, evaluate, f"kansai (gpu, {args.precision})"


# ------------------------------------------------------------------------------------------------------------- MLX
def run_mlx(args, params):
    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as mopt
    from mlx.utils import tree_flatten
    c = CFG

    class Block(mnn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = mnn.LayerNorm(c["d"], eps=1e-5), mnn.LayerNorm(c["d"], eps=1e-5)
            self.wq = self.wk = self.wv = self.wo = None
            self.fc1_w = self.fc1_b = self.fc2_w = self.fc2_b = None

        def __call__(self, x):
            b, s, _ = x.shape
            h = self.ln1(x)
            sh = lambda z: z.reshape(b, s, c["heads"], -1).transpose(0, 2, 1, 3)
            q, k, v = sh(h @ self.wq), sh(h @ self.wk), sh(h @ self.wv)
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(c["d"] // c["heads"]) ** -0.5, mask="causal")
            x = x + a.transpose(0, 2, 1, 3).reshape(b, s, -1) @ self.wo
            h = mnn.gelu(self.ln2(x) @ self.fc1_w + self.fc1_b)
            return x + h @ self.fc2_w + self.fc2_b

    class GPT(mnn.Module):
        def __init__(self):
            super().__init__()
            self.tok = self.pos = None
            self.blocks = [Block() for _ in range(c["layers"])]
            self.lnf = mnn.LayerNorm(c["d"], eps=1e-5)
            self.head_w = self.head_b = None

        def __call__(self, ids):
            x = self.tok[ids] + self.pos[: ids.shape[1]]
            for blk in self.blocks:
                x = blk(x)
            return self.lnf(x) @ self.head_w + self.head_b

    m = GPT()
    a = lambda k: mx.array(params[k])
    m.tok, m.pos = a("tok"), a("pos")
    for i, blk in enumerate(m.blocks):
        blk.ln1.weight, blk.ln1.bias, blk.ln2.weight, blk.ln2.bias = a(f"{i}.ln1.w"), a(f"{i}.ln1.b"), a(f"{i}.ln2.w"), a(f"{i}.ln2.b")
        blk.wq, blk.wk, blk.wv, blk.wo = a(f"{i}.wq"), a(f"{i}.wk"), a(f"{i}.wv"), a(f"{i}.wo")
        blk.fc1_w, blk.fc1_b, blk.fc2_w, blk.fc2_b = a(f"{i}.fc1.w"), a(f"{i}.fc1.b"), a(f"{i}.fc2.w"), a(f"{i}.fc2.b")
    m.lnf.weight, m.lnf.bias = a("lnf.w"), a("lnf.b")
    m.head_w, m.head_b = a("head.w"), a("head.b")
    if args.precision == "bf16":
        m.set_dtype(mx.bfloat16)
    assert len(tree_flatten(m.parameters())) == len(params)
    del params
    mx.eval(m.parameters())
    # MLX's Adam defaults to no bias correction, unlike PyTorch's and Kansai's: MP1a's frozen runs used that default;
    # --mlx-bias-correction is the corrected arm, added after them (KANSAI_PROTOCOL.md, MP1a's correction)
    opt = mopt.AdamW(learning_rate=LR, betas=list(BETAS), eps=EPS, weight_decay=WD, bias_correction=bool(args.mlx_bias_correction))

    def loss_fn(model, x, y):
        logits = model(x)
        return mnn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")

    grad_fn = mnn.value_and_grad(m, loss_fn)

    def train_step(x, y):
        loss, grads = grad_fn(m, x, y)
        grads, _ = mopt.clip_grad_norm(grads, CLIP)
        opt.update(m, grads)
        return loss

    if args.mlx_compile:   # MLX's recommended fast path: the whole step compiled, model and optimizer state as state
        from functools import partial
        state = [m.state, opt.state]
        train_step = partial(mx.compile, inputs=state, outputs=state)(train_step)

    def step(x, y):
        loss = train_step(mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32)))
        mx.eval(loss, m.parameters(), opt.state)
        return loss.item()

    def reset():
        mx.reset_peak_memory()

    def evaluate(x, y):
        loss = loss_fn(m, mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32)))
        mx.eval(loss)
        return loss.item()

    return step, mx.get_peak_memory, reset, evaluate, f"mlx {mx.__version__} ({args.precision}{', compiled' if args.mlx_compile else ''})"


# --------------------------------------------------------------------------------------------------------- PyTorch
def run_torch(args, params):
    import torch
    import torch.nn.functional as F
    c = CFG
    dev = torch.device("mps")
    peak = [0]

    def sample(*_):
        peak[0] = max(peak[0], torch.mps.current_allocated_memory())

    class Block(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            P = lambda k: torch.nn.Parameter(torch.from_numpy(params[f"{i}.{k}"]).to(dev))
            self.ln1 = torch.nn.LayerNorm(c["d"], eps=1e-5)
            self.ln2 = torch.nn.LayerNorm(c["d"], eps=1e-5)
            with torch.no_grad():
                self.ln1.weight.copy_(torch.from_numpy(params[f"{i}.ln1.w"])); self.ln1.bias.copy_(torch.from_numpy(params[f"{i}.ln1.b"]))
                self.ln2.weight.copy_(torch.from_numpy(params[f"{i}.ln2.w"])); self.ln2.bias.copy_(torch.from_numpy(params[f"{i}.ln2.b"]))
            self.wq, self.wk, self.wv, self.wo = P("wq"), P("wk"), P("wv"), P("wo")
            self.fc1_w, self.fc1_b, self.fc2_w, self.fc2_b = P("fc1.w"), P("fc1.b"), P("fc2.w"), P("fc2.b")

        def forward(self, x):
            b, s, _ = x.shape
            h = self.ln1(x)
            sh = lambda z: z.view(b, s, c["heads"], -1).transpose(1, 2)
            q, k, v = sh(h @ self.wq), sh(h @ self.wk), sh(h @ self.wv)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + a.transpose(1, 2).reshape(b, s, -1) @ self.wo
            h = F.gelu(self.ln2(x) @ self.fc1_w + self.fc1_b)
            return x + h @ self.fc2_w + self.fc2_b

    class GPT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            P = lambda k: torch.nn.Parameter(torch.from_numpy(params[k]).to(dev))
            self.tok, self.pos = P("tok"), P("pos")
            self.blocks = torch.nn.ModuleList([Block(i) for i in range(c["layers"])])
            self.lnf = torch.nn.LayerNorm(c["d"], eps=1e-5)
            with torch.no_grad():
                self.lnf.weight.copy_(torch.from_numpy(params["lnf.w"])); self.lnf.bias.copy_(torch.from_numpy(params["lnf.b"]))
            self.head_w, self.head_b = P("head.w"), P("head.b")

        def forward(self, ids):
            x = self.tok[ids] + self.pos[: ids.shape[1]]
            for blk in self.blocks:
                x = blk(x)
            return self.lnf(x) @ self.head_w + self.head_b

    m = GPT().to(dev)
    assert len(list(m.parameters())) == len(params)
    del params
    for mod in m.modules():
        mod.register_forward_hook(lambda *a: sample())
    for p in m.parameters():
        p.register_hook(lambda g: (sample(), g)[1])
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    def step(x, y):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        if args.precision == "bf16":
            with torch.autocast("mps", dtype=torch.bfloat16):
                logits = m(x)
        else:
            logits = m(x)
        loss = F.cross_entropy(logits.float().view(-1, c["vocab"]), y.view(-1))
        sample()
        loss.backward()
        sample()
        torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
        opt.step()
        sample()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    def reset():
        torch.mps.synchronize()
        peak[0] = torch.mps.current_allocated_memory()

    def evaluate(x, y):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        with torch.no_grad():
            if args.precision == "bf16":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    logits = m(x)
            else:
                logits = m(x)
            return F.cross_entropy(logits.float().view(-1, c["vocab"]), y.view(-1)).item()

    return step, (lambda: peak[0]), reset, evaluate, f"torch {torch.__version__} mps ({args.precision})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["kansai", "mlx", "torch"])
    ap.add_argument("--precision", required=True, choices=["fp32", "bf16"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out")
    ap.add_argument("--mlx-compile", action="store_true", help="MLX only: mx.compile the training step")
    ap.add_argument("--eval", action="store_true", help="validation loss on fixed windows after training")
    ap.add_argument("--mlx-bias-correction", action="store_true", help="MLX only: Adam with bias correction (added after MP1a)")
    args = ap.parse_args()
    params = init_params(args.seed)
    swap0 = swap_used_mb()
    step, peak, reset, evaluate, label = {"kansai": run_kansai, "mlx": run_mlx, "torch": run_torch}[args.framework](args, params)
    losses, times = [], []
    for k, (x, y) in enumerate(batches(args.seed, args.steps)):
        if k == 3:
            reset()   # the peak of steady training (the first steps also build caches, pipelines and moments)
        t0 = time.perf_counter()
        losses.append(step(x, y))
        times.append(time.perf_counter() - t0)
        if not math.isfinite(losses[-1]):
            break
    peak_live = int(peak())   # training's peak, before the evaluation
    valid = [evaluate(x, y) for x, y in valid_batches()] if args.eval else []
    swap1 = swap_used_mb()
    tokens = CFG["batch"] * CFG["seq"]
    timed = times[3:]
    out = dict(test="MP1a", framework=args.framework, precision=args.precision, label=label, seed=args.seed,
               mlx_compile=bool(args.mlx_compile), mlx_bias_correction=bool(args.mlx_bias_correction),
               steps=len(losses), config=CFG, losses=losses, step_s=timed,
               median_step_s=float(np.median(timed)) if timed else None,
               tokens_per_s=tokens / float(np.median(timed)) if timed else None,
               peak_live_bytes=peak_live, phys_footprint_peak_bytes=int(footprint()[1]),
               valid_loss=float(np.mean(valid)) if valid else None, swap_mb_before=swap0, swap_mb_after=swap1,
               env=dict(KANSAI_CACHE_MB=os.environ.get("KANSAI_CACHE_MB")))
    print(json.dumps({k: v for k, v in out.items() if k not in ("losses", "step_s", "config")}))
    print("loss: first", round(losses[0], 4), "last", round(losses[-1], 4))
    if args.out:
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
