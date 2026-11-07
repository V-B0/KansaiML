"""F1 and F2 (KANSAI_PROTOCOL.md 12.2, frozen): the same pre-LN GPT and training step as t0_train_bench.py, in MLX or PyTorch,
with float32 or float16 activations (weights and Adam's state stay float32).
    python f1_bench.py --fw mlx|torch --config S|M --dtype float32|float16 --device gpu|cpu --steps 5 --out OUT
    python f1_bench.py --fw ... --train 3000 --seed 1 --data DIR --out OUT"""
import argparse, json, math, os, time
import numpy as np

CONFIGS = {"T": dict(vocab=8192, d=64, heads=4, d_ff=128, layers=2, seq=64, batch=4),
           "S": dict(vocab=8192, d=128, heads=4, d_ff=512, layers=4, seq=512, batch=32),
           "M": dict(vocab=8192, d=384, heads=6, d_ff=1536, layers=6, seq=256, batch=16)}
ap = argparse.ArgumentParser()
for k, d in (("--fw", None), ("--config", "S"), ("--dtype", "float32"), ("--device", "gpu"), ("--data", None), ("--out", None)):
    ap.add_argument(k, default=d)
ap.add_argument("--steps", type=int, default=5); ap.add_argument("--train", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
c = CONFIGS[a.config]
half = a.dtype == "float16"


def make_mlx():
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    from mlx.utils import tree_flatten
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    mx.random.seed(a.seed)
    cast = (lambda t: t.astype(mx.float16)) if half else (lambda t: t)

    class Dense(nn.Module):
        def __init__(self, n_in, n_out, bias=True):
            super().__init__()
            s = math.sqrt(1 / n_in)
            self.weight = mx.random.uniform(-s, s, (n_out, n_in))
            if bias:
                self.bias = mx.zeros((n_out,))

        def __call__(self, x):
            y = x @ cast(self.weight).T
            return y + cast(self.bias) if "bias" in self else y

    class Norm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight, self.bias = mx.ones((d,)), mx.zeros((d,))

        def __call__(self, x):
            m = x.mean(-1, keepdims=True)
            return (x - m) / mx.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * cast(self.weight) + cast(self.bias)

    def gelu(x):
        return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            d = c["d"]
            self.ln1, self.ln2 = Norm(d), Norm(d)
            self.q, self.k, self.v, self.o = (Dense(d, d, False) for _ in range(4))
            self.fc1, self.fc2 = Dense(d, c["d_ff"]), Dense(c["d_ff"], d)

        def __call__(self, x):
            b, t, d = x.shape
            h = c["heads"]
            n = self.ln1(x)
            q, k, v = (m(n).reshape(b, t, h, d // h).transpose(0, 2, 1, 3) for m in (self.q, self.k, self.v))
            at = mx.fast.scaled_dot_product_attention(q, k, v, scale=math.sqrt(1 / (d // h)), mask="causal")
            x = x + self.o(at.transpose(0, 2, 1, 3).reshape(b, t, d))
            return x + self.fc2(gelu(self.fc1(self.ln2(x))))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = mx.random.normal((c["vocab"], c["d"])), mx.random.normal((c["seq"], c["d"]))
            self.blocks = [Block() for _ in range(c["layers"])]
            self.ln_f, self.head = Norm(c["d"]), Dense(c["d"], c["vocab"])

        def __call__(self, ids):
            x = cast(self.tok)[ids] + cast(self.pos)[mx.arange(ids.shape[1])]
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln_f(x))

    m = GPT()
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.1, bias_correction=True)    # PyTorch and Kansai correct the bias
    params = sum(p.size for _, p in tree_flatten(m.parameters()))

    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x).astype(mx.float32).reshape(-1, c["vocab"]), y.reshape(-1), reduction="mean")

    vg = nn.value_and_grad(m, loss_fn)

    def step(x, y):
        loss, g = vg(m, mx.array(x), mx.array(y))
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        mx.eval(m.parameters(), opt.state, loss)
        return loss.item()

    def val(x, y):
        loss = loss_fn(m, mx.array(x), mx.array(y)); mx.eval(loss); return loss.item()

    return params, step, val, (lambda: None)


def make_torch():
    import torch, torch.nn as tnn, torch.nn.functional as F
    device = "mps" if a.device == "gpu" else "cpu"
    torch.manual_seed(a.seed)

    class Block(tnn.Module):
        def __init__(self):
            super().__init__()
            d = c["d"]
            self.ln1, self.ln2 = tnn.LayerNorm(d), tnn.LayerNorm(d)
            self.q, self.k, self.v, self.o = (tnn.Linear(d, d, bias=False) for _ in range(4))
            self.fc1, self.fc2 = tnn.Linear(d, c["d_ff"]), tnn.Linear(c["d_ff"], d)

        def forward(self, x):
            b, t, d = x.shape
            h = c["heads"]
            n = self.ln1(x)
            q, k, v = (m(n).view(b, t, h, d // h).transpose(1, 2) for m in (self.q, self.k, self.v))
            at = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o(at.transpose(1, 2).reshape(b, t, d))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))

    class GPT(tnn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = tnn.Embedding(c["vocab"], c["d"]), tnn.Embedding(c["seq"], c["d"])
            self.blocks = tnn.ModuleList(Block() for _ in range(c["layers"]))
            self.ln_f, self.head = tnn.LayerNorm(c["d"]), tnn.Linear(c["d"], c["vocab"])

        def forward(self, ids):
            x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln_f(x))

    m = GPT().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    params = sum(p.numel() for p in m.parameters())

    def loss_fn(x, y):
        with torch.autocast(device, dtype=torch.float16, enabled=half):
            out = m(torch.from_numpy(x.astype(np.int64)).to(device))
        return F.cross_entropy(out.float().view(-1, c["vocab"]), torch.from_numpy(y.astype(np.int64)).to(device).view(-1))

    def step(x, y):
        loss = loss_fn(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return loss.item()

    def val(x, y):
        with torch.no_grad():
            return loss_fn(x, y).item()

    return params, step, val, (lambda: torch.mps.synchronize() if device == "mps" else None)


params, step, val, sync = (make_mlx if a.fw == "mlx" else make_torch)()
out = dict(fw=a.fw, config=a.config, dtype=a.dtype, device=a.device, params=params, seed=a.seed)
if a.train:
    train = np.memmap(os.path.join(a.data, "B.u16"), np.uint16, "r")[:30_000_000]
    held = np.fromfile(os.path.join(a.data, "C.u16"), np.uint16)
    rng = np.random.default_rng(a.seed)
    B, T = c["batch"], c["seq"]
    losses, t0 = [], time.perf_counter()
    for s in range(a.train):
        at = rng.integers(0, len(train) - T - 1, B)
        w = np.stack([np.asarray(train[i:i + T + 1]) for i in at]).astype(np.int64)
        losses.append(step(w[:, :-1], w[:, 1:]))
        if not math.isfinite(losses[-1]):
            break
    wall = time.perf_counter() - t0
    w = np.stack([held[i * (T + 1):(i + 1) * (T + 1)] for i in range(len(held) // (T + 1))]).astype(np.int64)
    vals = [val(w[i:i + B, :-1], w[i:i + B, 1:]) for i in range(0, len(w) - B + 1, B)]
    out.update(steps=len(losses), wall=wall, first=losses[0], last=float(np.mean(losses[-50:])), val=float(np.mean(vals)) if vals else None, finite=math.isfinite(losses[-1]))
else:
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, c["vocab"], (c["batch"], c["seq"])), rng.integers(0, c["vocab"], (c["batch"], c["seq"]))
    first = step(x, y); sync()
    t = time.perf_counter()
    for _ in range(a.steps):
        last = step(x, y)
    sync()
    out.update(s_per_step=(time.perf_counter() - t) / a.steps, first=first, last=last)
print(json.dumps({k: v for k, v in out.items()}), flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
