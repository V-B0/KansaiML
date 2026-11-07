"""MP1b: LoRA fine-tuning of a pretrained model, Qwen2.5-0.5B, in Kansai, MLX and PyTorch-MPS: the same checkpoint,
adapters, data and optimizer.

    python mp1_qwen.py --framework {kansai,mlx,torch} --seed S --steps N --out run.json

Each framework runs its own Python environment, as in mp1_gpt2.py. The checkpoint is ~/KansaiData/models/qwen2.5-0.5b
(Hugging Face safetensors, bfloat16, sha256 88c14255...). The base weights stay bfloat16 and frozen; LoRA adapters of
rank 8 and alpha 16 (output scale 2) go on all seven projections (q, k, v, o, gate, up, down) of all 24 layers, with A
drawn uniformly in +-1/sqrt(in) from numpy with the seed and loaded into all three, B zero, so each run starts from the
checkpoint itself. AdamW over the adapters only (lr 2e-4, betas 0.9/0.999, eps 1e-8, no weight decay), clipping to
norm 1.0. Batches of 4 x 512 Qwen tokens of WikiText-103's training text at offsets drawn from the seed; the validation
loss on 16 fixed windows of 4 x 512 tokens of its validation text, before training and after.

Each framework's standard LoRA setup: Kansai `kansai.hf.load(..., lora=...)`, adapters bfloat16 with a float32 master
(AdamW precision="master"), fused kernels on the GPU; MLX 0.29.3 with mlx-lm 0.29.1's Qwen2 model and LoRALinear
layers (adapters float32, as mlx-lm makes them), the training step under mx.compile as mlx-lm's trainer does, AdamW
with bias_correction=True (MLX's default is none; PyTorch's and Kansai's AdamW correct it); PyTorch
2.8.0 with transformers 4.57.6 (attn_implementation="sdpa") and peft 0.17.1 (adapters float32, its default for a
bfloat16 base). Loss: mean cross-entropy over every position, computed in float32.

Measured as in mp1_gpt2.py: losses, step times after the first 3, peak live memory by each framework's own count
(Kansai with KANSAI_CACHE_MB=0), the process's footprint, swap before and after."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/KansaiData/mp1"))
from footprint import footprint  # noqa: E402

MODEL = os.path.expanduser("~/KansaiData/models/qwen2.5-0.5b")
TRAIN = os.path.expanduser("~/KansaiData/mp1/qwen_train.u32")
VALID = os.path.expanduser("~/KansaiData/mp1/qwen_valid.u32")
BATCH, SEQ, RANK, ALPHA = 4, 512, 8, 16.0
LR, BETAS, EPS, CLIP = 2e-4, (0.9, 0.999), 1e-8, 1.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LAYERS, HIDDEN, FFN, HEADS, KV, HEAD_DIM = 24, 896, 4864, 14, 2, 64
EVAL_BATCHES = 16


def dims(name):
    """(in, out) of a target projection"""
    return {"q_proj": (HIDDEN, HEADS * HEAD_DIM), "k_proj": (HIDDEN, KV * HEAD_DIM), "v_proj": (HIDDEN, KV * HEAD_DIM),
            "o_proj": (HEADS * HEAD_DIM, HIDDEN), "gate_proj": (HIDDEN, FFN), "up_proj": (HIDDEN, FFN),
            "down_proj": (FFN, HIDDEN)}[name]


def adapter_init(seed):
    """{(layer, name): A (in, rank)} float32, drawn in a fixed order"""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(LAYERS):
        for name in TARGETS:
            d_in, _ = dims(name)
            bound = 1.0 / math.sqrt(d_in)
            out[(i, name)] = rng.uniform(-bound, bound, (d_in, RANK)).astype(np.float32)
    return out


def windows(path, seed, n):
    tokens = np.memmap(path, np.uint32, "r")
    rng = np.random.default_rng(seed)
    for _ in range(n):
        off = rng.integers(0, len(tokens) - SEQ - 1, BATCH)
        b = np.stack([tokens[o:o + SEQ + 1] for o in off]).astype(np.int64)
        yield b[:, :-1], b[:, 1:]


def swap_used_mb():
    import subprocess
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


# ---------------------------------------------------------------------------------------------------------- Kansai
def run_kansai(args, init):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
    import kansai
    from kansai import _core as core, hf, optim
    core.set_gpu_compute(True)
    m = hf.load(MODEL, lora=dict(rank=RANK, alpha=ALPHA, seed=args.seed))
    for i, layer in enumerate(m.layers):   # the shared adapter initialization
        for name in TARGETS:
            proj = getattr(layer.self_attn if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else layer.mlp, name)
            a = core.from_bytes(init[(i, name)], "float32", list(init[(i, name)].shape)).to(proj.weight.dtype)
            a._set_requires_grad(True)
            proj.lora.A = a
    params = m.parameters()
    assert len(params) == 2 * LAYERS * len(TARGETS), len(params)
    opt = optim.AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0, precision="master")
    vocab = m.config.vocab_size
    rows = BATCH * SEQ

    def loss_of(x, y):
        return m(x.tolist()).reshape([rows, vocab]).cross_entropy_index(y.reshape(-1).tolist())

    def step(x, y):
        loss = loss_of(x, y)
        loss.backward()
        value = loss.tolist()[0]
        del loss
        optim.clip_grad_norm_(params, CLIP)
        opt.step()
        opt.zero_grad()
        return value

    def evaluate(x, y):
        with kansai.no_grad():
            return loss_of(x, y).tolist()[0]

    def peak():
        core.gpu_sync()
        return core.storage_bytes()[1]

    def reset():
        core.gpu_sync()
        core.reset_storage_peak()

    return step, evaluate, peak, reset, "kansai (gpu, bf16 base, bf16 adapters + fp32 master)"


# ------------------------------------------------------------------------------------------------------------- MLX
def run_mlx(args, init):
    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as mopt
    from mlx.utils import tree_flatten
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from functools import partial
    model, _ = mlx_load(MODEL)
    model.freeze()
    keys = [f"self_attn.{n}" if n in ("q_proj", "k_proj", "v_proj", "o_proj") else f"mlp.{n}" for n in TARGETS]
    linear_to_lora_layers(model, LAYERS, dict(rank=RANK, scale=ALPHA / RANK, dropout=0.0, keys=keys))
    for i, layer in enumerate(model.model.layers):
        for name in TARGETS:
            mod = getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, name)
            mod.lora_a = mx.array(init[(i, name)])
            mod.lora_b = mx.zeros_like(mod.lora_b)
    trainable = tree_flatten(model.trainable_parameters())
    assert len(trainable) == 2 * LAYERS * len(TARGETS), len(trainable)
    # bias_correction=True: MLX's Adam defaults to none, unlike PyTorch's and Kansai's (MP1a's MLX arm ran without it)
    opt = mopt.AdamW(learning_rate=LR, betas=list(BETAS), eps=EPS, weight_decay=0.0, bias_correction=True)

    def loss_fn(mdl, x, y):
        logits = mdl(x)
        return mnn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")

    grad_fn = mnn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y):
        loss, grads = grad_fn(model, x, y)
        grads, _ = mopt.clip_grad_norm(grads, CLIP)
        opt.update(model, grads)
        return loss

    def step(x, y):
        loss = train_step(mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32)))
        mx.eval(loss, model.parameters(), opt.state)
        return loss.item()

    def evaluate(x, y):
        loss = loss_fn(model, mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32)))
        mx.eval(loss)
        return loss.item()

    def reset():
        mx.reset_peak_memory()

    return step, evaluate, mx.get_peak_memory, reset, f"mlx {mx.__version__} + mlx-lm (bf16 base, fp32 adapters, compiled)"


# --------------------------------------------------------------------------------------------------------- PyTorch
def run_torch(args, init):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    import transformers, peft
    dev = torch.device("mps")
    peak = [0]

    def sample(*_):
        peak[0] = max(peak[0], torch.mps.current_allocated_memory())

    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(TARGETS), lora_dropout=0.0,
                                            bias="none"))
    with torch.no_grad():
        for i, layer in enumerate(model.base_model.model.model.layers):
            for name in TARGETS:
                mod = getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, name)
                a = mod.lora_A["default"].weight
                a.copy_(torch.from_numpy(init[(i, name)].T.copy()).to(a.dtype))
                mod.lora_B["default"].weight.zero_()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 2 * LAYERS * len(TARGETS), len(trainable)
    for mod in model.modules():
        mod.register_forward_hook(lambda *a: sample())
    for p in trainable:
        p.register_hook(lambda g: (sample(), g)[1])
    opt = torch.optim.AdamW(trainable, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0)

    def loss_of(x, y):
        logits = model(input_ids=x).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))

    def step(x, y):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        loss = loss_of(x, y)
        sample()
        loss.backward()
        sample()
        torch.nn.utils.clip_grad_norm_(trainable, CLIP)
        opt.step()
        sample()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    def evaluate(x, y):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        with torch.no_grad():
            return loss_of(x, y).item()

    def reset():
        torch.mps.synchronize()
        peak[0] = torch.mps.current_allocated_memory()

    return step, evaluate, (lambda: peak[0]), reset, (f"torch {torch.__version__} mps + transformers {transformers.__version__}"
                                                       f" + peft {peft.__version__} (bf16 base, fp32 adapters)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["kansai", "mlx", "torch"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out")
    args = ap.parse_args()
    init = adapter_init(args.seed)
    swap0 = swap_used_mb()
    step, evaluate, peak, reset, label = {"kansai": run_kansai, "mlx": run_mlx, "torch": run_torch}[args.framework](args, init)
    valid_before = [evaluate(x, y) for x, y in windows(VALID, 424242, EVAL_BATCHES)]
    losses, times = [], []
    for k, (x, y) in enumerate(windows(TRAIN, 10_000 + args.seed, args.steps)):
        if k == 3:
            reset()
        t0 = time.perf_counter()
        losses.append(step(x, y))
        times.append(time.perf_counter() - t0)
        if not math.isfinite(losses[-1]):
            break
    peak_live = int(peak())
    valid_after = [evaluate(x, y) for x, y in windows(VALID, 424242, EVAL_BATCHES)]
    swap1 = swap_used_mb()
    timed = times[3:]
    out = dict(test="MP1b", framework=args.framework, label=label, seed=args.seed, steps=len(losses), losses=losses,
               step_s=timed, median_step_s=float(np.median(timed)) if timed else None,
               tokens_per_s=BATCH * SEQ / float(np.median(timed)) if timed else None, peak_live_bytes=peak_live,
               phys_footprint_peak_bytes=int(footprint()[1]), valid_before=float(np.mean(valid_before)),
               valid_after=float(np.mean(valid_after)), swap_mb_before=swap0, swap_mb_after=swap1,
               env=dict(KANSAI_CACHE_MB=os.environ.get("KANSAI_CACHE_MB")))
    print(json.dumps({k: v for k, v in out.items() if k not in ("losses", "step_s")}))
    if args.out:
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
