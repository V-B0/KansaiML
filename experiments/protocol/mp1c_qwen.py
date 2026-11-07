"""MP1c: a model only Kansai fits. MP1b's LoRA recipe, unchanged, on Qwen2.5-3B: does each framework's standard setup
fine-tune it on a 24 GB Mac, and what do the others need (gradient checkpointing) to fit?

    python mp1c_qwen.py --framework {kansai,mlx,torch} [--grad-checkpoint] --seed S --steps N --out run.json

The arms are MP1b's own functions in mp1_qwen.py (frozen with MP1b, not edited): this file only points them at the
3B checkpoint, sets its shapes from its config.json, and, with --grad-checkpoint, switches on each framework's standard
gradient checkpointing before the arm is built:
  - MLX: mlx-lm's `grad_checkpoint(model.layers[0])`, as its trainer does with --grad-checkpoint;
  - PyTorch: transformers' `gradient_checkpointing_enable(use_reentrant=False)`, with the model in training mode (Qwen2's
    dropout is 0, so that changes nothing else) and the key/value cache off.
The checkpoint is /Volumes/PortableSSD/KansaiData/models/qwen2.5-3b (Hugging Face Qwen/Qwen2.5-3B, safetensors,
bfloat16). Qwen2.5 shares one tokenizer, so MP1b's token files are used as they are.

Measured as MP1b, and written as it goes: the checkpoint's validation loss as soon as it is known, then every 10 steps,
to <out>.partial.json, so a run stopped because it doesn't fit still reports how far it got."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mp1_qwen as q  # noqa: E402

MODEL = "/Volumes/PortableSSD/KansaiData/models/qwen2.5-3b"


def configure():
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    q.MODEL = MODEL
    q.LAYERS, q.HIDDEN, q.FFN = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]
    q.HEADS, q.KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    q.HEAD_DIM = q.HIDDEN // q.HEADS
    assert (q.LAYERS, q.HIDDEN, q.FFN, q.HEADS, q.KV, q.HEAD_DIM) == (36, 2048, 11008, 16, 2, 128)
    assert cfg["vocab_size"] == 151936 and cfg["tie_word_embeddings"] and cfg["torch_dtype"] == "bfloat16"


def mlx_checkpointing():
    import mlx_lm
    from mlx_lm.tuner.trainer import grad_checkpoint
    load = mlx_lm.load

    def checkpointed_load(path, *a, **k):
        model, tok = load(path, *a, **k)
        grad_checkpoint(model.layers[0])   # patches the layer class: every decoder layer recomputes in backward
        return model, tok

    mlx_lm.load = checkpointed_load        # run_mlx imports `load` from mlx_lm when it is called


def torch_checkpointing():
    import peft
    get_peft_model = peft.get_peft_model

    def checkpointed(base, cfg, *a, **k):
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(base, cfg, *a, **k)
        model.train()                      # transformers checkpoints only in training mode
        return model

    peft.get_peft_model = checkpointed     # run_torch imports it from peft when it is called


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["kansai", "mlx", "torch"])
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out")
    args = ap.parse_args()
    configure()
    if args.grad_checkpoint:
        {"mlx": mlx_checkpointing, "torch": torch_checkpointing}[args.framework]()
    arm = args.framework + ("_ckpt" if args.grad_checkpoint else "")
    partial = dict(test="MP1c", arm=arm, seed=args.seed, stage="loading")

    def save_partial(**kw):
        partial.update(kw)
        if args.out:
            json.dump(partial, open(args.out + ".partial.json", "w"))

    save_partial()
    init = q.adapter_init(args.seed)
    swap0 = q.swap_used_mb()
    t_load = time.perf_counter()
    step, evaluate, peak, reset, label = {"kansai": q.run_kansai, "mlx": q.run_mlx, "torch": q.run_torch}[
        args.framework](args, init)
    save_partial(stage="validating", label=label, load_s=time.perf_counter() - t_load)
    valid_before = [evaluate(x, y) for x, y in q.windows(q.VALID, 424242, q.EVAL_BATCHES)]
    save_partial(stage="training", valid_before=float(np.mean(valid_before)))
    losses, times = [], []
    for k, (x, y) in enumerate(q.windows(q.TRAIN, 10_000 + args.seed, args.steps)):
        if k == 3:
            reset()
        t0 = time.perf_counter()
        losses.append(step(x, y))
        times.append(time.perf_counter() - t0)
        if (k + 1) % 10 == 0 or k < 3:
            save_partial(steps_done=k + 1, losses=losses, step_s=times)
        if not math.isfinite(losses[-1]):
            break
    peak_live = int(peak())
    save_partial(stage="validating after", steps_done=len(losses), losses=losses, step_s=times)
    valid_after = [evaluate(x, y) for x, y in q.windows(q.VALID, 424242, q.EVAL_BATCHES)]
    swap1 = q.swap_used_mb()
    timed = times[3:]
    out = dict(test="MP1c", arm=arm, framework=args.framework, grad_checkpoint=args.grad_checkpoint, label=label,
               seed=args.seed, steps=len(losses), losses=losses, step_s=timed,
               median_step_s=float(np.median(timed)) if timed else None,
               tokens_per_s=q.BATCH * q.SEQ / float(np.median(timed)) if timed else None, peak_live_bytes=peak_live,
               phys_footprint_peak_bytes=int(q.footprint()[1]), valid_before=float(np.mean(valid_before)),
               valid_after=float(np.mean(valid_after)), swap_mb_before=swap0, swap_mb_after=swap1,
               env=dict(KANSAI_CACHE_MB=os.environ.get("KANSAI_CACHE_MB")))
    print(json.dumps({k: v for k, v in out.items() if k not in ("losses", "step_s")}))
    if args.out:
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
