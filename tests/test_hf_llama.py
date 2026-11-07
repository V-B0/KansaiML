"""Llama-family training on the GPU (kansai.hf, core.lora_linear, the rms_norm / swiglu / rope kernels, grouped-query
fused attention) and intermediates freed by autograd's storage-free twins.

Checks:
- with GPU compute on, bfloat16/float16 RMSNorm, SwiGLU, rotary positions (on (batch, seq, heads * d)) and
  grouped-query attention agree with float64 values and gradients to the dtype's precision, and run their kernels;
- core.lora_linear gives the separate ops' bits, values and gradients, with x feeding three projections (the order
  in which its gradient contributions are summed matters);
- a tensor nobody saved for backward is freed when the program drops it, even while the graph that made it lives;
- kansai.hf loads a Qwen2 checkpoint (a small random one written here) and gives, in bfloat16 on the GPU, the logits of
  its float32 CPU run to bfloat16 precision; a LoRA step changes only the adapters."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
# the block cache keeps freed blocks and counts them as held; off, storage_bytes() counts live tensors only
os.environ.setdefault("KANSAI_CACHE_MB", "0")

import json

import numpy as np

import kansai
from kansai import _core as core, hf, optim
from kansai.llm.config import LlamaConfig, rope_tables
from kansai.llm.safetensors import save_file

F32, BF16, F16 = core.DType.float32, core.DType.bfloat16, core.DType.float16
TOL = {BF16: 1.5e-2, F16: 2e-3}


def tensor(a, dt=F32, grad=True):
    t = core.from_flat(np.asarray(a, np.float32).ravel().tolist(), list(np.shape(a)))
    if dt != F32:
        t = t.to(dt)
    t._set_requires_grad(grad)
    return t


def val(t):
    return np.array(t.to(F32).tolist(), np.float64).reshape(t.shape)


def err(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def run(fn, arrays, g, dt, kernels):
    ins = [tensor(a, dt) for a in arrays]
    core.gpu_sync()
    core.reset_gpu_stats()
    core.set_gpu_profiling(True)
    y = fn(*ins)
    y.backward(tensor(g, dt, False))
    core.gpu_sync()
    core.set_gpu_profiling(False)
    names = {n for n, _, _ in core.gpu_profile()}
    assert names >= set(kernels), (kernels, names)
    return [val(y)] + [val(t.grad) for t in ins]


def check_kernels():
    rng = np.random.default_rng(0)
    core.set_gpu_compute(True)
    try:
        for dt in (BF16, F16):
            # RMSNorm
            x, w, g = rng.standard_normal((4, 64, 128)), 1 + 0.1 * rng.standard_normal(128), rng.standard_normal((4, 64, 128))
            xr, wr, gr = (val(tensor(a, dt, False)) for a in (x, w, g))
            got = run(lambda a, b: a.rms_norm(b, 1e-6), [x, w], g, dt, ["rms_norm_fwd", "rms_norm_bwd"])
            inv = 1 / np.sqrt((xr ** 2).mean(-1, keepdims=True) + 1e-6)
            dot = (gr * wr * xr).sum(-1, keepdims=True)
            want = [xr * inv * wr, inv * gr * wr - xr * inv ** 3 * dot / 128, (gr * xr * inv).sum((0, 1))]
            assert all(err(a, b) < TOL[dt] for a, b in zip(got, want)), ("rms_norm", dt, [err(a, b) for a, b in zip(got, want)])
            # SwiGLU
            a, b, g = (rng.standard_normal((4, 64, 256)) for _ in range(3))
            ar, br, gr = (val(tensor(z, dt, False)) for z in (a, b, g))
            got = run(lambda p, q: p.swiglu(q), [a, b], g, dt, ["swiglu_fwd", "swiglu_bwd"])
            s = 1 / (1 + np.exp(-ar))
            want = [ar * s * br, gr * br * s * (1 + ar * (1 - s)), gr * ar * s]
            assert all(err(p, q) < TOL[dt] for p, q in zip(got, want)), ("swiglu", dt)
            # rotary positions on (batch, seq, heads * d)
            cfg = LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1, num_attention_heads=4, rope_theta=1e4)
            cos, sin = rope_tables(cfg, 64)
            x, g = rng.standard_normal((2, 64, 4 * 64)), rng.standard_normal((2, 64, 4 * 64))
            xr, gr = val(tensor(x, dt, False)), val(tensor(g, dt, False))
            got = run(lambda t: t.rope(cos, sin, 0, 4), [x], g, dt, ["rope"])
            c, sn = val(cos)[None, :, None, :], val(sin)[None, :, None, :]
            xh, gh, h = xr.reshape(2, 64, 4, 64), gr.reshape(2, 64, 4, 64), 32
            y = np.concatenate([xh[..., :h] * c - xh[..., h:] * sn, xh[..., h:] * c + xh[..., :h] * sn], -1).reshape(2, 64, -1)
            dx = np.concatenate([gh[..., :h] * c + gh[..., h:] * sn, gh[..., h:] * c - gh[..., :h] * sn], -1).reshape(2, 64, -1)
            assert err(got[0], y) < TOL[dt] and err(got[1], dx) < TOL[dt], ("rope", dt)
            # grouped-query attention: 8 query heads sharing 2 key/value heads
            B, S, H, HK, d = 2, 96, 8, 2, 32
            q, k, v = rng.standard_normal((B, S, H * d)), rng.standard_normal((B, S, HK * d)), rng.standard_normal((B, S, HK * d))
            g = rng.standard_normal((B, S, H * d))
            got = run(lambda a, b_, c_: core.attention(a, b_, c_, d ** -0.5, None, True, H, HK), [q, k, v], g, dt,
                      ["attention_fwd", "attention_bwd"])
            qr, kr, vr, gr = (val(tensor(z, dt, False)) for z in (q, k, v, g))
            G = H // HK
            # numpy's Accelerate build on macOS reports spurious overflow/invalid warnings from matmul; the values are
            # finite (a NaN would fail the comparison below)
            np.seterr(all="ignore")
            sp = lambda z, n: z.reshape(B, S, n, d).transpose(0, 2, 1, 3)
            qh, kh, vh, gh = sp(qr, H), np.repeat(sp(kr, HK), G, 1), np.repeat(sp(vr, HK), G, 1), sp(gr, H)
            sc = np.where(np.tril(np.ones((S, S), bool)), qh @ kh.transpose(0, 1, 3, 2) * d ** -0.5, -np.inf)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            dp = gh @ vh.transpose(0, 1, 3, 2)
            ds = p * (dp - (dp * p).sum(-1, keepdims=True)) * d ** -0.5
            back = lambda z: z.transpose(0, 2, 1, 3).reshape(B, S, -1)
            grp = lambda z: back(z.reshape(B, HK, G, S, d).sum(2))
            want = [back(p @ vh), back(ds @ kh), grp(ds.transpose(0, 1, 3, 2) @ qh), grp(p.transpose(0, 1, 3, 2) @ gh)]
            np.seterr(all="warn")
            assert all(err(a_, b_) < TOL[dt] for a_, b_ in zip(got, want)), ("gqa", dt, [err(a_, b_) for a_, b_ in zip(got, want)])
    finally:
        core.set_gpu_profiling(False)
        core.set_gpu_compute(False)
    print("RMSNorm, SwiGLU, rotary positions and grouped-query attention on the GPU agree with float64, values and "
          "gradients, in bfloat16 and float16: OK")


def check_lora_linear():
    rng = np.random.default_rng(1)
    core.set_gpu_compute(True)
    try:
        for dt in (BF16, F16):
            X, W, Bi, R, G = (rng.standard_normal((4, 128, 256)), 0.05 * rng.standard_normal((256, 384)),
                              0.1 * rng.standard_normal(384), rng.standard_normal((4, 128, 384)), rng.standard_normal((4, 128, 384)))
            As = [0.05 * rng.standard_normal((256, 8)) for _ in range(3)]
            Bs = [0.05 * rng.standard_normal((8, 384)) for _ in range(3)]
            res = []
            for fused in (True, False):
                core.reset_gpu_stats()
                core.set_gpu_profiling(fused)
                x, w, bias, r = tensor(X, dt), tensor(W, dt, False), tensor(Bi, dt, False), tensor(R, dt)
                a, b = [tensor(z, dt) for z in As], [tensor(z, dt) for z in Bs]
                s = core.from_flat([2.0], [1]).to(dt)
                outs = []
                for i in range(3):
                    if fused:
                        outs.append(core.lora_linear(x, w, bias, a[i], b[i], s, r))
                    else:
                        outs.append(r.add(core.linear(x, w, bias).add(x.matmul(a[i]).matmul(b[i]).mul(s))))
                y = outs[0].add(outs[1]).add(outs[2])
                y.backward(tensor(G, dt, False))
                core.gpu_sync()
                if fused:   # the adapters' gradient scale was folded into the products' loads, not written out
                    core.set_gpu_profiling(False)
                    assert "gemm_lp_scaled" in {n for n, _, _ in core.gpu_profile()}
                res.append([t.tobytes() for t in [y, x.grad, r.grad] + [t.grad for t in a + b]])
            assert res[0] == res[1], (dt, [p == q for p, q in zip(*res)])
    finally:
        core.set_gpu_compute(False)
    print("core.lora_linear = the separate ops, bit for bit, values and gradients, x feeding three projections "
          "(the gradient scale folded into the products' loads): OK")


def check_swiglu_wide():
    """SwiGLU four elements per thread (one 2-byte dtype, a size divisible by 4) = one per thread, bit for bit"""
    rng = np.random.default_rng(5)
    core.set_gpu_compute(True)
    try:
        for dt in (BF16, F16):
            n = 4 * 50000
            a = (rng.standard_normal(n + 2) * 4).astype(np.float32)
            b, g = rng.standard_normal(n + 2).astype(np.float32), rng.standard_normal(n + 2).astype(np.float32)
            a[:10] = [0.0, -0.0, 1e-30, -1e-30, 80, -80, 1e4, -1e4, np.inf, -np.inf]
            got = []
            for m in (n, n + 2):   # n: four per thread; n + 2: one per thread
                ta, tb = tensor(a[:m], dt), tensor(b[:m], dt)
                y = ta.swiglu(tb)
                y.backward(tensor(g[:m], dt, False))
                core.gpu_sync()
                got.append([np.frombuffer(t.tobytes(), np.uint16)[:n] for t in (y, ta.grad, tb.grad)])
            assert all((p == q).all() for p, q in zip(*got)), dt
    finally:
        core.set_gpu_compute(False)
    print("SwiGLU four elements per thread = one per thread, values and gradients, bit for bit: OK")


def check_intermediates_freed():
    x = tensor(np.ones((512, 512)), F32)
    w = tensor(np.ones((512, 512)) * 0.01, F32)
    held = lambda: core.storage_bytes()[0]
    y0 = x.matmul(w)
    z = y0.add(x)                                  # z's graph still refers to y0
    before = held()
    del y0                                         # nobody saved y0's values: add's backward needs only shapes
    freed = before - held()
    assert freed >= 512 * 512 * 4, freed
    z.sum().backward()
    assert x.grad is not None
    print(f"an intermediate nobody saved is freed once the program drops it ({freed / 2**20:.1f} MB), the graph intact: OK")


def tiny_checkpoint(path):
    cfg = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", hidden_size=128, intermediate_size=256,
               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=512, rms_norm_eps=1e-6,
               rope_theta=10000.0, max_position_embeddings=256, tie_word_embeddings=True, hidden_act="silu",
               torch_dtype="bfloat16")
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    rng = np.random.default_rng(3)
    t = {}
    def put(name, shape, std=0.05, ones=False):
        a = np.ones(shape, np.float32) if ones else (rng.standard_normal(shape) * std).astype(np.float32)
        t[name] = tensor(a, BF16, False)
    put("model.embed_tokens.weight", (512, 128))
    for i in range(2):
        p = f"model.layers.{i}"
        put(f"{p}.input_layernorm.weight", (128,), ones=True)
        put(f"{p}.post_attention_layernorm.weight", (128,), ones=True)
        for name, (o, n) in dict(q_proj=(128, 128), k_proj=(64, 128), v_proj=(64, 128)).items():
            put(f"{p}.self_attn.{name}.weight", (o, n))
            put(f"{p}.self_attn.{name}.bias", (o,))
        put(f"{p}.self_attn.o_proj.weight", (128, 128))
        put(f"{p}.mlp.gate_proj.weight", (256, 128))
        put(f"{p}.mlp.up_proj.weight", (256, 128))
        put(f"{p}.mlp.down_proj.weight", (128, 256))
    put("model.norm.weight", (128,), ones=True)
    save_file(t, os.path.join(path, "model.safetensors"))


def check_hf_model():
    with tempfile.TemporaryDirectory() as d:
        tiny_checkpoint(d)
        ids = np.random.default_rng(4).integers(0, 512, (4, 64)).tolist()
        ref_model = hf.load(d, dtype=F32, lora=dict(rank=8, alpha=16))
        with kansai.no_grad():
            ref = val(ref_model(ids))
        core.set_gpu_compute(True)
        try:
            m = hf.load(d, lora=dict(rank=8, alpha=16, seed=1))
            with kansai.no_grad():
                got = val(m(ids))
            assert err(got, ref) < 3e-2, err(got, ref)
            params = m.parameters()
            assert len(params) == 2 * 2 * 7 and all(p.dtype == BF16 for p in params)
            frozen_before = m.layers[0].self_attn.q_proj.weight.tobytes()
            opt = optim.AdamW(params, lr=1e-3, weight_decay=0.0, precision="master")
            loss = m(ids).reshape([256, 512]).cross_entropy_index([t for row in ids for t in row[1:] + row[:1]])
            loss.backward()
            opt.step()
            core.gpu_sync()
            assert m.layers[0].self_attn.q_proj.weight.tobytes() == frozen_before
            assert any(np.abs(val(p)).sum() > 0 for p in params if p.shape[0] == 8)   # some B left zero
        finally:
            core.set_gpu_compute(False)
    print(f"kansai.hf: a Qwen2 checkpoint's bfloat16 GPU logits = its float32 CPU ones to {err(got, ref):.1e}; a LoRA step "
          "changes only the adapters: OK")


if __name__ == "__main__":
    check_intermediates_freed()
    if core.metal_available() and core.gpu_low_precision_gemm_exact():
        check_kernels()
        check_lora_linear()
        check_swiglu_wide()
        check_hf_model()
    else:
        print("no Metal device (or no native low-precision product): the GPU checks are skipped")
    print("\nLlama-family training test passed.")
