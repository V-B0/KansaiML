"""The building blocks of Llama-family decoders: SiLU, SwiGLU, RMSNorm,
rotary position embeddings (rotate-half layout), in-place cache writes,
and the causal mask.

Each op is checked forward against a from-the-definition pure-Python
reference, backward against central differences, and against the
mathematical PROPERTIES that make the op what it is (so a bug that is
consistent between forward and backward still fails): RMSNorm is
invariant to input scale; RoPE is a pure rotation (preserves norms, is
the identity at position 0, is inverted by negating sin) and makes
q.k depend only on the RELATIVE position; a decode step rotated with a
position offset equals that row of the full-sequence rotation.
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from kansai import _core as core

rng = random.Random(21)
EPS = 1e-2


def close(a, b, tol, label):
    worst = max(abs(x - y) for x, y in zip(a, b))
    assert worst < tol, f"{label}: max diff {worst}"
    print(f"{label}: OK (max diff {worst:.2e})")


def central_diff(f, vals, shape):
    """Gradient of sum(f(tensor)) w.r.t. each element, by central differences."""
    grads = []
    for i in range(len(vals)):
        hi, lo = list(vals), list(vals)
        hi[i] += EPS
        lo[i] -= EPS
        fh = sum(f(core.from_flat(hi, shape)).tolist())
        fl = sum(f(core.from_flat(lo, shape)).tolist())
        grads.append((fh - fl) / (2 * EPS))
    return grads


# ---------------------------------------------------------------------
# SiLU / SwiGLU
# ---------------------------------------------------------------------

xs = [-30.0, -8.0, -2.5, -0.5, 0.0, 0.5, 1.0, 3.0, 12.0, 40.0] + [rng.uniform(-6, 6) for _ in range(40)]
silu_ref = [x / (1.0 + math.exp(-x)) for x in xs]
close(core.from_flat(xs, [len(xs)]).silu().tolist(), silu_ref, 2e-6, "silu forward (incl. +-30, +-40 saturation)")

small = [rng.uniform(-3, 3) for _ in range(12)]
t = core.from_flat(small, [3, 4], requires_grad=True)
t.silu().sum().backward()
close(t.grad.tolist(), central_diff(lambda z: z.silu(), small, [3, 4]), 2e-3, "silu backward vs central diff")

gate = [rng.uniform(-3, 3) for _ in range(24)]
up = [rng.uniform(-2, 2) for _ in range(24)]
sw_ref = [g / (1 + math.exp(-g)) * u for g, u in zip(gate, up)]
G, U = core.from_flat(gate, [4, 6], requires_grad=True), core.from_flat(up, [4, 6], requires_grad=True)
out = G.swiglu(U)
close(out.tolist(), sw_ref, 2e-6, "swiglu forward == silu(gate) * up")
close(out.tolist(), G.silu().mul(U).tolist(), 2e-6, "swiglu == silu().mul() composition")
out.sum().backward()
close(G.grad.tolist(), central_diff(lambda z: z.swiglu(core.from_flat(up, [4, 6])), gate, [4, 6]), 3e-3, "swiglu backward (gate)")
close(U.grad.tolist(), central_diff(lambda z: core.from_flat(gate, [4, 6]).swiglu(z), up, [4, 6]), 3e-3, "swiglu backward (up)")

# ---------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------

def rms_ref(x, w, rows, d, eps):
    out = []
    for r in range(rows):
        row = x[r * d:(r + 1) * d]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / d + eps)
        out.extend(v * inv * wi for v, wi in zip(row, w))
    return out

rows, d = 6, 16
xv = [rng.gauss(0, 2) for _ in range(rows * d)]
wv = [rng.uniform(0.5, 1.5) for _ in range(d)]
X, Wn = core.from_flat(xv, [2, 3, d], requires_grad=True), core.from_flat(wv, [d], requires_grad=True)
Y = X.rms_norm(Wn, 1e-6)
close(Y.tolist(), rms_ref(xv, wv, rows, d, 1e-6), 2e-6, "rms_norm forward (batched [2,3,16]) vs definition")
assert list(Y.shape) == [2, 3, d]

# invariance to input scale (up to eps), and unit RMS when weight == 1
scaled = core.from_flat([v * 37.5 for v in xv], [2, 3, d]).rms_norm(Wn, 1e-6)
close(scaled.tolist(), Y.tolist(), 1e-4, "rms_norm is invariant to the input's scale")
unit = core.from_flat(xv, [rows, d]).rms_norm(core.from_flat([1.0] * d, [d]), 1e-9).tolist()
for r in range(rows):
    ms = sum(v * v for v in unit[r * d:(r + 1) * d]) / d
    assert abs(ms - 1.0) < 1e-4, ms
print("rms_norm output has mean-square 1 per row when weight=1: OK")

# backward against central differences, for BOTH x and weight
c = [rng.gauss(0, 1) for _ in range(rows * d)]
loss = Y.mul(core.from_flat(c, [2, 3, d])).sum()
loss.backward()
def f_x(z): return z.rms_norm(core.from_flat(wv, [d]), 1e-6).mul(core.from_flat(c, [2, 3, d]))
def f_w(z): return core.from_flat(xv, [2, 3, d]).rms_norm(z, 1e-6).mul(core.from_flat(c, [2, 3, d]))
close(X.grad.tolist(), central_diff(f_x, xv, [2, 3, d]), 3e-2, "rms_norm backward (x) vs central diff")
close(Wn.grad.tolist(), central_diff(f_w, wv, [d]), 3e-2, "rms_norm backward (weight) vs central diff")

# bfloat16 activations/weights go through float32
Yb = X.detach().to("bfloat16").rms_norm(Wn.detach().to("bfloat16"), 1e-6)
assert Yb.dtype == core.DType.bfloat16
close(Yb.to("float32").tolist(), Y.tolist(), 0.05, "rms_norm on bfloat16 inputs ~ float32 result (bfloat16 rounding)")

for bad in (lambda: X.rms_norm(core.from_flat([1.0] * 5, [5]), 1e-6),):
    try:
        bad()
    except RuntimeError as e:
        assert "weight" in str(e)
    else:
        raise AssertionError("mismatched rms_norm weight length accepted")

# ---------------------------------------------------------------------
# RoPE (rotate-half)
# ---------------------------------------------------------------------

HD, P, theta = 8, 16, 10000.0
inv_freq = [theta ** (-2.0 * j / HD) for j in range(HD // 2)]
cos_t = [math.cos(p * f) for p in range(P) for f in inv_freq]
sin_t = [math.sin(p * f) for p in range(P) for f in inv_freq]
COS, SIN = core.from_flat(cos_t, [P, HD // 2]), core.from_flat(sin_t, [P, HD // 2])

def rope_ref(x, outer, S, pos_offset):
    h = HD // 2
    out = []
    for o in range(outer):
        for s in range(S):
            row = x[(o * S + s) * HD:(o * S + s + 1) * HD]
            p = pos_offset + s
            lo = [row[j] * math.cos(p * inv_freq[j]) - row[j + h] * math.sin(p * inv_freq[j]) for j in range(h)]
            hi = [row[j + h] * math.cos(p * inv_freq[j]) + row[j] * math.sin(p * inv_freq[j]) for j in range(h)]
            out.extend(lo + hi)
    return out

S = 5
xr = [rng.gauss(0, 1) for _ in range(2 * 3 * S * HD)]
XR = core.from_flat(xr, [2, 3, S, HD], requires_grad=True)
R = XR.rope(COS, SIN, 0)
close(R.tolist(), rope_ref(xr, 6, S, 0), 2e-6, "rope forward vs the rotation written out from the definition")

# identity at position 0
row0 = core.from_flat(xr[:HD], [1, HD])
assert row0.rope(COS, SIN, 0).tolist() == row0.tolist()
print("rope at position 0 is the identity: OK")

# norm preservation (it's a rotation)
Rl = R.tolist()
for i in range(6 * S):
    n_in = math.sqrt(sum(v * v for v in xr[i * HD:(i + 1) * HD]))
    n_out = math.sqrt(sum(v * v for v in Rl[i * HD:(i + 1) * HD]))
    assert abs(n_in - n_out) < 1e-5
print("rope preserves every row's norm: OK")

# decode-step equivalence: rotating row s alone at pos_offset == that row of the full-sequence rotation
full = core.from_flat(xr[:S * HD], [S, HD]).rope(COS, SIN, 0).tolist()
for s in range(S):
    single = core.from_flat(xr[s * HD:(s + 1) * HD], [1, HD]).rope(COS, SIN, s).tolist()
    close(single, full[s * HD:(s + 1) * HD], 1e-6, f"decode step at pos_offset={s} == row {s} of the full rotation")

# relative-position property: <rope_p(q), rope_r(k)> depends only on p - r
q = [rng.gauss(0, 1) for _ in range(HD)]
k = [rng.gauss(0, 1) for _ in range(HD)]
def dot_at(p, r):
    a = core.from_flat(q, [1, HD]).rope(COS, SIN, p).tolist()
    b = core.from_flat(k, [1, HD]).rope(COS, SIN, r).tolist()
    return sum(x * y for x, y in zip(a, b))
base = dot_at(5, 2)
for shift in (1, 4, 9):
    assert abs(dot_at(5 + shift, 2 + shift) - base) < 1e-4, shift
assert abs(dot_at(5, 2) - dot_at(3, 2)) > 1e-3   # but it DOES change with the actual offset
print("q.k after rope depends only on the relative position: OK")

# inverse = negate sin
NEG_SIN = core.from_flat([-v for v in sin_t], [P, HD // 2])
back = R.detach().rope(COS, NEG_SIN, 0)
close(back.tolist(), xr, 1e-5, "rope with negated sin inverts rope")

# backward == the transposed rotation, checked by central differences
cvec = [rng.gauss(0, 1) for _ in range(len(xr))]
R.mul(core.from_flat(cvec, [2, 3, S, HD])).sum().backward()
def f_rope(z): return z.rope(COS, SIN, 0).mul(core.from_flat(cvec, [2, 3, S, HD]))
sub = 24   # check a subset of coordinates to keep the finite-difference loop quick
full_cd = central_diff(f_rope, xr, [2, 3, S, HD])
close(XR.grad.tolist(), full_cd, 3e-2, "rope backward vs central diff")

for bad, msg in [(lambda: XR.rope(core.from_flat([1.0] * 10, [5, 2]), SIN), "cos/sin"),
                 (lambda: core.from_flat([1.0] * HD, [1, HD]).rope(COS, SIN, P), "cos/sin")]:
    try:
        bad()
    except RuntimeError as e:
        assert msg in str(e), e
    else:
        raise AssertionError("bad rope table / out-of-range offset accepted")
print("rope rejects tables that don't cover the requested positions: OK")

# ---------------------------------------------------------------------
# slice_assign_ and causal_mask
# ---------------------------------------------------------------------

for dt in ["float32", "float16", "bfloat16"]:
    cache = core.zeros([1, 2, 6, 4], dtype=dt)
    new = core.from_flat([float(i + 1) for i in range(1 * 2 * 3 * 4)], [1, 2, 3, 4])   # float32 source
    cache.slice_assign_(2, 2, new)
    got = cache.to("float32").tolist()
    want = [0.0] * 48
    for h in range(2):
        for s in range(3):
            for j in range(4):
                want[(h * 6 + (2 + s)) * 4 + j] = float(1 + (h * 3 + s) * 4 + j)
    assert got == want, dt
print("slice_assign_ writes exactly the target range (float32 / float16 / bfloat16 caches, float32 source): OK")
for bad in (lambda: core.zeros([1, 2, 6, 4]).slice_assign_(2, 5, core.zeros([1, 2, 3, 4])),
            lambda: core.zeros([1, 2, 6, 4]).slice_assign_(2, 0, core.zeros([1, 3, 3, 4]))):
    try:
        bad()
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad slice_assign_ accepted")
p = core.from_flat([1.0], [1], requires_grad=True)
try:
    p.slice_assign_(0, 0, core.from_flat([2.0], [1]))
except RuntimeError as e:
    assert "requires grad" in str(e)
else:
    raise AssertionError("slice_assign_ overwrote a tensor that requires grad")
print("slice_assign_ rejects out-of-range writes, shape mismatches, and tensors that require grad: OK")

m = core.Tensor.causal_mask(3, 5, 1).tolist()
for i in range(3):
    for j in range(5):
        assert (m[i * 5 + j] == 0.0) == (j <= 1 + i), (i, j, m[i * 5 + j])
assert core.Tensor.causal_mask(4, 4).softmax(1).tolist()[0:4] == [1.0, 0.0, 0.0, 0.0]
print("causal_mask(S, T, offset) allows exactly j <= offset + i: OK")

# causal_softmax: == softmax(scores + mask) with rows laid out [group, S]; masked entries exactly 0
G_, S_, T_, off = 3, 4, 9, 5
sc = [rng.uniform(-4, 4) for _ in range(2 * G_ * S_ * T_)]
SC = core.from_flat(sc, [2, G_ * S_, T_], requires_grad=True)
cs = SC.causal_softmax(S_, off)
want = []
for b in range(2):
    for r in range(G_ * S_):
        s_i = r % S_
        row = [sc[(b * G_ * S_ + r) * T_ + j] if j <= off + s_i else -1e30 for j in range(T_)]
        m = max(row)
        e = [math.exp(v - m) for v in row]
        z = sum(e)
        want.extend(v / z for v in e)
close(cs.tolist(), want, 1e-6, "causal_softmax forward == softmax(scores + causal mask) per query position")
got = cs.tolist()
for b in range(2):
    for r in range(G_ * S_):
        for j in range(off + (r % S_) + 1, T_):
            assert got[(b * G_ * S_ + r) * T_ + j] == 0.0
print("causal_softmax masked entries are exactly 0: OK")
cv = [rng.gauss(0, 1) for _ in range(len(sc))]
cs.mul(core.from_flat(cv, [2, G_ * S_, T_])).sum().backward()
f_cs = lambda z: z.causal_softmax(S_, off).mul(core.from_flat(cv, [2, G_ * S_, T_]))
close(SC.grad.tolist(), central_diff(f_cs, sc, [2, G_ * S_, T_]), 3e-3, "causal_softmax backward vs central diff")
core.from_flat([0.0] * 6, [1, 6]).causal_softmax(1, 0)
for bad in (lambda: core.from_flat([0.0] * 10, [5, 2]).causal_softmax(2, 0), lambda: core.from_flat([0.0] * 4, [2, 2]).causal_softmax(1, -1)):
    try:
        bad()
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad causal_softmax input accepted")

# token_nll: logsumexp(row) - row[target], including rows with huge logits
rows_ = [[rng.uniform(-5, 5) for _ in range(7)] for _ in range(4)] + [[900.0, 899.0, -900.0, 0.0, 1.0, 2.0, 3.0]]
tg = [3, 0, 6, 2, 1]
nll = core.Tensor.token_nll(core.from_flat([v for r in rows_ for v in r], [5, 7]), tg).tolist()
for r, t, got in zip(rows_, tg, nll):
    m = max(r)
    want = math.log(sum(math.exp(v - m) for v in r)) + m - r[t]
    assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (got, want)
for bad in (lambda: core.Tensor.token_nll(core.from_flat([0.0] * 6, [2, 3]), [0, 3]),
            lambda: core.Tensor.token_nll(core.from_flat([0.0] * 6, [2, 3]), [0])):
    try:
        bad()
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad token_nll input accepted")
print("token_nll matches logsumexp - logit[target] (stable for logits of +-900), rejects bad targets: OK")

# ---------------------------------------------------------------------
# fused decode attention == the unfused chain of ops, and == a from-scratch loop
# ---------------------------------------------------------------------

def attn_reference(qkv, kc, vc, nh, nkv, hd, pos, S, cos, sin, scale, qn=None, kn=None, eps=1e-6):
    """Pure-Python: per (head, query position) rms-norm, rotate-half rope, causal softmax over the cache."""
    g, h2 = nh // nkv, hd // 2
    width = (nh + 2 * nkv) * hd
    def head(vec, norm):
        if norm is not None:
            inv = 1.0 / math.sqrt(sum(v * v for v in vec) / hd + eps)
            vec = [v * inv * w for v, w in zip(vec, norm)]
        return vec
    def rot(vec, p):
        return ([vec[j] * cos[p][j] - vec[j + h2] * sin[p][j] for j in range(h2)] +
                [vec[j + h2] * cos[p][j] + vec[j] * sin[p][j] for j in range(h2)])
    ks, vs = [dict() for _ in range(nkv)], [dict() for _ in range(nkv)]   # new rows by absolute position
    for sidx in range(S):
        row = qkv[sidx * width:(sidx + 1) * width]
        for kv in range(nkv):
            ks[kv][pos + sidx] = rot(head(row[(nh + kv) * hd:(nh + kv + 1) * hd], kn), pos + sidx)
            vs[kv][pos + sidx] = row[(nh + nkv + kv) * hd:(nh + nkv + kv + 1) * hd]
    out = []
    for sidx in range(S):
        row = qkv[sidx * width:(sidx + 1) * width]
        for hh in range(nh):
            kv = hh // g
            q = [v * scale for v in rot(head(row[hh * hd:(hh + 1) * hd], qn), pos + sidx)]
            keys = [kc[kv][j] if j < pos else ks[kv][j] for j in range(pos + sidx + 1)]
            vals = [vc[kv][j] if j < pos else vs[kv][j] for j in range(pos + sidx + 1)]
            sc = [sum(a * b for a, b in zip(q, k)) for k in keys]
            m = max(sc)
            e = [math.exp(v - m) for v in sc]
            z = sum(e)
            out.extend(sum(e[j] * vals[j][d] for j in range(len(e))) / z for d in range(hd))
    return out

for nh, nkv, hd, pos, S, use_norm in [(4, 2, 8, 5, 1, False), (4, 2, 8, 5, 3, True), (6, 1, 16, 0, 2, False), (4, 4, 8, 9, 1, True),
                                      (4, 2, 64, 37, 1, False), (4, 2, 64, 3, 4, True), (2, 1, 128, 50, 2, True), (2, 2, 96, 17, 1, False)]:
    ML = 80
    base = rng.uniform(0.3, 1.0)
    inv_f = [10000.0 ** (-2.0 * j / hd) for j in range(hd // 2)]
    cs = [[math.cos(p * f) for f in inv_f] for p in range(ML)]
    sn = [[math.sin(p * f) for f in inv_f] for p in range(ML)]
    scale = hd ** -0.5
    flat = lambda tab, k=1.0: core.from_flat([v * k for r in tab for v in r], [ML, hd // 2])
    qkv_v = [rng.gauss(0, 1) for _ in range(S * (nh + 2 * nkv) * hd)]
    kc_v = [[[rng.gauss(0, 1) for _ in range(hd)] for _ in range(pos)] for _ in range(nkv)]
    vc_v = [[[rng.gauss(0, 1) for _ in range(hd)] for _ in range(pos)] for _ in range(nkv)]
    def make_cache(rows):
        data = []
        for kv in range(nkv):
            for j in range(ML):
                data.extend(rows[kv][j] if j < pos else [0.0] * hd)
        return core.from_flat(data, [1, nkv, ML, hd])
    qn_v = [rng.uniform(0.5, 1.5) for _ in range(hd)] if use_norm else None
    kn_v = [rng.uniform(0.5, 1.5) for _ in range(hd)] if use_norm else None
    qkv_t = core.from_flat(qkv_v, [1, S, (nh + 2 * nkv) * hd])
    kcache, vcache = make_cache(kc_v), make_cache(vc_v)
    got = core.decode_attention(qkv_t, kcache, vcache, flat(cs, scale), flat(sn, scale), flat(cs), flat(sn), nh, nkv, hd, pos,
                                core.from_flat(qn_v, [hd]) if use_norm else None, core.from_flat(kn_v, [hd]) if use_norm else None, 1e-6)
    assert list(got.shape) == [1, S, nh * hd]
    want = attn_reference(qkv_v, kc_v, vc_v, nh, nkv, hd, pos, S, cs, sn, scale, qn_v, kn_v)
    close(got.tolist(), want, 2e-5, f"decode_attention nh={nh} nkv={nkv} hd={hd} pos={pos} S={S} norm={use_norm} vs from-scratch loop")
    # the caches now hold the new (rotated k, raw v) rows at pos..pos+S-1 and the old rows are untouched
    kflat = kcache.tolist()
    for kv in range(nkv):
        for sidx in range(S):
            row = qkv_v[sidx * (nh + 2 * nkv) * hd:(sidx + 1) * (nh + 2 * nkv) * hd]
            kraw = row[(nh + kv) * hd:(nh + kv + 1) * hd]
            if use_norm:
                inv = 1.0 / math.sqrt(sum(v * v for v in kraw) / hd + 1e-6)
                kraw = [v * inv * w for v, w in zip(kraw, kn_v)]
            h2 = hd // 2
            p = pos + sidx
            rk = ([kraw[j] * cs[p][j] - kraw[j + h2] * sn[p][j] for j in range(h2)] +
                  [kraw[j + h2] * cs[p][j] + kraw[j] * sn[p][j] for j in range(h2)])
            base_i = (kv * ML + p) * hd
            assert max(abs(a - b) for a, b in zip(kflat[base_i:base_i + hd], rk)) < 2e-6
            vraw = row[(nh + nkv + kv) * hd:(nh + nkv + kv + 1) * hd]
            assert vcache.tolist()[base_i:base_i + hd] == core.from_flat(vraw, [hd]).tolist()   # float32-rounded copy
        for j in range(pos):
            assert kflat[(kv * ML + j) * hd:(kv * ML + j + 1) * hd] == core.from_flat(kc_v[kv][j], [hd]).tolist()
print("decode_attention writes exactly the new cache rows and leaves older rows alone: OK")

tab = core.from_flat([1.0] * 8, [8, 1])
cz = lambda: core.zeros([1, 1, 4, 2])
for bad, frag in [(lambda: core.decode_attention(core.zeros([1, 1, 5]), cz(), cz(), tab, tab, tab, tab, 1, 1, 2, 0), "qkv"),
                  (lambda: core.decode_attention(core.zeros([1, 1, 6]), cz(), cz(), tab, tab, tab, tab, 1, 1, 2, 4), "exceed"),
                  (lambda: core.decode_attention(core.zeros([1, 1, 6]), cz(), cz(), tab, tab, tab, tab, 1, 1, 2, 0, core.zeros([2]), None), "norm")]:
    try:
        bad()
    except RuntimeError as e:
        assert frag in str(e), e
    else:
        raise AssertionError("bad decode_attention input accepted")
print("decode_attention rejects bad shapes and positions past the cache: OK")

print("\nLlama building-block ops test passed.")
