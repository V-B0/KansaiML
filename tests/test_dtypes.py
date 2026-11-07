"""Tensor dtypes beyond float32: float16, bfloat16, float64, fp8 (E4M3FN,
E5M2), int8/uint8/int32/int64.

What is checked, and against what -- deliberately NOT against the
implementation's own conversion routines:

* DECODE correctness, exhaustively: every one of the 65,536 float16 bit
  patterns against Python's struct 'e' (an independent IEEE-754 binary16
  implementation); every bfloat16 pattern against the definition (the
  high 16 bits of a float32); every one of the 256 codes of each fp8
  format against a from-the-spec re-derivation in this file plus
  known landmark values (448, 2^-9, 57344, ...).
* ENCODE correctness by BRUTE FORCE: for random inputs (plus ties,
  overflow boundaries, subnormals, +-0, +-inf, NaN), the encoded value
  must be the NEAREST representable value of the format, ties to even --
  computed here by searching all the format's decoded values, so a bug
  that is consistent between the encoder and decoder still gets caught.
* Integer casts: truncation toward zero, saturation, NaN -> 0.
* Data movement (reshape / transpose / slice / cat / index_select) on
  every dtype, against the float32 path as the oracle; and the rewritten
  transpose kernel against an independent nested-loop reference for
  every axis pair of a 4D tensor.
* The dispatch rules: float16 + float16 stays float16, float16 + float32
  promotes to float32, float16 + bfloat16 promotes to float32; float64 and
  integer ARITHMETIC raises a clear error (storage/conversion only);
  data_ptr()-style float32-only access refuses other dtypes loudly.
* Autograd through the low-precision path: a bfloat16 parameter used via
  .to(float32) receives a bfloat16 gradient equal to the float32
  gradient rounded once.
* Byte-level round trips (tobytes / from_bytes) and size validation.
"""

import array
import bisect
import math
import os
import random
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from kansai import _core as core

rng = random.Random(12345)


def u16_tensor(patterns, dtype):
    return core.from_bytes(array.array("H", patterns).tobytes(), dtype, [len(patterns)])


def u8_tensor(patterns, dtype):
    return core.from_bytes(bytes(patterns), dtype, [len(patterns)])


def same(a, b):
    """Exact equality treating NaN == NaN and distinguishing -0.0 from +0.0."""
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


# ---------------------------------------------------------------------
# 1. Exhaustive decode checks
# ---------------------------------------------------------------------

f16_decoded = u16_tensor(list(range(65536)), "float16").to("float32").tolist()
for bits in range(65536):
    expect = struct.unpack("<e", struct.pack("<H", bits))[0]
    assert same(f16_decoded[bits], expect), f"float16 decode of 0x{bits:04x}: {f16_decoded[bits]} vs {expect}"
print("float16 decode matches struct 'e' for all 65536 patterns: OK")

bf16_decoded = u16_tensor(list(range(65536)), "bfloat16").to("float32").tolist()
for bits in range(65536):
    expect = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
    assert same(bf16_decoded[bits], expect), f"bfloat16 decode of 0x{bits:04x}"
print("bfloat16 decode matches the definition for all 65536 patterns: OK")


def ref_e4m3(code):
    s, e, m = code >> 7, (code >> 3) & 15, code & 7
    if e == 15 and m == 7:
        return float("nan")
    v = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -v if s else v


def ref_e5m2(code):
    s, e, m = code >> 7, (code >> 2) & 31, code & 3
    if e == 31:
        v = float("inf") if m == 0 else float("nan")
    elif e == 0:
        v = m * 2.0 ** -16
    else:
        v = (1 + m / 4) * 2.0 ** (e - 15)
    return -v if s else v


e4m3_decoded = u8_tensor(list(range(256)), "float8_e4m3").to("float32").tolist()
e5m2_decoded = u8_tensor(list(range(256)), "float8_e5m2").to("float32").tolist()
for code in range(256):
    assert same(e4m3_decoded[code], ref_e4m3(code)), f"e4m3 decode of 0x{code:02x}"
    assert same(e5m2_decoded[code], ref_e5m2(code)), f"e5m2 decode of 0x{code:02x}"
assert e4m3_decoded[0x7E] == 448.0 and e4m3_decoded[0x01] == 2.0 ** -9 and e4m3_decoded[0x08] == 2.0 ** -6
assert e5m2_decoded[0x7B] == 57344.0 and e5m2_decoded[0x01] == 2.0 ** -16 and math.isinf(e5m2_decoded[0x7C])
print("fp8 E4M3FN / E5M2 decode matches the spec for all 256 codes each, landmarks 448 / 57344 / 2^-9 / 2^-16: OK")


# ---------------------------------------------------------------------
# 2. Encode = nearest representable value, ties to even (brute force)
# ---------------------------------------------------------------------

def build_nearest(decoded_by_code, is_special):
    """encode(x) -> code of the nearest FINITE representable value (ties to
    the even code), using only the decoded value table. Inputs beyond the
    largest finite value clamp to it -- callers decide separately whether
    the format under test saturates there or overflows to inf."""
    by_value = {}
    for code, v in enumerate(decoded_by_code):
        if not is_special(v):
            by_value.setdefault(v, []).append(code)
    values = sorted(by_value)
    max_finite, min_finite = values[-1], values[0]

    def code_of(v):
        return min(by_value[v])  # +0.0 / -0.0 share a value; zero is handled by the caller

    def encode(x):
        if x >= max_finite:
            return code_of(max_finite)
        if x <= min_finite:
            return code_of(min_finite)
        i = bisect.bisect_left(values, x)
        lo_v, hi_v = values[i - 1], values[i]
        if x == hi_v:
            return code_of(hi_v)
        mid = (lo_v + hi_v) / 2
        if x < mid:
            return code_of(lo_v)
        if x > mid:
            return code_of(hi_v)
        lo_c, hi_c = code_of(lo_v), code_of(hi_v)
        return lo_c if (lo_c & 1) == 0 else hi_c

    return encode, max_finite


def check_encode(name, dtype, decoded, special, samples, overflow_to_inf_at=None):
    """overflow_to_inf_at: for IEEE-overflowing formats (float16, bfloat16)
    the magnitude at which the format returns inf instead of clamping; the
    brute-force comparison skips those inputs (checked separately below).
    fp8 formats saturate, so every sample is compared."""
    enc, max_finite = build_nearest(decoded, special)
    t = core.from_flat(samples, [len(samples)]).to(dtype)
    got_codes = list(t.tobytes()) if dtype.startswith("float8") else list(array.array("H", t.tobytes()))
    checked = 0
    for x, g in zip(samples, got_codes):
        if math.isnan(x) or math.isinf(x) or x == 0:
            continue
        if overflow_to_inf_at is not None and abs(x) >= overflow_to_inf_at:
            continue
        expect_code = enc(x)
        checked += 1
        if g != expect_code and not (decoded[g] == 0.0 and decoded[expect_code] == 0.0):
            raise AssertionError(f"{name}: encode({x!r}) -> 0x{g:x} (={decoded[g]!r}), "
                                 f"expected 0x{expect_code:x} (={decoded[expect_code]!r})")
    print(f"{name} encode == nearest representable (ties to even) on {checked} samples: OK")


def random_floats(n, lo_exp, hi_exp):
    out = []
    for _ in range(n):
        out.append(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.0) * 2.0 ** rng.randint(lo_exp, hi_exp))
    return out


def tie_points(decoded, special):
    vals = sorted(set(v for v in decoded if not special(v) and v >= 0))
    ties = []
    for a, b in zip(vals, vals[1:]):
        ties.append((a + b) / 2)
        ties.append(-(a + b) / 2)
    return ties


f16_vals = [v for v in f16_decoded]
bf16_vals = [v for v in bf16_decoded]
is_special = lambda v: math.isnan(v) or math.isinf(v)

# float16: normal range, subnormal range, overflow boundary
samples = random_floats(20000, -26, 15) + [65504.0, 65519.9, 65520.0, 65536.0, -65520.0, 1e-8, 2.0 ** -25, 2.0 ** -24,
                                            3 * 2.0 ** -25, 2.0 ** -14, 2.0 ** -15]
# exact float32 ties (midpoints between adjacent half values that float32 can hold exactly)
samples += [x for x in tie_points(f16_vals, is_special) if abs(x) < 70000]
check_encode("float16", "float16", f16_vals, is_special,
             [float(struct.unpack("<f", struct.pack("<f", x))[0]) for x in samples], overflow_to_inf_at=65520.0)
ov = core.from_flat([65504.0, 65519.9, 65520.0, 1e30, -65520.0, -70000.0], [6]).to("float16").tolist()
assert ov[0] == 65504.0 and ov[1] == 65504.0 and ov[2] == float("inf") and ov[3] == float("inf") \
    and ov[4] == float("-inf") and ov[5] == float("-inf"), ov
print("float16 overflow: <65520 rounds to 65504, >=65520 -> inf (IEEE): OK")

samples = random_floats(20000, -126, 127) + [3.3895313892515355e38, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8]
samples += [x for x in tie_points(bf16_vals, is_special) if abs(x) < 3e38]
check_encode("bfloat16", "bfloat16", bf16_vals, is_special,
             [float(struct.unpack("<f", struct.pack("<f", x))[0]) for x in samples], overflow_to_inf_at=3.3961775e38)
ov = core.from_flat([3.3895313892515355e38, 3.4028234663852886e38, -3.4028234663852886e38], [3]).to("bfloat16").tolist()
assert ov[0] == 3.3895313892515355e38 and ov[1] == float("inf") and ov[2] == float("-inf"), ov
print("bfloat16 overflow: float32's max rounds to inf (IEEE): OK")

e4_special = lambda v: math.isnan(v)
samples = random_floats(20000, -12, 9) + [447.9, 448.0, 449.0, 464.0, 480.0, 1000.0, 2.0 ** -10, 2.0 ** -9 * 1.5]
samples += tie_points(e4m3_decoded, e4_special)
check_encode("float8_e4m3", "float8_e4m3", e4m3_decoded, e4_special, [float(struct.unpack("<f", struct.pack("<f", x))[0]) for x in samples])

e5_special = lambda v: math.isnan(v) or math.isinf(v)
samples = random_floats(20000, -19, 16) + [57344.0, 60000.0, 61439.0, 61440.0, 1e6, 2.0 ** -17, 2.0 ** -16 * 1.5]
samples += [x for x in tie_points(e5m2_decoded, e5_special) if abs(x) < 70000]
check_encode("float8_e5m2", "float8_e5m2", e5m2_decoded, e5_special, [float(struct.unpack("<f", struct.pack("<f", x))[0]) for x in samples])

# specials: NaN stays NaN, +-inf, +-0 keep their sign
specials = core.from_flat([float("nan"), float("inf"), float("-inf"), 0.0, -0.0], [5])
for dt in ["float16", "bfloat16", "float8_e5m2"]:
    r = specials.to(dt).to("float32").tolist()
    assert math.isnan(r[0]) and r[1] == float("inf") and r[2] == float("-inf"), dt
    assert same(r[3], 0.0) and same(r[4], -0.0), f"{dt}: signed zero lost"
r = specials.to("float8_e4m3").to("float32").tolist()
assert math.isnan(r[0]) and r[1] == 448.0 and r[2] == -448.0, "e4m3 has no inf: inf saturates, NaN stays NaN"
print("NaN / inf / signed-zero handling in every float dtype: OK")

# ---------------------------------------------------------------------
# 3. Integer casts, float64, int64
# ---------------------------------------------------------------------

src = core.from_flat([1.9, -1.9, 127.5, 300.0, -300.0, float("nan"), 0.4999], [7])
assert src.to("int8").tolist() == [1, -1, 127, 127, -128, 0, 0], src.to("int8").tolist()
assert src.to("uint8").tolist() == [1, 0, 127, 255, 0, 0, 0], src.to("uint8").tolist()
assert src.to("int32").tolist() == [1, -1, 127, 300, -300, 0, 0]
big = core.from_bytes(struct.pack("<qq", 2 ** 62 + 1, -(2 ** 62) - 3), "int64", [2])
assert big.tolist() == [2 ** 62 + 1, -(2 ** 62) - 3], "int64 must round-trip exactly through tolist()"
assert big.tobytes() == struct.pack("<qq", 2 ** 62 + 1, -(2 ** 62) - 3)
d = core.from_bytes(struct.pack("<dd", 0.1, 1e-300), "float64", [2])
assert d.tolist() == [0.1, 1e-300], "float64 values must survive exactly"
assert d.to("float32").to("float64").tolist()[0] != 0.1, "float32 round-trip loses double precision (as it must)"
print("integer casts truncate + saturate, int64 / float64 round-trip exactly: OK")

# ---------------------------------------------------------------------
# 4. Data movement on every dtype vs. the float32 oracle
# ---------------------------------------------------------------------

DTYPES = ["float16", "bfloat16", "float64", "float8_e4m3", "float8_e5m2", "int8", "uint8", "int32", "int64"]
vals = [float(rng.randint(0, 7)) for _ in range(2 * 3 * 4 * 5)]  # small integers: exact in EVERY dtype
base32 = core.from_flat(vals, [2, 3, 4, 5])
for dt in DTYPES:
    t = base32.to(dt)
    assert t.to("float32").tolist() == vals, f"{dt}: small integers must round-trip exactly"
    for label, fn in [
        ("reshape", lambda x: x.reshape([6, 20])),
        ("transpose(0,3)", lambda x: x.transpose(0, 3)),
        ("transpose(1,2)", lambda x: x.transpose(1, 2)),
        ("slice", lambda x: x.slice(2, 1, 3)),
        ("index_select", lambda x: x.index_select(1, [2, 0, 2])),
        ("cat", lambda x: core.cat([x, x.slice(1, 0, 2)], 1)),
    ]:
        got = fn(t)
        want = fn(base32)
        assert got.dtype == t.dtype, f"{dt} {label}: dtype must be preserved, got {got.dtype}"
        assert list(got.shape) == list(want.shape), f"{dt} {label}: shape"
        assert got.to("float32").tolist() == want.tolist(), f"{dt} {label}: values differ from the float32 oracle"
print(f"reshape / transpose / slice / index_select / cat preserve dtype and values on {len(DTYPES)} dtypes: OK")


def naive_transpose(flat, shape, d0, d1):
    nd = len(shape)
    out_shape = list(shape)
    out_shape[d0], out_shape[d1] = out_shape[d1], out_shape[d0]

    def strides(sh):
        st = [1] * nd
        for i in range(nd - 2, -1, -1):
            st[i] = st[i + 1] * sh[i + 1]
        return st

    si, so = strides(shape), strides(out_shape)
    out = [0.0] * len(flat)
    n = len(flat)
    for idx in range(n):
        rem, coord = idx, []
        for d in range(nd):
            coord.append(rem // si[d])
            rem %= si[d]
        coord[d0], coord[d1] = coord[d1], coord[d0]
        out[sum(c * s for c, s in zip(coord, so))] = flat[idx]
    return out, out_shape


shape4 = [3, 2, 4, 5]
flat4 = [float(i) for i in range(3 * 2 * 4 * 5)]
t4 = core.from_flat(flat4, shape4)
for d0 in range(4):
    for d1 in range(4):
        if d0 == d1:
            continue
        want, want_shape = naive_transpose(flat4, shape4, d0, d1)
        got = t4.transpose(d0, d1)
        assert list(got.shape) == want_shape and got.tolist() == want, f"transpose({d0},{d1}) vs naive reference"
print("rewritten transpose kernel matches a nested-loop reference for every axis pair of a 4D tensor: OK")

# ---------------------------------------------------------------------
# 5. Dispatch rules
# ---------------------------------------------------------------------

a16 = core.from_flat([1.0, 2.0, 3.0], [3]).to("float16")
b16 = core.from_flat([0.5, 0.25, 0.125], [3]).to("float16")
r = a16.add(b16)
assert r.dtype == core.DType.float16 and r.tolist() == [1.5, 2.25, 3.125], (r.dtype, r.tolist())
assert a16.add(b16.to("float32")).dtype == core.DType.float32, "float16 + float32 -> float32"
assert a16.add(b16.to("bfloat16")).dtype == core.DType.float32, "float16 + bfloat16 -> float32"
assert a16.mul(b16).sum().dtype == core.DType.float16
assert core.promote_types("float16", "float32") == core.DType.float32
assert core.promote_types("int8", "float16") == core.DType.float16
# a value that float16 rounds: 2049 is not representable (ulp is 2 above 2048)
big16 = core.from_flat([2048.0], [1]).to("float16").add(core.from_flat([1.0], [1]).to("float16"))
assert big16.tolist() == [2048.0], "1 is below float16's ulp at 2048: the sum must round (to even) back to 2048"

for bad, why in [(lambda: core.zeros([2], dtype="float64").exp(), "float64"),
                 (lambda: core.zeros([2], dtype="int32").add(core.zeros([2], dtype="int32")), "int32"),
                 (lambda: core.zeros([2], dtype="float64").add(core.zeros([2])), "float64")]:
    try:
        bad()
    except RuntimeError as e:
        assert "float32" in str(e), f"{why}: error message should tell the user how to proceed: {e}"
    else:
        raise AssertionError(f"{why} arithmetic should raise, not silently compute in float32")
print("float16/bfloat16 promote through float32; float64 / integer arithmetic raises a clear error: OK")

# the float32-only raw access guard is real: a kernel can never see half-precision bytes as floats
try:
    core.matmul_nt(core.zeros([2, 2], dtype="float16"), core.zeros([2, 2]))
except RuntimeError as e:
    assert "float32" in str(e)
else:
    raise AssertionError("a float32-only kernel accepted a float16 tensor")
print("float32-only kernels refuse non-float32 tensors instead of reinterpreting bytes: OK")

# matmul with a low-precision operand
x = core.from_flat([1.0, 2.0, 3.0, 4.0], [2, 2])
w = core.from_flat([0.5, -1.0, 2.0, 0.25], [2, 2]).to("bfloat16")
want = x.matmul(w.to("float32")).tolist()
got = x.matmul(w)
assert got.dtype == core.DType.float32 and got.tolist() == want
print("float32 @ bfloat16 matmul computes in float32: OK")

# ---------------------------------------------------------------------
# 6. Autograd through the low-precision path
# ---------------------------------------------------------------------

w16 = core.from_flat([0.3, -1.7, 2.2, 0.9], [4]).to("bfloat16")
w16._set_requires_grad(True)
xs = core.from_flat([1.1, 2.3, -0.7, 4.0], [4])
loss = w16.to("float32").mul(xs).sum()
loss.backward()
g = w16.grad
assert g is not None and g.dtype == core.DType.bfloat16, "gradient must come back in the parameter's own dtype"
assert g.tolist() == xs.to("bfloat16").tolist(), "d(sum(w*x))/dw = x, rounded once to bfloat16"
print("bfloat16 parameter: gradient is bfloat16 and equals the float32 gradient rounded once: OK")

a = core.from_flat([[1.0, 2.0, 3.0, 4.0][i] for i in range(4)], [2, 2]).to("float16")
a._set_requires_grad(True)
bb = core.from_flat([0.5, 1.5, -2.0, 1.0], [2, 2]).to("float16")
out = a.matmul(bb).sum()
out.backward()
ga = a.grad
assert ga.dtype == core.DType.float16
# d/da sum(a @ b) = ones @ b^T -> row sums of b broadcast: [b00+b01, b10+b11] for every row
assert ga.tolist() == [2.0, -1.0, 2.0, -1.0], ga.tolist()
print("float16 matmul backward returns a float16 gradient with the right values: OK")

# ---------------------------------------------------------------------
# 7. In-place update of a low-precision parameter, byte round trips
# ---------------------------------------------------------------------

p = core.from_flat([1.0, 2.0, 3.0], [3]).to("bfloat16")
p.add_(core.from_flat([0.5, 0.5, 0.5], [3]), -1.0)
assert p.tolist() == [0.5, 1.5, 2.5]
p2 = core.from_flat([256.0], [1]).to("bfloat16")
p2.add_(core.from_flat([1.0], [1]), 1.0)   # bfloat16 ulp at 256 is 2: the +1 is lost (tie to even)
assert p2.tolist() == [256.0]
print("add_ on bfloat16 parameters rounds once per element (and loses sub-ulp updates, as documented): OK")

for dt in DTYPES + ["float32"]:
    t = base32.to(dt)
    back = core.from_bytes(t.tobytes(), dt, [2, 3, 4, 5])
    assert back.tobytes() == t.tobytes() and back.dtype == t.dtype
    assert len(t.tobytes()) == t.nbytes == 120 * core.dtype_size(dt)
try:
    core.from_bytes(b"\x00" * 7, "float16", [4])
except RuntimeError as e:
    assert "needs 8" in str(e)
else:
    raise AssertionError("from_bytes accepted a wrongly-sized buffer")
print("tobytes / from_bytes round-trip every dtype; wrong buffer sizes are rejected: OK")

print("\nTensor dtype test passed.")
