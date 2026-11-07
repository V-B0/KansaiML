"""Element-wise numpy reference for the GGUF K-quant formats (shared by test_kquant.py and test_gguf.py):
written from the format definition with per-element index arithmetic, independent of the C++ kernels."""

import numpy as np

rng = np.random.default_rng(11)


BLOCK = {"gguf_q2_k": 84, "gguf_q3_k": 110, "gguf_q4_k": 144, "gguf_q5_k": 176, "gguf_q6_k": 210}
F16_FIELDS = {"gguf_q2_k": [80, 82], "gguf_q3_k": [108], "gguf_q4_k": [0, 2], "gguf_q5_k": [0, 2], "gguf_q6_k": [208]}


def random_blocks(fmt, rows, nb):
    b = BLOCK[fmt]
    raw = rng.integers(0, 256, size=(rows, nb, b), dtype=np.uint8)
    for off in F16_FIELDS[fmt]:   # sane float16 super-scales
        raw[:, :, off:off + 2] = (rng.uniform(0.001, 0.05, size=(rows, nb)).astype(np.float16)
                                  .view(np.uint8).reshape(rows, nb, 2))
    return raw


def f16(raw, off):
    return raw[..., off:off + 2].copy().view(np.float16).astype(np.float64)[..., 0]


def scale_min_k4(sc12):
    """8 (scale, min) pairs from the 12 packed bytes, element-wise from the definition."""
    s = np.zeros(sc12.shape[:-1] + (8,), np.int64)
    m = np.zeros_like(s)
    b = sc12.astype(np.int64)
    for j in range(8):
        if j < 4:
            s[..., j] = b[..., j] & 63
            m[..., j] = b[..., j + 4] & 63
        else:
            s[..., j] = (b[..., j + 4] & 15) | ((b[..., j - 4] >> 6) << 4)
            m[..., j] = (b[..., j + 4] >> 4) | ((b[..., j] >> 6) << 4)
    return s, m


def ref_dequant(fmt, raw):
    rows, nb, _ = raw.shape
    out = np.zeros((rows, nb, 256), np.float64)
    e = np.arange(256)
    if fmt in ("gguf_q4_k", "gguf_q5_k"):
        d, dmin = f16(raw, 0), f16(raw, 2)
        sc, mn = scale_min_k4(raw[..., 4:16])
        qs_off = 16 if fmt == "gguf_q4_k" else 48
        chunk, within = e // 64, e % 64
        half, l = within // 32, within % 32
        byte = raw[..., qs_off + chunk * 32 + l].astype(np.int64)
        q = np.where(half == 0, byte & 15, byte >> 4)
        if fmt == "gguf_q5_k":
            qh = raw[..., 16 + l].astype(np.int64)
            q = q + (((qh >> (2 * chunk + half)) & 1) << 4)
        sub = 2 * chunk + half
        out = d[..., None] * np.take_along_axis(sc, np.broadcast_to(sub, sc.shape[:-1] + (256,)), -1) * q \
            - dmin[..., None] * np.take_along_axis(mn, np.broadcast_to(sub, mn.shape[:-1] + (256,)), -1)
    elif fmt == "gguf_q6_k":
        d = f16(raw, 208)
        sc = raw[..., 192:208].copy().view(np.int8).astype(np.int64)
        half, r = e // 128, e % 128
        quad, l = r // 32, r % 32
        ql_idx = half * 64 + np.where(quad % 2 == 0, l, 32 + l)
        qlb = raw[..., ql_idx].astype(np.int64)
        low = np.where(quad < 2, qlb & 15, qlb >> 4)
        qhb = raw[..., 128 + half * 32 + l].astype(np.int64)
        high = (qhb >> (2 * quad)) & 3
        q = (low | (high << 4)) - 32
        sidx = half * 8 + l // 16 + 2 * quad
        out = d[..., None] * np.take_along_axis(sc, np.broadcast_to(sidx, sc.shape[:-1] + (256,)), -1) * q
    elif fmt == "gguf_q2_k":
        d, dmin = f16(raw, 80), f16(raw, 82)
        sc = raw[..., 0:16].astype(np.int64)
        half, r = e // 128, e % 128
        shift, l = r // 32, r % 32
        q = (raw[..., 16 + half * 32 + l].astype(np.int64) >> (2 * shift)) & 3
        s = np.take_along_axis(sc, np.broadcast_to(e // 16, sc.shape[:-1] + (256,)), -1)
        out = d[..., None] * (s & 15) * q - dmin[..., None] * (s >> 4)
    elif fmt == "gguf_q3_k":
        d = f16(raw, 108)
        b = raw[..., 96:108].astype(np.int64)
        sc = np.zeros(raw.shape[:2] + (16,), np.int64)
        for j in range(4):
            sc[..., j] = (b[..., j] & 15) | (((b[..., 8 + j] >> 0) & 3) << 4)
            sc[..., 4 + j] = (b[..., 4 + j] & 15) | (((b[..., 8 + j] >> 2) & 3) << 4)
            sc[..., 8 + j] = (b[..., j] >> 4) | (((b[..., 8 + j] >> 4) & 3) << 4)
            sc[..., 12 + j] = (b[..., 4 + j] >> 4) | (((b[..., 8 + j] >> 6) & 3) << 4)
        sc -= 32
        half, r = e // 128, e % 128
        j, l32 = r // 32, r % 32
        qs = raw[..., 32 + half * 32 + l32].astype(np.int64)
        q2 = (qs >> (2 * j)) & 3
        hm = (raw[..., l32].astype(np.int64) >> (half * 4 + j)) & 1
        sidx = half * 8 + 2 * j + l32 // 16
        out = d[..., None] * np.take_along_axis(sc, np.broadcast_to(sidx, sc.shape[:-1] + (256,)), -1) * (q2 - 4 * (1 - hm))
    else:
        raise ValueError(f"ref_dequant: no reference for {fmt}")
    return out.reshape(rows, nb * 256)


