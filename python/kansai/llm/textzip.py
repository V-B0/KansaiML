"""Text compression with a language model: each token is coded with the probability the model gave it.

`encode(model, ids)` runs the model one token at a time and codes each token with an arithmetic coder, using that
step's distribution turned into integer frequencies; `decode(model, data)` runs the same steps and reads the tokens
back. It works only if the decoder's model gives the same bits the encoder's gave at every step, which Kansai does on
the same kind of machine (whether different machines agree is KANSAI_PROTOCOL.md's VC1, bar B). The encoder runs one
token at a time, exactly as the decoder must: a one-call prefill of the text would compute other bits (Kansai's
kernels aren't batch-invariant), and decoding would fail.

The coder is Witten, Neal and Cleary's 32-bit arithmetic coder, in exact integer arithmetic. Frequencies come from the float32 logits: softmax in
float64, scaled to 2^24 - vocab, floored, plus 1 for every token, so every token stays codable.
"""

import struct

import numpy as np

TOTAL_BITS = 24
_FULL, _HALF, _QUARTER = (1 << 32) - 1, 1 << 31, 1 << 30


def _freqs(logits):
    z = np.frombuffer(logits.tobytes(), np.float32).astype(np.float64)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    f = np.floor(p * ((1 << TOTAL_BITS) - len(p))).astype(np.int64) + 1
    return f, np.concatenate([[0], np.cumsum(f)])


class _Encoder:
    """Witten, Neal and Cleary's arithmetic coder, 32-bit, with pending bits for the middle-half case."""

    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, _FULL, 0, []

    def _emit(self, bit):
        self.bits.append(bit)
        self.bits.extend([1 - bit] * self.pending)
        self.pending = 0

    def code(self, cum_lo, cum_hi, total):
        rng = self.high - self.low + 1
        self.high = self.low + rng * cum_hi // total - 1
        self.low = self.low + rng * cum_lo // total
        while True:
            if self.high < _HALF:
                self._emit(0)
            elif self.low >= _HALF:
                self._emit(1)
                self.low -= _HALF; self.high -= _HALF
            elif self.low >= _QUARTER and self.high < 3 * _QUARTER:
                self.pending += 1
                self.low -= _QUARTER; self.high -= _QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < _QUARTER else 1)
        bits = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8))


class _Decoder:
    def __init__(self, data):
        self.bits = [(byte >> (7 - i)) & 1 for byte in data for i in range(8)]
        self.pos, self.low, self.high, self.value = 0, 0, _FULL, 0
        for _ in range(32):
            self.value = 2 * self.value + self._bit()

    def _bit(self):
        b = self.bits[self.pos] if self.pos < len(self.bits) else 0
        self.pos += 1
        return b

    def target(self, total):
        rng = self.high - self.low + 1
        return ((self.value - self.low + 1) * total - 1) // rng

    def consume(self, cum_lo, cum_hi, total):
        rng = self.high - self.low + 1
        self.high = self.low + rng * cum_hi // total - 1
        self.low = self.low + rng * cum_lo // total
        while True:
            if self.high < _HALF:
                pass
            elif self.low >= _HALF:
                self.low -= _HALF; self.high -= _HALF; self.value -= _HALF
            elif self.low >= _QUARTER and self.high < 3 * _QUARTER:
                self.low -= _QUARTER; self.high -= _QUARTER; self.value -= _QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1
            self.value = 2 * self.value + self._bit()


def encode(model, ids, first=None, prefill=False):
    """Bytes coding `ids` (a list of token ids) under `model`. The first token is coded given `first` (a token id the
    decoder also knows, e.g. BOS) or, if None, stored raw. With `prefill`, every token's probabilities come from one
    call over the whole text instead of one call per token: much faster, and decodable only where the model is
    batch-invariant (kansai.use_batch_invariant(), on for the decoder too)."""
    enc = _Encoder()
    cache = model.new_cache(len(ids) + 2)
    head = struct.pack("<II", len(ids), 0xFFFFFFFF if first is None else first)
    if first is None:
        head += struct.pack("<I", ids[0])
        prev, rest = ids[0], ids[1:]
    else:
        prev, rest = first, ids
    if prefill and rest:
        V = model.cfg.vocab_size
        lg = model.forward([prev] + list(rest[:-1]), cache, last_only=False)
        rows = np.frombuffer(lg.tobytes(), np.float32).reshape(len(rest), V)
        for i, t in enumerate(rest):
            f, cum = _freqs(rows[i].copy())
            enc.code(int(cum[t]), int(cum[t + 1]), int(cum[-1]))
        return head + enc.finish()
    for t in rest:
        f, cum = _freqs(model.forward([prev], cache))
        enc.code(int(cum[t]), int(cum[t + 1]), int(cum[-1]))
        prev = t
    return head + enc.finish()


def decode(model, data):
    n, first = struct.unpack_from("<II", data, 0)
    off = 8
    ids = []
    if first == 0xFFFFFFFF:
        ids.append(struct.unpack_from("<I", data, off)[0])
        off += 4
        prev = ids[0]
    else:
        prev = first
    dec = _Decoder(data[off:])
    cache = model.new_cache(n + 2)
    while len(ids) < n:
        f, cum = _freqs(model.forward([prev], cache))
        x = dec.target(int(cum[-1]))
        t = int(np.searchsorted(cum, x, side="right") - 1)
        dec.consume(int(cum[t]), int(cum[t + 1]), int(cum[-1]))
        ids.append(t)
        prev = t
    return ids
