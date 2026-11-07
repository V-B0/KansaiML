"""Experts on machines you don't trust, with the bits of one machine.

Kansai computes an expert the same way wherever it runs (on the same kind of chip; KANSAI_PROTOCOL.md's VC1 bar B),
so two honest servers given the same rows return the same bytes. `CheckedPool` sends every remote expert to two
servers and takes the answer only if both agree byte for byte. When they don't, this process computes that expert
itself from the model file, takes its own answer and knows which server sent something else: that server is dropped,
its experts are computed here from then on, and the evidence is kept (the call, layer and expert, the server, the
SHA-256 of what it sent and of the right answer, and the input rows, so anyone with the file can recompute it).

Agreement can't catch two servers that lie the same way. With `audit` > 0, that share of agreeing answers, chosen by
SHA-256(seed, call, layer, expert) so neither server can know which, is recomputed here as well.

    pool = CheckedPool(model, [(host, port), (host2, port2), (host3, port3)], pair=lambda li, e: (e % 3, (e + 1) % 3))

`pair(layer, expert)` gives the two servers for that expert, or None to compute it here. Servers are kansai.llm.pool's.
"""

import hashlib
import struct

import numpy as np

from kansai import _core as core
from .pool import _EXPERT, _HEAD, _MAGIC, _REPLY, _REPLY_HEAD, _expert_output, _recv


class CheckedPool:
    """Counters: requests, bytes_sent, bytes_received, agreed, disagreed, audited, computed_here. `banned` is the set
    of servers caught; `evidence` a list of what caught them."""

    def __init__(self, model, servers, pair, audit=0.0, seed=0):
        import socket
        self.model, self.pair, self.audit, self.seed = model, pair, audit, seed
        self.cfg = model.cfg
        self.socks = []
        for host, port in servers:
            s = socket.create_connection((host, port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socks.append(s)
        self.banned, self.evidence = set(), []
        self.requests = self.bytes_sent = self.bytes_received = 0
        self.agreed = self.disagreed = self.audited = self.computed_here = 0
        self.calls = {}
        for li, L in enumerate(model.layers):
            if L.moe is not None:
                L.moe.remote = self._hook(li)

    def detach(self):
        for L in self.model.layers:
            if L.moe is not None:
                L.moe.remote = None
        for s in self.socks:
            s.close()
        self.socks = []

    def _audited(self, call, li, e):
        if self.audit <= 0:
            return False
        d = hashlib.sha256(f"{self.seed}:{call}:{li}:{e}".encode()).digest()
        return int.from_bytes(d[:8], "little") < self.audit * 2.0 ** 64

    def _hook(self, li):
        moe, I = self.model.layers[li].moe, self.cfg.intermediate_size

        def remote(by_expert, h):
            call = self.calls[li] = self.calls.get(li, -1) + 1
            pairs = {}
            for e in by_expert:
                p = self.pair(li, e)
                if p is not None and not (set(p) & self.banned):
                    pairs[e] = tuple(p)
            if not pairs:
                return {}
            groups = {}
            for e, p in pairs.items():
                for k in p:
                    groups.setdefault(k, []).append(e)
            n, D = h.shape
            hb = h.tobytes()
            flag = core.packed_int8_activations()
            for k, experts in groups.items():
                parts = [_HEAD.pack(_MAGIC, li, flag, n, D, len(experts)), hb]
                for e in experts:
                    rows = by_expert[e][0]
                    parts.append(_EXPERT.pack(e, len(rows)) + struct.pack(f"<{len(rows)}I", *rows))
                msg = b"".join(parts)
                self.socks[k].sendall(msg)
                self.requests += 1
                self.bytes_sent += len(msg)
            got = {}                                        # server -> {expert: bytes}

            def take(k):
                magic, size = _REPLY_HEAD.unpack(_recv(self.socks[k], _REPLY_HEAD.size))
                if magic != _REPLY:
                    raise ConnectionError(f"swarm: server {k} sent a malformed reply")
                body, off = _recv(self.socks[k], size), 0
                self.bytes_received += _REPLY_HEAD.size + size
                got[k] = {}
                for e in groups[k]:
                    m = len(by_expert[e][0]) * D * 4
                    got[k][e] = body[off:off + m]
                    off += m

            def wait(e):
                a, b = pairs[e]
                for k in (a, b):
                    if k not in got:
                        take(k)
                ya, yb = got[a][e], got[b][e]
                rows = by_expert[e][0]
                if ya == yb and not self._audited(call, li, e):
                    self.agreed += 1
                    return core.from_bytes(ya, "float32", [len(rows), D])
                if ya == yb:
                    self.audited += 1
                else:
                    self.disagreed += 1
                mine = _expert_output(moe, e, h, rows, I)
                self.computed_here += 1
                right = mine.tobytes()
                for k, y in ((a, ya), (b, yb)):
                    if y != right:
                        self.banned.add(k)
                        self.evidence.append(dict(call=call, layer=li, expert=int(e), server=k, sent=hashlib.sha256(y).hexdigest(),
                                                  right=hashlib.sha256(right).hexdigest(), rows=[int(r) for r in rows],
                                                  input=np.frombuffer(h.index_select(0, rows).tobytes(), np.float32).copy(),
                                                  int8_activations=bool(flag)))
                return mine
            return {e: (lambda e=e: wait(e)) for e in pairs}
        return remote


def recheck(model, ev):
    """Recompute one piece of evidence from the model file: True if the right answer is what `right` says and the
    server's isn't."""
    li, e = ev["layer"], ev["expert"]
    moe, I, D = model.layers[li].moe, model.cfg.intermediate_size, model.cfg.hidden_size
    x = core.from_bytes(np.ascontiguousarray(ev["input"], np.float32), core.DType.float32, [len(ev["rows"]), D])
    flag = core.packed_int8_activations()
    core.set_packed_int8_activations(ev["int8_activations"])
    try:
        y = _expert_output(moe, e, x, list(range(len(ev["rows"]))), I).tobytes()
    finally:
        core.set_packed_int8_activations(flag)
    return hashlib.sha256(y).hexdigest() == ev["right"] != ev["sent"]
