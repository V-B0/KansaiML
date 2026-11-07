"""Pooling machines for one mixture-of-experts model.

Some of each layer's experts run in other Kansai processes, on this machine or another, each streaming its own share
of the experts from its own disk with its own cache. The output doesn't change: a remote expert gets the same input
rows and computes the same products it would locally, and the layer still sums every expert's output in the router's
order. (Across machines that holds as long as their kernels give the same bits.)

Only plain numbers cross the wire, never pickle or code. A request is the layer, the activation mode, the layer's
input and, per expert, the rows that picked it; a reply is each expert's output rows, in request order.

    server:  python -m kansai.llm.pool serve MODEL.gguf [--port 0] [--slots 8]     prints "listening on HOST:PORT"
    client:  pool = ExpertPool(model, [("127.0.0.1", port)], owner=lambda li, e: 0 if e % 2 else -1)   # -1: here
"""

import argparse
import socket
import struct
import sys

from kansai import _core as core

_MAGIC, _REPLY = b"KXP1", b"KXR1"
_HEAD = struct.Struct("<4sHBIIH")        # magic, layer, int8 activations, rows, width, experts
_EXPERT = struct.Struct("<HI")           # expert, rows that picked it
_REPLY_HEAD = struct.Struct("<4sQ")      # magic, bytes that follow
_MAX_ROWS = 1 << 16


def _recv(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:])
        if not k:
            raise ConnectionError("pool: connection closed mid-message")
        got += k
    return bytes(buf)


def _expert_output(moe, e, h, rows, I):
    gu = moe.gate_up[e].matmul(h.index_select(0, rows))
    return moe.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I)))


class ExpertPool:
    """Attach to a model from `llm.load`. `servers` is a list of (host, port); `owner(layer, expert)` gives the index
    of the server that computes that expert, or -1 for this process. A `WeightStream` on the same model then manages
    only the experts kept here. Counters: requests, bytes_sent, bytes_received."""

    def __init__(self, model, servers, owner):
        self.model, self.owner = model, owner
        self.cfg = model.cfg
        self.socks = []
        for host, port in servers:
            s = socket.create_connection((host, port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socks.append(s)
        self.requests = self.bytes_sent = self.bytes_received = 0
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

    def _hook(self, li):
        def remote(by_expert, h):
            groups = {}
            for e in by_expert:
                k = self.owner(li, e)
                if k >= 0:
                    groups.setdefault(k, []).append(e)
            if not groups:
                return {}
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
            got = {}

            def take(k):
                magic, size = _REPLY_HEAD.unpack(_recv(self.socks[k], _REPLY_HEAD.size))
                if magic != _REPLY:
                    raise ConnectionError(f"pool: server {k} sent a malformed reply")
                body, off = _recv(self.socks[k], size), 0
                self.bytes_received += _REPLY_HEAD.size + size
                for e in groups[k]:
                    m = len(by_expert[e][0]) * D * 4
                    got[e] = core.from_bytes(body[off:off + m], "float32", [len(by_expert[e][0]), D])
                    off += m

            def wait(e, k):
                if e not in got:
                    take(k)
                return got[e]
            return {e: (lambda e=e, k=k: wait(e, k)) for k, experts in groups.items() for e in experts}
        return remote


def serve(model, host="127.0.0.1", port=0, slots=None, threads=4, cheat=0.0, cheat_seed=0):
    """Compute experts for one client at a time, until it disconnects; then wait for the next. With `slots`, a
    `WeightStream` keeps this process's experts in the page cache as the client's would. Prints the port it bound.
    `cheat` is for tests of checking (swarm.py): that share of outputs, chosen by SHA-256(cheat_seed, layer, expert,
    the input's bytes), is multiplied by 1 + 2^-20 before it is sent, so servers with the same seed lie alike."""
    import hashlib
    from .stream import WeightStream
    cfg, layers = model.cfg, model.layers
    if slots:
        WeightStream(model, slots, threads=threads)
    I = cfg.intermediate_size
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind((host, port))
    lsock.listen(1)
    print(f"listening on {host}:{lsock.getsockname()[1]}", flush=True)
    while True:
        conn, _ = lsock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                try:
                    head = _recv(conn, _HEAD.size)
                except ConnectionError:
                    break
                magic, li, flag, n, D, ne = _HEAD.unpack(head)
                moe = layers[li].moe if li < len(layers) else None
                if magic != _MAGIC or moe is None or D != cfg.hidden_size or not 0 < n <= _MAX_ROWS or not 0 < ne <= cfg.num_experts:
                    break                            # not a request this server can answer: drop the client
                h = core.from_bytes(_recv(conn, n * D * 4), "float32", [n, D])
                need = {}
                for _ in range(ne):
                    e, m = _EXPERT.unpack(_recv(conn, _EXPERT.size))
                    rows = list(struct.unpack(f"<{m}I", _recv(conn, 4 * m)))
                    if e >= cfg.num_experts or e in need or not 0 < m <= n or any(r >= n for r in rows):
                        raise ValueError("bad expert entry")
                    need[e] = (rows, None)
                core.set_packed_int8_activations(bool(flag))
                pending = (moe.on_experts(need, h) if moe.on_experts is not None else None) or {}
                out = []
                for e, (rows, _) in need.items():
                    if e in pending:
                        pending[e]()
                    y = _expert_output(moe, e, h, rows, I)
                    if cheat > 0:
                        d = hashlib.sha256(f"{cheat_seed}:{li}:{e}:".encode() + h.tobytes()).digest()
                        if int.from_bytes(d[:8], "little") < cheat * 2.0 ** 64:
                            y = y.mul(core.from_flat([1.0 + 2.0 ** -20], [1]))
                    out.append(y.tobytes())
                body = b"".join(out)
                conn.sendall(_REPLY_HEAD.pack(_REPLY, len(body)) + body)
        except (ValueError, ConnectionError, OSError):
            pass
        finally:
            conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kansai.llm.pool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="compute this model's experts for an ExpertPool client")
    s.add_argument("model"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=0)
    s.add_argument("--slots", type=int, default=0, help="experts kept per layer in the page cache (0: no WeightStream)")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--cheat", type=float, default=0.0, help="for tests: nudge this share of outputs by one part in a million")
    s.add_argument("--cheat-seed", type=int, default=0)
    a = ap.parse_args(argv)
    from . import load
    serve(load(a.model), a.host, a.port, a.slots or None, a.threads, a.cheat, a.cheat_seed)


if __name__ == "__main__":
    sys.exit(main())
