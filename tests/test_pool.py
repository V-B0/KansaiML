"""ExpertPool: experts computed in other processes give the same bits as computing them all here, with or without a
WeightStream on either side, for prompts and decoding, in both activation modes. A server drops a malformed request
and serves the next client."""
import os, socket, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "python")
sys.path.insert(0, HERE)
sys.path.insert(0, PY)
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
SEQ = [5, 17, 3, 99, 42, 8, 8, 61, 0, 77, 23, 12, 90, 5, 17, 3]


def decode(model):
    out = []
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        c = model.new_cache(len(SEQ) + 1)
        out.append(model.forward(SEQ[:4], c).tobytes())
        out += [model.forward([t], c).tobytes() for t in SEQ[4:]]
    core.set_packed_int8_activations(True)
    return out


def server(path, *extra):
    p = subprocess.Popen([sys.executable, "-m", "kansai.llm.pool", "serve", path, *extra], stdout=subprocess.PIPE, text=True,
                         env=dict(os.environ, PYTHONPATH=PY))
    line = p.stdout.readline()
    assert line.startswith("listening on 127.0.0.1:"), line
    return p, int(line.rsplit(":", 1)[1])


with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    plain = decode(model)
    top = model.cfg.num_experts_per_tok
    procs = [server(path), server(path, "--slots", str(top))]
    try:
        owner = lambda li, e: e % 3 - 1                     # a third here, a third on each server
        pool = llm.ExpertPool(model, [("127.0.0.1", port) for _, port in procs], owner)
        assert decode(model) == plain
        sent = pool.requests
        assert sent > 0 and pool.bytes_received > 0
        print(f"two servers computing two thirds of the experts: bit-identical, {sent} requests: OK")

        s = llm.WeightStream(model, top + 1, overlap=True)
        s.clear(); s.warm()
        assert decode(model) == plain
        assert all(owner(li, e) == -1 for li, held in s.lru.items() for e in held)
        s.detach()
        s = llm.WeightStream(model, 1)                               # fewer slots than a token needs: the rest is remote
        s.clear(); s.warm()
        assert decode(model) == plain
        s.detach()
        print("with a WeightStream here (top + 1 slots, then 1), which only ever holds this process's experts: bit-identical: OK")

        pool.detach()                                                # every expert remote, on one server
        pool = llm.ExpertPool(model, [("127.0.0.1", procs[1][1])], lambda li, e: 0)
        assert decode(model) == plain
        pool.detach()
        assert decode(model) == plain
        print("every expert on one server, then detached: bit-identical: OK")

        bad = socket.create_connection(("127.0.0.1", procs[0][1]))
        bad.sendall(b"KXP1" + b"\xff" * 40)
        try:
            assert bad.recv(1) == b""                                # dropped, nothing computed
        except ConnectionResetError:
            pass
        bad.close()
        pool = llm.ExpertPool(model, [("127.0.0.1", procs[0][1])], lambda li, e: 0 if e % 2 else -1)
        assert decode(model) == plain
        pool.detach()
        print("a malformed request is dropped and the server serves the next client: OK")
    finally:
        for p, _ in procs:
            p.kill()
