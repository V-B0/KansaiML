"""CheckedPool (llm.swarm): every expert computed by two of three servers, compared byte for byte. With honest servers
the output is one machine's, bit for bit. A server that lies on a share of its answers is caught at its first lie,
dropped, and the evidence rechecks from the model file; the output is still one machine's. Two servers that lie alike
agree, so only audits catch them: with every answer audited they are caught and the output stays exact."""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "python")
sys.path.insert(0, HERE)
sys.path.insert(0, PY)
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm
from kansai.llm.swarm import CheckedPool, recheck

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


PAIR = lambda li, e: (e % 3, (e + 1) % 3)

with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    plain = decode(model)

    def swarm(extra, audit=0.0, pair=PAIR):
        procs = [server(path, *x) for x in extra]
        pool = CheckedPool(model, [("127.0.0.1", port) for _, port in procs], pair, audit=audit, seed=4)
        try:
            out = decode(model)
        finally:
            pool.detach()
            for p, _ in procs:
                p.terminate(); p.wait()
        return pool, out

    pool, out = swarm([[], [], []])
    assert out == plain and pool.agreed > 0 and not pool.disagreed and not pool.banned
    print(f"three honest servers, every expert on two: one machine's bits ({pool.agreed} answers agreed): OK")

    pool, out = swarm([[], ["--cheat", "0.3", "--cheat-seed", "1"], []])
    assert out == plain, "a lying server changed the output"
    assert pool.banned == {1} and pool.evidence and all(ev["server"] == 1 for ev in pool.evidence)
    assert all(recheck(model, ev) for ev in pool.evidence)
    first = pool.evidence[0]
    print(f"a server lying on 30 % of its answers: caught at call {first['call']}, layer {first['layer']}, expert {first['expert']}, "
          f"dropped; {len(pool.evidence)} pieces of evidence recheck; the output is one machine's: OK")

    colluders = [[], ["--cheat", "0.3", "--cheat-seed", "2"], ["--cheat", "0.3", "--cheat-seed", "2"]]
    both = lambda li, e: (1, 2)                       # every expert on the two that lie alike
    pool, out = swarm(colluders, pair=both)
    assert out != plain and not pool.banned, "two servers lying alike should get past agreement alone"
    pool, out = swarm(colluders, audit=1.0, pair=both)
    assert out == plain and pool.banned == {1, 2}
    assert all(recheck(model, ev) for ev in pool.evidence)
    print(f"two servers lying alike pass agreement alone (output changed), and are caught when every answer is audited: OK")
