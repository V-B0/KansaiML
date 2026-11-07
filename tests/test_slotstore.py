"""The Kansai Protocol's slot store (python/kansai/slotstore.py): a 10^12-slot parameter space that costs disk only
where it has been written, with a bit-reproducible lazy seed, crash-consistent commits, snapshots, compaction, and
training that is bit-identical to training on a dense in-memory table."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.slotstore import SlotStore, SlotStoreCorrupt, SlotStoreError, seeded_normal

tmp = tempfile.TemporaryDirectory()
n_made = [0]


def fresh(name=None, **kw):
    n_made[0] += 1
    p = os.path.join(tmp.name, name or f"s{n_made[0]}")
    return SlotStore.create(p, **kw), p


def expect(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


# ------------------------------------------------------------------------------------------ the lazy seed
M = (1 << 64) - 1


def mix(x):
    x ^= x >> 30; x = (x * 0xBF58476D1CE4E5B9) & M
    x ^= x >> 27; x = (x * 0x94D049BB133111EB) & M
    return x ^ (x >> 31)


def seeded_scalar(seed, slot, j, dim, std):
    """The same function in plain Python integers, written independently of the NumPy version."""
    key = mix(((seed * 2 + 1) + 0x9E3779B97F4A7C15) & M)
    total = 0
    for k in range(3):
        h = mix((key + ((slot * dim + j) * 3 + k + 1) * 0x9E3779B97F4A7C15) & M)
        total += sum((h >> s) & 0xFFFF for s in (0, 16, 32, 48))
    return np.float32(((total + 6.0) / 65536.0 - 6.0) * std)


rng = np.random.default_rng(0)
ids = np.concatenate([rng.integers(0, 10**12, 20), [0, 1, 10**12 - 1]])
block = seeded_normal(7, ids, 5, 0.02)
for r, slot in enumerate(ids):
    for j in range(5):
        assert block[r, j] == seeded_scalar(7, int(slot), j, 5, 0.02), (slot, j)
print("the vectorised seed equals an independent plain-Python implementation, bit for bit (23 slots x 5 values, "
      "slot addresses up to 10^12): OK")

alone = np.concatenate([seeded_normal(7, [int(s)], 5, 0.02) for s in ids])
assert np.array_equal(alone, block), "a slot's value depends on which other slots were requested with it"
assert not np.array_equal(seeded_normal(8, ids, 5, 0.02), block)
big = seeded_normal(3, np.arange(4096), 16, 1.0)
assert abs(big.mean()) < 0.02 and abs(big.std() - 1) < 0.02 and np.abs(big).max() <= 6.0
adj = np.corrcoef(big[:-1].ravel(), big[1:].ravel())[0, 1]
col = np.corrcoef(big[:, :-1].ravel(), big[:, 1:].ravel())[0, 1]
assert abs(adj) < 0.02 and abs(col) < 0.02, (adj, col)
print(f"seed values: independent of batching, differ by master seed; mean {big.mean():+.4f}, std {big.std():.4f}, "
      f"max |x| {np.abs(big).max():.2f}, neighbour correlation {adj:+.4f}/{col:+.4f}: OK")

# ------------------------------------------------------------------------------------------ basic behaviour
s, p = fresh(n_slots=10**12, dim=16, seed=11, init_std=0.02, page_slots=64)
far = np.array([0, 5, 63, 64, 10**12 - 1, 123456789012])
rows = s.read(far)
assert np.array_equal(rows["w"], seeded_normal(11, far, 16, 0.02))
assert not rows["m"].any() and not rows["v"].any()
assert s.stats()["log_bytes"] == 0 and s.stats()["pages_touched"] == 0
new_w = rng.normal(size=(len(far), 16)).astype(np.float32)
s.write(far, {"w": new_w})
got = s.read(far)
assert np.array_equal(got["w"], new_w) and not got["m"].any()
other_in_page = s.read(np.array([1]))["w"]                 # slot 1 shares page 0 with slot 0: still its seed value
assert np.array_equal(other_in_page, seeded_normal(11, [1], 16, 0.02))
s.commit(); s.close()
with SlotStore.open(p) as s2:
    assert np.array_equal(s2.read(far)["w"], new_w)
    assert np.array_equal(s2.read(np.array([7]))["w"], seeded_normal(11, [7], 16, 0.02))
print("10^12 declared slots: untouched slots equal their seed, written rows read back exactly, state survives reopening: OK")

expect(IndexError, s2.read, np.array([10**12]))
expect(IndexError, s2.read, np.array([-1]))
expect(ValueError, s2.write, np.array([3, 3]), {"w": np.zeros((2, 16), np.float32)})
expect(ValueError, s2.write, np.array([3]), {"w": np.zeros((1, 15), np.float32)})
expect(KeyError, s2.write, np.array([3]), {"nope": np.zeros((1, 16), np.float32)})
print("out-of-range ids, repeated ids, wrong shapes and unknown fields are refused: OK")

# ------------------------------------------------------------------------------------------ crash consistency
s, p = fresh(n_slots=10**9, dim=8, page_slots=16)
a = np.arange(0, 100, dtype=np.int64) * 1000
s.write(a, {"w": np.ones((100, 8), np.float32)}); s.commit()
good = os.path.getsize(os.path.join(p, "pages.log"))
s.write(a[:10], {"w": np.full((10, 8), 5.0, np.float32)})          # written, never committed
assert np.all(s.read(a[:10])["w"] == 5.0)
s.close()                                                            # "crash": no commit
with SlotStore.open(p) as s2:
    assert np.all(s2.read(a[:10])["w"] == 1.0), "an uncommitted write survived a crash"
    assert os.path.getsize(os.path.join(p, "pages.log")) == good
with open(os.path.join(p, "pages.log"), "ab") as f:
    f.write(b"torn half record " * 7)
with SlotStore.open(p) as s2:
    assert os.path.getsize(os.path.join(p, "pages.log")) == good and np.all(s2.read(a)["w"] == 1.0)
print("an uncommitted write and a torn tail after the last commit are discarded on reopening: OK")

data = open(os.path.join(p, "pages.log"), "rb").read()
for what, mutate in (("a flipped byte inside a committed record", lambda b: b[:200] + bytes([b[200] ^ 1]) + b[201:]),
                     ("a log truncated inside the committed region", lambda b: b[:-50])):
    open(os.path.join(p, "pages.log"), "wb").write(mutate(data))
    expect(SlotStoreCorrupt, SlotStore.open, p)
open(os.path.join(p, "pages.log"), "wb").write(data)
os.remove(os.path.join(p, "commit.json"))
expect(SlotStoreCorrupt, SlotStore.open, p)
os.remove(os.path.join(p, "meta.json"))
expect(SlotStoreError, SlotStore.open, p)
print("corruption inside the committed log, a missing commit record and a missing meta file are all refused: OK")


# ------------------------------------------------------------------------------------------ training equivalence
def adam_rows(w, m, v, g, t, lr=0.2, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step on already-gathered rows (float32 throughout); the same function drives both runs."""
    m = (b1 * m + (1 - b1) * g).astype(np.float32)
    v = (b2 * v + (1 - b2) * g * g).astype(np.float32)
    mh = m / np.float32(1 - b1 ** t)
    vh = v / np.float32(1 - b2 ** t)
    return (w - np.float32(lr) * mh / (np.sqrt(vh) + np.float32(eps))).astype(np.float32), m, v


N, D, STEPS, BATCH = 1024, 8, 60, 300
target = seeded_normal(99, np.arange(N), D, 1.0)


def batch_ids(step):
    return np.random.default_rng(1000 + step).integers(0, N, BATCH)       # repeats happen on purpose


def grads(w_rows, ids_all, uniq, inv):
    """Gradient of 0.5*|w - target|^2 summed over the batch's repeated ids, per unique slot."""
    g = np.zeros((len(uniq), D), np.float32)
    np.add.at(g, inv, (w_rows[inv] - target[uniq][inv]))
    return g


def train_dense(w, m, v, steps):
    for t in steps:
        uniq, inv = np.unique(batch_ids(t), return_inverse=True)
        g = grads(w[uniq], None, uniq, inv)
        w[uniq], m[uniq], v[uniq] = adam_rows(w[uniq], m[uniq], v[uniq], g, t + 1)


def train_store(store, steps, commit_every=7):
    for t in steps:
        uniq, inv = np.unique(batch_ids(t), return_inverse=True)
        r = store.read(uniq)
        g = grads(r["w"], None, uniq, inv)
        w, m, v = adam_rows(r["w"], r["m"], r["v"], g, t + 1)
        store.write(uniq, {"w": w, "m": m, "v": v})
        if t % commit_every == commit_every - 1:
            store.commit()


W = seeded_normal(5, np.arange(N), D, 0.02); Mm = np.zeros((N, D), np.float32); V = np.zeros((N, D), np.float32)
loss0 = float(((W - target) ** 2).mean())
train_dense(W, Mm, V, range(STEPS))
loss1 = float(((W - target) ** 2).mean())
s, p = fresh(n_slots=N, dim=D, seed=5, init_std=0.02, page_slots=64)
train_store(s, range(STEPS)); s.commit()
allr = s.read(np.arange(N))
assert np.array_equal(allr["w"], W) and np.array_equal(allr["m"], Mm) and np.array_equal(allr["v"], V)
assert loss1 < 0.5 * loss0, (loss0, loss1)
print(f"{STEPS} Adam steps on a slot store give weights AND optimizer state bit-identical to a dense table "
      f"(loss {loss0:.3f} -> {loss1:.3f}): OK")
st = s.stats()
before, after = s.compact()
assert after == st["live_bytes"] and after < before
assert np.array_equal(s.read(np.arange(N))["w"], W)
print(f"compaction: log {before:,} -> {after:,} bytes (live data only), contents unchanged; write amplification "
      f"{st['write_amplification']:.2f}x: OK")
s.close()

# snapshot / restore / reopen-and-continue all reproduce the uninterrupted run
s, p = fresh(n_slots=N, dim=D, seed=5, init_std=0.02, page_slots=64)
train_store(s, range(20)); s.snapshot("step20")
train_store(s, range(20, 45)); s.commit()
s.restore("step20")
train_store(s, range(20, STEPS)); s.commit()
assert np.array_equal(s.read(np.arange(N))["w"], W)
s.close()
s, p = fresh(n_slots=N, dim=D, seed=5, init_std=0.02, page_slots=64)
train_store(s, range(30)); s.commit(); s.close()
with SlotStore.open(p) as s2:
    train_store(s2, range(30, STEPS)); s2.commit()
    got = s2.read(np.arange(N))
assert np.array_equal(got["w"], W) and np.array_equal(got["m"], Mm) and np.array_equal(got["v"], V)
print("restoring a snapshot, and closing then reopening mid-training, both reproduce the uninterrupted run exactly: OK")

# ------------------------------------------------------------------------------------------ 10^12 slots on disk
HUGE, DIM = 10**12, 16
logs = []
for rep in range(2):
    s, p = fresh(n_slots=HUGE, dim=DIM, seed=2026, init_std=0.02, page_slots=64)
    r = np.random.default_rng(5)
    for step in range(30):
        touched = np.unique(r.integers(0, HUGE, 2000))
        rows = s.read(touched)
        s.write(touched, {"w": rows["w"] + np.float32(0.01), "m": rows["m"] + np.float32(0.1)})
    s.commit()
    logs.append(open(os.path.join(p, "pages.log"), "rb").read())
    st = s.stats()
    s.close()
assert logs[0] == logs[1], "the same operations produced different bytes"
touched_slots = 30 * 2000
assert st["pages_touched"] <= touched_slots
row_bytes = 3 * DIM * 4                                                # w, m, v of one slot
assert st["log_bytes"] < touched_slots * (row_bytes + 2 + 20) * 1.01 + 1, st   # one small record per written slot: no page padding
untouched = np.array([HUGE // 2 + 1, 777777777777])
with SlotStore.open(p) as s2:
    assert np.array_equal(s2.read(untouched)["w"], seeded_normal(2026, untouched, DIM, 0.02))
print(f"declared {HUGE:,} slots ({HUGE * DIM * 4 / 1e12:.0f} TB as float32 weights alone): {touched_slots:,} touched slots "
      f"in {st['pages_touched']:,} pages cost {st['log_bytes'] / 1e6:.1f} MB of log (a full-page design would have cost "
      f"{touched_slots * 64 * row_bytes / 1e6:.0f} MB); two identical runs wrote identical bytes; "
      "untouched slots still read as their seed: OK")

print("\nSlot store test passed.")
