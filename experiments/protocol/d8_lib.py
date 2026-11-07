"""D8 (KANSAI_PROTOCOL.md 12.2, frozen): knowledge-file keys made of hidden-state codes and tokens, and the scorer."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.knowledge import context_hash

STAGES = 4; CENTROIDS = 256; K = 255; BUDGET = 47_031_076; MS = (20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 300)
# a level is (tokens, state codes); later levels override earlier ones
SCHEMES = {"S": [(0, 1), (0, 2), (0, 3), (0, 4)],
           "H": [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)],
           "T": [(1, 0), (2, 0), (3, 0), (4, 0)]}                      # the token control: the reference's own levels


def key_columns(stream, codes, spec, level, idx):
    """(len(idx), level) array for context_hash(.., level, ..): zeros, the codes (last stage first), then the tokens, oldest first."""
    nt, ns = spec
    cols = [np.zeros(len(idx), np.int64)] * (level - nt - ns)
    cols += [codes[idx, s].astype(np.int64) for s in range(ns - 1, -1, -1)]
    cols += [stream[idx - nt + 1 + m].astype(np.int64) for m in range(nt)]
    return np.stack(cols, 1)


def score(km, levels, X, Y, codes, seq=512):
    """KnowledgeMemory.features for these levels, no back-off, on windows X, Y (n, seq); contexts stay inside a window, as in
    score_windows. -> order_used, total, p (raveled)."""
    stream, target = X.ravel(), Y.ravel()
    n = len(stream); O = np.zeros(n, np.int64); T = np.zeros(n, np.int64); P = np.zeros(n, np.float64)
    pos = np.arange(n) % seq
    for lv, spec in enumerate(levels, 1):
        idx = np.flatnonzero(pos >= max(spec[0] - 1, 0))
        win = key_columns(stream, codes, spec, lv, idx)
        found, j = km._lookup(win, lv)
        t = km.tables[lv]
        tot = np.where(found, t["totals"][j], 0)
        c, _ = km._continuation_count(lv, j, target[idx])
        pk = np.where(c > 0, c / np.maximum(tot, 1), 0.0)
        hit = idx[found]
        O[hit] = lv; T[hit] = tot[found]; P[hit] = pk[found]
    return O, T, P


def level_hash(stream, codes, spec, level, idx):
    return context_hash(key_columns(stream, codes, spec, level, idx), level, 0)
