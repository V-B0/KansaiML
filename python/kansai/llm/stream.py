"""Managing the page cache for a GGUF model larger than RAM.

Left alone, a mapped mixture-of-experts model pages in whatever it touches
and lets the OS guess what to drop, which thrashes once a token reads more
than the free RAM. This keeps a chosen set in the page cache instead: every
tensor read on every token, and the most recently used experts of each layer
up to `slots`. As soon as a layer's router has picked, the experts it lacks are
read ahead with plain reads, on several threads, before the kernels touch them.
The weights stay memory-mapped and the output is unchanged; only what is
resident, and when, differs. The OS can still drop pages under pressure,
unless `pin()` has locked the always-read tensors.

With `overlap`, a layer's reads are handed back to the model unfinished, so the
shared expert and the experts already resident run while they land. With
`ahead`, the next layer's router is applied to this layer's input as soon as
this layer's reads are queued, and the experts it names are read behind them;
the next layer cancels what hasn't started and drops what it doesn't use.
"""

import ctypes
import os
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait

_EXPERT_TENSORS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
_ALWAYS = ("attn_q", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_kv_b", "attn_k_b", "attn_v_b", "attn_output", "attn_norm", "ffn_norm",
           "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")


class WeightStream:
    """Attach to a model from `llm.load` of a GGUF file. `slots` is experts kept per layer; fewer than a token needs
    makes sense when other processes compute the rest (pool.py), since what a chunk needs is never dropped. `piece` splits reads into pieces of that many bytes (None: whole ranges). Counters: hits,
    misses, read_seconds (time the model waited on reads), evict_seconds, bytes_read, ahead_used, ahead_wasted.
    `policy` picks which cached expert goes when a layer is over `slots`: "lru", the least recently used, or "lfu",
    the least used so far (ties: the least recent)."""

    def __init__(self, model, slots, threads=4, piece=None, overlap=False, ahead=False, policy="lru"):
        cfg = model.cfg
        if not cfg.num_experts:
            raise ValueError("WeightStream: this model has no experts")
        if slots < 1:
            raise ValueError(f"WeightStream: slots={slots}; at least 1 expert per layer must be kept")
        if policy not in ("lru", "lfu"):
            raise ValueError(f"WeightStream: policy {policy!r} is not 'lru' or 'lfu'")
        self.policy = policy
        self.g, self.slots, self.piece, self.overlap, self.ahead = model.gguf, slots, piece, overlap, ahead
        self.pool = ThreadPoolExecutor(threads)
        self.hits = self.misses = self.bytes_read = self.ahead_used = self.ahead_wasted = 0
        self.read_seconds = self.evict_seconds = 0.0
        self.pinned = 0
        self.lru = {}
        self.model = model
        moe = [li for li, L in enumerate(model.layers) if L.moe is not None]
        self.next = dict(zip(moe, moe[1:]))
        self.spec, self.zombies = {}, {}         # layer -> {expert: futures} read on the layer before's guess; guesses dropped
        self.uses = {}                           # while still being read; and, for lfu, how often each expert was needed
        for li in moe:
            self.lru[li] = OrderedDict()
            self.spec[li], self.zombies[li], self.uses[li] = {}, [], Counter()
            model.layers[li].moe.on_experts = self._hook(li)

    def detach(self):
        for L in self.model.layers:
            if L.moe is not None:
                L.moe.on_experts = None
        self.pool.shutdown()

    def always_ranges(self):
        """(file, offset, bytes) of every tensor read on every token. token_embd is left out: a token reads only its own row."""
        out = []
        for name, t in self.g.tensors.items():
            if name == "output.weight" or name == "output_norm.weight" or (name.startswith("blk.") and name.split(".")[2] in _ALWAYS):
                out.append((t.file, t.offset, t.nbytes))
        return out

    def expert_ranges(self, li, e):
        """(file, offset, bytes) of one expert's three matrices."""
        out = []
        for s in _EXPERT_TENSORS:
            t = self.g.tensors[f"blk.{li}.{s}.weight"]
            each = t.nbytes // t.shape[0]
            out.append((t.file, t.offset + e * each, each))
        return out

    def _pieces(self, ranges):
        if not self.piece:
            return ranges
        return [(f, off + i, min(self.piece, n - i)) for f, off, n in ranges for i in range(0, n, self.piece)]

    def _submit(self, ranges):
        self.bytes_read += sum(r[2] for r in ranges)
        return [self.pool.submit(f.prefetch, off, n) for f, off, n in self._pieces(ranges)]

    def _wait(self, futures):
        t0 = time.perf_counter()
        wait(futures)
        for fu in futures:
            if not fu.cancelled():
                fu.result()
        self.read_seconds += time.perf_counter() - t0

    def read(self, ranges):
        """Read ranges into the page cache on the pool's threads; returns seconds taken."""
        t0 = time.perf_counter()
        self._wait(self._submit(ranges))
        return time.perf_counter() - t0

    def evict(self, ranges):
        t0 = time.perf_counter()
        for f, off, n in ranges:
            f.evict(off, n)
        self.evict_seconds += time.perf_counter() - t0

    def warm(self):
        """Read everything a token always needs. Call once, before the first token."""
        return self.read(self.always_ranges())

    def pin(self):
        """Lock the always-read tensors in RAM (mlock through a second, shared mapping of each file, whose pages are
        the model's own), so the OS can drop only experts. Returns bytes locked; they stay locked until the process ends."""
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong)
        libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        page, maps = os.sysconf("SC_PAGE_SIZE"), {}
        for f, off, n in self.always_ranges():
            if f.path not in maps:
                fd = os.open(f.path, os.O_RDONLY)
                maps[f.path] = libc.mmap(None, f.size, 1, 1, fd, 0)       # PROT_READ, MAP_SHARED
                os.close(fd)
            start = off - off % page
            if libc.mlock(maps[f.path] + start, n + off - start) != 0:
                raise OSError(ctypes.get_errno(), f"WeightStream.pin: mlock failed after {self.pinned / 1e9:.2f} GB")
            self.pinned += n
        return self.pinned

    def clear(self):
        """Forget the cached experts and drop every managed page."""
        for li, held in self.lru.items():
            self._drop_spec(li, (), block=True)
            for e in held:
                self.evict(self.expert_ranges(li, e))
            held.clear()
        self.evict(self.always_ranges())

    def _drop_spec(self, li, needed, block=False):
        """The layer before's guesses for li that li doesn't need: cancel what hasn't started; once the rest has landed,
        evict it unless li has since taken it. Pieces still being read are left to finish rather than waited on."""
        for e, futures in list(self.spec[li].items()):
            if e not in needed:
                for fu in futures:
                    fu.cancel()
                self.zombies[li].append((e, futures))
                self.ahead_wasted += 1
                del self.spec[li][e]
        keep = []
        for e, futures in self.zombies[li]:
            if block:
                wait(futures)
            if all(fu.done() for fu in futures):
                if e not in self.lru[li]:
                    self.evict(self.expert_ranges(li, e))
            else:
                keep.append((e, futures))
        self.zombies[li] = keep

    def _guess(self, li, h):
        """Read behind this layer's reads the experts the next layer's router picks from this layer's input."""
        nl = self.next.get(li)
        if nl is None or h is None or h.shape[0] != 1:
            return
        moe = self.model.layers[nl].moe
        for e, _ in moe.picks(h, self.model.cfg.num_experts_per_tok)[0]:
            if e not in self.lru[nl] and e not in self.spec[nl]:
                self.spec[nl][e] = self._submit(self.expert_ranges(nl, e))

    def _hook(self, li):
        held = self.lru[li]

        def on_experts(needed, h=None):
            self._drop_spec(li, needed)
            if self.policy == "lfu":
                self.uses[li].update(list(needed))      # needed maps expert -> rows; count the experts
            lacking, landing = [], {}
            for e in needed:
                if e in held:
                    self.hits += 1
                    held.move_to_end(e)
                elif e in self.spec[li]:
                    self.hits += 1
                    self.ahead_used += 1
                    held[e] = True
                    landing[e] = self.spec[li].pop(e)
                else:
                    self.misses += 1
                    held[e] = True
                    lacking.append(e)
            over = []                                  # what this chunk needs is never dropped
            if self.policy == "lfu":
                order = list(held)
                over = sorted((e for e in order if e not in needed), key=lambda e: (self.uses[li][e], order.index(e)))[:max(0, len(held) - self.slots)]
            else:
                for e in held:                         # oldest first
                    if len(held) - len(over) <= self.slots:
                        break
                    if e not in needed:
                        over.append(e)
            for e in over:
                del held[e]
                self.evict(self.expert_ranges(li, e))
            for e in lacking:
                landing[e] = self._submit(self.expert_ranges(li, e))
            if self.ahead:
                self._guess(li, h)
            if not self.overlap:
                self._wait([fu for fs in landing.values() for fu in fs])
                return None
            return {e: (lambda fs=fs: self._wait(fs)) for e, fs in landing.items()}
        return on_experts
