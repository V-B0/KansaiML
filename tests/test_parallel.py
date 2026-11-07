"""The spinning thread pool behind every parallel kernel: each index of every parallel region runs exactly
once, whatever the region sizes, the timing, or how many Python threads call at the same time (a region
requested while another is running just runs inline on its caller)."""

import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core

assert core.parallel_threads() >= 1
assert core.parallel_selftest(20000, 1) == 0
print(f"20,000 back-to-back parallel regions on {core.parallel_threads()} threads: every index ran exactly once: OK")

errors = []
def hammer(seed):
    errors.append(core.parallel_selftest(4000, seed))
threads = [threading.Thread(target=hammer, args=(s,)) for s in range(1, 7)]
for t in threads: t.start()
for t in threads: t.join()
assert errors == [0] * 6, errors
print("6 Python threads requesting parallel regions concurrently (24,000 regions): no index lost or duplicated: OK")
print("\nParallel pool test passed.")
