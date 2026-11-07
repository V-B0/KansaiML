"""L1's condition (d) measured as the bar says: footprint during search, in a process that didn't build the library. l1_run.py read its own lifetime peak.
    python l1_search_only.py --lib LIB.hzip --l1 results/l1/l1.json --out results/l1/search_only.json"""
import argparse, json, os, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
from kansai.library import Library
from r2a_run import footprint

ap = argparse.ArgumentParser(); ap.add_argument("--lib", required=True); ap.add_argument("--l1", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
rows = json.load(open(a.l1))["rows"]
lib = Library(a.lib)
opened = footprint()[1]
times = []
for r in rows:
    t = time.perf_counter()
    lib.search(f"{r['title']} {r['blank']}", 3)
    times.append(time.perf_counter() - t)
out = dict(after_open=opened, peak=footprint()[1], median=statistics.median(times), slowest=max(times), queries=len(rows))
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out))
