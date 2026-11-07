"""Q1's verdict from results/q1: (a) every Kansai arm's per-tensor hashes agree; (b) Kansai equals one llama.cpp output
on every block. Also reports how llama.cpp's own outputs differ from one another."""
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "q1")
main = json.load(open(os.path.join(R, "kansai_main.json")))
arms = {"main": {n: r["sha256"] for n, r in main["tensors"].items()}}
for name in ("kansai_threads3", "harness_arm64_O0", "harness_x86_64_O3"):
    d = json.load(open(os.path.join(R, name + ".json")))
    arms[name] = d["sha256"] if "sha256" in d else {n: r["sha256"] for n, r in d["tensors"].items()}
names = sorted(arms["main"])
disagree = {k: [n for n in names if v.get(n) != arms["main"][n]] for k, v in arms.items() if k != "main"}
a = all(len(arms[k]) == len(names) for k in arms) and not any(disagree.values())
tot = main["totals"]
b_keys = [k for k in tot if k.startswith("kansai_vs_")]
b = any(tot[k]["blocks_differing"] == 0 for k in b_keys)
verdict = "PASS" if a and b else "PARTIAL" if a else "FAIL"
out = dict(verdict=verdict, a_machine_independent=a, b_matches_llama=b, tensors=len(names),
           arms_disagreeing={k: len(v) for k, v in disagree.items()}, totals=tot)
json.dump(out, open(os.path.join(R, "q1_verdict.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
