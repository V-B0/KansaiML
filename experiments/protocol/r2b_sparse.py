"""R2b (c) (KANSAI_PROTOCOL.md 12.2, frozen): load the real layout of Kimi-K2-Thinking UD-Q2_K_XL. Each of the 8 shards is rebuilt
as a sparse file: its real header bytes (fetched with a range request) and its true size, with the weights as holes.
No weights are downloaded and no forward pass runs.
    python r2b_sparse.py --dir D --out results/r2b/sparse.json"""
import argparse, collections, ctypes, json, os, struct, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Thinking", choices=["Thinking", "Instruct"])     # Thinking is the frozen file; Instruct was run afterwards as a diagnostic
a = ap.parse_args()
REPO = f"unsloth/Kimi-K2-{a.model}-GGUF"; SUB = "UD-Q2_K_XL"; STEM = f"Kimi-K2-{a.model}-UD-Q2_K_XL"
os.makedirs(a.dir, exist_ok=True); os.makedirs(os.path.dirname(a.out), exist_ok=True)
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/main/{SUB}", timeout=60))
sizes = {os.path.basename(f["path"]): f["size"] for f in tree}
assert len(sizes) == 8, sizes


def fetch(name, n):
    r = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/{SUB}/{name}", headers={"Range": f"bytes=0-{n - 1}"})
    return urllib.request.urlopen(r, timeout=300).read()


from kansai.llm.gguf import GGUFFile
fetched = 0
for name, size in sorted(sizes.items()):
    path = os.path.join(a.dir, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        continue
    n = 16 << 20 if "-00001-of-" in name else 2 << 20
    head = fetch(name, n); fetched += len(head)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(size)
print(f"fetched {fetched / 1e6:.0f} MB of headers; on disk {sum(os.stat(os.path.join(a.dir, n)).st_blocks * 512 for n in sizes) / 1e6:.0f} MB for {sum(sizes.values()) / 1e9:.1f} GB of files", flush=True)


def footprint():
    class Info(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    i = Info()
    if ctypes.CDLL("libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(i)):
        raise OSError("proc_pid_rusage failed")
    return i.f7, i.f28


from kansai import llm
used = set()
for m in ("packed", "packed_slices", "tensor"):
    def wrap(orig):
        def f(self, name):
            used.add(name)
            return orig(self, name)
        return f
    setattr(GGUFFile, m, wrap(getattr(GGUFFile, m)))
t0 = time.time()
try:
    model = llm.load(os.path.join(a.dir, f"{STEM}-00001-of-00008.gguf"))
except (TypeError, NotImplementedError, ValueError) as e:
    json.dump(dict(model=STEM, pass_c=False, error=str(e), seconds=time.time() - t0), open(a.out, "w"), indent=1)
    print(f"load failed after {time.time() - t0:.1f}s: {e}\n\nR2b (c): NOT met")
    sys.exit(0)
load_s = time.time() - t0
cur, peak = footprint()
g = model.gguf; cfg = model.cfg
unused = sorted(set(g.tensors) - used)
total = sum(t.numel for t in g.tensors.values())
kinds = collections.Counter(t.type_name for t in g.tensors.values())
B = g.tensors
one = lambda n: B[n].nbytes
expert = lambda i: (one(f"blk.{i}.ffn_gate_exps.weight") + one(f"blk.{i}.ffn_up_exps.weight") + one(f"blk.{i}.ffn_down_exps.weight")) / cfg.num_experts
experts_per_token = sum(cfg.num_experts_per_tok * expert(i) for i in range(1, cfg.num_hidden_layers))
dense = sum(t.nbytes for n, t in B.items() if not any(x in n for x in ("_exps", "token_embd")))
res = dict(model=STEM, tensors=len(g.tensors), unused=unused, types=dict(kinds), total_parameters_in_file=total, mapped_parameters=model.num_parameters(), load_seconds=load_s, footprint=cur, peak_footprint=peak,
           cfg={k: v for k, v in cfg.to_dict().items() if k != "rope_freq_factors"}, attn_scale=cfg.attn_scale, expert_bytes_per_token=experts_per_token, always_read_bytes=dense,
           file_bytes=sum(sizes.values()))
res["pass_c"] = len(g.tensors) == 1096 and not unused and 1.0e12 <= model.num_parameters() <= 1.1e12 and load_s <= 60 and peak <= 2e9
json.dump(res, open(a.out, "w"), indent=1, default=str)
print(f"{len(g.tensors)} tensors, unused {unused[:6]}; types {dict(kinds)}")
print(f"parameters: {model.num_parameters() / 1e12:.4f} T mapped, {total / 1e12:.4f} T in the file; loaded in {load_s:.1f}s; footprint {cur / 1e9:.2f} GB, peak {peak / 1e9:.2f} GB")
print(f"per token: experts {experts_per_token / 1e9:.2f} GB; always read (attention, dense, shared, routers, head) {dense / 1e9:.2f} GB")
print(f"\nR2b (c): {'met' if res['pass_c'] else 'NOT met'}")
