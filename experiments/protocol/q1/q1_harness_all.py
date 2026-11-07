"""Q1: run one standalone build of Kansai's quantizer (q1_harness.cpp, built for some instruction set and setting)
over every tensor that a llama.cpp output stores as Q4_K, several tensors at a time, and record each tensor's SHA-256.
    python q1_harness_all.py --binary BIN [--arch x86_64] --input F16.gguf --names-from QUANT.gguf --out OUT.json"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
from kansai.llm import GGUFFile


def main(a):
    inp, names_from = GGUFFile(a.input), GGUFFile(a.names_from)
    names = [n for n, t in names_from.tensors.items() if t.type_name == "Q4_K"]
    tmp = tempfile.mkdtemp(dir=a.tmp)

    def one(name):
        t = inp.tensors[name]
        if t.type_name != "F16":
            raise SystemExit(f"{name}: input is {t.type_name}, the harness reads F16")
        cols, rows = t.shape[-1], t.nbytes // (2 * t.shape[-1])
        path = os.path.join(tmp, name + ".bin")
        cmd = ([f"/usr/bin/arch", f"-{a.arch}"] if a.arch else []) + [a.binary, "q4k", t.file.path, str(t.offset), str(rows), str(cols), path]
        subprocess.run(cmd, check=True)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        os.remove(path)
        return name, h

    t0, shas = time.time(), {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (name, h) in enumerate(ex.map(one, names)):
            shas[name] = h
            if i % 50 == 0 or i == len(names) - 1:
                print(f"{i + 1}/{len(names)} tensors, {time.time() - t0:.0f}s", flush=True)
    os.rmdir(tmp)
    digest = hashlib.sha256("".join(shas[n] for n in names).encode()).hexdigest()
    json.dump(dict(binary=a.binary, arch=a.arch, seconds=time.time() - t0, sha256=shas, digest=digest), open(a.out, "w"), indent=1)
    print(f"digest {digest[:16]} over {len(names)} tensors in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True); ap.add_argument("--arch"); ap.add_argument("--input", required=True)
    ap.add_argument("--names-from", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--tmp", default="/Volumes/PortableSSD/KansaiData/quant")
    main(ap.parse_args())
