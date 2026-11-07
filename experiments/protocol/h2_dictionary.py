"""H2 (KANSAI_PROTOCOL.md, Round 2, frozen; measurement only): bits per byte of the WikiText-103 validation text under xz / bzip2 / zlib,
under the core alone, and under core + count memory (ideal code lengths, as in C2), and what would have to be shared.
    python h2_dictionary.py --data D --work W"""
import argparse, bz2, json, lzma, math, os, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--work", required=True); a = ap.parse_args()
raw = open(os.path.join(a.data, "wikitext-103-raw", "wiki.valid.raw"), "rb").read()
ntok = os.path.getsize(os.path.join(a.data, "valid.u16")) // 2
bpt = len(raw) / ntok
p3 = json.load(open(os.path.join(HERE, "results", "p3", "real_big.json")))
core = np.mean([c["core_loss"] for c in p3["cores"]]); mix = np.mean([c["mixed_loss"] for c in p3["cores"]])
cls = {"zlib -9": len(zlib.compress(raw, 9)), "bzip2 -9": len(bz2.compress(raw, 9)), "xz -9e": len(lzma.compress(raw, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))}
bpb = {k: 8 * v / len(raw) for k, v in cls.items()}
bpb["size-S core alone (3.7 MB of weights)"] = core / math.log(2) / bpt
bpb["core + count memory (the pack)"] = mix / math.log(2) / bpt
pack = os.path.getsize(os.path.join(a.work, "wiki_pack.hzip")); corebytes = 1.85e6 * 2
print(f"validation text: {len(raw):,} bytes, {ntok:,} tokens ({bpt:.2f} bytes/token)")
for k, v in bpb.items():
    print(f"  {k:42} {v:6.3f} bits/byte   ratio {8 / v:5.2f}:1")
big_xz = 1.98     # xz on 80 MB of WikiText tokens, hyperzip benchmark (KANSAI_PROTOCOL.md 9.5)
save = (big_xz - bpb["core + count memory (the pack)"]) / 8        # bytes saved per byte of text against a large-file xz
shared = pack + corebytes
print(f"\nshared dictionary: the pack as .hzip {pack / 1e6:.0f} MB (+ {corebytes / 1e6:.1f} MB of core weights); rebuilt in about 135 s on one CPU thread; tables 3.0 GB in RAM")
print(f"against a large-file xz ({big_xz} bits/byte, from the hyperzip benchmark) the pair saves {100 * save * 8 / big_xz:.0f} % of the compressed size; "
      f"the shared {shared / 1e6:.0f} MB pays for itself after {shared / save / 1e9:.1f} GB of text compressed this way")
print("not built: an arithmetic coder, and bit-identical probabilities on the sending and receiving machines (the batch-invariant kernels exist for the neural part; the count part is integer arithmetic).")
json.dump(dict(bytes=len(raw), tokens=ntok, bits_per_byte=bpb, pack_hzip_bytes=pack, break_even_bytes=float(shared / save)), open(os.path.join(HERE, "results", "g1", "h2.json"), "w"), indent=1)
