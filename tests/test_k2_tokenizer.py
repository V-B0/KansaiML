"""Kimi K2's pre-tokenizer ("kimi-k2"): Han runs alone, letters split at case changes, digits in threes. If K2's GGUF
header is on this machine, its tokenizer also gives llama.cpp's ids for R2's three prompts and its 513 held-out ids."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from kansai.llm import tokenizer as T

split = re.compile(T.translate_regex(T._KIMI_K2_RE)).findall
assert split("KansaiML runs 12345 tokens: 漢字テスト cat's HTTPServer\n\n") == \
    ["Kansai", "ML", " runs", " ", "123", "45", " tokens", ":", " ", "漢字", "テスト", " cat's", " HTTPServer", "\n\n"]
print("kimi-k2 splits: case changes, Han runs, digits in threes: OK")

K2 = os.path.expanduser("~/KansaiData/r2d/k2/Kimi-K2-Instruct-UD-Q2_K_XL-00001-of-00008.gguf")
REF = os.path.join(HERE, "..", "experiments", "protocol", "results", "r2", "reference.json")
if os.path.exists(K2) and os.path.exists(REF):
    from kansai.llm.gguf import GGUFFile
    tok = T.Tokenizer.from_gguf(GGUFFile(K2))
    ref = json.load(open(REF))
    assert all(tok.encode(p["prompt"], add_special_tokens=False) == p["prompt_ids"] for p in ref["prompts"])
    text = open(os.path.expanduser("~/KansaiData/r2d/wiki.txt"), encoding="utf-8").read()
    ids = tok.encode(text, add_special_tokens=False)
    assert ids[:len(ref["heldout_ids"])] == ref["heldout_ids"] and tok.decode(ids) == text
    print("K2's own tokenizer gives llama.cpp's ids for R2's prompts and 513 held-out ids: OK")
else:
    print("K2's header isn't here: skipped the comparison with llama.cpp")
