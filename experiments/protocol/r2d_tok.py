"""Token ids for R2d's reuse logging, from llama.cpp's own tokenizer: Kansai has no 'deepseek-llm' pre-tokenizer.   python r2d_tok.py --gguf F --wiki TEXT --out IDS.json"""
import argparse, json, os, subprocess, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..")
SERVER, PORT = "/Applications/Ollama.app/Contents/Resources/llama-server", 49783
ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--wiki", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
srv = subprocess.Popen([SERVER, "-m", a.gguf, "--device", "none", "-ngl", "0", "-t", "2", "-c", "64", "-np", "1", "--no-warmup", "--port", str(PORT), "--host", "127.0.0.1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                break
        except Exception:
            time.sleep(1)
    texts = dict(wikipedia=open(a.wiki, encoding="utf8").read(), python=open(os.path.join(R, "python", "kansai", "llm", "model.py"), encoding="utf8").read())
    out = {}
    for k, v in texts.items():
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}/tokenize", json.dumps({"content": v, "add_special": False}).encode(), {"Content-Type": "application/json"})
        out[k] = json.load(urllib.request.urlopen(r, timeout=600))["tokens"]
    json.dump(out, open(a.out, "w"))
    print({k: len(v) for k, v in out.items()})
finally:
    srv.terminate(); srv.wait(30)
