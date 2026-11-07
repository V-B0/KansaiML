"""Chat with a language model running on compressed weights.

    python3 examples/llm/chat.py /path/to/Qwen2.5-1.5B-Instruct --format q4nl
    python3 examples/llm/chat.py /path/to/model --save /path/to/compressed   # quantize once ...
    python3 examples/llm/chat.py /path/to/compressed                        # ... then start instantly

The model is a GGUF file (llama.cpp / Ollama), an Ollama reference
(`ollama:qwen2.5-coder:7b`, read straight from ~/.ollama -- nothing is
copied or converted), a Hugging Face checkpoint directory (config.json,
*.safetensors, tokenizer.json), or a directory written by --save.

    python3 examples/llm/chat.py ollama:qwen2.5-coder:7b
    python3 examples/llm/chat.py ollama:qwen2.5-coder:14b --speculative lookup
    python3 examples/llm/chat.py ollama:qwen2.5-coder:7b --draft /path/to/Qwen2.5-1.5B-Instruct
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from kansai import llm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="GGUF file, ollama:<name>:<tag>, or a model directory")
    ap.add_argument("--format", default="q4nl", choices=["q4nl", "q4", "q8", "bf16", "f16"],
                    help="weight format when quantizing a Hugging Face checkpoint (default q4nl, 4.25 bits/weight)")
    ap.add_argument("--head-format", default="q8", help="format of the output (lm_head) matrix")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--edge-layers", type=int, default=0,
                    help="keep the first and last N layers at 8 bits (a little larger, noticeably closer to full precision)")
    ap.add_argument("--save", metavar="DIR", help="write the compressed model to DIR and exit")
    ap.add_argument("--max-len", type=int, default=4096, help="context length to allocate")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repeat-penalty", type=float, default=1.05)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--system", default=None, help="system prompt")
    ap.add_argument("--prompt", default=None, help="answer one prompt and exit instead of chatting")
    ap.add_argument("--raw", action="store_true", help="treat --prompt as raw text to continue (no chat template)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speculative", choices=["off", "lookup"], default="off",
                    help="draft tokens by n-gram lookup in the conversation and verify several per pass "
                         "(output is identical to plain decoding; faster when the reply repeats the context)")
    ap.add_argument("--draft", metavar="MODEL", help="a small model with the same tokenizer to draft with (implies speculative decoding)")
    ap.add_argument("--draft-k", type=int, default=4, help="at most this many guessed tokens per pass")
    args = ap.parse_args()

    t0 = time.time()
    is_gguf = args.model.startswith("ollama:") or os.path.isfile(args.model)
    model = llm.load(args.model, verbose=True) if is_gguf or llm.is_compressed(args.model) else \
        llm.load(args.model, fmt=args.format, head_fmt=args.head_format, group=args.group, verbose=True, edge_layers=args.edge_layers)
    print(f"model ready in {time.time() - t0:.1f}s: {model.num_parameters() / 1e9:.2f}B parameters, "
          f"{model.nbytes() / 2**30:.2f} GiB of packed weights", flush=True)
    if args.save:
        llm.save_compressed(model, args.save, source_dir=args.model)
        print(f"saved compressed model to {args.save}")
        return

    tok = llm.load_tokenizer(args.model)
    fmt = llm.detect_chat_format(tok)
    stop = {i for i in (tok.eos_id, tok.vocab.get("<|im_end|>"), tok.vocab.get("<|eot_id|>")) if i is not None}
    if args.draft or args.speculative == "lookup":
        draft = llm.ModelDraft(llm.load(args.draft, fmt="q4nl"), args.max_len) if args.draft else llm.PromptLookup(min_ngram=2)
        sess = llm.SpeculativeSession(model, draft, draft_k=args.draft_k, max_len=args.max_len, seed=args.seed)
    else:
        sess = llm.Session(model, max_len=args.max_len, seed=args.seed)

    def respond(ids):
        stream = llm.TokenStream(tok)
        def show(t):
            print(stream.push(t), end="", flush=True)
        g = sess.generate(ids, max_new_tokens=args.max_new, temperature=args.temperature, top_k=args.top_k,
                          top_p=args.top_p, repetition_penalty=args.repeat_penalty, stop_ids=stop, on_token=show)
        print(stream.flush(), flush=True)
        extra = f", {100 * sess.acceptance():.0f}% of guesses accepted" if hasattr(sess, "acceptance") else ""
        print(f"  [{g.prefill_tokens} prompt tokens @ {g.prefill_tps:.0f} tok/s, "
              f"{g.decode_tokens} generated @ {g.decode_tps:.1f} tok/s{extra}]", flush=True)
        return g.ids

    if args.prompt is not None and (args.raw or fmt is None):
        print(args.prompt, end="")
        respond(tok.encode(args.prompt))
        return

    system = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(system)

    def turn(user):
        messages.append({"role": "user", "content": user})
        text = llm.apply_chat_template(messages, fmt, bos=tok.bos_token or "")
        reply = respond(tok.encode(text, add_special_tokens=False))
        messages.append({"role": "assistant", "content": tok.decode(reply, skip_special_tokens=True)})

    if args.prompt is not None:
        turn(args.prompt)
        return
    while True:
        try:
            user = input("\n> ").strip()
        except EOFError:
            break
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            messages[:] = system
            sess.reset()
        elif user:
            turn(user)


if __name__ == "__main__":
    main()
