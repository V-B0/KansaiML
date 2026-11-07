"""Running Llama-family language models on compressed weights."""

import os

from .compressed import is_compressed, load_compressed, save_compressed
from .config import LlamaConfig
from .gguf import GGUFFile
from .stream import WeightStream
from .gguf_model import load_gguf, ollama_model_path
from .generate import Generation, Session, perplexity
from .loader import load_model
from .speculative import ModelDraft, PromptLookup, SpeculativeSession
from .model import KVCache, LlamaModel
from .safetensors import SafeTensors, save_file
from .tokenizer import Tokenizer, TokenStream, apply_chat_template, detect_chat_format


def __getattr__(name):
    if name == "ExpertPool":            # imported on first use, so `python -m kansai.llm.pool` runs it fresh
        from .pool import ExpertPool
        return ExpertPool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load(path, **kwargs):
    """Load a model: a GGUF file or an Ollama reference ("ollama:qwen2.5-coder:7b"), a compressed
    Kansai model directory (instant, memory-mapped), or a Hugging Face checkpoint directory
    (quantized on the fly; see `load_model`)."""
    if path.startswith("ollama:"):
        path = ollama_model_path(path[len("ollama:"):])
    if os.path.isfile(path):
        return load_gguf(path, **{k: v for k, v in kwargs.items() if k == "verbose"})
    return load_compressed(path) if is_compressed(path) else load_model(path, **kwargs)


def load_tokenizer(path):
    """The tokenizer that goes with `load(path)`: read from the GGUF file itself, or tokenizer.json."""
    if path.startswith("ollama:"):
        path = ollama_model_path(path[len("ollama:"):])
    if os.path.isfile(path):
        return Tokenizer.from_gguf(GGUFFile(path))
    return Tokenizer.from_pretrained(path)


__all__ = ["WeightStream", "ExpertPool", "ModelDraft", "PromptLookup", "SpeculativeSession", "GGUFFile", "load_gguf", "ollama_model_path", "load_tokenizer", "LlamaConfig", "KVCache", "LlamaModel", "load", "load_model", "save_compressed", "load_compressed",
           "SafeTensors", "save_file", "Session", "Generation", "perplexity", "Tokenizer", "TokenStream",
           "apply_chat_template", "detect_chat_format"]
