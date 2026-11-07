"""Compressing a trained model's `Linear` layers to 4-8 bit packed weights.

    report = kansai.compress.quantize_model(model, "q4nl")

replaces every `nn.Linear` reachable from `model` (through attributes and
lists, the same paths `Module.named_parameters` walks) with an
`nn.PackedLinear`, in place. The packed layers run directly on the
compressed weights; see `kansai.llm` for loading billion-parameter
language models this way straight from disk.

Formats: "q8" (8.25 bits/weight at group 64), "q4" (uniform 4-bit) and
"q4nl" (NormalFloat 4-bit, 4.25 bits/weight), plus "f16" / "bf16" for a
plain 2x. Embeddings, norms, biases and convolutions are left alone.
"""

from .nn import Linear, Module, PackedLinear


def quantize_model(model, fmt="q4nl", group=64, clip_search=True, skip=None):
    """Replace every Linear in `model` by a PackedLinear (in place).

    `skip(name, layer) -> bool` keeps chosen layers in full precision
    (commonly the last classifier layer); names are attribute paths like
    "layers.2". Returns a dict with the converted layer names, the float32
    bytes they used (`bytes_before`), the packed bytes now (`bytes_after`)
    and their ratio (`compression`)."""
    if isinstance(model, Linear):
        raise ValueError("quantize_model: pass a model containing Linears, or use PackedLinear.from_linear")
    report = {"layers": [], "bytes_before": 0, "bytes_after": 0}

    def convert(value, name):
        if isinstance(value, Linear):
            if skip and skip(name, value):
                return value
            packed = PackedLinear.from_linear(value, fmt, group, clip_search)
            report["layers"].append(name)
            report["bytes_before"] += value.weight.numel() * 4
            report["bytes_after"] += packed.weight.nbytes
            return packed
        if isinstance(value, Module):
            for key, child in list(vars(value).items()):
                new = convert(child, f"{name}.{key}" if name else key)
                if new is not child:
                    setattr(value, key, new)
        elif isinstance(value, (list, tuple)):
            items = [convert(v, f"{name}.{i}") for i, v in enumerate(value)]
            return tuple(items) if isinstance(value, tuple) else items
        return value

    convert(model, "")
    report["compression"] = report["bytes_before"] / max(report["bytes_after"], 1)
    return report
