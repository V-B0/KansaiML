## What and why

<!-- What this changes, and why. Link the issue if there is one. -->

## How it was checked

- [ ] The test suite passes: `for f in tests/test_*.py; do python3 "$f" || echo "FAILED: $f"; done`
- [ ] New code has tests against an independent reference (float64 NumPy, central differences, or `transformers`)
- [ ] A new GPU path's test asserts its kernel ran (`core.gpu_profile()` names)
- [ ] Touches kernels, autograd, ops or optimizers: `python3 tests/exactness_check.py --compare <your before>` is identical
      in every mode, or the description says which bits change and why
- [ ] No models, checkpoints or datasets added to the repository

## Numbers

<!-- Only if this claims speed, memory or quality: the machine, the command, before and after, more than one run.
     Against MLX or PyTorch-MPS: their versions and every optimizer setting. Runs that went badly are reported too. -->

## Notes for the reviewer

<!-- Anything tricky, anything not done, and whether an AI assistant wrote part of it. -->
