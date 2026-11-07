---
name: Replication report
about: Run KansaiML's exactness check on your Mac and report whether it gives the same bits
labels: replication
---

Every KansaiML result so far comes from one M4 Pro. This report shows whether another Mac gives the same training bits.

**Run** (from a fresh clone, built as in the README, about 1–3 minutes):

```bash
python3 tests/exactness_check.py
```

**Your Mac:** chip, memory, macOS version, Python version, the commit you built (`git rev-parse --short HEAD`).

**Output** (all of it):

```
```

The CPU's fixed-order modes (`fixed`, and `fixed-neon` on a chip with SME) are designed to match on any Mac. `cpu`, `gpu`
and `gpu-fixed` may differ on another chip. Either way the result is useful.
