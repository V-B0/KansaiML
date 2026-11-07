"""Builds KansaiML's website into docs/ (served by GitHub Pages from the main branch's /docs folder).

    python3 site/build.py

The site is drawn with the app's own materials, so the two stay one design:
- titles in the app's 5x7 pixel face (app/assets/font.txt), drawn as SVG with the app's one-pixel dark shadow;
- panels, buttons, wells and chips as 9-slice SVGs of the app's PixelFrame (stepped corners, black outline, maroon
  highlight) in its palette (app/Sources/KansaiApp/UI/Pixel.swift);
- the dithered band at the bottom of the ground (PixelBackground's 4x4 Bayer pattern);
- the app's sprites (app/Resources/sprites, from app/art/build_art.lua) and the ZMode sheets (site/zmode_sprites.sh).

Every benchmark number on the page is read from the frozen runs' verdict files (experiments/protocol/results), never typed.
docs/community.json is the community announcement written by `kansai community announce`; the build never touches it.
"""

import json
import os
import re
import shutil
import struct
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SITE, DOCS = os.path.join(ROOT, "site"), os.path.join(ROOT, "docs")
RES = os.path.join(ROOT, "experiments", "protocol", "results")
SPRITES = os.path.join(ROOT, "app", "Resources", "sprites")

# the app's palette (Pixel.swift)
DARK, MAROON, RED, LIGHT, GRAY = 0x040404, 0x5C0A0E, 0xC81E28, 0xFFB4A8, 0x6F7781
PANEL, PANEL_HI, INK, DANGER, OK, WARN = 0x260406, 0x360609, 0xFFF1EE, 0xFF7A70, 0x5FBF7F, 0xE3A73F


def rgb(h, a=255):
    return ((h >> 16) & 255, (h >> 8) & 255, h & 255, a)


def mix(fg, bg, t):
    """fg over bg at opacity t, as one opaque colour"""
    f, b = rgb(fg), rgb(bg)
    return tuple(round(f[i] * t + b[i] * (1 - t)) for i in range(3)) + (255,)


def write_png(path, w, h, px):
    """px(x, y) -> (r, g, b, a) or None for transparent"""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(px(x, y) or (0, 0, 0, 0))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)


# --- PixelFrame, as 9-slice images ---------------------------------------------------------------------------------

def inside(x, y, w, h, s, d=0):
    """PixelFrame(step: s) inset by d: stepped corners, two steps of s"""
    x, y, w, h = x - d, y - d, w - 2 * d, h - 2 * d
    if x < 0 or y < 0 or x >= w or y >= h:
        return False
    cx, cy = min(x, w - 1 - x), min(y, h - 1 - y)       # distance from the nearest vertical / horizontal edge
    return not ((cx < 2 * s and cy < s) or (cx < s and cy < 2 * s))


def frame(name, step, layers, corner=None, mid=4):
    """PixelFrame as a 9-slice SVG in CSS pixels: layers [(inset, colour)] painted outside in, each covering the frame
    inset by `inset` px (colour None: transparent). Vector rects with crisp edges, so the frame stretches without seams
    or resampling at any pixel density."""
    # each corner slice holds the deepest ring's stepped corner (its inset plus two steps), so the edge slices between
    # them are uniform and stretch cleanly
    need = max(d for d, _ in layers) + 2 * step
    corner = corner or need
    assert corner >= need, (name, corner, need)
    size = 2 * corner + mid
    def colour(x, y):
        col = None
        for d, c in layers:
            if inside(x, y, size, size, step, d):
                col = c
        return col
    rects = []
    for y in range(size):
        x = 0
        while x < size:
            c = colour(x, y)
            x0 = x
            while x < size and colour(x, y) == c:
                x += 1
            if c is not None:
                rects.append(f'<rect x="{x0}" y="{y}" width="{x - x0}" height="1" fill="#{c[0]:02x}{c[1]:02x}{c[2]:02x}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
           f'shape-rendering="crispEdges">{"".join(rects)}</svg>')
    path = os.path.join(DOCS, "assets", "frames", name + ".svg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(svg)


def frames():
    # in CSS px, the app's points: a panel's step is 3, its black outline 3, its lit edge 2. Corner slices: panels 11,
    # buttons, wells and the rail's selection 6, chips 3 (style.css uses the same numbers).
    frame("panel", 3, [(0, rgb(DARK)), (3, rgb(MAROON)), (5, rgb(PANEL))])
    frame("panel-hi", 3, [(0, rgb(DARK)), (3, rgb(MAROON)), (5, rgb(PANEL_HI))])
    frame("panel-red", 3, [(0, rgb(DARK)), (3, rgb(RED)), (5, rgb(PANEL))])          # the selected panel
    frame("btn-primary", 2, [(0, rgb(RED))], 6)
    frame("btn-primary-hover", 2, [(0, rgb(0xDA2C36))], 6)
    frame("btn-primary-down", 2, [(0, rgb(0xA8121B))], 6)
    frame("btn", 2, [(0, mix(LIGHT, PANEL, 0.5)), (2, rgb(PANEL))], 6)
    frame("btn-hover", 2, [(0, mix(LIGHT, 0x3D070B, 0.5)), (2, rgb(0x3D070B))], 6)
    frame("well", 2, [(0, rgb(MAROON)), (2, rgb(DARK))], 6)
    frame("nav-on", 2, [(0, rgb(RED)), (2, rgb(0x4A0A0F))], 6)
    for tone, stroke in (("neutral", mix(LIGHT, PANEL, 0.35)), ("ok", mix(OK, PANEL, 0.7)), ("danger", mix(DANGER, PANEL, 0.7)),
                         ("owner", rgb(RED)), ("warn", mix(WARN, PANEL, 0.7))):
        frame("chip-" + tone, 1, [(0, stroke), (1, None)], 3, mid=2)


def dither():
    """PixelBackground's band: 6 px cells (12 at 2x), a 4x4 Bayer threshold, denser toward the bottom"""
    bayer = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
    rows, cell = 16, 12
    col = mix(MAROON, DARK, 0.55)
    def px(x, y):
        r, c = y // cell, x // cell
        density = (r + 0.5) / rows
        return col if bayer[r % 4][c % 4] / 16 < density * 0.42 else None
    write_png(os.path.join(DOCS, "assets", "frames", "dither.png"), 4 * cell, rows * cell, px)


# --- the pixel face ------------------------------------------------------------------------------------------------

def load_font():
    font = {}
    for block in open(os.path.join(ROOT, "app", "assets", "font.txt")).read().strip().split("\n\n"):
        lines = block.strip("\n").split("\n")
        font[lines[0]] = lines[1:8]
    return font


FONT = load_font()


def pixel_svg(text, cls="px"):
    """`text` in the 5x7 face (6 cells per character) with the app's shadow one cell down and right, as an inline SVG
    whose width and height CSS sets from --cells (so the cell size is one CSS variable, --px)"""
    up = text.upper()
    lit = set()
    for i, ch in enumerate(up):
        g = FONT.get(ch)
        if g is None:
            continue
        for y, row in enumerate(g):
            for x, c in enumerate(row):
                if c == "#":
                    lit.add((i * 6 + x, y))
    w, h = max(1, len(up) * 6 - 1) + 1, 8
    shadow = {(x + 1, y + 1) for x, y in lit} - lit
    def path(cells):
        return "".join(f"M{x} {y}h1v1h-1z" for x, y in sorted(cells, key=lambda c: (c[1], c[0])))
    return (f'<svg class="{cls}" style="--cells:{w}" viewBox="0 0 {w} {h}" aria-hidden="true" focusable="false" '
            f'shape-rendering="crispEdges"><path class="px-shadow" d="{path(shadow)}"/><path class="px-glyph" d="{path(lit)}"/></svg>')


# --- the numbers ---------------------------------------------------------------------------------------------------

def data():
    a = json.load(open(os.path.join(RES, "mp1a", "mp1a_verdict.json")))
    b = json.load(open(os.path.join(RES, "mp1b", "mp1b_verdict.json")))
    bc = [json.load(open(os.path.join(RES, "mp1a_mlxbc", f"mlx_bf16_compiled_bc_s{s}.json"))) for s in (1, 2, 3)]
    d = {}
    for test, v in (("mp1a", a), ("mp1b", b)):
        s = v["summary"]
        d[f"{test}.verdict"] = v["verdict"]
        for fw in ("kansai", "mlx", "torch"):
            d[f"{test}.{fw}.step"] = f"{s[fw]['step_s']:.3f}"
            d[f"{test}.{fw}.mem"] = f"{s[fw]['peak_live_gb']:.2f}"
            d[f"{test}.{fw}.loss"] = f"{s[fw]['valid_after' if test == 'mp1b' else 'valid_loss']:.4f}"
            d[f"{test}.{fw}.tps"] = f"{s[fw]['tokens_per_s']:,.0f}"
        steps = {fw: s[fw]["step_s"] for fw in ("kansai", "mlx", "torch")}
        mems = {fw: s[fw]["peak_live_gb"] for fw in ("kansai", "mlx", "torch")}
        d[f"{test}.speed_vs_mlx"] = f"{steps['mlx'] / steps['kansai']:.2f}"
        d[f"{test}.speed_vs_torch"] = f"{steps['torch'] / steps['kansai']:.2f}"
        d[f"{test}.mem_vs_mlx"] = f"{mems['kansai'] / mems['mlx']:.2f}"
        # bar widths: a share of the largest value in each group, in whole percent
        for metric, vals in (("step", steps), ("mem", mems)):
            top = max(vals.values())
            for fw, x in vals.items():
                d[f"{test}.{fw}.{metric}_w"] = f"{round(100 * x / top)}"
        if test == "mp1b":
            d["mp1b.kansai.loss_before"] = f"{s['kansai']['valid_before']:.4f}"
            d["mp1b.correctness"] = f"{100 * v['bars']['correctness']['rel_diff_vs_transformers']:.3f}"
    d["version"] = re.search(r'^version = "([^"]+)"', open(os.path.join(ROOT, "pyproject.toml")).read(), re.M).group(1)
    d["mp1a.mlx_bc.loss"] = f"{sum(r['valid_loss'] for r in bc) / 3:.4f}"
    # MP1d: MP1b's comparison after the speed work (Kansai and MLX; PyTorch's step is MP1b's)
    v = json.load(open(os.path.join(RES, "mp1d", "mp1d_verdict.json")))
    sp, mem, rep = v["bars"]["1_speed"], v["bars"]["3_memory"], v["reported"]
    steps = {"kansai": sp["kansai_step_s"], "mlx": sp["mlx_step_s"], "torch": b["summary"]["torch"]["step_s"]}
    d["mp1d.verdict"] = v["verdict"]
    for fw, x in steps.items():
        d[f"mp1d.{fw}.step"] = f"{x:.3f}"
        d[f"mp1d.{fw}.step_w"] = f"{round(100 * x / max(steps.values()))}"
    d["mp1d.speed_vs_mlx"] = f"{steps['mlx'] / steps['kansai']:.2f}"
    d["mp1d.speed_vs_torch"] = f"{steps['torch'] / steps['kansai']:.2f}"
    d["mp1d.mem_vs_mlx"] = f"{mem['ratio']:.2f}"
    d["mp1d.kansai.loss"] = f"{rep['valid_after_mean']['kansai']:.4f}"
    d["mp1d.mlx.loss"] = f"{rep['valid_after_mean']['mlx']:.4f}"
    d["mp1d.same_bits"] = "every" if v["bars"]["2_same_bits_as_mp1b"]["passed"] else "not every"
    # MP1c: Qwen2.5-3B, which the others' standard setups don't fit
    v = json.load(open(os.path.join(RES, "mp1c", "mp1c_verdict.json")))
    arms = v["reported"]["arms"]
    d["mp1c.verdict"] = v["verdict"]
    st = {a: arms[a]["median_step_s"] for a in ("kansai", "mlx_ckpt", "torch_ckpt")}
    mm = {a: arms[a]["peak_live_gb"] for a in ("kansai", "mlx_ckpt", "torch_ckpt")}
    for a in st:
        d[f"mp1c.{a}.step"] = f"{st[a]:.2f}"
        d[f"mp1c.{a}.step_w"] = f"{round(100 * st[a] / max(st.values()))}"
        d[f"mp1c.{a}.mem"] = f"{mm[a]:.2f}"
        d[f"mp1c.{a}.mem_w"] = f"{round(100 * mm[a] / max(mm.values()))}"
        d[f"mp1c.{a}.loss"] = f"{arms[a]['valid_after']:.4f}"
    d["mp1c.vs_mlx_ckpt"] = f"{st['mlx_ckpt'] / st['kansai']:.2f}"
    d["mp1c.vs_torch_ckpt"] = f"{st['torch_ckpt'] / st['kansai']:.2f}"
    # the ledger's counts, from RESULTS.md's table
    table = open(os.path.join(ROOT, "RESULTS.md")).read().split("## Every test", 1)[1].split("\n## ", 1)[0]
    rows = [l for l in table.split("\n") if l.startswith("| ") and not l.startswith("| ID ") and not l.startswith("|---")]
    outcome = [l.split("|")[4].strip().strip("*") for l in rows]
    outcome = [o.replace("*", "") for o in outcome]
    n_pass = sum(1 for o in outcome if o.startswith("PASS") or o.endswith("run 4 PASS"))   # P3-lite: run 4 is its result
    n_fail = sum(1 for o in outcome if o.startswith("FAIL"))
    d["ledger.total"], d["ledger.pass"], d["ledger.fail"] = str(len(rows)), str(n_pass), str(n_fail)
    d["ledger.other"] = str(len(rows) - n_pass - n_fail)
    for k in ("pass", "fail", "other"):
        d[f"ledger.{k}_w"] = f"{100 * int(d['ledger.' + k]) / len(rows):.2f}"
    return d


# --- the page ------------------------------------------------------------------------------------------------------

def render(template, values):
    out = re.sub(r"\{\{px:([^}|]+)(?:\|([a-z-]+))?\}\}", lambda m: pixel_svg(m.group(1), "px " + (m.group(2) or "")), template)
    missing = []
    def val(m):
        if m.group(1) not in values:
            missing.append(m.group(1))
            return m.group(0)
        return values[m.group(1)]
    out = re.sub(r"\{\{([a-z0-9_.]+)\}\}", val, out)
    if missing:
        raise SystemExit(f"no value for {sorted(set(missing))}")
    return out


def main():
    os.makedirs(DOCS, exist_ok=True)
    frames()
    dither()
    values = data()
    html = render(open(os.path.join(SITE, "index.html")).read(), values)
    open(os.path.join(DOCS, "index.html"), "w").write(html)
    for f in ("style.css", "site.js"):
        shutil.copy(os.path.join(SITE, f), os.path.join(DOCS, f))
    # the page checks announcements against the key KansaiML itself trusts (python/kansai/community.py)
    key = re.search(r'^OWNER_KEY = "([0-9a-f]{64})"', open(os.path.join(ROOT, "python", "kansai", "community.py")).read(), re.M)
    if not key:
        raise SystemExit("python/kansai/community.py has no OWNER_KEY")
    js = open(os.path.join(SITE, "community.js")).read()
    assert "__OWNER_KEY__" in js
    open(os.path.join(DOCS, "community.js"), "w").write(js.replace("__OWNER_KEY__", key.group(1)))
    sp = os.path.join(DOCS, "assets", "sprites")
    os.makedirs(sp, exist_ok=True)
    for f in os.listdir(SPRITES):
        if f.endswith(".png"):
            shutil.copy(os.path.join(SPRITES, f), os.path.join(sp, f))
    zm = os.path.join(DOCS, "assets", "zmode")
    os.makedirs(zm, exist_ok=True)
    for f in os.listdir(os.path.join(SITE, "assets", "zmode")):
        shutil.copy(os.path.join(SITE, "assets", "zmode", f), os.path.join(zm, f))
    shutil.copy(os.path.join(ROOT, "assets", "KansaiML.png"), os.path.join(DOCS, "assets", "KansaiML.png"))
    open(os.path.join(DOCS, ".nojekyll"), "w").close()   # serve files as they are (no Jekyll)
    print(f"built docs/index.html ({len(html) // 1024} KB), {len(values)} numbers from the verdict files")


if __name__ == "__main__":
    main()
