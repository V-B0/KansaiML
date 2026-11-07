#!/bin/bash
# The website's two animated sprites, made with ZMode (the author's 2.5D sprite editor): the logo tile and the Kansai
# Odysseus emblem, each turned in 2.5D as a flat slab with a thin edge, swaying 28 degrees either way with an 8 degree
# tilt, 24 frames at 12 fps (a seamless loop). Run from the repository's root on a Mac that has ZMode built:
#   ZMODE=~/Desktop/ZMode/build/zmode site/zmode_sprites.sh
# ZMode's --export doesn't quit when it's done, so each run waits for the sheet's JSON and then closes the editor.
set -euo pipefail
cd "$(dirname "$0")/.."
ZMODE=${ZMODE:-$HOME/Desktop/ZMode/build/zmode}
OUT=site/assets/zmode
mkdir -p "$OUT"
sway="--depth flat --mirror-back --clip empty --key root,0,8,-28,0 --key root,12,8,28,0 --key root,24,8,-28,0"
export_sheet() {   # name sprite max-depth
    rm -f "${OUT:?}/${1:?}.json" "${OUT:?}/${1:?}.png"
    "$ZMODE" --open "$PWD/app/Resources/sprites/$2" --max-depth "0,$3,$3" $sway --export "$PWD/$OUT/$1.png,3,2,1,0" >/dev/null 2>&1 &
    local pid=$!
    for _ in $(seq 1 60); do [ -f "$OUT/$1.json" ] && break; sleep 0.5; done
    sleep 1
    kill "$pid" 2>/dev/null || true
    [ -f "$OUT/$1.json" ] || { echo "ZMode didn't export $1" >&2; exit 1; }
    echo "$OUT/$1.png"
}
export_sheet logo_sway logo.png 4
export_sheet ody_sway odysseus.png 3
