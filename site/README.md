# The KansaiML website

The site is built here and served by GitHub Pages from `docs/` on the main branch. It's drawn with the app's own
materials: its pixel face for titles, its stepped frames and palette, its sprites (`app/art/build_art.lua`) and two
ZMode animations (`site/zmode_sprites.sh`). Every benchmark number is read from the frozen runs' verdict files.

## Build

```bash
python3 site/build.py
```

Edit `site/index.html`, `style.css`, `site.js` or `community.js`, never `docs/` by hand: the build rewrites it (except
`docs/community.json`). To look at it locally, serve `docs/` (the page's signature check needs `localhost` or https):

```bash
python3 -m http.server 8765 --directory docs
```

## Publish (once)

On GitHub: Settings → Pages → Build and deployment → Source: **Deploy from a branch**, branch **main**, folder **/docs**.
The site appears at `https://v-b0.github.io/KansaiML/` a minute after each push.

## Open the community run (Kansai Odysseus 1.0)

The run stays invisible everywhere until its owner signs an announcement. The owner key was made on the owner's Mac with
`kansai community keygen`: it lives in `~/.kansai/owner/community.key`, and its public half is `OWNER_KEY` in
`python/kansai/community.py`, built into every copy of KansaiML and into the website. **Keep a copy of that key file
somewhere safe** (a password manager, an encrypted backup): without it no announcement can be signed, and a new key
means a new release.

When it's time:

```bash
kansai community announce --summary "One or two sentences on what the run is." \
    --opens 2026-12-01T18:00:00Z --how "How people join, in a sentence." \
    --host HOST:7651 --link "How to take part=https://github.com/V-B0/KansaiML"
python3 -m kansai community --file docs/community.json      # check it as every reader will
git add docs/community.json && git commit -m "Open Kansai Odysseus 1.0" && git push
```

The website, `kansai community` and the app's "Check whether it's open" button then show the run, each after checking
the signature against `OWNER_KEY`; an announcement anyone else writes is refused. To take it down, run
`kansai community announce --status closed ...` and push, or delete `docs/community.json` and push. `--status paused`
and `--status finished` keep it visible with that state, and `--expires` hides it after a date.
