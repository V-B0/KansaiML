# KansaiML.app

A native macOS (SwiftUI) front end to the `kansai` command line: this Mac's limits, the runs it hosts or joined, their members and
invites, and giving the Mac to a run. It never reaches into Kansai's internals. Every action runs `kansai <command> ... --json` and reads
what it prints; when a command fails it prints `{"error": "..."}` and exits 1, and the app shows that message as is. The commands, flags
and JSON are the ones in `python/kansai/cli.py`.

```
./build.sh            # builds build/KansaiML.app (release build, Info.plist, icon, ad-hoc signature); KANSAI_VERSION sets the version (default 1.0.0)
swift build -c release
```

Needs the Swift toolchain (Command Line Tools are enough; no Xcode project) and macOS 14+.

## Finding `kansai`
In order: `$KANSAI_CLI` (a path, or a command line such as `/path/python -m kansai`), `kansai` on PATH, `~/.local/bin/kansai`,
`/opt/homebrew/bin/kansai`, `/usr/local/bin/kansai`, `~/Library/Application Support/KansaiML/venv/bin/kansai` (where the installer puts it).
An app started from the Finder gets a short PATH, which is why the fixed places are checked too. `kansai` runs without `PYTHONSTARTUP`,
`PYTHONINSPECT`, `PYTHONHOME`, `PYTHONEXECUTABLE`, `PYTHONUSERBASE` and `PYTHONBREAKPOINT`, and without `PYTHONPATH` unless `KANSAI_CLI` is
set (development). Ids and names from the host are checked against the shapes kansai makes (`u-`/`m-`/`i-` and 8 hex digits, run
names) before they reach a command line, positional values follow `--`, and option values are passed as `--opt=value`. From this
repository:

```
KANSAI_CLI="/path/to/venv/bin/python -m kansai" PYTHONPATH=$PWD/../python .build/release/KansaiApp
```

## Screens
A sidebar holds the sections, with every run listed under Runs; the top bar shows the page title and whether this Mac is hosting and
working. ⌘1 This Mac, ⌘2 Runs, ⌘3 Join a run, ⌘4 Work, ⌘R refresh, ⌘N new invite on a run's page; Esc closes the invite code and the
confirmations, Return submits Join.

- **This Mac**: `status` (name, chip, cores, memory, and the live reading: CPU and GPU in use, free memory, memory pressure), refreshed
  every 3 s while the page is shown. The limits are three sliders, the adaptive switch and the pause-below slider, saved with
  `limits --cpu --gpu --ram --adaptive on|off --pause-below`.
- **Runs**: the runs from `status`, `use NAME` ("Make current": `kansai` and Work act on the current run), and `create NAME --owner X`.
- **A run's page** (pick it in the sidebar). `host --json --port N [--no-discovery]` is started and stopped here (SIGINT stops it; its one
  JSON line gives the address and certificate fingerprint).
  - Members (`members --all`): one row per machine with a status square (online, paused with its reason, suspended, offline or
    removed), what it may use as three small meters with the floor and ceiling as ticks, and a ⋯ menu (permissions and rules,
    suspend or resume, remove). The owner's machine has no menu: on the host the command line acts as that machine.
  - Selecting a user (or a machine's "Permissions and rules…") opens an inspector on the right: role, the eight permissions as
    checkboxes (`grant`/`revoke`), and that member's contribution rule (`contribution WHO --min ... --max ...`).
  - Removing anything, and cancelling an invite, asks first and names what goes.
  - Invites: a new one (`invite --role --expires --uses`), shown once, large, with a Copy button and the `kansai join CODE` line; the
    open ones (`invites`, `cancel`).
  - Rules: the rule for every machine. `kansai` keeps the rules but has no command that lists them, so the sliders start from, and the
    page lists, the rules found in the audit log.
  - Log: `log --last 50`.
- **Join a run**: sixteen digits in four boxes of four. The last digit is a Luhn check digit (`check_digit`/`normalize_code` in
  `python/kansai/collab.py`, ported to `Core/InviteCode.swift`), so a typo shows as soon as the sixteenth digit is typed. Optional host
  address, machine name and user name. Runs `join CODE [--host] [--name] [--as]`.
- **Work**: starts and stops `work --json --interval S` for the current run and shows each report: the shares it may use as meters with
  the floor and ceiling as ticks (exact numbers in the help tag), or the reason it is paused. SIGINT stops it; if the host suspends or
  removes the machine, the command's error is shown.

The host and work processes the app started get SIGINT when it quits. Polling is one short `kansai` process every 3 s (6 s for the
member list), every 15 s while the app is in the background, and none on the Join page.

## Self-checks
```
.build/release/KansaiApp --shots shots              # renders every screen to PNG from the built-in demo data and quits (no window)
KANSAI_APP_DEMO=1 .build/release/KansaiApp          # the window on the built-in demo data instead of the command line
KANSAI_HOME=/tmp/scratch KANSAI_CLI=... .build/release/KansaiApp --selftest
```
The demo is a run "tinystories-1b" hosted here, with an owner, an admin, two workers (one machine paused with a reason, one suspended) and
one open invite. Its answers are JSON in cli.py's shapes and go through the app's own parsing, so the screenshots need no running host.
`--selftest` drives the app's model, without a window, against the real command line: it creates a run, saves limits, starts the host
through the long-running runner, makes an invite and checks its code, joins it from a second home (`$KANSAI_HOME/second`), grants,
revokes, changes the role, suspends and resumes that member, sets a rule for every machine and one for that user, removes its machine
through the confirmation, makes and cancels an invite, streams `work`,
stops both processes with SIGINT and checks the host removed its lock. It refuses to run without `KANSAI_HOME`, so `~/.kansai` is never
touched.

## Look
The pixel wordmark, stepped pixel panels, 16x16 sprites and a dark ground, in Kansai's red. The pixel art uses five colours: `040404` (dark), `5C0A0E` (maroon), `C81E28` (red), `FFB4A8`
(light), `6F7781` (grey); panels are `260406`/`360609`. Around them, tokens with one job each: secondary text is the light colour at 72 %
(6.2:1 on a panel), labels on red are `FFF1EE`, destructive text and outlines `FF7A70`, and two status colours, `5FBF7F` (online,
working, done) and `E3A73F` (paused, attention), used only for status squares, chips and meter fills. Red is the brand: the logo, the one
primary button of a panel, selection, and the in-progress step.

Three type roles. The 5x7 pixel face is display only: the wordmark, page titles, a run's name as its page title, invite-code digits.
Everything else is SF Pro in sentence case (11 / 12 / 13 / 15 / 20 pt), with tabular digits for numbers that change; SF Mono only for
literal data (ids, addresses, fingerprints, command lines). Every control draws a focus ring in the light colour; pixel text and sprites
carry accessibility labels (sprites inside a labelled button are hidden, the button's title says it), status squares say what they mean,
meters give their value and bounds.

The icons are drawn in Aseprite (`art/*.aseprite`) and exported to `Resources/sprites/*.png`: 16x16 white glyphs with a 1 px black
shadow, 24x24 red tiles in the logo's frame (the chosen sidebar section shows its tile; the others show the plain glyph), the 80x80
logo (drawn at 40 pt, its pixels exactly on a Retina screen) and the 48x48 Kansai Odysseus emblem (96 pt, on the empty Runs page and in
About KansaiML). `PixelIcon` draws `sprites/<name>.png` unsmoothed, at whole multiples of its pixels, and falls back to the older
palette sprites only for names without a PNG; `build.sh` copies the folder into the bundle. Glyphs sit on panel-coloured surfaces
(panels, the sidebar, button bases), never on the bare near-black ground, so their black shadow stays visible. For the fallback sprites,
edit `assets/icons.txt` / `assets/font.txt` (letters K M R L G) and run `python3 tools/gen_sprites.py` to regenerate
`Sources/KansaiApp/UI/SpriteData.swift`. `UI/Pixel.swift`, `UI/SpriteData.swift` and `UI/Theme.swift` are shared with the installer
through symlinks. `tools/make_icon.swift` makes `Resources/AppIcon.icns` from `../assets/KansaiML.png`, scaled up 10x without smoothing.
Nothing moves: the app watches this Mac's CPU and GPU, so its ground is a static dithered band drawn once per window size.

The app is signed ad hoc only. Until a Developer ID certificate and notarisation are set up, macOS asks for a confirmation on the first
start (right-click, Open) unless the installer removed the quarantine mark.
