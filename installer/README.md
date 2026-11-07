# KansaiML Installer

A native SwiftUI installer drawn with the app's own pixels (`Pixel.swift`, `SpriteData.swift` and `Theme.swift` are symlinks into
`../app`, and `Resources/sprites` into `../app/Resources/sprites`; `build.sh` copies the sprites into the bundle), so it looks like
KansaiML.app: the logo and wordmark, SF Pro in sentence case for everything read, the steps as a checklist of drawn glyphs (a check
when done, a cross when failed, the step's own glyph while it runs or waits), one red primary button. The welcome screen has a slow, sparse ember drift below the content (none with Reduce Motion);
the other screens are still.

What it does, in order: looks up the latest release of the GitHub repository (`KansaiRepo` in its Info.plist, default `V-B0/KansaiML`),
checks that the release's `KansaiML-<version>-macos-arm64.zip.sha256` carries a valid Ed25519 signature (`.sha256.sig`) by the release
key built into the installer, downloads the zip, **refuses to go on unless it matches that signed checksum**, and unpacks it. A missing
or wrong signature stops everything before the package is downloaded.
The package holds `KansaiML.app` and `wheels/kansaiml-<version>-cp39-cp39-macosx_*_arm64.whl`. The app replaces `KansaiML.app` in
`/Applications` (or `~/Applications`, or a folder you choose), keeping the old copy until the new one is in place, and the quarantine mark
is removed from that one app, only once the signature has verified. The command line goes into its own virtual environment, `~/Library/Application Support/KansaiML/venv`,
made with `/usr/bin/python3 -I -m venv` and filled with `pip install --isolated --no-index --no-deps` from the wheel, so nothing is
downloaded for it. Every tool runs with `PYTHON*`, `PIP_*`, `DYLD_*`, `DEVELOPER_DIR`, `SDKROOT` and `TOOLCHAINS` removed from the
environment, `PATH=/usr/bin:/bin:/usr/sbin:/sbin` and `PIP_CONFIG_FILE=/dev/null`. An existing venv is reused only if it, its `bin`, its
`bin/python` and its `pyvenv.cfg` belong to you and aren't writable by group or others, and its python leads to `/usr/bin`, the Command
Line Tools or the venv itself; otherwise it goes to the Trash and is made again. `~/.local/bin/kansai` links to the venv's `bin/kansai`; a `kansai` that was already there and isn't a link is
moved to `kansai.before-kansaiml`. If `~/.local/bin` isn't on PATH (looked for in the process's PATH, `/etc/paths`, `/etc/paths.d` and
the usual shell files; the installer doesn't run your shell), it says so and gives the line to add to `~/.zshrc`:
`export PATH="$HOME/.local/bin:$PATH"`.

`/usr/bin/python3` is a stub that asks to install Apple's Command Line Tools when they are missing, so the installer looks for the real one
(`xcode-select -p`) before running it. Without it, or with a Python older than 3.9, it says to run `xcode-select --install` and doesn't
start. The wheel is built for CPython 3.9 (macOS's own); if a future Command Line Tools ships another Python, pip's refusal is shown as is.

It also updates (it shows when a newer release exists) and uninstalls: the app and the venv go to the Trash and the link is removed (only
if it points into the venv). `~/.kansai` (runs and keys; `$KANSAI_HOME` if set) is kept unless you tick the box.

## Signing
`tools/sign.swift` makes the key pair and the signatures (Ed25519 with CryptoKit; base64 throughout):

```sh
swift installer/tools/sign.swift keygen release.key          # writes the private key (0600, never overwrites), prints the public key
swift installer/tools/sign.swift pubkey release.key          # prints the public key again
swift installer/tools/sign.swift sign release.key FILE       # writes FILE.sig, prints its path
swift installer/tools/sign.swift verify PUBKEY FILE FILE.sig # exit 0 ("ok") or 1
KANSAI_SIGNING_PUBKEY=<public key> installer/build.sh --zip  # the key goes into Info.plist as KansaiSigningKey
```

A release publishes `<package>.zip`, `<package>.zip.sha256` and `<package>.zip.sha256.sig`. An installer built without
`KANSAI_SIGNING_PUBKEY` is a development build: it refuses every release from the network (its welcome screen says so).

```sh
installer/build.sh --zip          # builds "build/KansaiML Installer.app" and dist/KansaiML-Installer-macos.zip (both in installer/)
installer/tests/e2e.sh            # signed install, reinstall, untrusted venv, corrupt download, no checksum, no / foreign / stale signature,
                                  # built-in key, development build, local packages, uninstall: against a local fake release
.build/release/KansaiInstaller --snapshots <dir>                      # a PNG of every screen, rendered off screen
.build/release/KansaiInstaller --headless [--uninstall [--remove-data]]  # no window: prints the stages (scripting, tests)
```

`tests/e2e.sh` needs `app/build/KansaiML.app` (run `app/build.sh`; `KANSAI_APP` points elsewhere). It makes a test key pair, signs the
fake release with it, and packages that app with a stand-in
wheel made by `tests/make_wheel.sh` (a minimal pure-Python wheel named like the real one, written by hand with zip, whose `kansai` prints
its version), serves the release from 127.0.0.1 with `python3 -m http.server`, and keeps everything in a temp folder (`KEEP=1` leaves it).

Test hooks (environment): `KANSAI_INSTALL_API` (releases URL), `KANSAI_INSTALL_DIR` (app folder; also stops it looking at the real
`/Applications`), `KANSAI_INSTALL_ZIP` / `KANSAI_INSTALL_SHA256` (a package on disk), `KANSAI_INSTALL_NO_OPEN`, `KANSAI_INSTALL_NO_TRASH`,
`KANSAI_INSTALL_VENV` (the venv), `KANSAI_INSTALL_BIN` (the folder for the `kansai` link), `KANSAI_HOME` (the runs folder the uninstall
box removes), `KANSAI_INSTALL_VERBOSE` (stages to stderr as they happen). Two hooks change what is trusted, and apply only when the
releases URL is on loopback (or a file) or the package is on disk: `KANSAI_INSTALL_PUBKEY` (a test public key instead of the built-in
one; then every file of the release must be local too) and `KANSAI_INSTALL_ALLOW_UNSIGNED=1` (a development build without any key;
the quarantine mark then stays). A package on disk needs `<zip>.sha256` and `<zip>.sha256.sig` beside it unless unsigned is allowed.
Nothing is cached: every answer is read fresh.

The app is signed ad hoc only. Until a Developer ID certificate and notarisation are set up, macOS asks for a confirmation on the first
start (right-click, Open).
