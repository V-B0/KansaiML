# Installing KansaiML

The PyPI package is `kansaiml`; its import name and command are `kansai`. On a Mac it uses Accelerate and Metal. On
Linux it runs on the CPU, with OpenBLAS when that's installed.

| Way | Command for users | Status |
|---|---|---|
| Script (macOS, Linux) | `curl -fsSL https://raw.githubusercontent.com/V-B0/KansaiML/main/packaging/install.sh \| sh` | Tested on macOS with a local wheel. Needs the package on PyPI, or `KANSAI_SOURCE=git+https://github.com/V-B0/KansaiML` to build from source. |
| pip / pipx | `pipx install kansaiml` or `pip install kansaiml` | Wheels for macOS are built by the release workflow; on Linux pip builds from source (needs `build-essential python3-dev`, ideally `libopenblas-dev`). Not yet published. |
| apt (Debian, Ubuntu) | `sudo apt install kansaiml` after adding the repository (below) | `debian/build-deb.sh` and `debian/make-apt-repo.sh` written; CI builds and installs the .deb on Ubuntu 24.04. Not tested on this Mac. |
| Homebrew | `brew install v-b0/kansaiml/kansaiml` | `homebrew/kansaiml.rb.in` and `make-formula.sh` written, untested (no Homebrew here). |
| macOS app and installer | `KansaiML Installer.app` from a release | Built from `app/` and `installer/`; signed ad hoc only, so macOS asks for a right-click → Open on first launch until a Developer ID certificate and notarisation are set up. |

`install.sh` puts a private environment in `~/Library/Application Support/KansaiML` (macOS) or `~/.local/share/kansaiml`
(Linux) and links `kansai` into `~/.local/bin`. It never runs as root. `KANSAI_UNINSTALL=1` removes both; runs and
keys in `~/.kansai` stay. The script's header lists its other settings.

## What publishing needs (your accounts; nothing here publishes on its own)

0. **A signing key, once.** Run `swift installer/tools/sign.swift keygen ~/kansai-signing.key` and keep that file
   off the repository, backed up. Put the public key it prints into the repository variable
   `KANSAI_SIGNING_PUBKEY`, which builds it into the installer. The installer refuses any release whose checksums
   aren't signed by this key, so someone who gets into the GitHub account still can't ship a different app.
1. **A GitHub release.** Push a tag `vX.Y.Z` matching `version` in `pyproject.toml`. `.github/workflows/release.yml`
   builds the macOS wheels, app, installer and .deb, and attaches them with SHA-256 files. Then sign them from your own
   machine: `packaging/sign-release.sh vX.Y.Z ~/kansai-signing.key`. A repository secret `KANSAI_SIGNING_KEY` would let
   the workflow sign instead, but anyone who can change the workflows could use it too.
2. **PyPI.** Create the `kansaiml` project on PyPI and add this repository as a trusted publisher (workflow
   `release.yml`, environment `pypi`). Then set the repository variable `PUBLISH_PYPI` to `true`, and the release
   workflow uploads the wheels and the source archive. Until then `install.sh` needs `KANSAI_SOURCE`.
3. **apt.** Make a GPG key for signing (`gpg --quick-gen-key "KansaiML apt"`). Run
   `packaging/debian/make-apt-repo.sh <folder of .debs> <repo folder> <key id>` and publish the folder as static files,
   e.g. a GitHub Pages repository `V-B0/kansaiml-apt`. Users then run:

   ```
   curl -fsSL https://v-b0.github.io/kansaiml-apt/kansaiml.gpg | sudo tee /usr/share/keyrings/kansaiml.gpg > /dev/null
   echo "deb [signed-by=/usr/share/keyrings/kansaiml.gpg] https://v-b0.github.io/kansaiml-apt stable main" | sudo tee /etc/apt/sources.list.d/kansaiml.list
   sudo apt update && sudo apt install kansaiml
   ```

   A .deb is tied to its distribution's Python, so build one per Ubuntu/Debian release you support. Getting into
   Debian's or Ubuntu's own archives is a separate, much longer process.
4. **Homebrew.** Create a repository `V-B0/homebrew-kansaiml`, then after a release run
   `packaging/homebrew/make-formula.sh X.Y.Z ../homebrew-kansaiml`. Commit `Formula/kansaiml.rb` there after
   `brew install --build-from-source` and `brew test` pass.
5. **Signing the Mac app** (optional but removes the first-launch warning): an Apple Developer ID certificate and
   `notarytool`.
