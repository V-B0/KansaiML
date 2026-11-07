# Security

## Reporting a vulnerability

Please report security problems privately: use GitHub's **Report a vulnerability** button on this repository's
Security tab (private vulnerability reporting). Don't open a public issue for them. Include what you found, how to
reproduce it, and what an attacker could do with it. Reports are answered on a best-effort basis; this is a one-person
open-source project with no bug bounty.

In scope: the `kansai` command line and Python package, collaboration (`kansai.net`, `kansai.collab`, `kansai.jobs`,
`kansai.models`), the file readers (GGUF, safetensors, hyperzip), the macOS app and installer, and the packaging and
release workflows. Out of scope: problems that need an attacker who already runs code as your user on your machine.

## How collaboration is protected

- **Joining.** An invite is 16 digits (15 random and a check digit), single-use by default, expires within 30 days
  (24 hours by default), and is stored only as a 100,000-round PBKDF2 hash. The code never crosses the network: the
  joiner proves it holds the code with an HMAC bound to the TLS certificate it sees, and the host proves the same back,
  so a machine in the middle fails both. Five wrong codes from one address (or one IPv6 /64) lock it out for 10
  minutes.
- **Sessions.** After joining, a machine pins the host's certificate and logs in with a 32-byte secret, of which the
  host stores only the SHA-256. The secret changes every week, in two steps that survive a crash, under a file lock.
- **Permissions.** Every request is checked against the sender's permissions at that moment. A restriction is lifted
  only by whoever placed it or someone who outranks them. An invite dies with its maker's authority. Suspending or
  removing a machine ends its sessions at once.
- **Data only.** Machines receive data in fixed formats (job, result and model files with strict parsers), never
  code. Shared models are GGUF, safetensors and JSON/text only; pickled weights, which can run code when loaded, are
  refused.
- **Every downloaded file is checked before it's used** (`kansai.scan`), and a file that fails is deleted.
  - GGUF headers are parsed with hard limits: 1 GiB of header, 2^20 keys, 2^22 tensors, strings and arrays up to 2^24,
    arrays nested at most 2 deep, at most 8 dimensions, alignment a power of two. Every tensor needs a known type and
    a shape that fits its data.
  - safetensors offsets and sizes must match the file.
  - JSON may be at most 64 MiB and nested at most 64 deep, with no `NaN`. Nesting is measured before the file is parsed.
- **Trust is earned.** A machine's results are checked in every window until 5 have been accepted, and again for a
  week after any is rejected; only then are they sampled. A machine that falsifies even one window early on is caught.
- **Bans.** An owner or admin can ban an address (an IPv6 address counts as its /64) or a user, which removes them
  and bans every address they joined from. Banned addresses can't join again; the ban is checked before an invite
  is even tried. Members already in from that address keep their access until they're removed. The ban list holds
  pseudonyms, not addresses.
- **Limits.**
  - Connections: 1,024 at once and 32 per address.
  - Before login: messages up to 64 KiB, numbers up to 20 digits, no `NaN` or `Infinity`.
  - Per machine: 4 sessions, 200 requests a second, one job at a time.
  - Status reports: a few hundred bytes.
  - Bad results: 3 failed results in a day suspend a machine.
  - Downloads: at most 100 GB unless raised.
  - Invites: 50 open per user.
- **Files.** Everything under `~/.kansai` is readable by you alone.
- **Checking this machine.** `kansai doctor` looks at KansaiML's own files and process, nothing else on the computer,
  and `join`, `host` and `work` refuse to start while it finds anything critical (`--unsafe` overrides, and says so).
  - Critical: running as root; anything in `~/.kansai` other users can read; a symlink there; KansaiML's code or its
    Python writable or owned by another user; `DYLD_INSERT_LIBRARIES`; a `PYTHONPATH` folder others can write to.
  - Warnings: `PYTHONSTARTUP` or `PYTHONINSPECT` set; a joined run without a well-formed pinned certificate.
  - `kansai doctor --fix` repairs the permissions. It never deletes anything.

  KansaiML doesn't scan computers for malware. Any member who wanted to cheat could fake the report, so it would
  prove nothing to a run. Scanning people's files would also break the promise in [PRIVACY.md](PRIVACY.md), and
  antivirus is its own craft. A run is protected instead by what it accepts: data in fixed formats, results that
  are checked, and members who can be removed and banned.
- **Releases.** Release checksums are signed with an Ed25519 key kept offline, and the installer refuses a release
  it can't verify against the key built into it. GitHub Actions are pinned to commits, and only the job that publishes
  a release can write to the repository.

## Known limits

- **A run's `state.json` lets anyone who reads it join with any open invite.** Over the network the stored hash, not
  the code, is what a joiner proves it knows. Keep a host's files private and invites short-lived. Only a
  password-authenticated key exchange (a PAKE) would remove this; Python's standard library has none.
- **Offline guessing.** Anyone who connects gets a transcript they can test guesses against offline: about 10^20
  hash operations for one code, which an invite's expiry makes impractical, not impossible.
- **TLS 1.2.** Apple's Python ships LibreSSL 2.8.3, which has no TLS 1.3. The ciphers are limited to ECDHE with AES-GCM
  or ChaCha20-Poly1305.
- **Secrets on disk.** They are stored in files only you can read, as SSH keys are, not in the macOS Keychain, whose
  prompts would stall an unattended `kansai work`.
- **The host and the owner are trusted by the run's members.** A host sees members' names, addresses and status (see
  [PRIVACY.md](PRIVACY.md)), and the owner decides who's in. A compromised host can't run code on members' machines but
  can send them wrong jobs or models within the limits above.
- **Signing.** The macOS app is signed ad hoc until a Developer ID certificate and notarisation are set up, so macOS asks
  before its first launch.

## Reviews so far

Five adversarial passes on 2026-11-03, each finding fixed and kept as a test. They are described in `DEVLOG.md`
(Collab 3 and Security 1–5) and `RESULTS.md`.
