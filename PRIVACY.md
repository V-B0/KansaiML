# Privacy

## KansaiML itself collects nothing

KansaiML has no telemetry, analytics, accounts, cookies or ads, and doesn't contact the project or anyone else on its
own. The only network connections are the ones you start:

- **Collaboration.** `kansai host`, `join`, `work` and `models get` connect to the run's host, which another person
  may run.
- **Installing.** `packaging/install.sh` and the macOS installer download from GitHub (and pip from PyPI), so GitHub's
  and PyPI's own privacy policies apply to those downloads.
- **Discovery.** `kansai join` without `--host` broadcasts a small question on your local network to find hosts with
  open invites.
- **The community run.** `kansai community`, and the app's "Check whether it's open" button, fetch one file from the
  KansaiML website (`v-b0.github.io/KansaiML/community.json`, hosted by GitHub Pages) and check its signature on your
  machine. Only when you ask, never in the background; the request carries nothing about you beyond what any web
  request does (your IP address reaches GitHub). The website itself sets no cookies, runs no analytics and loads
  nothing from other sites.

## What a run's host learns, and keeps

When your machine joins a run, the person hosting it gets the following. It's stored only on the host's machine, in
`~/.kansai/hosted/<run>/`.

| What | Where it's kept | How long |
|---|---|---|
| Your name in the run and this machine's name, as you or your computer gave them (often your real name, e.g. "Anna's MacBook") | `state.json` | Until the owner deletes the run |
| Your role, permissions and any limits the owner set for your machine | `state.json` | Until the owner deletes the run |
| A hash of your machine's secret (not the secret) | `state.json` | Until the owner deletes the run |
| Your IP address when you join, and if wrong codes from it caused a lockout | The address in `sources.jsonl`; the append-only log holds only a pseudonym | 90 days unless the owner changes it (`kansai retention DAYS`) |
| What your machine did: joining, key changes, model downloads, jobs done and rejected | `audit.jsonl`, `jobs/` | Until the owner deletes the run |
| If the owner bans you: a keyed pseudonym of each address you joined from (it can only be matched against an address someone already knows, with the host's key) | `state.json` | Until the ban is lifted; `kansai forget` leaves it, since erasing it would lift the ban |
| While `kansai work` runs: how much CPU, GPU and memory Kansai may use, and whether and why it's paused | The host's memory only | Until the host stops |
| Labels your machine computed for the run's jobs | `jobs/` | Until the owner deletes them |

Everyone in the run with the `view` permission can see members' names, roles, machine names and live status. Only
admins and the owner see the log, IP addresses included.

The host can't see your files, run code on your machine, or read anything outside what's listed above. Your machine
gives only what your limits allow (`kansai limits`), and `kansai leave` takes it out of the run. The record of what it
did stays in the host's log.

## If you run a run with other people

You decide why and how members' data is used, which in the EU and UK likely makes you its *data controller* under the
GDPR:
- Tell members what you collect and why. This page can serve as the factual part.
- Keep only what the run needs.
- Erase a member's data when they ask: `kansai remove` and then `kansai forget`. That erases their names, keys and
  addresses. The audit log keeps only random ids, so it stays whole without holding personal data.
- Keep addresses no longer than you need: `kansai retention DAYS`; the default is 90.

Share only models and data you're allowed to redistribute: `kansai models add` sends a model's files to every member
who fetches it, so its licence has to allow that.

This page describes what the software does. It isn't legal advice: if you run a public project with many volunteers,
get advice for your country.
