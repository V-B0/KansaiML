#!/bin/zsh
# R2 (KANSAI_PROTOCOL.md 12.2, procedure frozen 2026-11-03): Kimi K2 run on this laptop from the SSD.
# Start it only once the user has said to pause the other large process for the whole run (several hours): it pauses
# those services at the start and brings them back when it ends for any reason. Resumable: finished steps are kept.
cd "$(dirname "$0")"
F=/Volumes/PortableSSD/KansaiData/models/kimi-k2-instruct/Kimi-K2-Instruct-UD-Q2_K_XL-00001-of-00008.gguf
P=$HOME/KansaiData/venv/bin/python; D=results/r2; LOGITS=$HOME/KansaiData/r2/logits; LA=~/Library/LaunchAgents
mkdir -p $D $LOGITS logs
# the other large process's launch agents, by label, from a local file kept out of the repository (one label per line)
AGENTS=(${(f)"$(cat ~/.kansai/pause_agents 2>/dev/null)"})
restore() { for s in ${(Oa)AGENTS}; do launchctl load $LA/$s.plist 2>/dev/null; done; echo "services restored $(date '+%F %T')"; restored=1; }
trap '[ -n "$restored" ] || restore' EXIT
trap 'echo "stopped by a signal $(date +%T)"; exit 1' INT TERM HUP

# Preflight: the file, the drive's link, memory.
for i in 1 2 3 4 5 6 7 8; do [ -f "${F/00001-of/0000$i-of}" ] || { echo "missing shard $i"; exit 2; }; done
resets=$(/usr/bin/log show --last 10m --predicate '(eventMessage CONTAINS[c] "usb reset" OR eventMessage CONTAINS[c] "USB device reset") AND process != "log"' 2>/dev/null | grep -ci reset)  # `log` records its own command line
[ "$resets" -gt 0 ] && { echo "the kernel logged $resets USB resets in the last 10 minutes: not trusting the drive"; exit 2; }
echo "pausing $(date '+%F %T')"
for s in $AGENTS; do launchctl unload $LA/$s.plist 2>/dev/null; done
for i in {1..30}; do
  w=$(vm_stat | awk '/Pages wired down/{gsub(/\./,"",$4); print int($4*16384/1e9)}')
  [ "$w" -lt 6 ] && break
  sleep 2
done
sleep 60
echo "wired $w GB, swap: $(sysctl -n vm.swapusage)"

step() {  # name, output, command...
  local name=$1 out=$2; shift 2
  [ -f "$out" ] && { echo "$name: done before"; return 0; }
  echo "$name start $(date +%T), swap: $(sysctl -n vm.swapusage)"
  "$@" || { echo "$name failed with $? $(date +%T)"; exit 1; }
  echo "$name end $(date +%T)"
}
step measure   $D/read.json      $P -u r2_run.py measure --gguf $F --out $D/read.json
step reference $D/reference.json $P -u r2_run.py reference --gguf $F --out $D/reference.json
step kansai    $D/kansai.json    $P -u r2_run.py kansai --gguf $F --ref $D/reference.json --read $D/read.json --logits $LOGITS --out $D/kansai.json
step exact     $D/exact.json     $P -u r2_exact.py --gguf $F --ref $D/reference.json --logits $LOGITS --out $D/exact.json
step yarn      $D/yarn.json      $P -u r2_run.py yarn --gguf $F --ref $D/reference.json --out $D/yarn.json
$P r2_run.py verdict --dir $D
