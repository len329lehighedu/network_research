#!/bin/sh
# Batch watcher for agent sessions.
#
# Run it as a background Bash command (run_in_background) right after launching a batch chain, so the
# session is woken when this script exits. It never touches the batch; it only reads `ps` and the log.
#   exit 0  the chain is gone: finished or stopped. Read the log ("chain end" line, errors) to tell which.
#   exit 1  no job process gained CPU time over STALL_CHECKS checks in a row: the Mac slept or is in a
#           dark wake (jobs crawl), or a job hangs. Check `ps -o time` against wall time; try
#           `caffeinate -u -t 5` to force a full wake, then restart this watcher.
#   exit 2  bad arguments, or the chain was not running when the watcher started.
#
# Usage: sh tools/watch_batch.sh <chain_pattern> <job_pattern> [log_file] [interval_s] [stall_checks]
#   chain_pattern  text unique to the chain's command line, usually the jobs file path (the chain's
#                  `sh -c '... < jobs.txt'` holds it for the whole run, waits included)
#   job_pattern    text in each job's command line, usually the runner script name
#   log_file       optional; its last lines are printed on exit
#   interval_s     seconds between checks (default 600)
#   stall_checks   checks without CPU progress before exit 1 (default 2, i.e. 20 min)
#
# Why per pid: summing CPU time over all job processes drops at every wave change (old jobs end, new
# ones start at 0), which gave a false stall on 2026-12-05 01:41. Here a new pid, or a pid whose CPU
# seconds grew, counts as progress.
# Lines holding "watch_batch" are dropped from every match: this watcher's own command line (and the
# shell that launched it) contains both patterns.

CHAIN=$1; JOB=$2; LOG=${3:-}; INTERVAL=${4:-600}; STALL_CHECKS=${5:-2}
if [ -z "$CHAIN" ] || [ -z "$JOB" ]; then
  echo "usage: sh tools/watch_batch.sh <chain_pattern> <job_pattern> [log_file] [interval_s] [stall_checks]"; exit 2
fi

chain_alive() { ps -axo command= | grep -F -- "$CHAIN" | grep -v -e watch_batch -e grep >/dev/null; }

# One line per job process: "<pid> <cpu seconds>". macOS `ps time=` is [[H:]M:]S(.ss); fold it to seconds.
snap() { ps -axo pid=,time=,command= | grep -F -- "$JOB" | grep -v -e watch_batch -e grep \
         | awk '{n = split($2, a, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + a[i]; printf "%s %d\n", $1, s}'; }

finish() {  # $1 = exit code, $2 = message
  echo "$2"
  if [ -n "$LOG" ] && [ -f "$LOG" ]; then echo "--- last lines of $LOG"; tail -n 5 "$LOG"; fi
  exit "$1"
}

if ! chain_alive; then finish 2 "chain matching '$CHAIN' is not running at watcher start $(date +%H:%M)"; fi
echo "watching '$CHAIN' (jobs '$JOB') every ${INTERVAL}s from $(date +%H:%M)"

prev=$(snap); stale=0
while :; do
  sleep "$INTERVAL"
  if ! chain_alive; then finish 0 "chain gone $(date +%H:%M)"; fi
  now=$(snap)
  if [ -n "$now" ]; then
    moved=$({ echo "$prev" | sed 's/^/P /'; echo "$now" | sed 's/^/N /'; } \
            | awk '$1 == "P" {p[$2] = $3} $1 == "N" {if (!($2 in p) || $3 > p[$2]) m = 1} END {print m + 0}')
    if [ "$moved" -eq 0 ]; then stale=$((stale + 1)); else stale=0; fi
  else
    stale=0  # between two chained batches (a wait loop) no job runs; that is not a stall
  fi
  if [ "$stale" -ge "$STALL_CHECKS" ]; then
    echo "$now"
    finish 1 "CPU STALL $(date +%H:%M): no job process gained CPU time in $((INTERVAL * STALL_CHECKS)) s"
  fi
  prev=$now
done
