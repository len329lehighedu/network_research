#!/bin/sh
# Round 13 step 4 (DECISIONS D13-7 and 'D13-7 made concrete'): why E3 waits.
# 80 jobs = 4 cells (0.75 v_dom x settings I, II x lambda 0.1, 0) x 20 validation worlds, 25 runs each.
# Order, all under ONE caffeinate:
#   1. states  : base runs (E3 everywhere) and the sampled states; each job stops on a gate failure
#                (base group payoff / rotating share != Round 12's saved E3 row of the same run);
#   2. cuts    : the N terciles of each cell, written once to n_cut_points.csv BEFORE any forced run;
#   3. effects : one intervene row per sampled state (the forced run of the other action).
# Mode `now`: start at once. Mode `after`: wait for the ring batch's "chain end" line first (step 2e).
# Second argument: parallel jobs (default 4; more only with Le Minh's OK, claude-research.md section 3).
# Smoke 2026-12-07 (beside the ring batch at -P 11): states job about 6.5 s, effects job about 54 s,
# so about 2 min + 18 min at -P 4.
# The code is NOT frozen: the hashes of every repo module it imports are written at the start and
# checked at the end ('hashes unchanged' or a FAIL line). Do not edit them while the chain runs.
# Launch from the repo root:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why/run_chain_e3_why.sh after 4 \
#       >> reinforcement_learning/data/rl_community/e3_why/log_e3_why.txt 2>&1 &
# Jobs skip an output file that exists, so a stopped chain can be launched again as is
# (cuts refuses to overwrite n_cut_points.csv: delete it only if the states files changed).
D=reinforcement_learning/data/rl_community/e3_why
RING_LOG=reinforcement_learning/data/rl_community/ring10/log_r13_ring10.txt
RUN="PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e3_wait.py"
MODULES="reinforcement_learning/e3_wait.py reinforcement_learning/community_rl.py reinforcement_learning/community_ppo.py
reinforcement_learning/rl_recommender.py reinforcement_learning/case_signal.py reinforcement_learning/run_community_rules.py
reinforcement_learning/bandit_toy.py game/game.py game/contact_value_payoff.py game/multiday_game.py game/network_game.py
network_sis/network_communities.py network_sis/sis_experiment.py"
MODE=${1:-}
P=${2:-4}
case "$MODE" in now|after) ;; *) echo "usage: sh $0 now|after [parallel jobs, default 4]"; exit 2;; esac
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2;; esac
if [ "$P" -lt 1 ] || [ "$P" -gt 14 ]; then echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2; fi

echo "start $(date '+%Y-%m-%d %H:%M') mode $MODE, -P $P, git $(git rev-parse --short HEAD)"
if [ "$MODE" = after ]; then
  echo "waiting for the ring batch's chain end ($RING_LOG) $(date '+%Y-%m-%d %H:%M')"
  # '^chain end': the ring log also holds 'waiting for the step 1 chain end (...)' from its own start, which
  # a plain 'chain end' matched, so the first launch (11:25) did not wait (stopped after 8 states jobs).
  while ! grep -q '^chain end' "$RING_LOG" 2>/dev/null; do sleep 60; done
  echo "ring batch ended; continue $(date '+%Y-%m-%d %H:%M')"
fi
shasum -a 256 $MODULES > "$D/hashes_at_launch.txt"

echo "states start $(date '+%Y-%m-%d %H:%M')"
xargs -P "$P" -L 1 sh -c "$RUN states \"\$@\"" _ < "$D/jobs.txt" || { echo "states FAILED (a gate or a job error above); stop"; exit 1; }
N_STATES=$(ls $D/states_*.csv 2>/dev/null | wc -l | tr -d ' ')
[ "$N_STATES" = 80 ] || { echo "states: $N_STATES files, expected 80; stop"; exit 1; }
echo "states done $(date '+%Y-%m-%d %H:%M'): 80 files, every base run = its saved E3 row"

sh -c "$RUN cuts" || { echo "cuts FAILED; stop"; exit 1; }

echo "effects start $(date '+%Y-%m-%d %H:%M')"
xargs -P "$P" -L 1 sh -c "$RUN effects \"\$@\"" _ < "$D/jobs.txt" || { echo "effects FAILED (a job error above)"; }
N_EFFECTS=$(ls $D/effects_*.csv 2>/dev/null | wc -l | tr -d ' ')
if shasum -a 256 -c --quiet "$D/hashes_at_launch.txt"; then echo "hashes unchanged"; else echo "FAIL: a module changed during the chain"; fi
echo "chain end $(date '+%Y-%m-%d %H:%M'): $N_STATES states + $N_EFFECTS effects files (expect 80 + 80)"
