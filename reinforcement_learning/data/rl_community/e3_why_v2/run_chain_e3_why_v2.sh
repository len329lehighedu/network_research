#!/bin/sh
# Round 13 step 4, standard method (DECISIONS 'Step 4 STANDARD METHOD', fixed before the run): past-only sampling.
# 80 jobs = 4 cells (0.75 v_dom x settings I, II x lambda 0.1, 0) x 20 validation worlds, 25 runs each.
# Order, all under ONE caffeinate:
#   1. states  : base runs (gate: = Round 12's saved E3 rows) and the drawn states (u < 0.08 at O = 1-2 days);
#   2. cuts    : e3_wait.cut_points on this folder: the N terciles, written once BEFORE any forced run;
#   3. effects : one forced run per state (gates: only (d, k) changes up to day d; first row = intervene's;
#                drawn states = the states file).
# Smoke 2026-12-07 12:58 (alone): 3 runs, 60 states: states job 0.9 s, effects job 10.4 s (0.16 s per forced run),
# so about 2 min + 20 min at -P 4 (about 29,700 forced runs).
# The hashes of every module the runner imports are written at the start and checked at the end.
# Launch from the repo root:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_v2/run_chain_e3_why_v2.sh 4 \
#       >> reinforcement_learning/data/rl_community/e3_why_v2/log_e3_why_v2.txt 2>&1 &
D=reinforcement_learning/data/rl_community/e3_why_v2
RUN="PYTHONPATH=.:game:network_sis .venv/bin/python $D/e3_why_v2.py"
MODULES="$D/e3_why_v2.py reinforcement_learning/e3_wait.py reinforcement_learning/community_rl.py
reinforcement_learning/community_ppo.py reinforcement_learning/rl_recommender.py reinforcement_learning/case_signal.py
reinforcement_learning/run_community_rules.py game/multiday_game.py game/network_game.py
network_sis/network_communities.py network_sis/sis_experiment.py"
P=${1:-4}
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number 1-4 in the daytime, got '$P'"; exit 2;; esac
echo "start $(date '+%Y-%m-%d %H:%M') -P $P, git $(git rev-parse --short HEAD)"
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
