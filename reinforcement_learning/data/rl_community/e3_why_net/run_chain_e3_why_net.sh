#!/bin/sh
# Q2 / D-b (DECISIONS 'Q2 / D-b', fixed before the run): step 4's toggle on the 10x20 networks ring10 and uniform10.
# 160 jobs = 2 networks x 4 cells (0.75 v_dom x settings I, II x lambda 0.1, 0) x 20 validation worlds, 25 runs each.
# Order, all under ONE caffeinate:
#   1. states  : base runs (gate: = the network's saved E3 rows) and the drawn states (u < 0.08 at O = 1-2 days);
#   2. cuts    : e3_wait.cut_points per network folder: N terciles, written once BEFORE any forced run;
#   3. effects : one forced run per state (gates as e3_why_v2).
# Checks 2026-12-08 (`e3_why_net.py checks`): K1-K5 PASS. Smoke (3 runs, world 3, setting I lambda 0.1): states 0.5 s,
# effects 9.7 s (about 0.17 s per forced run) on both networks -> about 2 + 45 min at -P 4.
# The hashes of every module the runner imports are written at the start and checked at the end.
# Launch from the repo root:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_net/run_chain_e3_why_net.sh 4 \
#       >> reinforcement_learning/data/rl_community/e3_why_net/log_e3_why_net.txt 2>&1 &
D=reinforcement_learning/data/rl_community/e3_why_net
RUN="PYTHONPATH=.:game:network_sis .venv/bin/python $D/e3_why_net.py"
MODULES="$D/e3_why_net.py reinforcement_learning/data/rl_community/e3_why_v2/e3_why_v2.py reinforcement_learning/e3_wait.py
reinforcement_learning/community_rl.py reinforcement_learning/community_ppo.py reinforcement_learning/rl_recommender.py
reinforcement_learning/case_signal.py reinforcement_learning/run_community_rules.py game/multiday_game.py game/network_game.py
network_sis/network_communities.py network_sis/sis_experiment.py"
P=${1:-4}
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number, got '$P'"; exit 2;; esac
echo "start $(date '+%Y-%m-%d %H:%M') -P $P, git $(git rev-parse --short HEAD)"
shasum -a 256 $MODULES > "$D/hashes_at_launch.txt"

echo "states start $(date '+%Y-%m-%d %H:%M')"
xargs -P "$P" -L 1 sh -c "$RUN states \"\$@\"" _ < "$D/jobs.txt" || { echo "states FAILED (a gate or a job error above); stop"; exit 1; }
N_STATES=$(ls $D/ring10/states_*.csv $D/uniform10/states_*.csv 2>/dev/null | wc -l | tr -d ' ')
[ "$N_STATES" = 160 ] || { echo "states: $N_STATES files, expected 160; stop"; exit 1; }
echo "states done $(date '+%Y-%m-%d %H:%M'): 160 files, every base run = its saved E3 row"

for NET in ring10 uniform10; do
  echo "cuts $NET"
  sh -c "$RUN cuts --network $NET" || { echo "cuts $NET FAILED; stop"; exit 1; }
done

echo "effects start $(date '+%Y-%m-%d %H:%M')"
xargs -P "$P" -L 1 sh -c "$RUN effects \"\$@\"" _ < "$D/jobs.txt" || { echo "effects FAILED (a job error above)"; }
N_EFFECTS=$(ls $D/ring10/effects_*.csv $D/uniform10/effects_*.csv 2>/dev/null | wc -l | tr -d ' ')
if shasum -a 256 -c --quiet "$D/hashes_at_launch.txt"; then echo "hashes unchanged"; else echo "FAIL: a module changed during the chain"; fi
echo "chain end $(date '+%Y-%m-%d %H:%M'): $N_STATES states + $N_EFFECTS effects files (expect 160 + 160)"
