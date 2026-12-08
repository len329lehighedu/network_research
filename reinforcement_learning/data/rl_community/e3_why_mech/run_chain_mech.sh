#!/bin/sh
# Step 4 mechanism diagnostic (DECISIONS 'Step 4 mechanism diagnostic'): 80 jobs = 4 cells x 20 validation worlds,
# 25 runs each, at the step 4 states. Each job stops on a gate failure (G1 = step 4 rows, G2 replay = base, G3).
# Smoke: about 2.5 s per run, so about 65 s per job, about 25 min at -P 4.
# Launch from the repo root under ONE caffeinate -i:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_mech/run_chain_mech.sh 4 \
#       >> reinforcement_learning/data/rl_community/e3_why_mech/log_mech.txt 2>&1 &
M=reinforcement_learning/data/rl_community/e3_why_mech
P=${1:-4}
MODULES="reinforcement_learning/e3_wait.py $M/e3_mechanism.py reinforcement_learning/community_rl.py
reinforcement_learning/community_ppo.py reinforcement_learning/rl_recommender.py reinforcement_learning/case_signal.py
reinforcement_learning/run_community_rules.py game/multiday_game.py game/network_game.py network_sis/network_communities.py
network_sis/sis_experiment.py"
echo "start $(date '+%Y-%m-%d %H:%M') -P $P, git $(git rev-parse --short HEAD)"
shasum -a 256 $MODULES > "$M/hashes_at_launch.txt"
xargs -P "$P" -L 1 sh -c "PYTHONPATH=.:game:network_sis .venv/bin/python $M/e3_mechanism.py \"\$@\"" _ < "$M/jobs.txt" \
  || echo "a job FAILED (see above)"
N=$(ls $M/mech_*.csv 2>/dev/null | wc -l | tr -d ' ')
if shasum -a 256 -c --quiet "$M/hashes_at_launch.txt"; then echo "hashes unchanged"; else echo "FAIL: a module changed during the chain"; fi
echo "chain end $(date '+%Y-%m-%d %H:%M'): $N mech files (expect 80)"
