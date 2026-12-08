#!/bin/sh
# Round 13 explore 1: the step 2e rule batch on the CONTROL network uniform10 (10 x 20, outside links spread evenly
# over all community pairs; DECISIONS 'Explore 1 control network', 'Explore 1 n_star grid', 'Explore 1 reading').
# FROZEN code (frozen/, PYTHONPATH = frozen/ only). 640 validation jobs (20 training worlds x 25 runs), then 640 eval
# jobs (20 eval worlds x 50 runs): 8 cells x 20 worlds x {setting I, II} x {--signal-rules (step 2 rules + E1 with the
# uniform10 n_star grid + E2), --e3-rules (never / m1 / m2 + the 15 E3 rules)}, all --network uniform10.
# Same jobs as ring10/ (only the label differs); the ring batch took 2.5 h + 5.2 h at -P 11.
# Mode `after`: wait for the step 2f PPO chain's "chain end" line (ppo_ring10/log_r13_ppo_ring10.txt), then run.
# Mode `now`: run at once; refuses to start while a PPO job (community_ppo) is running, so two big batches never overlap.
# Second argument: parallel jobs (default 4; more only with Le Minh's OK, claude-research.md section 3).
# Launch from the repo root under ONE caffeinate -i (the wait is inside it), e.g.:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/uniform10/run_chain_uniform10.sh after 11 \
#       > reinforcement_learning/data/rl_community/uniform10/log_r13_uniform10.txt 2>&1 &
# The runner skips any output file that exists, so a stopped chain can be launched again as is.
D=reinforcement_learning/data/rl_community/uniform10
F=$D/frozen
PPO_LOG=reinforcement_learning/data/rl_community/ppo_ring10/log_r13_ppo_ring10.txt
MODE=${1:-}
P=${2:-4}
case "$MODE" in now|after) ;; *) echo "usage: sh $0 now|after [parallel jobs, default 4]"; exit 2;; esac
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2;; esac
if [ "$P" -lt 1 ] || [ "$P" -gt 14 ]; then echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2; fi
if [ ! -f "$F/reinforcement_learning/run_community_rules.py" ]; then echo "no frozen runner in $F; run from the repo root"; exit 2; fi

wait_ppo() {
  echo "waiting for the step 2f chain end ($PPO_LOG) $(date '+%Y-%m-%d %H:%M')"
  # A missing log (2f not launched yet) makes grep fail quietly, so the loop keeps waiting.
  while ! grep -q 'chain end' "$PPO_LOG" 2>/dev/null; do sleep 60; done
  echo "step 2f chain ended; continue $(date '+%Y-%m-%d %H:%M')"
}
run_jobs() {
  echo "$1 start $(date '+%Y-%m-%d %H:%M') (-P $P)"
  xargs -P "$P" -L 1 sh -c "PYTHONPATH=$F .venv/bin/python $F/reinforcement_learning/run_community_rules.py \"\$@\"" _ < "$D/jobs_$1.txt"
  echo "$1 done $(date '+%Y-%m-%d %H:%M')"
}

echo "start $(date '+%Y-%m-%d %H:%M') mode $MODE, -P $P"
if [ "$MODE" = now ] && pgrep -f 'community_pp[o].py' > /dev/null; then
  echo "a community_ppo job is running; use mode 'after' (two big batches must not overlap)"; exit 1
fi
[ "$MODE" = after ] && wait_ppo
run_jobs validation
run_jobs eval
echo "chain end $(date '+%Y-%m-%d %H:%M'): $(ls $D/community_rules_uniform10_validation_*.csv 2>/dev/null | wc -l | tr -d ' ') validation, $(ls $D/community_rules_uniform10_eval_*.csv 2>/dev/null | wc -l | tr -d ' ') eval files (expect 640 + 640)"
