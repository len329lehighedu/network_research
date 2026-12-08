#!/bin/sh
# Round 13 step 2e: the rule batch on the 10 x 20 ring (D13-3, D13-4), FROZEN code.
# 640 validation jobs (20 training worlds x 25 runs), then 640 eval jobs (20 eval worlds x 50 runs):
# 8 cells x 20 worlds x {setting I, II} x {--signal-rules (step 2 rules + E1 with the ring n_star grid + E2),
# --e3-rules (never / m1 / m2 + the 15 E3 rules)}. Smoke (-P 4): about 6 s per run for a signal job, 3.8 s for E3,
# i.e. about 65 CPU-hours in all: validation about 5.4 h and eval about 10.9 h at -P 4.
# Mode `now`: validation at once, then WAIT for the step 1 chain's "chain end" line, then eval.
# Mode `after`: wait for step 1's chain end first, then validation, then eval.
# Second argument: parallel jobs (default 4; more only with Le Minh's OK, claude-research.md section 2).
# Step 1's chain is waited for through any log_r13_step1_p*.txt in its folder (run_chain_p8.sh and run_chain_p11.sh
# write log_r13_step1_p8.txt / _p11.txt; the killed -P 4 start's log_r13_step1.txt has no "chain end" line).
# Launch from the repo root under ONE caffeinate -i (the wait is inside it), e.g.:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/ring10/run_chain_ring10.sh after 11 \
#       > reinforcement_learning/data/rl_community/ring10/log_r13_ring10.txt 2>&1 &
# The runner skips any output file that exists, so a stopped chain can be launched again as is.
D=reinforcement_learning/data/rl_community/ring10
F=$D/frozen
STEP1_DIR=reinforcement_learning/data/rl_community/ppo_r13_step1
MODE=${1:-}
P=${2:-4}
case "$MODE" in now|after) ;; *) echo "usage: sh $0 now|after [parallel jobs, default 4]"; exit 2;; esac
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2;; esac
if [ "$P" -lt 1 ] || [ "$P" -gt 14 ]; then echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2; fi

wait_step1() {
  echo "waiting for the step 1 chain end ($STEP1_DIR/log_r13_step1_p*.txt) $(date '+%Y-%m-%d %H:%M')"
  # An unmatched glob stays literal; grep then fails quietly and the loop keeps waiting.
  while ! grep -q 'chain end' $STEP1_DIR/log_r13_step1_p*.txt 2>/dev/null; do sleep 60; done
  echo "step 1 chain ended; continue $(date '+%Y-%m-%d %H:%M')"
}
run_jobs() {
  echo "$1 start $(date '+%Y-%m-%d %H:%M') (-P $P)"
  xargs -P "$P" -L 1 sh -c "PYTHONPATH=$F .venv/bin/python $F/reinforcement_learning/run_community_rules.py \"\$@\"" _ < "$D/jobs_$1.txt"
  echo "$1 done $(date '+%Y-%m-%d %H:%M')"
}

echo "start $(date '+%Y-%m-%d %H:%M') mode $MODE, -P $P"
[ "$MODE" = after ] && wait_step1
run_jobs validation
[ "$MODE" = now ] && wait_step1
run_jobs eval
echo "chain end $(date '+%Y-%m-%d %H:%M'): $(ls $D/community_rules_ring10_validation_*.csv 2>/dev/null | wc -l | tr -d ' ') validation, $(ls $D/community_rules_ring10_eval_*.csv 2>/dev/null | wc -l | tr -d ' ') eval files (expect 640 + 640)"
