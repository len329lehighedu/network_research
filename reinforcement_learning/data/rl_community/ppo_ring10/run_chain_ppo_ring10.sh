#!/bin/sh
# Round 13 step 2f: PPO on the 10 x 20 ring (DECISIONS 'Step 2f PPO on the ring'), FROZEN code.
# The Round 12 D9 learner unchanged (setting C, --signal), --network ring10, tag ent0b60sig -> ent0b60sig_ring10[_p050_lag2]:
# 64 train jobs (8 cells x settings II, I x seeds 0-3; 0.75 v_dom first) then 16 evaluates (one per cell and setting).
# Argument: parallel jobs (default 11, Le Minh's night setting). Launch from the repo root under ONE caffeinate -i:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_ring10/run_chain_ppo_ring10.sh 11 \
#       > reinforcement_learning/data/rl_community/ppo_ring10/log_r13_ppo_ring10.txt 2>&1 &
D=reinforcement_learning/data/rl_community/ppo_ring10
FZ=$D/frozen
P=${1:-11}
case "$P" in ''|*[!0-9]*) echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2;; esac
if [ "$P" -lt 1 ] || [ "$P" -gt 14 ]; then echo "parallel jobs must be a whole number 1-14, got '$P'"; exit 2; fi
COMMON="--flip-prob 0.01 --signal --tag ent0b60sig --network ring10 --output-dir $D"
TRAIN="--lr 0.003 --entropy-coef 0 --gae-lambda 0.8 --batch 60 --updates 333"
# Refuse to start on top of results: saved data is never overwritten (CLAUDE.md). Test the listing, not ls's exit status.
if [ -n "$(ls $D/*.npz $D/community_ppo_eval_* 2>/dev/null)" ]; then echo "result files already in $D; not starting"; exit 1; fi
echo "start $(date '+%Y-%m-%d %H:%M') (-P $P)"
xargs -P "$P" -L 1 sh -c "PYTHONPATH=$FZ .venv/bin/python $FZ/reinforcement_learning/community_ppo.py train \"\$@\" $TRAIN $COMMON" _ < $D/jobs_train.txt \
  && echo "train done $(date '+%Y-%m-%d %H:%M'); evaluate starts" \
  && xargs -P "$P" -L 1 sh -c "PYTHONPATH=$FZ .venv/bin/python $FZ/reinforcement_learning/community_ppo.py evaluate \"\$@\" $COMMON" _ < $D/jobs_eval.txt
echo "chain end $(date '+%Y-%m-%d %H:%M'): $(ls $D/*.npz 2>/dev/null | wc -l | tr -d ' ') npz, $(ls $D/community_ppo_eval_* 2>/dev/null | wc -l | tr -d ' ') eval files (expect 64 + 16)"
