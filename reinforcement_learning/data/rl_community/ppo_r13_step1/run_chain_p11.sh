#!/bin/sh
# Round 13 step 1 chain at -P 11 (Le Minh, 2026-12-06): same 32 train jobs, then 8 evaluates, same flags and FROZEN
# code as run_chain.sh (-P 4, started 16:12, killed 16:44 before any file was written; its log is log_r13_step1.txt).
# 32 jobs / 11 slots = 3 waves (11 + 11 + 10), as the Round 12 group batch (train 3 h 40). Replaces run_chain_p8.sh
# (written the same day, never launched: 8 slots need 4 waves). Launched from the repo root under ONE caffeinate -i:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain_p11.sh \
#       > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p11.txt 2>&1 &
D=reinforcement_learning/data/rl_community/ppo_r13_step1
F="--flip-prob 0.01 --lr 0.003 --entropy-coef 0.003 --gae-lambda 0.8 --batch 60 --updates 333 --signal --output-dir $D"
# Refuse to start on top of results: saved data is never overwritten (CLAUDE.md). Test the listing, not ls's exit
# status: ls fails as soon as ONE of the two patterns has no match, which would let the chain start.
if [ -n "$(ls $D/*.npz $D/community_ppo_eval_* 2>/dev/null)" ]; then echo "result files already in $D; not starting"; exit 1; fi
echo "start $(date '+%Y-%m-%d %H:%M') (-P 11)"
xargs -P 11 -L 1 sh -c "PYTHONPATH=$D/frozen .venv/bin/python $D/community_ppo_group.py train \"\$@\" $F" _ < $D/jobs_train.txt \
  && echo "train done $(date '+%Y-%m-%d %H:%M'); evaluate starts" \
  && xargs -P 11 -L 1 sh -c "PYTHONPATH=$D/frozen .venv/bin/python $D/community_ppo_group.py evaluate \"\$@\" $F" _ < $D/jobs_eval.txt
echo "chain end $(date '+%Y-%m-%d %H:%M'): $(ls $D/*.npz 2>/dev/null | wc -l | tr -d ' ') npz, $(ls $D/community_ppo_eval_* 2>/dev/null | wc -l | tr -d ' ') eval files"
