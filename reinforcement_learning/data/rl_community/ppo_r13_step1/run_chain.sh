#!/bin/sh
# Round 13 step 1 chain: 32 train jobs, then 8 evaluates, on the FROZEN code of this folder only
# (PYTHONPATH = frozen/, nothing from the repo). Launched from the repo root under ONE caffeinate -i:
#   nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain.sh \
#       > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1.txt 2>&1 &
D=reinforcement_learning/data/rl_community/ppo_r13_step1
F="--flip-prob 0.01 --lr 0.003 --entropy-coef 0.003 --gae-lambda 0.8 --batch 60 --updates 333 --signal --output-dir $D"
echo "start $(date '+%Y-%m-%d %H:%M')"
xargs -P 4 -L 1 sh -c "PYTHONPATH=$D/frozen .venv/bin/python $D/community_ppo_group.py train \"\$@\" $F" _ < $D/jobs_train.txt \
  && echo "train done $(date '+%Y-%m-%d %H:%M'); evaluate starts" \
  && xargs -P 4 -L 1 sh -c "PYTHONPATH=$D/frozen .venv/bin/python $D/community_ppo_group.py evaluate \"\$@\" $F" _ < $D/jobs_eval.txt
echo "chain end $(date '+%Y-%m-%d %H:%M'): $(ls $D/*.npz 2>/dev/null | wc -l | tr -d ' ') npz, $(ls $D/community_ppo_eval_* 2>/dev/null | wc -l | tr -d ' ') eval files"
