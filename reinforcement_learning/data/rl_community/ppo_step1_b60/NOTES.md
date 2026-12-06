# ppo_step1_b60 — step 1 final setting (setting C), lab notebook

Contents (2026-12-02, train 16:29-20:10, eval about 3 min; log `log_round12_ppo_step1_b60.txt`): setting C =
entropy 0, lambda_GAE 0.8, lr 3e-3, batch 60 x 333 updates, neutral start, seeds 0-3, all 8 cells, run from the frozen
copy `community_ppo_frozen.py` saved here. Result (DECISIONS 2026-12-02 'Step 1 result with setting C'): D3 passes
8/8; greedy map m1 in 31/32 networks, m2 in 1 (0.75 / lambda 0 seed 2).

## Visits replay for D3's decision agreement (2026-12-05, Claude, for Report 12 step 1)

Why: D3 (DECISIONS 2026-12-01) also asks for "the share of community-days decided like the best rule"; it had not
been computed (STATE step 1 coverage item 6). No training, no new policy: each cell's CHOSEN network (the eval file's
chosen_run / chosen_mode) is replayed on the same 20 eval worlds x 50 runs with the same seeds and rng([seed, 1]) as
`evaluate`, recording each community-day's own count O and decision.

Code: `reinforcement_learning/community_ppo_visits.py --setting C` (the step 4b replay, extended 2026-12-05 to the
2-input step 1 network; sha256 eb61251c0d5464cadf866b2d7cd45b6497211e8e4525adcd3702e2bb53d0ce87 at the run). Gate:
every replayed run must reproduce its saved rotating_path, or the script stops before writing.
Regression for the edit (settings I / II must be unchanged): setting I, 0.75 / lambda 0.1, rerun into a scratch folder
and compared byte for byte with the saved `ppo_step3_sig/community_ppo_visits_v07125_lam0100_eps010_ent0b60sig_d120.csv`.

Command (from the repository root, about 3 min per job, 2026-12-05):

    for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "--v $v --intro-rate $lam --setting C"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_ppo_visits.py "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/ppo_step1_b60/log_visits.txt

Outputs: `community_ppo_visits_<cell>_ent0b60_d120.csv` (columns own, visits, rotations, runs, chosen_run,
chosen_mode), log `log_visits.txt`. Read by `reinforcement_learning/summarize_round12.py step1` (share decided like
the best rule = sum over O of rotations if O >= m else visits - rotations, over all visits; it also checks that the
replay's rotating share equals the eval rows').

Result (run 18:23-18:31, log ends 'chain end'): 8/8 x 1000 runs reproduce the saved rotating_path; regression for
settings I / II byte-identical (cmp). Readings: `readings_step1.txt` (summarize_round12.py step1). Share of eval
community-days decided like the best rule: 0.50 v_dom 100.0 / 100.0 / 99.8 / 99.7%; 0.75: 100.0% (lambda 0, m2) /
88.7% (0.025, m2) / 100.0% (0.05, m1) / 82.6% (0.1, m2). Where m2 is best at lambda 0.025 and 0.1 the pick is a sampled
m1 network (see the step 1 table). Runs identical to the best rule (same payoff): 764 / 651 / 118 / 123 at 0.50;
906 / 0 / 1000 / 0 at 0.75. Setting C - first attempt: +80 [-47, +212] at 0.75 / lambda 0.1 (the earlier '+77' in
DECISIONS 2026-12-02 is C - m1).
