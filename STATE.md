# STATE — current round (overwrite; keep ~60 lines)

Last updated: 2026-11-30 (step 4 scripts) · Round 11 · last commit `c2caf1c report 10` · Round 11 work is uncommitted.
Read at the start of every session. Durable choices are in [DECISIONS.md](DECISIONS.md); code layout and pitfalls in [CODE_MAP.md](CODE_MAP.md); emails in the Google Doc log (see CLAUDE.md).

## Wayne's latest request (Round 11, reply to the Round 10 email)
- Give Followers value through the dynamics, not a bonus: random outside introductions over a longer horizon (e.g. 120 days); under V3 a small daily chance of a random type switch. A per-Follower bonus is only a robustness check.
- Simple rules first, tuned on validation runs: always rotate, pure Nash, rotate the first T days, rotate a community while it has >= m cases. "If no single rule is best across v and introduction rates, RL likely has room."
- Per-community RL: each community, each day, rotation or pure Nash from its infected count and recent follow rate. Must beat the best tuned rule on held-out runs, paired intervals over worlds.
- Two figures: (a) cumulative payoff + Follower share over time for RL, best rule, always rotate, pure Nash, waves visible; (b) policy map of when RL rotates vs case count and follow rate.

## Checklist
- [x] Step 1: outside introductions (lambda) + type flips (epsilon) in `game/multiday_game.py` and `compare_world_once`; lambda = eps = 0 reproduces the saved d42 rows.
- [x] Step 2: simple rules, 320 files `community_rules_{validation,eval}_*_d120.csv`; summarizer `summarize_community_rules.py`.
- [x] Step 2b (our extension): follow-dependent m, hysteresis, exposure; 320 files `*_d120_extra.csv`.
- [x] Step 3: per-community RL (`reinforcement_learning/community_rl.py`), done 2026-11-30 06:40 (4 cores, 22:30 to 06:40). 32 train runs `rl_community/community_rl_v*_lam*_eps010_lr{0.5,2}_seed{0,1}{.npz,_curve.csv,_val.csv}`, 8 eval files `community_rl_eval_*_d120.csv`; log `reinforcement_learning/data/rl_community/log_round11_community_rl_p4.txt`. Summary: `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --rl`.
- [x] Step 4: figures, cell v = 0.5 v_dom, lambda = 0.05 (agreed with Le Minh 2026-11-30); scripts written by Claude at Le Minh's request, run by Le Minh 2026-11-30 09:52. (a) `figures/sub_fig/fig_community_rl_paths.png` from `figures_code/fig_community_rl_paths.py`, numbers in `figures/fig_community_rl_paths_log.txt`; (b) `figures/sub_fig/fig_community_rl_policy.png` from `figures_code/fig_community_rl_policy.py`, numbers in `figures/fig_community_rl_policy_log.txt`; (b) reads `rl_community/community_rl_visits_*_d120.csv` (8 cells) from `reinforcement_learning/community_rl_visits.py`, log `log_round11_community_rl_visits.txt` (all 8 x 1000 replayed runs equal their saved eval rows). Checked: day-120 values = the --rl / step 2 tables, rotating shares = eval rows.
- [ ] Step 3 start check (decided 2026-11-30, see DECISIONS): `community_rl.py --init m2|neutral` at 0.75 v_dom, lambda 0 / 0.025 / 0.1; 24 train runs + 6 evaluate jobs, log `rl_community/log_round11_community_rl_init.txt`. Le Minh fills the 2 blanks in `initial_theta`, runs the sanity check, then the batch. Summary of the results still to write.
- [ ] Report 11 (`reports/report11-*.md`) + row in `reports/README.md`. Draft so far: header, Setup, Step 2.
- [ ] Email draft `emails/round11-draft.md`, then cross-review in a fresh session against the report and Wayne's email.
- [ ] Le Minh commits Round 11 (code, data, logs, report, STATE.md).

## Results so far (move into Report 11)
Setting: V3, 200 people, 120 days, beta 0.04, gamma 0.2, L_day 10, c 0.05, eps 0.01, v = 0.5 / 0.75 v_dom (0.0475 / 0.07125), lambda in {0, 0.025, 0.05, 0.1}. Eval = 20 worlds x 50 paired runs, world-bootstrap CIs; T, m and every pick chosen on validation (20 training worlds x 25 runs).
- Step 2: "rotate a community while it has >= m cases" dominates. m1 - pure Nash: +1702 / +1674 / +1570 / +1144 at 0.5 (lambda 0 / .025 / .05 / .1); best m - pure Nash at 0.75: +2417 (m2) / +2211 (m2) / +1760 (m1) / +1507 (m2); 20/20 worlds everywhere. It wins on both fewer infections and more contacts. Always rotate - pure Nash fades with lambda (+656 down to -130 at 0.5); best T is erratic. Single rule (best average validation gain) = m1; regret of m1 vs the best rule in each cell: 0 in 5 cells, -9 / +231 / +174 at 0.75.
- Step 2b: nothing beats m1/m2 on eval (follow-dependent -227..+29, hysteresis -382..+100, exposure -16..-677); validation gains of the picks did not replicate (winner's curse). Expect RL ~ m1.
- Step 3: RL does NOT beat the best tuned rule. RL - best Wayne rule (eval, world CI): at 0.5 -57 [-162, +38] / +15 [-18, +50] / -32 [-71, +6] / +14 [-4, +34]; at 0.75 +51 [-233, +318] / -95 [-328, +159] / +31 [-109, +171] / -235 [-438, -38] (lambda 0 / .025 / .05 / .1). So 7 cells tie and 1 is worse. RL - pure Nash is +1158..+2468, 20/20 worlds, which is the m-rule's own gain. The learned greedy maps are m1: weighted by eval community-days, the RL decides unlike m1 on 0.02-0.54% at 0.5 and 0.10-1.78% at 0.75 (log of fig_community_rl_policy.py). It decides unlike m2, the best rule at 0.75 for lambda 0 / .025 / .1, on 11-20%, because it keeps rotating at 1 case. Most departures from m1 are in cells met on < 0.1% of community-days. The exception is 0.75 / lambda .05: pure Nash at 3-5 cases with follow 0.65-0.90 on 0.76% of community-days, with no measurable payoff effect (RL - m1 +31 [-109, +171]). At 0.75 RL never found m2 (it already trails on validation by 290 / 170 at lambda 0 / .1). Started from m1, it is not a winner's curse. This fits Wayne's own test: one simple rule (m1) is near-best everywhere, so RL has little room.
- Caveat for the email: the m-rule assumes exact same-day case counts per community (perfect surveillance).

## Open items
- Report 10 still has the stale heading "Code changes this round (uncommitted)".
- The Round 9 kappa = 2 exploration (+40 [27, 54] at 0.75) has never been shown to Wayne.
- Decided 2026-11-30: run the start check (m2 / neutral starts) before concluding; see the checklist. In the report and email, say the step 3 RL "started at m1 and stayed close to it", not "learned m1".
- Possible robustness checks after step 3: per-Follower bonus, eps grid, noisy case counts.
- Unknown whether the GitHub repo is public; if it is, STATE.md and DECISIONS.md are visible to Wayne.
