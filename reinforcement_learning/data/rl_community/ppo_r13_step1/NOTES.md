# Lab notebook: Round 13 step 1 — entropy bonus + E1 start check, own vs group reward (2026-12-06)

Step 1 fork of Round 13. Decisions: DECISIONS 'Round 13 setup' (D13-1, D13-2, 'Step 1 reading', fixed before the run).
Main log of the round: STATE.md, Round 13 checklist.

## Question

The professor (Round 13 email): PPO misses pre-emption (E1) at 0.50 v_dom with true counts. He suspects (a) the
per-community reward and (b) no entropy bonus. His test: add a small entropy bonus and start PPO at E1; if it leaves
E1 the problem is the objective, if it stays the problem is exploration. Round 12 already ran (a) with entropy 0
(`../ppo_step3_group/`: group reward, E1 start, 0/16 keep; own reward `../ppo_step3_e1/`: 4/16 keep). This batch adds
the entropy bonus 0.003 to both rewards.

## Code (frozen)

- `community_ppo_group.py` = `../ppo_step3_group/community_ppo_group.py` (sha1 6a926b06e2, the gated Round 12 group
  variant: repo `community_ppo.py` + `--reward {own, group}`; `group` = the day's payoff of all 200 people / 8).
- `frozen/` = copies of EVERY repo module the script imports (found by `runpy` + `sys.modules`), plus
  `community_ppo.py` and `summarize_community_rules.py` for the readings. All equal to the repo at commit 2010043
  (working tree clean for code). PYTHONPATH = `frozen/` ONLY, so a missing module fails loudly instead of falling back
  to the repo (the repo dirs are namespace packages, which would otherwise merge). Import check: ALL FROZEN.
- Why frozen: the step 2 fork edits shared modules (`network_communities.py`, `run_community_rules.py`) while this runs.
- sha256 (first 12): see `hashes.txt`.

## Gates (16:15-16:30), PASS

- **Train, entropy 0** (`gate_smoke/`, `gate_smoke_check.py`): 2 updates x batch 60, `--runs 1`; the header and update
  rows 0-1 of the curve are identical, as text, to the saved Round 12 curves: own reward lam 0 seed 0 and lam 0.1 seed 1
  (`ppo_step3_e1`), group reward the same two (`ppo_step3_group`).
- **Entropy 0.003:** update-0 play identical to entropy 0 (play comes before the update), `entropy_coef_used` 0.003 in
  the curve, update 1 differs (entropy 0.2808 vs 0.2864 own; 0.3369 vs 0.3517 group).
- **Evaluate** (`gate_eval/`): the frozen code's `evaluate` on copies of the saved Round 12 networks (lam 0, 4 seeds,
  own and group) writes eval files byte-identical to the saved ones (1000 runs each). This covers the evaluation code
  path, which changed in the repo after Round 12's batch (E3 kind added).
- **Readings script** `r13_readings.py --dry` (new arms pointed at their entropy-0 twins) reproduces the Round 12
  readings: keep 4/16 and 0/16; GE1 - E1 rule -530 [-667, -396] ... -319 [-463, -182]; own pick - E1 -379 ... -289.
- Trap met: the agent's Bash runs zsh, where an unquoted `$F` is NOT split into words (argparse then sees one
  argument). The chain runs under `sh`, which splits.

## Runs

- Cells: setting I (true counts), v = 0.50 v_dom = 0.0475, lambda 0 / 0.025 / 0.05 / 0.1, flip 0.01.
- Arms: OE3 = own reward, tag `ent003b60sige1`; GE3 = group reward, tag `ent003b60sige1grp`. Both E1 start
  (e1_m1_n2.20), entropy 0.003, seeds 0-3, setting C otherwise (lam_GAE 0.8, lr 3e-3, batch 60 x 333 updates,
  `--signal`). 32 train jobs (`jobs_train.txt`), then 8 evaluates (`jobs_eval.txt`), chain `run_chain.sh`.
- Readings: fixed in DECISIONS 'Step 1 reading' before the run; script `r13_readings.py` (output -> `readings_r13.txt`).
- Time: about 10 s per update at -P 4 (smoke), about 1 h per job, 8 waves -> about 8-9 h, plus about 5 min of evaluates.

## Log

- 2026-12-06 16:12 launched from the repo root:
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain.sh > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1.txt 2>&1 &`
  (pids: sh 72010, caffeinate 72012; -P 4). First wave at update 0: batch payoff 5466.43 (lam 0) / 3846.05
  (lam 0.025), bonus 0.0030 in the log. Expected end about 01:00-02:00 on 2026-12-07.
- Watcher: `sh tools/watch_batch.sh ppo_r13_step1/run_chain.sh ppo_r13_step1/community_ppo_group.py
  reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1.txt` (background task of the step 1 fork
  session; exit 0 = chain gone, 1 = stall, 2 = not running). Keep-awake requested from the app (session_idle).
- On the end: log must end with "chain end ...: 32 npz, 8 eval files" and no Traceback; then
  `PYTHONPATH=reinforcement_learning/data/rl_community/ppo_r13_step1/frozen .venv/bin/python reinforcement_learning/data/rl_community/ppo_r13_step1/r13_readings.py > reinforcement_learning/data/rl_community/ppo_r13_step1/readings_r13.txt`
  and read it by DECISIONS 'Step 1 reading'.
- 2026-12-06 16:39 PAUSED at Le Minh's request: `kill -STOP` on xargs 72014 and the 4 training processes
  72027 / 72040 / 72053 / 72066 (first wave, past update 150/333: own and group, lam 0 and 0.025, seed 0). Nothing
  killed, no file written yet. The watcher was stopped (a paused chain looks like a stall). caffeinate 72012 still runs
  and keeps the Mac from idle sleep. Resume: `kill -CONT 72027 72040 72053 72066 72014`, then re-arm the watcher.
  The seeds fix every random stream, so a pause does not change the results.
- 2026-12-06 16:44 KILLED for good at Le Minh's request (all 7 processes: sh 72010, caffeinate 72012, xargs 72014,
  pythons 72027 / 72040 / 72053 / 72066). No result file had been written (the first 4 jobs were at update 150-199);
  `log_r13_step1.txt` stays as the record of that start (no "chain end" line, because the chain was killed).
  Reason: Le Minh can give 8 cores from 23:00. Arithmetic: -P 4 from 23:00 ends about 06:30; -P 8 about 03:00-03:45
  (4 waves; one job = 58 min at -P 4 here, 70 min at -P 11 in the Round 12 group batch). Keeping the 4 half-done jobs
  would not shorten -P 8: 28 jobs still need 4 waves.
- New chain `run_chain_p8.sh` = `run_chain.sh` with -P 8 (train and evaluate) and a guard that refuses to start if any
  `*.npz` or `community_ppo_eval_*` is already in this folder. Checked without launching: dry run (python -> echo)
  gives 32 train + 8 evaluate command lines with the full flags; guard tested on 4 cases (npz / eval / both -> exit 1,
  none -> starts); `sh -n` syntax ok. First guard version used ls's exit status and did NOT fire when only one kind of
  file existed (ls fails if one pattern has no match); fixed to test the listing.
- Launch (Le Minh, from 23:00, repo root; Le Minh tells the agent, who then arms the watcher):
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain_p8.sh > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p8.txt 2>&1 &`
  Watcher: `sh tools/watch_batch.sh ppo_r13_step1/run_chain_p8.sh ppo_r13_step1/community_ppo_group.py reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p8.txt`.
- 2026-12-07 00:09 Le Minh switched to -P 11 (asked for 10; 10 slots still need 4 waves, 10 + 10 + 10 + 2, so no
  faster than 8; 11 slots need 3 waves). New chain `run_chain_p11.sh` = `run_chain_p8.sh` with -P 11 (train and
  evaluate); `run_chain_p8.sh` is kept, never launched. Checked without launching: `sh -n` ok; dry run 32 distinct
  train lines + 8 evaluate lines; guard exit 1 with an npz or an eval file present, starts when none.
  Expected: train about 3 h 40 (the Round 12 group batch, same code and jobs, at -P 11: 16:46 -> 20:26), evaluates
  about 3 min.
- Launch (Le Minh, repo root), then tell the agent, who arms the watcher:
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain_p11.sh > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p11.txt 2>&1 &`
  Watcher: `sh tools/watch_batch.sh ppo_r13_step1/run_chain_p11.sh ppo_r13_step1/community_ppo_group.py reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p11.txt`.
- 2026-12-07 00:10 LAUNCHED by Le Minh (-P 11): chain sh 21894, caffeinate 21915, xargs 21937, 11 training jobs.
  Log `log_r13_step1_p11.txt`: 11 jobs at update 0, no Traceback; update-0 batch payoffs equal the killed -P 4 start
  and the gates (lam 0 seed 0 5466.43, lam 0.025 seed 0 3846.05; own and group identical at update 0, as expected:
  play comes before the update). Watcher armed 00:12 (background task of the step 1 fork session, patterns
  `ppo_r13_step1/run_chain_p11.sh` / `ppo_r13_step1/community_ppo_group.py`); app keep-awake requested. Expected end
  about 03:55.
- 2026-12-07 03:53 chain end: train 00:10 -> 03:50 (32 jobs, mean 4181 s, max 4349 s), evaluates 3 min; log has
  "chain end ...: 32 npz, 8 eval files", 0 Traceback / error lines; each eval file 1001 lines. Watcher exit 0 at about
  03:55. Readings 04:00: `readings_r13.txt` (command above, 9 s).

## Result (read by DECISIONS 'Step 1 reading', fixed before the batch)

Answer: with the entropy bonus PPO still leaves E1, and the group reward leaves it MORE often than the own reward. So
exploration is not the problem; the objective is, in the signal-to-noise sense, not in the "benefit invisible" sense.

| arm (16 runs: 4 cells x 4 seeds) | entropy 0.003 (this batch) | entropy 0 (Round 12 twin) | fixed verdict |
|---|---|---|---|
| own reward, E1 start | OE3 keep 7/16 | 4/16 (`ppo_step3_e1`) | partial (5-11) |
| group reward, E1 start | GE3 keep 1/16 | 0/16 (`ppo_step3_group`) | leaves E1 -> objective (<= 4) |

- Neutral-start arms: NOT RUN (D13-2 rule: only if an arm keeps >= 8/16; max is 7/16).
- Entropy effect on keep: own 7/16 vs 4/16, two-sided Fisher p = 0.46; group 1/16 vs 0/16, p = 1.00. Not detectable.
- Reward effect on keep: own vs group with entropy, 7/16 vs 1/16, p = 0.037; pooled over both entropy levels 11/32 vs
  1/32, p = 0.003. The group reward (= what the eval scores) keeps pre-emption LESS. This contradicts "the
  per-community reward hides the benefit to others" as the cause; it fits credit assignment / signal-to-noise (a
  community's own action moves the 200-person payoff very little against everyone else's noise).
- What "keep" means here: 5 of the 7 OE3 keeps rotate at O = 0 only from N = 3.0 (4 only at N = 3.5, the grid edge;
  corrected 2026-12-07 by the main session re-check, it said 5 only at 3.5); 2 of 16 keep it from N = 2.5 (E1's threshold is n* = 2.20). So even the kept runs mostly raise the threshold to the edge. P(rotate | O 0,
  follow 0.7, N 3.5) in kept OE3 runs 0.41-0.92.
- Entropy did act: last-20-update policy entropy 0.018-0.104 (OE3) / 0.014-0.127 (GE3) vs 0.007-0.067 / 0.007-0.063 at
  entropy 0; at the start P(rotate | O 0, N 3.5) was 0.88 (Round 12), so the states were tried and dropped.
- Validation (cheap check, `_val.csv`): kept OE3 runs score +27 above their cell's mean greedy validation payoff, lost
  runs -21; seed spread within a cell is about +-100-200. Keeping the edge-only pre-emption buys little.
- Eval (world-paired, 20 worlds x 50 runs; `readings_r13.txt` table):
  - pick - E1 rule (m1, n* 2.20): -226 to -359, CI below 0 in 8/8 rows (OE3 -277, -319, -226, -240; GE3 -274, -310,
    -359, -329 for lambda 0, 0.025, 0.05, 0.1). E1 stays the better policy; PPO converges below it even from it.
  - pick - entropy-0 twin: OE3 +102, +38, +110, +49 (no CI above 0); GE3 +256 [+135, +377], +143 [-2, +296],
    +94 [+24, +165], -10 [-89, +67]. The bonus helps the group arm's pick a little, never up to E1.
  - pick - m1: OE3 +21, +23, +133 [+9, +271], +118 [+33, +207]; GE3 +24, +33, -0, +29. PPO with entropy ends at
    about m1, slightly above it in 2 own-reward cells.
- Main session: re-check from the raw files before the report (claude-research.md section 9).

## Reading for the report and email (explained to Le Minh 2026-12-07; Le Minh: easy to follow, keep it for the email)

One line: even when PPO starts AT E1 with an entropy bonus it drops E1, although E1 is better. So the learning signal
does not show PPO the benefit of pre-emption: the benefit is real but small against the noise. Not exploration.

1. "Does not keep" is stronger than "does not find". From the neutral start (Round 12) PPO never found E1; here it was
   handed E1 and still left it (own reward keeps 7/16, group 1/16, and the kept runs mostly only at the grid edge,
   N = 3.5). If the problem were exploration, the E1 start would have kept it.
2. Why it cannot see it: pre-emption is like buying insurance. Rotating on a case-free day costs contacts for sure,
   today, in this community. The benefit is an outbreak that does not happen, days later, often in another community,
   and whether an outbreak happens is mostly luck. In training PPO mostly sees "paid, nothing happened": the cost is
   clear, the benefit drowns in noise, so the gradient pulls toward "no rotation without cases".
   Numbers: on eval E1 beats the PPO picks by 226-359, about 5-10% of the payoff; in Round 12 the critic saw E1's edge
   as 0.00-0.03 SD of the advantage; lambda_GAE 1.0 (the full long-run return instead of the critic) kept 8/16.
3. The group reward is worse, against the professor's expectation. He expected the per-community reward to hide the
   benefit to others, so the group reward should help. In fact the group reward adds the luck of the other 7
   communities to every decision: one community's effect is diluted and the noise grows (credit assignment). Like a
   group grade for 8 people: nobody can tell whether their own part was good. Own 11/32 vs group 1/32 (p = 0.003).
4. Meaning for the paper.
   - Answer to the professor: both his hypotheses (per-community reward; no entropy) were tested; neither rescues E1.
     The cause is signal-to-noise.
   - The discovery story keeps its scope: PPO finds rules whose benefit shows quickly and locally (response to case
     counts, m1; waiting on neighbor pressure, which led to E3 in setting II). It does not find actions whose benefit is
     delayed, shared and rarely seen.
   - Possible policy point: pre-emption is hard to learn by trial and error; it has to be designed from a model and
     recommended. Caveat: shown for this PPO and budget (333 updates x 60), not in general.
   - E1 stays the best rule at 0.50 v_dom, setting I.
- CORRECTION 2026-12-08 (main session) to item 3: Round 12's paired deviation check
   (`../ppo_step3_e1/diag_deviation/snr_deviation.md`, recomputed from the run files) gives signal / noise per run
   own 0.016-0.035 vs group 0.026-0.052, i.e. the group payoff shows pre-emption 1.4-2.3x more clearly per run (signal
   6-11x, noise 4-5x). So "the group reward dilutes the effect and the signal gets weaker" is NOT supported by that
   check. The check holds the other 7 at E1; in training all 8 sample at once, so the multi-agent credit noise it
   leaves out is the likely reason the group reward keeps less. That is a reading, not measured. Report 13 step 1
   uses this version.
5. If the professor wants more: reduce noise, not more exploration. E.g. a difference reward (the group payoff minus the
   payoff had this community not rotated, paired runs with the same random numbers), or lambda_GAE 1. Outside the
   Round 13 checklist: his decision.
