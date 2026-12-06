# Lab notebook: D10 stage 1, E3 rules on setting II validation (Round 12, 2026-12-04/05)

The decision and the readings fixed before the run are in DECISIONS.md ("D10", 2026-12-04). The checklist is in STATE.md, Group D.

## What E3 is

- E3 "own_raised" (m, c): a community rotates iff O >= m + c * N (detected own cases O, detected neighbor cases N; setting II = p 0.5, delay 2).
  - Neighbor cases RAISE the own-case bar, the opposite of E1 (O >= m OR N >= n*).
  - c = 0 is min_cases ceil(m). Ties rotate.
  - The test is exact in units of 1/25: rotate iff 25 * O >= 25 * m + c * k, with N = k / 25.
- Grid: m in {0.5, 1, 1.5} x c in {0.5, 0.75, 1, 1.25, 1.5} = 15 rules.
  - Taken from the greedy maps of the step 3 setting II PPO networks (`ppo_step3_sig/readings_n_caps.txt`, N_cap(O) about (O - m) / c with m 0.5-0.7, c 1-1.3).
  - Fixed before any E3 payoff was computed.

## Code (no repo file changed)

- `run_e3_validation.py`: one job = one (v, lambda, world), 25 validation runs, one CSV `e3_validation_<cell>_w<ww>_d120_p050_lag2.csv`. It skips a job whose file exists.
  - It calls compare_world_once with the setting II signal rules. Inside its own process only, it points the E1 slot at the E3 grid: the module globals RULE_E1_MIN_CASES, RULE_E1_NEIGHBOR and RULE_E2_MIN_CASES, and a factory for CommunityRotationRule.
  - So the E3 rows use the same seeds as every saved rule row and pair run for run with them.
  - Rows kept: rule_never, rule_cases_m1, rule_cases_m2 (pairing) and the 15 rule_e3_m{m}_c{c}.
- `e3_readings.py`: the readings fixed in D10, plus G1 over every pairing row. Run from the repo root with `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_readings.py`.
- Code at launch, sha1 prefixes:
  - rl_recommender.py faaa55c9d147 (mtime 12-03 19:56)
  - run_community_rules.py e60ee828a235
  - case_signal.py a12e9dc7ddeb
  - run_e3_validation.py 57deb30b687f
  - Git HEAD b33dc48; the Round 12 code is uncommitted.
  - Do not edit those repo files while the batch runs.

## Gates (2026-12-04 22:55, `run_e3_validation.py --gate`)

- G3, hand decisions on 5 communities: PASS.
  - Inputs: O = [0, 1, 1, 2, 3], N = [0, 0.48, 0.52, 1.60, 2.00].
  - Expected, by hand: (0.5, 1) -> 01001; (1.5, 0.75) -> 00001; (1, 0.5) -> 00011; (1, 0) -> 01111. The (1.5, 0.75) case (O = 3, bar 3.00) and the (1, 0) case (O = 1, bar 1) include ties, which rotate. (Corrected 2026-12-05: this line and the gate comment in `run_e3_validation.py` first named (1, 0.5) as a tie case; it has none, 2 > 1.80 and 3 > 2.00. The expected decisions were right; the script is left unchanged so its hash stays valid.)
- G2, E3 (1, 0) = rule_cases_m1 and (1.5, 0) = rule_cases_m2, run for run (group_payoff and rotating_path; world 0, 2 runs, 0.75 / lambda 0.1): PASS.
- G1, never / m1 / m2 = the saved `_p050_lag2_signal` validation rows (world 0, runs 0-1): PASS.
  - After the first real job (0.75 / lambda 0.1, world 0, 102 s): 0 of 75 pairing rows differ.
- Timing: about 4 s per run with 18 rule rows, about 100 s per job. 160 jobs, about 70 min at -P 4.

## Run

- Queued 2026-12-04 22:51 by the main session (co-researcher mode; Le Minh approved D10: "ok chốt. thực hiện thôi").
  - It waits for the GAE-horizon chain (pid 25524) to end, then runs 160 jobs at -P 4.
  - The whole chain, wait loop included, is under ONE `caffeinate -i`. Log: `log_e3_validation.txt`.
- Command (from the repo root):
  `caffeinate -i sh -c 'while kill -0 25524 2>/dev/null; do sleep 60; done; echo "e3 start $(date +%H:%M)"; xargs -P 4 -L 1 sh -c "PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_validation.py \"\$@\"" _ < reinforcement_learning/data/rl_community/e3_diag/jobs.txt; echo "chain end $(date +%H:%M)"' 2>&1 | tee -a reinforcement_learning/data/rl_community/e3_diag/log_e3_validation.txt`
- Watcher: scratch `watch_e3.sh` wakes the main session when the chain ends, or when batch CPU time stops advancing for 20 min.
- 2026-12-05 01:41: FALSE stall alarm from `watch_e3.sh`. It summed CPU time over all batch processes, and the sum drops when a wave of GAE jobs ends and the next one starts.
  - The Mac was awake: no sleep event since 21:14. 12/16 GAE npz were done, and the 4 wave-4 jobs were at 100% CPU with CPU time about equal to elapsed time.
  - Replaced at 01:45 by `watch_e3_v2.sh`, which tracks CPU per pid: a new pid or a pid whose CPU time grew counts as progress.

## Readings (fixed in D10)

- Per cell: the E3 pick, best D8 rule, E3 pick - best D8 (world-paired), E3 pick - m1 / m2, and the rotating shares.
  - For context, the PPO II pick's validation score - best D8 (mean only; PPO was picked on the same 500 runs).
- Screen: if E3 pick - best D8 > 0 in >= 2 of 0.75 / lambda 0.025, 0.05, 0.1, go to stage 2 (repo rule kind with Le Minh's blank, then eval). Otherwise stop.

## Expectations and plan per outcome (written 2026-12-04 23:00, before any result was read)

Basis: `ppo_step3_sig/readings_check_ii.txt`. On VALIDATION the best PPO II seed-mode beats the best D8 rule by:
- +159 at 0.75 / lambda 0.025 (1 of 4 seeds above the rule);
- +59 at 0.75 / lambda 0.05 (2 of 4);
- +197 at 0.75 / lambda 0.1 (4 of 4).

The eval margins (+443 / +390 / +191) are larger. This is mainly because the validation-picked rule (e2_m2, m2, m2) did worse on eval than m1. On eval, PPO - m1 is +285 [-39, +605], +166 [-37, +368] and +163 [-24, +332].

- Expected at 0.75:
  - If E3 captures PPO's strategy, E3 pick - best D8 on validation should be about +160 / +60 / +200, plus its own upward selection bias.
  - So the screen most likely passes at lambda 0.025 and 0.1. Lambda 0.05 is marginal.
  - Validation CIs will probably cover 0.
- Expected at 0.50: E1 stays best; PPO II lost to E1 there and to m1 at lambda 0.025. The E3 pick is the smallest c and at or below m1.
  - Pattern to look for: neighbor cases should make a community rotate LESS when contacts are worth more (0.75) and MORE when they are worth less (0.50, E1).
- One world (0.75 / lambda 0.1, world 0) ran as a test job before the batch. It is 1 of 20 worlds and is not read.

Plan per outcome:
- S1, screen passes (>= 2 of 3) and the pick is inside the grid. Stage 2:
  - Repo kind 'own_raised' in CommunityRotationRule (Le Minh fills the comparison line) and an E3 flag in run_community_rules.
  - Gate: repo E3 rows = these scratch rows, run for run, on 2 worlds x 8 cells; plus G3 by hand.
  - Eval batch: setting II, 160 jobs of 50 runs, about 2.3 h at -P 4.
  - Then E3 joins setting II's candidate set and every family is re-picked on validation. Judged on eval, world-paired: new best - old best, E3 pick - PPO II pick, E3 - m1. Plus a decomposition (infected days, attendance, follow), as for E1.
  - S1a: E3 about equal to PPO II (CI covers 0) and above the old best. 'RL points to a simple rule: under imperfect surveillance, rotate for a local outbreak, not for a widespread one.'
  - S1b: E3 above the old best but below PPO II. E3 explains part of PPO's edge; report the share.
  - S1c: E3 not above the old best on eval. The validation edge was selection noise.
- S2, screen fails (<= 1 of 3): stop, no eval (D10). Report that the raised threshold is not worth anything as a linear rule.
  - PPO II's eval edge at 0.75 would then be read as mostly robustness against a validation-picked rule that did worse on eval, plus a small real gain at lambda 0.1.
  - Any follow-up (e.g. PPO's greedy map played as a fixed rule) is for Le Minh to decide.
- S3, the pick sits on the grid edge (c = 0.5 or 1.5, or m = 0.5 with the smallest c): the grid may be misplaced. Report it.
  - A wider grid would be a new decision, fixed before running, with eval as the judge. It is not extended automatically.
- S4, E3 also beats E1 at 0.50 (unexpected): check pairing and the pick before reading it. It does not change the screen.
- Any outcome: nothing is read until G1 shows 0 differences over all pairing rows and every cell has 20 worlds.
- Le Minh, 2026-12-05 00:20: if S1, write the summary and wait for Le Minh before any stage 2 step. If S2-S4, Claude may run simple diagnostic commands on the Mac to find the root cause (at most -P 4 at night, each run logged here).

## Result (read 2026-12-05 03:43-03:55 by the main session)

Chain: 160/160 files, no error in the log, E3 jobs 02:35-03:42 (`chain end 03:42`). Readings: `e3_readings.py` -> `readings_e3.txt`.

### Fixed readings (D10)

- G1 (full): 0 of 12,000 pairing rows differ from the saved setting II validation rows; every cell has 20 worlds x 25 runs.
- Screen: E3 pick - best D8 > 0 in **3/3** screen cells -> STAGE 2 by the rule.

| v/vdom | lam | best D8 | E3 pick | E3 - best D8 | E3 - m1 | rot E3 / m1 / m2 | PPO pick - best D8 (mean) |
|---|---|---|---|---|---|---|---|
| 0.50 | 0 | e1_m1_n1.28 | m0.5_c0.50 | -119 [-333, +101] | -27 [-250, +194] | 0.088 / 0.104 / 0.034 | -59 |
| 0.50 | 0.025 | e1_m1_n1.56 | m0.5_c0.50 | -88 [-281, +127] | -84 [-258, +88] | 0.117 / 0.133 / 0.042 | -169 |
| 0.50 | 0.05 | e1_m1_n1.56 | m0.5_c0.50 | +36 [-106, +187] | +74 [-100, +246] | 0.137 / 0.159 / 0.048 | -82 |
| 0.50 | 0.1 | e1_m1_n1.56 | m0.5_c0.50 | -140 [-276, -6] | -9 [-176, +140] | 0.166 / 0.192 / 0.056 | -113 |
| 0.75 | 0 | cases_m1 | m0.5_c0.75 | +252 [-147, +636] | +252 [-147, +636] | 0.113 / 0.182 / 0.065 | -39 |
| 0.75 | 0.025 | e2_m2 | m0.5_c0.75 | +247 [-66, +555] | +458 [+137, +748] | 0.131 / 0.214 / 0.074 | +159 |
| 0.75 | 0.05 | cases_m2 | m0.5_c0.50 | +226 [-98, +553] | +255 [+29, +486] | 0.178 / 0.234 / 0.078 | +59 |
| 0.75 | 0.1 | cases_m2 | m1_c0.50 | +204 [+60, +352] | +253 [-13, +512] | 0.099 / 0.263 / 0.087 | +197 |

### Classification: S1 by the screen, with the S3 flag (picks on the c = 0.5 edge)

- At 0.75 / lambda 0.05 and 0.1 the pick has c = 0.5, the smallest c in the grid. By the letter of the plan that is S3.
- But c = 0 is not unknown: by G2, E3 (m <= 1, 0) = m1 and E3 (1.5, 0) = m2, rules already in D8. So the edge picks have a measured neighbour on both sides (diagnostic C below), and both picks beat both neighbours in mean. The best c lies in (0, 0.75); the grid is not misplaced, only coarse there.
- At 0.50 the pick is the corner m0.5_c0.50 in all four cells, as expected. It is about m1 (pick - m1 -84 to +74) and below E1 in 3/4 cells.
  - 0.50 / lambda 0.05 (+36 over E1, CI covers 0) is not a real S4: 1/15 E3 rules beat E1 there, and the pick is m1 with slightly less rotation.
- On validation, E3 pick - best D8 (+247 / +226 / +204) is at least the PPO II pick's (+159 / +59 / +197) in all three screen cells. Both were picked on the same 500 runs: E3 among 15 rules, PPO among 8 seed-modes.

### Follow-up diagnostics (NOT fixed before; saved data only; `e3_diagnostics.py` -> `readings_e3_diagnostics.txt`, 7 s)

Run under Le Minh's 00:20 instruction (S3 flag -> simple diagnostics allowed). No simulation, no new rule, no grid extension.

- **A. Leave-one-world-out.** For each validation world, pick E3 and D8 on the other 19 worlds and score the two picks on the held-out one. This removes the selection bias of both families.

  | cell | LOWO E3 - D8 | in-sample (screen) | E3 pick stability | D8 pick stability |
  |---|---|---|---|---|
  | 0.75 / 0.025 | +42 [-220, +299], 10/20 | +247 | m0.5_c0.75 17/20 | e2_m2 20/20 |
  | 0.75 / 0.05 | +134 [-157, +418], 11/20 | +226 | m0.5_c1.00 10, m0.5_c0.50 10 | cases_m2 15, m1 5 |
  | 0.75 / 0.1 | +163 [-38, +343], 14/20 | +204 | m1_c0.50 17/20 | cases_m2 16, e2_m2 4 |

  - Out of sample the screen-cell edge shrinks to +42 / +134 / +163. Still positive in mean, every CI covers 0.
  - In the other cells LOWO is LARGER than in-sample where the D8 pick flips between near-tied rules: 0.75 / 0 (+531, m1 vs e2_m2) and 0.50 / 0.05 (+222, E1 n*1.56 vs 2.20). A held-out world that decides the pick then scores the other rule badly, so those LOWO numbers reflect the D8 family's selection noise, not E3's strength.
- **B. Plateau** (E3 rules above the best D8 rule, of 15):
  - 0.75 / lambda 0.1: 10/15 (all of rows m 0.5 and m 1).
  - 0.75 / lambda 0.05: 8/15 (all of row m 0.5, plus 3 of row m 1).
  - 0.75 / lambda 0.025: 5/15. 0.75 / lambda 0: 5/15.
  - 0.50: 0 / 0 / 1 / 0.
  - So at 0.75 the gain is a region (m <= 1), not one lucky rule. Row m 1.5 never beats the best D8 rule.
- **C. Edge bracketing.**
  - 0.75 / 0.05, pick m0.5_c0.50: minus the c0 neighbour (m1) +255 [+29, +486]; minus c0.75 +65 [-202, +352].
  - 0.75 / 0.1, pick m1_c0.50: minus the c0 neighbour (m1) +253 [-13, +512]; minus c0.75 +134 [-25, +298].
  - The surface is flat within noise next to the pick.
- **D. Decomposition** (identity 2v·E - c·H - L·I checked on every row, max error 5e-12). At 0.75, E3 pick minus m1 by lambda 0 / 0.025 / 0.05 / 0.1:

  | lambda | total | contact | infection | infected person-days | rotating share |
  |---|---|---|---|---|---|
  | 0 | +252 | +82 | +159 | -16 | -0.068 |
  | 0.025 | +458 | +150 | +291 | -29 | -0.082 |
  | 0.05 | +255 | +77 | +169 | -17 | -0.056 |
  | 0.1 | +253 | +62 | +169 | -17 | -0.164 |

  - Against m1, E3 rotates LESS and has FEWER infections: about 2/3 of the gain is infection cost, 1/3 contact.
  - Minus m2 at lambda 0.05 / 0.1: +226 / +204, about the same or more rotation (+0.101 / +0.012) and 21 / 16 fewer infected person-days. Same rotation budget, better aimed.
- **F. Compliance explains the 'less rotation, fewer infections' against m1.**
  - At 0.75 / lambda 0.1, m1 rotates on 26% of community-days and wears compliance down: follow 0.844, final willingness 0.225.
  - The E3 pick rotates on 10%, keeps follow 0.919 and willingness 0.410, and still has fewer infected person-days (711.5 vs 728.4; m2 727.0).
  - Same pattern at lambda 0 / 0.025 / 0.05.
  - At 0.50, E3 and m1 have about equal compliance and infections.
- **E. Against PPO II's greedy caps** (N_cap at O = 1/2/3/4, follow 0.6):
  - lambda 0.025: the PPO pick 0.52/1.44/2.44/3.48 is almost exactly E3 (m0.5, c1): 0.5/1.5/2.5/3.5. That rule scores +407 over m1 on validation (pick +458) and is the LOWO pick in 3/20 folds.
  - lambda 0.05: PPO 0.64/2.40/>4 vs the pick m0.5_c0.50 1/3/5. Both are steep.
  - lambda 0.1: PPO 0.28/1.20/2.20/3.24 is about E3 (m0.7, c1). The pick m1_c0.50 (0/2/4/6) is steeper. The E3 rules nearest PPO (m0.5 / m1 at c1) score +112 / +162 over m1, inside the same plateau.

### Reading

- At 0.75 v_dom, a two-number rule 'rotate iff O >= m + c·N' with m <= 1 and c in about 0.5-1 beats every D8 rule on validation in-sample. Out of sample (LOWO) the edge is +40 to +160, with CIs covering 0.
- The mechanism is clear on the saved rows. Against m1, the rule skips rotations when cases are widespread around the community, which saves compliance; the rotations it keeps are the ones that stop a local outbreak.
- This is what the PPO II networks learned (their caps sit on the E3 plateau).
- Expected on eval (written before stage 2, not a decision): E3 - m1 about +50 to +250 with CIs touching 0. That is most likely S1b (part of PPO's edge) or S1c. E3 - the validation-picked old best will look larger, because e2_m2 / m2 / m2 did worse than m1 on eval (as for PPO).

### Waiting for Le Minh (S1 -> summary and wait; nothing of stage 2 started)

- Stage 2 as fixed in D10: repo kind 'own_raised' (Le Minh's blank), E3 flag in run_community_rules, gate (repo = scratch rows, 2 worlds x 8 cells, plus G3), then eval at -P 4 (160 jobs, about 2.3 h).
- Open question for Le Minh: keep the 15-rule grid as run (Claude's recommendation: the edge is bracketed by c = 0 and adding rules adds selection), or add c = 0.25 before eval. Adding it would be a new decision, fixed before the eval runs.

## Stage 2 (Le Minh 'ok thực hiện thôi', 2026-12-05; DECISIONS 'D10 stage 2 GO')

- S2-1: kind 'own_raised' in `CommunityRotationRule`. Le Minh's fill: `counts - (m + c * neighbor) >= -self.TIE_TOL`; scratch check 13 PASS.
- S2-2: `compare_world_once(include_e3_rules=True)` and runner `--e3-rules` (suffix `_e3`). The list comprehension was filled by Claude at Le Minh's request; scratch check W1-W5 PASS; case_signal.py 28 PASS.
- S2-3 gate (`gate_stage2/`, 10:26-10:33): the repo runner, validation worlds 0 and 19 x 8 cells x 25 runs (16 jobs, -P 4, about 101 s per job).
  - `compare_gate.py` -> `readings_gate.txt`: 7,200 rule rows, 0 differing cells over every stage 1 column. **PASS.**
  - So the stage 1 validation files in this folder stand as E3's validation rows.
- S2-4 eval batch: launched 10:34 by Claude (co-researcher mode; -P 4 as fixed in the stage 2 decision), ONE caffeinate. Log: `log_e3_eval.txt`; watcher: scratch `watch_e3_eval.sh`, CPU tracked per pid.
  - Jobs: `jobs_eval.txt`, 160 lines = 2 v x 4 lambda x 20 eval worlds, 50 runs each. Expected time: about 2.2 h.
  - Output: `rl_community/community_rules_eval_*_d120_p050_lag2_e3.csv`.
  - Command (repo root): `caffeinate -i sh -c 'xargs -P 4 -L 1 sh -c "PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py --split eval --flip-prob 0.01 --detect-prob 0.5 --detect-delay 2 --e3-rules \"\$@\"" _ < reinforcement_learning/data/rl_community/e3_diag/jobs_eval.txt' 2>&1 | tee reinforcement_learning/data/rl_community/e3_diag/log_e3_eval.txt`
  - Code at launch (sha1 prefixes): rl_recommender 1482b5d0d076, run_community_rules 04e75c59691b, case_signal a12e9dc7ddeb. Do not edit them while the batch runs.
- S2-5 readings: `e3_eval_readings.py`, written before the batch. Its readings are those fixed in D10 S1. It reads nothing until G1 (eval) shows 0 differences and every cell has 20 x 50 runs.

## Stage 2 expectations and plan per outcome (written 2026-12-05 10:50, eval batch running, no eval E3 row read)

### Basis

Saved eval rows of the D8 rules and PPO II, setting II. Each number is relative to m1 on the same split.

| cell | old best (val pick) | old best, val / eval | m2, val / eval | PPO II, eval | rotating share, PPO / m1 (eval) |
|---|---|---|---|---|---|
| 0.75 / 0 | m1 | 0 / 0 | -430 / -407 | +60 [-217, +346] | 0.093 / 0.177 |
| 0.75 / 0.025 | e2_m2 | +211 / -157 | -162 / -344 | +285 [-39, +605] | 0.102 / 0.206 |
| 0.75 / 0.05 | m2 | +28 / -224 | +28 / -224 | +166 [-37, +368] | 0.124 / 0.231 |
| 0.75 / 0.1 | m2 | +49 / -28 | +49 / -28 | +163 [-24, +332] | 0.113 / 0.263 |

- On eval at 0.75 the best D8 rule is m1 in every lambda > 0 cell.
- The rules that rotate LESS than m1 everywhere (m2, e2_m2) lose 80-370 relative to m1 from validation to eval.
- PPO II also rotates about half as often as m1, but it beats m1 on eval. So less rotation can survive the move to eval if it is aimed.
- The open question for E3 (val rotating share 0.10-0.18, about PPO's) is whether it moves like PPO or like m2.
  - For PPO: its caps sit on the E3 plateau.
  - Against: E3 is picked among 15 rules on validation, and LOWO shrank the edge to +42 / +134 / +163.

### Expected at the screen cells (0.75 / lambda 0.025, 0.05, 0.1)

Rough, not a rule. CIs are about ±200-300 on eval (PPO - m1 had ±180-320).

| reading | expected |
|---|---|
| E3 pick - m1 | about +100 to +250 / +50 to +200 / +100 to +200, CIs touching 0 |
| E3 pick - old best (= new - old, since E3 is the new best in all three) | about +250 to +400 / +270 to +420 / +130 to +230; CI above 0 likely at lambda 0.025 and 0.05 |
| E3 pick - PPO II | about -150 to +50 in each; CI covering 0 |
| share of PPO's eval edge over the old best that E3 recovers | about 0.6-1.0 |

### Expected elsewhere

- 0.75 / lambda 0 (old best m1, E3 pick m0.5_c0.75): E3 - m1 about 0 to +200, CI covering 0.
- 0.50:
  - The E3 pick is about m1 (the corner), so E3 - m1 is about -50 to +50.
  - E3 - old best (E1) is about -100, since E1 - m1 on eval is +29 to +107.
  - At 0.50 / lambda 0.05 the new best switches from E1 to E3 (E3 was +36 on validation), so new - old there is about -100 to 0. That is the price of adding a family: report it, do not hide it.

### Plan per outcome (D10's S1a / b / c, judged at the three screen cells, world-paired on eval)

Nothing is read until G1 (eval) shows 0 differences and every cell has 20 worlds x 50 runs.

- **S1a:** E3 - PPO CI covers 0 AND E3 - old best CI above 0, in >= 2 of 3 cells.
  - Message: under imperfect surveillance, a two-number rule ('rotate for a local outbreak, not for a widespread one') captures PPO's edge.
  - Mechanism (decomposition on eval): fewer rotations than m1, compliance kept, fewer infections.
  - Report 12: E3 enters the setting II rule table; one figure overlays the E3 pick's caps on the PPO II greedy caps; a decomposition table.
  - Caveats to state: the grid was read from PPO's maps (so 'RL-discovered'), the pick was made among 15 rules on validation, and eval is clean.
  - Next steps are for Le Minh / the professor, e.g. the email framing. E3 in setting I is not planned (2/32 setting I networks raise the threshold).
- **S1b:** E3 - old best CI above 0, but E3 - PPO CI below 0, in >= 2 of 3 cells.
  - Report the share of PPO's edge that E3 recovers.
  - What PPO adds beyond E3 is then open. Candidates: a follow-dependent cap (the PPO caps are lower at follow 0.825 than at 0.6) and the trend T.
  - A diagnostic would need a replay that logs states; Le Minh decides.
- **S1c:** E3 - old best not above 0 (CI covers 0 or below) in >= 2 of 3 cells, or E3 - m1 <= 0.
  - The validation edge was selection plus the validation -> eval shift that hit m2. The linear rule does not reproduce PPO's eval edge.
  - PPO's own eval edge over m1 is also within noise (CIs touch 0), so the honest summary would be 'no simple rule beats m1 on eval in setting II; PPO's edge is not explained'.
  - A post-hoc look (labelled so) at the PPO-like grid rule E3 (0.5, 1), which needs no selection, would be the only extra reading.
- **Mixed** (none of the above in >= 2 cells): report cell by cell, no headline.
- **Every outcome:** the decomposition and the rotating shares on eval, and E3 - m1 on eval vs validation per cell (did E3 move like PPO or like m2?).

## Stage 2 RESULT (eval batch 10:33-12:52, 160/160 files, no error; read 12:55 by the main session)

Readings: `e3_eval_readings.py` -> `readings_e3_eval.txt`.
- G1 (eval): 0 of 24,000 pairing rows differ from the saved setting II eval rows. All 8 cells have 20 worlds x 50 runs.
- The batch shared the CPU with the fork's warm-up batch from 11:44. Results are not affected: every row is deterministic per seed.

### Fixed readings (picked on validation, judged on eval, world-paired)

| cell | old best | E3 pick | new - old (= E3 - old here) | E3 - PPO II | E3 - m1 | share of PPO's edge |
|---|---|---|---|---|---|---|
| 0.75 / 0 | m1 | m0.5_c0.75 | +298 [+23, +566], 13/20 | +237 [+52, +411] | +298 [+23, +566] | (PPO edge small) |
| 0.75 / 0.025 | e2_m2 | m0.5_c0.75 | +388 [+158, +631], 15/20 | -54 [-251, +128] | +231 [+1, +452] | 0.88 |
| 0.75 / 0.05 | m2 | m0.5_c0.50 | +299 [+109, +479], 15/20 | -91 [-271, +112] | +75 [-140, +292] | 0.77 |
| 0.75 / 0.1 | m2 | m1_c0.50 | +178 [+65, +293], 16/20 | -14 [-195, +154] | +149 [+16, +286] | 0.93 |
| 0.50 / 0 | E1 n1.28 | m0.5_c0.50 | +0 (E1 kept) | -124 | -101 [-263, +37] | - |
| 0.50 / 0.025 | E1 n1.56 | m0.5_c0.50 | +0 (E1 kept) | +33 | -170 [-304, -45] | - |
| 0.50 / 0.05 | E1 n1.56 | m0.5_c0.50 | -114 [-252, +38] (new best = E3) | -0 | -18 [-153, +116] | - |
| 0.50 / 0.1 | E1 n1.56 | m0.5_c0.50 | +0 (E1 kept) | +82 | -17 [-155, +125] | - |

- **Classification: S1a in 3/3 screen cells.** E3 - old best has its CI above 0 and E3 - PPO II has its CI covering 0 in all three.
- Against the ranges written at 10:50:
  - Every screen-cell number falls inside its range (E3 - old, E3 - PPO, E3 - m1, share).
  - Outside: 0.75 / lambda 0 (+298, above the 0 to +200 expected).
  - Outside at 0.50: E3 - m1 -101 (lambda 0) and -170 with CI below 0 (lambda 0.025), against -50 to +50 expected; E3 - E1 about -200 at lambda 0 / 0.025, against about -100 expected; new - old -114 at lambda 0.05, against -100 to 0 expected.
- **E3 mean is below PPO in all three cells** (-14 to -91). Precise wording: E3 recovers 77-93% of PPO's eval edge over the old best and is not separable from PPO.
- Against m1, the CI is above 0 at lambda 0.025 (barely, +1) and lambda 0.1, and covers 0 at 0.05. PPO - m1 covered 0 in all three.
- At 0.75 / lambda 0, E3 beats PPO, +237 [+52, +411]. PPO was only +60 over m1 there.
- At 0.50, E3 does not help: E1 stays best in 3 cells. At lambda 0.05 the new pick is E3, which costs -114 [-252, +38]: the price of a bigger candidate set, reported as such.
- **Decomposition on eval, 0.75, E3 minus m1** (lambda 0 / 0.025 / 0.05 / 0.1):

  | lambda | total | infection | contact | rotating share | final willingness, E3 vs m1 |
  |---|---|---|---|---|---|
  | 0 | +298 | +213 | +76 | -0.068 | 0.40 vs 0.36 |
  | 0.025 | +231 | +173 | +50 | -0.078 | 0.36 vs 0.30 |
  | 0.05 | +75 | +63 | +8 | -0.049 | 0.30 vs 0.26 |
  | 0.1 | +149 | +81 | +50 | -0.162 | 0.40 vs 0.23 |

  - So E3 rotates less, keeps compliance, and has fewer infections; infection is 55-85% of the gain.
  - Against the old best (m2 / e2_m2), it rotates about as often or more and has fewer infections: aimed, not just more.

### Post-hoc (not fixed before; `e3_eval_grid.py` -> `readings_e3_eval_grid.txt`): every E3 rule on eval, no selection

- **0.75, lambda > 0:**
  - The whole m 0.5 row beats m1 (5/5 in each cell, +25 to +246). Row m 1 is around 0 to +156; row m 1.5 loses.
  - 7-10 of 15 rules beat m1, and 10-13 of 15 beat the old best.
  - The plateau found on validation holds on eval.
- **The validation picks are not the best on eval.**
  - At lambda 0.05 the c = 0.5 edge pick (+75) is the weakest of its row; c 0.75-1.25 give +166 to +246.
  - At lambda 0.1 the m 1 pick (+149) is below most of row m 0.5.
  - So the S3 edge picks cost something on eval, but the family does not depend on them.
- **The PPO-like rule E3 (0.5, 1)**, no selection, minus m1 at 0.75 (lambda 0 / 0.025 / 0.05 / 0.1): +167 / +240 / +166 / +130. Each CI covers 0; all four are positive.
- **0.50:** every E3 rule is below m1, except one at +4.
- **Validation -> eval, E3 pick minus m1 at 0.75:**
  - E3: +252 -> +298, +458 -> +231, +255 -> +75, +253 -> +149.
  - PPO, by comparison: about +370 -> +285, +87 -> +166, +246 -> +163.
  - E3 lost 100-230 from validation to eval at lambda > 0: selection among 15 rules plus the shift that also hit m2. It still ends above m1 in all four 0.75 cells.

### Reading

- In setting II (50% detected, 2 days late), how a community should respond to neighbor cases depends on the value of contacts:
  - at 0.75 v_dom it should RAISE its own-case bar (E3: rotate for a local outbreak, not for one already all around it), which captures most of PPO's edge;
  - at 0.50 v_dom it should LOWER the bar (E1), and E3 is worse than m1 there.
- This is the pattern pre-registered at 23:00 on 2026-12-04.
- The mechanism is compliance: rotations spent when cases are already widespread wear down willingness without stopping much. E3 spends them early, on isolated cases.
- Not tested: why setting I at 0.75 / lambda 0.1 instead favours E1 (pre-emption) over PPO. A possible reason is that a timely N (true counts) can warn before an outbreak, while a delayed and thinned N mostly reports one that has already spread. This is a hypothesis only.

## D10-I: E3 in setting I, validation screen (Le Minh 'Run it now', 2026-12-05; DECISIONS 'D10-I')

- Code: `run_e3_validation_I.py` imports `run_e3_validation.py` unchanged (sha1 57deb30b687f) and sets its SETTING to (1.0, 0). No repo file changed, so the fork's code freeze until about 16:45 holds.
- Output: `e3_validation_<cell>_w<ww>_d120_setI.csv`.
- Gates at about 13:15 (`--gate`):
  - G2 (setting I) c = 0 = m1 / m2: PASS.
  - G1 never / m1 / m2 = the saved setting I `_signal` validation rows (world 0, runs 0-1): PASS.
- Batch: `jobs_I.txt` (160 jobs, the 0.75 cells first), -P 4, ONE caffeinate. Log `log_e3_validation_I.txt`; watcher scratch `watch_e3_I.sh` (per pid).
  - It runs alongside the fork's warm-up batch, so 8 jobs share the Mac.
- Readings: `e3_readings_I.py`, written before any result (dry run OK).
- Expected (written before any result): STOP. On setting I validation E1 is +203 / +56 / +300 over m1 at the three screen cells, and E3 is the opposite response to N. Lambda 0.05 is the cell where E3 could pass.

### D10-I RESULT (batch 13:19-14:29, 160/160 files, no error; read 14:32; `e3_readings_I.py` -> `readings_e3_I.txt`)

- G1 (full, setting I): 0 of 12,000 pairing rows differ. Every cell has 20 worlds.
- **Screen 3/3 -> by the fixed rule, E3 needs a setting I eval (a new decision).** This is AGAINST the expectation written before the run (STOP).

| cell | best D8 | E3 pick | E3 - best D8 (val) | E3 - m1 (val) | LOWO E3 - D8 | plateau | rot E3 / m1 / best D8 |
|---|---|---|---|---|---|---|---|
| 0.75 / 0 | m2 | m0.5_c0.75 | +400 [+94, +730] | +678 | +365 [+5, +733] | 8/15 | 0.117 / 0.245 / 0.127 |
| 0.75 / 0.025 | e1_m2_n2.64 | m0.5_c0.50 | +425 [+25, +831] | +628 | +34 [-311, +370] | 10/15 | 0.173 / 0.290 / 0.227 |
| 0.75 / 0.05 | e1_m1_n2.64 | m0.5_c1.50 | +421 [+81, +753] | +477 | +217 [-96, +516] | 11/15 | 0.099 / 0.320 / 0.387 |
| 0.75 / 0.1 | e1_m2_n2.64 | m0.5_c1.25 | +179 [-61, +416] | +479 | +349 [+104, +584] | 8/15 | 0.129 / 0.371 / 0.290 |
| 0.50 (4 cells) | e1_m1_n2.20 | m0.5_c0.50 | -347 to -468, CIs below 0 | -31 to -215 | same | 0/15 | E3 rotates less than m1 and E1 |

- **At 0.75 the whole m 0.5 row beats m1 by +298 to +678 in every cell.**
  - The surface is flat in c, and the picks hit both c edges (c 0.5 at lambda 0.025, c 1.5 at lambda 0.05). That is unbracketed at c = 1.5.
  - m 0.5 is the lowest m in the grid, and it is the best row in every 0.75 cell.
- **At 0.50, E3 is far below E1 (-347 to -468)**, as in setting II.
- **Reading so far (validation only).** The setting I / II contrast written before (raise the bar only under imperfect surveillance) is NOT supported.
  - At 0.75 a raised bar pays with true counts too. At 0.50 E1 wins in both settings.
  - So the sign depends on v (the value of contacts), not on the signal quality.
- The PPO I networks did not raise the threshold (2/32), so here PPO missed BOTH E1 (at 0.50) and E3 (at 0.75).
  - PPO I pick - best D8 on validation: +87 / +146 / +263 / -175 at 0.75.

## D10-I eval: E3 on the setting I eval runs (Le Minh 'Run eval now', 2026-12-05; DECISIONS 'D10-I eval')

- Why: the D10-I screen passed 3/3 against the expected STOP. Validation picks are made on the same runs, so only eval can be reported, and the setting I / II contrast (E1 vs E3) is untested without it.
- Code (no repo file changed; the fork's code freeze until ~16:45 holds): `run_e3_eval_I.py` imports `run_community_rules.world_and_seeds` and the repo `compare_world_once` unchanged and sets `rl_recommender.RULE_E3_SETTING = (1.0, 0)` inside its own process only. Rows: never / m1 / m2, the 15 E3 rules, the case-blind rows. Output `e3_eval_<cell>_w<ww>_d120_setI.csv` here.
- Gates (14:34, `run_e3_eval_I.py --gate`, `log_gate_eval_I.txt`):
  - GI-1 PASS: the repo E3 rows in setting I = the D10-I scratch rows, validation world 0, runs 0-1, 36 rule rows (group_payoff, rotating_path). So the repo tolerance test and the scratch exact test agree in setting I, and the scratch setI validation files stand as E3's setting I validation.
  - GI-2 PASS: never / m1 / m2 and the 5 case-blind rows = the saved setting I `_signal` eval rows, world 0, runs 0-1 (16 rows).
  - First try crashed in the gate itself (case-blind rows have no rotating_path); fixed in the gate's compare only.
- Run: launched 14:36 by Claude, 160 jobs (`jobs_eval_I.txt`, screen cells first) at -P 4 under ONE caffeinate (pid 81288), log `log_e3_eval_I.txt`, watcher scratch `watch_e3_eval_I.sh` (chain end or 20-min CPU stall per pid). The fork's warm-up batch (-P 4) runs alongside until ~16:45.
- Readings: `e3_eval_readings_I.py`, written before any result (dry run on 0 files OK). Fixed reading and expectations: DECISIONS 'D10-I eval'. In short:
  - old picks HOLD on setting I eval (vs m1 +207 / +84 / +358 at 0.75 / lambda 0.025, 0.05, 0.1), so E3 - old best should be well below E3 - m1: about +30 to +350, weakest at lambda 0.025 (LOWO +34);
  - E3 - m1 about +250 to +500; E3 - PPO I about 0 to +250 at lambda 0.025, +200 to +450 at 0.05 / 0.1 (PPO I - m1 on eval +233 / +36 / +70);
  - at 0.50 the new best stays E1 (new - old = 0), E3 far below E1.

### D10-I eval RESULT (batch 14:36-16:54, 160/160 files, no error; read 17:30 by the main session; `e3_eval_readings_I.py` -> `readings_e3_eval_I.txt`)

- G1 (eval, setting I): 0 of 64,000 pairing rows differ; 8/8 cells complete.
- **Fixed reading: E3 - old best has its CI above 0 in 2/3 screen cells and a mean below 0 in 0/3 -> E3 is the best simple rule at 0.75 in BOTH settings; the setting I / II contrast is dropped.**

| cell | old best (val) | E3 pick | E3 - old best (= new - old) | E3 - PPO I | E3 - m1 |
|---|---|---|---|---|---|
| 0.75 / 0 | m2 | m0.5_c0.75 | +377 [+141, +594], 16/20 | +399 [+100, +702] | +368 [+151, +587] |
| 0.75 / 0.025 | e1_m2_n2.64 | m0.5_c0.50 | +343 [+68, +611], 14/20 | +317 [+80, +535] | +550 [+298, +782] |
| 0.75 / 0.05 | e1_m1_n2.64 | m0.5_c1.50 | +396 [+146, +648], 16/20 | +444 [+264, +636] | +479 [+271, +680] |
| 0.75 / 0.1 | e1_m2_n2.64 | m0.5_c1.25 | +31 [-218, +293], 8/20 | +319 [+143, +467] | +389 [+155, +597] |
| 0.50 (4 cells) | e1_m1_n2.20 | m0.5_c0.50 | new = old; E3 - E1 -462 to -633 | -137 to -272 | -140 to -275 |

- Against the expectations written before (DECISIONS 'D10-I eval'):
  - E3 - old best: expected +30 to +350, weakest at lambda 0.025. Got +343 / +396 / +31: the weakest cell is lambda 0.1 (where E1 is strongest on eval, +358 over m1), and lambda 0.05 is above the range.
  - E3 - m1: expected +250 to +500; got +550 / +479 / +389 (lambda 0.025 above).
  - E3 - PPO I: expected 0 to +250 at lambda 0.025 and +200 to +450 at 0.05 / 0.1; got +317 / +444 / +319 (lambda 0.025 above). CIs above 0 in all four 0.75 cells.
  - 0.50: as expected (new best = E1; E3 far below).
- Decomposition at 0.75, E3 - m1: about 2/3 infection (-L dI +253 to +371), 1/3 contact; rotating share -0.11 to -0.24; follow 0.90-0.93 vs 0.81-0.89; final willingness 0.33-0.41 vs 0.18-0.34. E3 rotates much less, keeps trust, and has fewer infections. Same pattern as setting II.
- PPO I misses E3 as well as E1: in setting I a simple rule beats the learner by +317 to +444 at 0.75 (all CIs above 0) and E1 beats it by +326 to +361 at 0.50.

#### Post-hoc (not fixed before; `e3_eval_grid_I.py` -> `readings_e3_eval_grid_I.txt`): every E3 rule on eval, no selection

- At 0.75 the m 0.5 row beats m1 in every cell (+141 to +550); 9 / 12 / 13 / 14 of the 15 E3 rules beat m1 (lambda 0 / 0.025 / 0.05 / 0.1).
- The PPO-II-like rule E3 (0.5, 1), 'rotate iff O >= 0.5 + N', minus m1: +419 [+207, +654] / +474 [+187, +735] / +544 [+335, +766] / +398 [+189, +600]; one fixed rule, CIs above 0 in all four 0.75 cells.
- The pick's validation edge over m1 held on eval: +678 -> +368, +628 -> +550, +477 -> +479, +479 -> +389.
- At 0.50, 0/15 E3 rules beat m1.

#### Reading

- The response to neighbor cases depends on v, in both settings: at 0.50 v_dom neighbor pressure should LOWER the bar (E1, pre-empt); at 0.75 it should RAISE the own-case bar (E3). The earlier 'raise the bar only under imperfect surveillance' story is dropped.
- Caveat: the picks sit on the m 0.5 and c edges (c 0.5, 1.25, 1.5), not bracketed; the whole-row result shows the gain does not hinge on one rule.
