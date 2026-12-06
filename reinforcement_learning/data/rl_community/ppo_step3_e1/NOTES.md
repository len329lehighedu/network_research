# Lab notebook: E1 start check and its follow-ups (Round 12, 2026-12-04)

A running log, newest entry last. It records what was run, with which code, where the outputs are, and what each
run showed, so that nothing has to be re-run to recover a number. Decisions live in `DECISIONS.md` (2026-12-04 lines)
and the checklist in `STATE.md`; this file is the detail.

## Code state

- Git HEAD `b33dc48`. The Round 12 code is NOT committed: `community_ppo.py` and `case_signal.py` are untracked, and
  `community_rl.py`, `rl_recommender.py`, `run_community_rules.py` and `summarize_community_rules.py` are modified.
  The frozen copies and the sha1 prefixes below pin what ran.
- sha1 prefixes at 14:34:
  - `community_ppo.py` 5cde135a84 (12-04 12:31). Same as `ppo_step3_e1/community_ppo_frozen.py`.
  - `community_rl.py` c2e7103d25 (12-02 20:46).
  - `rl_recommender.py` faaa55c9d1 (12-03 19:56).
  - `case_signal.py` a12e9dc7dd (12-02 22:09).
  - `run_community_rules.py` e60ee828a2 (12-02 21:14).
  - `game/multiday_game.py` f14bc611cc (11-29 18:46).
- Do not edit these modules while a batch below runs. The frozen copies import them from the repo.

## 1. E1 start check batch (`ppo_step3_e1/`)

- **12:40, launched by Le Minh.** The command, the cells and the readings are in STATE ("BATCH READY") and in
  DECISIONS ("E1 start check").
- **Run:** 28 train jobs + 7 evaluates, -P 11, all under one caffeinate. Log `log_round12_ppo_step3_e1.txt`.
- **Outputs:** `community_ppo_<cell>_ent0b60sige1[_p050_lag2]_lr0.003_seed<s>.npz`, plus `_curve.csv` and `_val.csv`,
  and `community_ppo_eval_<cell>_ent0b60sige1[_p050_lag2]_d120.csv`.
- **Readings script** (copy kept as `e1_readings.py` in this folder; scratch original):
  `PYTHONPATH=.:game:network_sis .venv/bin/python /private/tmp/claude-501/s/837629957829/scratchpad/e1_readings.py`.

### 14:22, early look: wave 1, 11 of 28 runs

P(rotate) is at O = 0, follow 0.7, T 0. At the start it is 0.11 / 0.11 / 0.33 / 0.72 / 0.85 / 0.88 at
N = 0 / 1 / 2 / 2.5 / 3 / 3.5.

| run | O = 0 rotation | P(rotate \| O 0, N 3.0 / 3.5) at update 333 |
|---|---|---|
| I 0.50 λ0, seeds 0 and 1 | lose, lose | 0.03 / 0.10, 0.01 / 0.05 |
| I 0.50 λ0.025, seed 0 | keep, rotates only at N ≥ 3.5 | 0.32 / 0.69 |
| I 0.50 λ0.025, seed 1 | keep, rotates only at N ≥ 3.0 | 0.58 / 0.76 |
| I 0.50 λ0.05, seeds 0 and 1 | lose, lose | 0.04 / 0.07, 0.13 / 0.29 |
| I 0.50 λ0.1, seeds 0 and 1 | lose, lose | 0.02 / 0.05, 0.02 / 0.04 |
| I 0.75 λ0.1 (e1_m2_n2.64), seed 0 | lose | 0.00 / 0.01 |
| II 0.50 λ0.025, seed 0 | lose | 0.01 / 0.01 |
| II 0.50 λ0.1, seed 0 | lose; also no longer rotates at O = 1 for some follow rates | 0.00 / 0.00 |

In short, 9/11 runs lose. The two λ0.025 runs keep pre-emptive rotation, but with the threshold moved up
(outcome D). The cell verdict waits for all 4 seeds and eval.

### 16:21, batch done: result (Claude)

- **Checks.** 28 npz and 7 eval files; no Traceback or error in the log. The frozen copy is still identical to the
  repo `community_ppo.py` (5cde135a84), and all module sha1 prefixes match the list above.
- **Output files.** Full readings in `readings_e1_start.txt` (from `e1_readings.py`). The extra column against rule
  cases_m is in `readings_e1_vs_m.txt` (from `e1_vs_m.py`). Both scripts are in this folder.

**Per run** (row O = 0 of the update-333 greedy map; keep = it rotates at O = 0 for some N ≤ 3.5 at some follow rate):

| cell | keep | where the keep runs still rotate at O = 0 | P(rotate \| O 0, f 0.7, N 3.0 / 3.5), 4 seeds |
|---|---|---|---|
| I 0.50 λ0 (e1_m1_n2.20) | 1/4 | seed 2: N = 3.5 at follow 0.45-0.6 only | .03/.10, .01/.05, .22/.44, .19/.40 |
| I 0.50 λ0.025 | 3/4 | seeds 0, 3: N = 3.5; seed 1: N ≥ 3.0 (all follow rates) | .32/.69, .58/.76, .05/.09, .39/.68 |
| I 0.50 λ0.05 | 0/4 | | .04/.07, .13/.29, .02/.04, .11/.34 |
| I 0.50 λ0.1 | 0/4 | | .02/.05, .02/.04, .24/.39, .00/.01 |
| I 0.75 λ0.1 (e1_m2_n2.64) | 0/4 | | ≤ .01 in all 4 |
| II 0.50 λ0.025 (e1_m1_n1.56) | 0/4 | | ≤ .04 in all 4 |
| II 0.50 λ0.1 | 0/4 | | .00 in all 4; also stops rotating at O = 1 for some follow rates |

At the start P(rotate | O 0, f 0.7, N 3.0 / 3.5) is .85/.88 (setting I m1), .73/.85 (m2) and .89/.89 (setting II).
In all 28 runs, P(rotate | O 0, f 0.7) at N = 0-2.5 falls to ≤ 0.20. So 24/28 runs lose pre-emptive rotation. The 4
keeps only rotate at the top of the N grid (effective n* 3.0-3.5 instead of 2.20).

**Cells (reading fixed before):** six drift back; I 0.50 λ0.025 "holds E1" (3/4) on the count, but only with n*
moved up to 3.0-3.5 (outcome D).

**Eval** (20 eval worlds × 50 runs, world-paired bootstrap, mean [95% CI], worlds ahead / 20). The pick is made over
4 seeds × greedy / sample on validation. E1 is also the best rule in every cell, so pick − best rule = pick − E1.

| set | v/v_dom | λ | pick | pick − E1 | pick − neutral PPO | pick − cases_m | E1 − cases_m |
|---|---|---|---|---|---|---|---|
| I | 0.50 | 0 | seed0 sample | −379 [−519, −252], 1/20 | −54 [−101, −4], 6/20 | −81 [−135, −22], 6/20 | +299 [+175, +427] |
| I | 0.50 | 0.025 | seed3 sample (a keep run) | −358 [−516, −204], 4/20 | −15 [−185, +151], 9/20 | −15 [−185, +151], 9/20 | +342 [+173, +519] |
| I | 0.50 | 0.05 | seed2 sample | −336 [−483, −183], 2/20 | +25 [−63, +112], 12/20 | +23 [−52, +98], 12/20 | +359 [+207, +508] |
| I | 0.50 | 0.1 | seed2 sample | −289 [−417, −160], 4/20 | +69 [−33, +169], 13/20 | +69 [−33, +169], 13/20 | +358 [+204, +521] |
| I | 0.75 | 0.1 | seed1 sample | −360 [−555, −169], 5/20 | −73 [−243, +109], 6/20 | −177 [−336, −13], 6/20 (m2) | +184 [+24, +340] |
| II | 0.50 | 0.025 | seed3 greedy | −70 [−223, +88], 9/20 | +162 [+9, +320], 13/20 | −41 [−176, +87], 11/20 | +29 [−86, +137] |
| II | 0.50 | 0.1 | seed2 sample | −143 [−300, +15], 9/20 | +62 [−43, +181], 10/20 | −37 [−196, +119], 8/20 | +107 [+6, +211] |

The neutral PPO equals rule m1 exactly at I 0.50 λ0.025 and λ0.1 (difference +0 [+0, +0]).

**Classification: outcome B (drifts back to m1).**
- In the four main cells (setting I, 0.50 v_dom, where E1 beats m1 by +300 to +360 on eval):
  - each pick loses to E1 by 289-379, with the CI below 0;
  - each pick is within the noise of both rule m1 and the neutral PPO.
- The one cell that "holds" on the count is a D. It keeps pre-emption only at N ≥ 3.0-3.5, and its pick, a keep run,
  is −358 vs E1 and −15 vs m1. So the D reads as B: rotating only at the top of the N grid recovers none of E1's gain.
- Exploration changes cannot help, because PPO leaves E1 even when it starts there. C stays the only learner.
- **Setting II.** E1's own margin over m1 is small (+29 [−86, +137] at λ0.025; +107 [+6, +211] at λ0.1), so these
  cells are a weak test.
  - Started at E1, PPO there does not drift to the neutral learner's "threshold rising with N" strategy. It drifts to
    no pre-emption (≈ m1), and that beats the neutral pick by +162 [+9, +320] at λ0.025.
  - So the neutral setting II strategy looks like a stuck point, not the direction the gradient prefers from E1.
- **I 0.75 λ0.1 (m2 start).** The start rotates only at O ≥ 2 (or N ≥ 2.64). In 3/4 seeds the final greedy map rotates at O = 1 at
  every follow rate and N, so it moved toward m1, and the training rotating share rose from about 0.24 to 0.33-0.35. The pick is −177 [−336, −13] vs rule m2 and −360 vs E1, the worst cell.
- **Next (planned for outcome B):** why does PPO leave E1? The deviation diagnostic (section 2) tests the own
  incentive with no learning. The group-reward experiment (section 3) tests community-level credit directly.

## 2. Deviation diagnostic (`ppo_step3_e1/diag_deviation/`)

- **What it tests:** one community skips its pre-emptive rotations (plays O ≥ m only) while the other 7 play E1.
  It is paired with all-E1 on the same seed, for k = 0..7.
- **Scope:** validation worlds, 20 × 50 runs (runs 25-49 are new seeds in the same worlds); the batch's 7 cells.
- **Why:** PPO credits each community with its own payoff, so its update follows the community's own incentive.
- **Readings:** fixed in DECISIONS ("Deviation diagnostic") before the runs.
- **Script:** `e1_deviation.py` (sha1 af9972a1b6). The `run` command does one cell × one world. The `check` command
  is the gate.
- **Gate at 14:26, PASS:**
  - all-E1 = the saved rule rows on 3 rules × 3 runs; e.g. 737.4750, 6992.6600, 7680.9400 for e1_m1_n2.20, λ0;
  - the 8 community totals sum to group_payoff;
  - the deviator never pre-empts.
- **Smoke test:** 2 worlds × 2 runs, then `e1_deviation_summary.py`. OK. Speed is about 0.25 s per 120-day run.
- **14:28, queued (Claude):** it starts when the E1 batch's processes are gone. 140 jobs (`jobs.txt`), -P 7, about
  35 min, all under one caffeinate.
- **Outputs:**
  - `dev_v<v>_lam<l>_m<m>_n<n*>_p<p>_lag<k>_w<ww>.csv`: rows = run × deviator (-1 = all E1); columns = group payoff,
    the 8 community totals, pre-emptive rotations and pre-emptive states per community;
  - `summary_deviation.md`;
  - log `log_diag_deviation.txt`.

### 16:46, done: result (Claude)

- **Checks.** Ran 16:18-16:46: 140 csv files of 450 rows each (50 runs × 9 variants), no `.part` left, and no error
  in the log.
- **Files.** `summary_deviation.md` is the fixed summary. `snr_deviation.md` adds signal-to-noise, from
  `e1_deviation_snr.py` in this folder; it was added after the run to read the result.

Change when ONE community skips its pre-emptive rotations, the other 7 playing E1. Paired with all-E1; mean over the 8
deviators; world bootstrap over 20 validation worlds × 50 runs.

| cell | own gain | others' change | group change | pre-emptive days / community-run | others' share of the group change | (E1 − m) / 8, val |
|---|---|---|---|---|---|---|
| I 0.50 λ0 | −6.1 [−12.2, +0.4] | −52.0 [−76.5, −25.8] | −58.1 [−87.8, −26.5] | 2.6 | 0.89 | +39.5 |
| I 0.50 λ0.025 | **−9.3 [−17.5, −1.7]** | −57.8 [−106.5, −12.7] | −67.1 [−123.4, −15.2] | 3.5 | 0.86 | +31.6 |
| I 0.50 λ0.05 | −4.2 [−11.1, +2.9] | −42.7 [−83.4, +0.4] | −47.0 [−93.8, +1.8] | 4.3 | 0.91 | +49.7 |
| I 0.50 λ0.1 | −5.5 [−11.8, +1.0] | −26.2 [−66.9, +11.6] | −31.7 [−77.5, +11.2] | 5.7 | 0.83 | +44.2 |
| I 0.75 λ0.1 (m2) | +3.2 [−10.3, +17.3] | +8.9 [−64.7, +75.9] | +12.1 [−73.0, +91.2] | 11.9 | 0.73 | +9.0 |
| II 0.50 λ0.025 | −0.9 [−7.7, +6.0] | −26.4 [−60.1, +6.2] | −27.3 [−66.5, +11.1] | 2.8 | 0.97 | +0.5 |
| II 0.50 λ0.1 | +3.2 [−2.3, +9.2] | +2.5 [−28.9, +34.1] | +5.7 [−29.0, +42.0] | 4.1 | 0.44 | +16.4 |

Signal-to-noise per run (mean / run SD of the paired difference; `snr_deviation.md`):

| cell | own | group | t group / t own |
|---|---|---|---|
| I 0.50 λ0 | −0.025 | −0.044 | 1.8 |
| I 0.50 λ0.025 | −0.035 | −0.052 | 1.5 |
| I 0.50 λ0.05 | −0.016 | −0.037 | 2.3 |
| I 0.50 λ0.1 | −0.019 | −0.026 | 1.4 |

**Reading (fixed before the run):**
- **No cell has an own gain > 0 with its CI above 0.** So skipping pre-emption never pays for the deviating community
  itself. The "own incentive pushes PPO away from E1" explanation is NOT supported. Community credit does not reward
  leaving E1.
- **I 0.50 λ0.025: own gain −9.3 [−17.5, −1.7], CI below 0.** Pre-emption pays for the community itself, so the
  reward split cannot explain a drift there. It is also the one cell where PPO kept some pre-emption (3/4 runs, at
  n* 3.0-3.5). This is consistent, but it is one cell.
- **The other 6 cells: CI covers 0.** The own incentive is too small to see, so the gradient is weak and noisy.

**What it says about the mechanism:**
- **Pre-emptive rotation is mostly a public good.** In the four setting I 0.50 cells, 83-91% of the group's loss from
  one deviation falls on the other 7 communities. A community's own share is −4 to −9 per run, against a run SD of
  about 250-290.
- **So community credit gives E1 almost no restoring force:** there is no push away from it, but nothing holds it
  either. PPO still drifted away in 24/28 runs. Some other systematic force must move it; candidates (not tested):
  - rotating on a no-case day costs at once (contacts, c), while its benefit is delayed and diffuse, beyond the
    λ_GAE 0.8 horizon;
  - the critic;
  - pressure through the weights shared with O ≥ 1 states.
- **What a group reward changes.** The expected signal for pre-emption becomes 6-11× larger in setting I 0.50
  (−58 vs −6 at λ0). The noise also grows (run SD about 1200-1300 vs 250-290), so the t per run improves only
  1.4-2.3×. The group-reward experiment is therefore a fair test, not a sure win.
- **Setting II and I 0.75 λ0.1:** no detectable incentive either way. E1's margin over m is itself small there
  (+0.5, +16.4, +9.0 per community on validation).

## 3. Group-reward experiment (`ppo_step3_group/`, see its NOTES.md)

- **Question:** is community-level credit why PPO leaves E1? The same learner credits every community with the mean
  payoff of all 8 communities.
- **Status:** done 16:46-20:30. Result in `../ppo_step3_group/NOTES.md`: GE1 keeps 0/16 (own reward: 4/16), so community credit is NOT the main cause. The group reward makes the learner worse (less rotation overall, picks below the own-reward picks). The open candidate is a learner bias against rotating (immediate cost vs a delayed benefit beyond λ_GAE 0.8), not tested.
