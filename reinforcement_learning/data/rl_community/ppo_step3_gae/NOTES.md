# Lab notebook: GAE-horizon test (Round 12, 2026-12-04)

This is a diagnostic only. It is not the reported learner. The decision record, with the readings fixed before the run,
is DECISIONS.md under 2026-12-04, "GAE-horizon test". The earlier steps are in `../ppo_step3_e1/NOTES.md` and
`../ppo_step3_group/NOTES.md`.

## Question

Started AT E1, the D9 learner drifts back to m1 (`ppo_step3_e1/`, outcome B). Two explanations are already ruled out:

- **The reward split.** The deviation diagnostic found that skipping pre-emption never pays for the deviating
  community.
- **Community credit.** The group reward keeps 0/16 runs, so it is not the main cause either.

In every case the learner drifts toward LESS rotation whenever the signal for rotating is weak.

Candidate: λ_GAE 0.8 credits a decision mostly with the next few days (mean window 1 / (1 − 0.8) = 5 days; the weight
halves after about 3). The cost of rotating falls on the same day. Its benefit, infections that do not happen, comes
later and is spread out. So does PPO keep E1 when the advantage credits the whole rest of the run?

## Code

- `community_ppo_frozen.py`: a copy of the repo `community_ppo.py`, sha1 5cde135a84, the same file the E1 batch used.
  The other modules are imported from the repo, so they must not be edited while this runs:
  - `community_rl` c2e7103d25
  - `rl_recommender` faaa55c9d1
  - `case_signal` a12e9dc7dd
  - `run_community_rules` e60ee828a2
  - `multiday_game` f14bc611cc
- One change from the own-reward E1 start: `--gae-lambda 1.0`. With γ = 1 the advantage is then return-to-go − V,
  which is the Round 11 REINFORCE-with-baseline credit.
- Everything else is setting C: entropy 0, lr 3e-3, batch 60, 333 updates, `--signal`, flip 0.01, own reward.

## Pre-run checks (Claude, 2026-12-04 ~21:00)

- **Dry run** (scratch `dry_gae/`): the batch command with `--updates 1 --batch 2 --runs 1`, on 2 cells, then their
  evaluates. All files were written with no errors, and the npz saves `gae_lambda` = 1.0 and `start_rule` =
  e1_m1_n2.20.
- **GAE at λ = 1.** On a random 7-day × 3-community example, `gae_advantages(r, V, 1.0)` = reverse cumulative sum of r
  minus V, as expected by telescoping. True.

## Runs

- **Cells:** setting I, v = 0.50 v_dom = 0.0475, λ = 0 / 0.025 / 0.05 / 0.1, start e1_m1_n2.20 (`cells.txt`).
- **Jobs:** seeds 0-3, 16 train jobs (`jobs_train.txt`), then 4 evaluates, at -P 4 overnight. Le Minh runs it, with
  the whole chain under one caffeinate.
- **Tag** `ent0b60sige1gae100`; log `log_round12_ppo_step3_gae.txt`.
- **Comparator:** `../ppo_step3_e1/` (tag `ent0b60sige1`, λ_GAE 0.8), the same cells and seeds.

### Readings, fixed before the run (DECISIONS)

- **Per run.** Keep or lose O = 0 rotation for some N ≤ 3.5 on the update-333 greedy map. Also P(rotate | O 0,
  follow 0.7, T 0) at N = 3.0 / 3.5; at the start it is .85 / .88.
- **Counts vs the λ_GAE 0.8 E1 start (4/16 keep).**
  - ≥ 12/16 keep: the short GAE horizon causes the drift.
  - ≥ 12/16 lose: the horizon is not the main cause.
  - Anything else: partial.
- **Inertia guard.** A keep supports the horizon only if the policy still moves: the run's mean approx_kl over the 333
  updates must be at least half the mean of the λ_GAE 0.8 runs of the same cell. Otherwise it reads as "too noisy to
  move".
- **Eval, world-paired.** Compare the pick against rule e1_m1_n2.20, against the λ_GAE 0.8 E1-start pick, and against
  m1.
- **If the horizon is the cause.** The next step, not decided here, is the neutral start at λ_GAE 1.0. It must pass
  step 1 again before it could replace C.

## Log

- **21:25:** folder, frozen copy, cells and jobs written; dry run passed. The EXACT handover command was also run in
  zsh with only the budget, the output folder, the job files and the log path swapped to scratch (`dry_gae2/`, 2 train
  + 2 evaluate): all files written, no error, `chain end` printed. Command handed to Le Minh (STATE line). Claude's
  watcher waits for the log, then exits on error, `chain end`, or a log unchanged for > 25 min.
- **22:31:** Le Minh started the command. 4 train processes at full CPU, caffeinate holds PreventUserIdleSystemSleep, first
  update logged (update-0 batch rotating share 0.240, as in the λ_GAE 0.8 E1 start). Expected end about 02:30-03:30.
- **02:35 (2026-12-05):** chain end. 16 npz and 4 eval files, no Traceback or error in the log. Code unchanged: the
  frozen copy and the repo `community_ppo.py` are both 5cde135a84, and the other modules keep the hashes above.
  Another session's chain (`../e3_diag/`, D10 stage 1) was queued to wait for this chain to end; it started at
  02:37. It is not part of this test.

## Result (read 2026-12-05 02:36 by Claude; `gae_readings.py` -> `readings_gae.txt`)

### Classification by the readings fixed before: PARTIAL

- **Keep counts.** λ_GAE 1.0 keeps 8/16 against 4/16 at λ_GAE 0.8. By cell (λ 0 / 0.025 / 0.05 / 0.1): 1 / 2 / 2 / 3
  of 4, against 1 / 3 / 0 / 0.
- **Inertia guard.** All 8 keeps pass. Their mean approx_kl is 0.57-1.34× the λ_GAE 0.8 cell mean; the guard needs
  ≥ 0.5×.
  - Limit of the guard: advantages are normalized per batch, so a noisier advantage moves the policy about as far as a
    clean one. approx_kl shows that the policy moves, not that it moves for a reason.
- **8/16 is neither ≥ 12 keep nor ≥ 12 lose,** so the short horizon is a partial cause.
- **Where the keeps are.** The O = 0 rotation that survives is mostly at N ≥ 3.0. Three keeps also rotate at
  N 2.5 (λ0.05 seed 0, λ0.1 seeds 1 and 3), and λ0.1 seed 1 also at N 2.0. At the start E1 rotates from N 2.20.
  - P(rotate | O 0, f 0.7, N 3.0 / 3.5) over the 8 keeps: .26/.48, .13/.29, .41/.68, .97/.99, .51/.75, .99/1.00,
    .28/.45, .89/.96. At the start it is .85 / .88.
  - So a keep is an E1 with a higher N bar, not E1 as it started.
  - Every run, in both arms, still rotates at O = 1 at every follow rate.

### Eval, world-paired (20 eval worlds × 50 runs), setting I, 0.50 v_dom

| λ | pick used | pick − E1 rule | pick − λ_GAE 0.8 E1-start pick | pick − m1 | rot pick / λ0.8 pick / E1 / m1 |
|---|---|---|---|---|---|
| 0 | seed3 sample | −327 [−455, −199], 1/20 | +53 [−39, +147], 12/20 | −28 [−108, +51], 9/20 | 0.126 / 0.124 / 0.131 / 0.121 |
| 0.025 | seed1 sample | −285 [−410, −156], 5/20 | +72 [−19, +169], 13/20 | +57 [−75, +192], 9/20 | 0.174 / 0.177 / 0.186 / 0.170 |
| 0.05 | seed0 greedy | −99 [−204, +3], 10/20 | +237 [+105, +365], 18/20 | +260 [+134, +374], 16/20 | 0.223 / 0.204 / 0.231 / 0.208 |
| 0.1 | seed1 greedy | −57 [−170, +51], 9/20 | +232 [+113, +349], 14/20 | +301 [+162, +447], 16/20 | 0.297 / 0.265 / 0.307 / 0.270 |

- **λ 0.05 and 0.1.** Validation picked the strongest keeps (seed 0 at λ0.05, seed 1 at λ0.1).
  - They are not separable from the E1 rule (CI includes 0).
  - They beat both m1 and the λ_GAE 0.8 E1-start pick by +230 to +300, with CIs that exclude 0.
- **λ 0 and 0.025.** The pick stays clearly below E1 (−327, −285) and is not separable from m1 or from the λ_GAE 0.8
  pick. This is where E1 − m1 is largest (the λ_GAE 0.8 E1-start pick − m1 was −81 / −15 there).

### Other readings (from the saved curves; added after the run, not fixed before)

Training rotating share, mean of 4 seeds, by update window. The start is the same in both arms.

| λ | arm | 0 | 0-10 | 10-30 | 30-60 | 100-150 | 300-333 |
|---|---|---|---|---|---|---|---|
| 0 | λ_GAE 0.8 | .237 | .150 | .090 | .125 | .125 | .127 |
| 0 | λ_GAE 1.0 | .237 | .211 | .156 | .141 | .125 | .128 |
| 0.1 | λ_GAE 0.8 | .379 | .310 | .244 | .267 | .249 | .258 |
| 0.1 | λ_GAE 1.0 | .379 | .385 | .348 | .320 | .299 | .285 |

- **λ_GAE 0.8 drops fast and overshoots.** It drops within the first 10-30 updates, below the level it ends at (0.090
  at λ 0), then comes back up.
- **λ_GAE 1.0 drifts down too, but slowly.** It ends at about the same training share at λ 0 / 0.025 and a little
  higher at λ 0.05 / 0.1 (0.221 / 0.285 vs 0.208 / 0.258).
- **The λ_GAE 0.8 moves are early and large.** approx_kl at update 0 is 26.6e-4 (λ 0, mean of 4 seeds), 15.6e-4 over
  updates 1-5, and 0.4e-4 over the last 33. The critic starts at output 0 (EV 0 at update 0) and reaches EV 0.58 by
  updates 1-5.
  - With V = 0, the λ_GAE 0.8 advantage is a pure 5-day reward window. So the drift happens mostly while the critic
    still knows nothing.
  - λ_GAE 1.0's update-0 approx_kl is 4× smaller (6.2e-4).
- **Critic fit is much worse at λ_GAE 1.0.** EV over the last 50 updates is 0.53 / 0.36 / 0.27 / 0.17, against
  0.94 / 0.90 / 0.87 / 0.79 at λ_GAE 0.8. The Monte-Carlo targets carry the noise of every remaining day.
  - So λ_GAE 1.0 is not a clean replacement for C. Its advantages are noisy, and the guard above cannot tell noise
    from signal.

### Update-0 replay (added after the run, not fixed before; `update0_push.py` -> `readings_update0_push.txt`)

**Why.** The curves above put the λ_GAE 0.8 drift in the first ~10 updates. Those updates hold 16-32% of the run's
summed approx_kl in 3% of the updates, with clip fraction 0.9-1.6% against 0.1-0.2% at λ_GAE 1.0. The critic is
still at output 0 then. So the update-0 batch should show what pushes the policy off E1.

**Method.** No model was trained or saved, and the run took about 3 minutes (02:38-02:41).
- Update 0 of every run (4 cells × 4 seeds) was rebuilt exactly. Checks:
  - batch payoff and rotating share equal row 0 of both arms' curves;
  - the critic is 0 on every state;
  - one real `ppo_update` from copies reproduces each arm's saved update-0 approx_kl, 32/32 match.
- Decisions were split into 3 classes:
  - **E1-N:** O = 0, N ≥ 2.20. E1 rotates there because of N.
  - **O0-low:** O = 0, N < 2.20. 65-85% of all rows. The soft E1 start rotates there with P ≈ 0.12, so these are
    random rotations.
  - **O ≥ 1.**
- For each class: the mean push on the logit, A·(a − p) with batch-normalized A, and the mean A of rotate and stay
  decisions.

| | λ_GAE 0.8 | λ_GAE 1.0 |
|---|---|---|
| O0-low: A of rotate / stay | +0.30 / +0.39 | +0.10 / +0.12 |
| O0-low: push negative | 16/16 runs | 9/16 runs |
| E1-N: A of rotate / stay | −0.12 / −0.10 | +0.01 / +0.01 |
| E1-N: push negative | 7/16 runs (mean +0.001) | 8/16 runs (mean +0.001) |
| one update: ΔP(rotate) at O0 N2.2 / N3.0 / N3.5 / O1 N0 | −0.045 / −0.023 / −0.019 / −0.019 | −0.005 / −0.003 / −0.002 / +0.006 |
| one update: P(O0, N3.0) drops | 16/16 runs | 7/16 runs |

**Reading.**
- **Where the push comes from.** At update 0 under λ_GAE 0.8 (V = 0, so A is a ~5-day reward window), the soft
  start's random rotations in the common safe states look worse than staying, in every run. Their cost falls today;
  their benefit, if any, falls later.
- **Collateral damage.** The update that cuts them also lowers P(rotate) where E1 rotates on purpose: at O = 0 with
  high N, and at O = 1. The shared output bias and the shared Adam step carry it there.
- **E1-N decisions are not judged at all.** In both arms the E1-N advantage of rotating equals that of staying. The
  pre-emptive rotation is neither punished nor rewarded at update 0.
- **λ_GAE 1.0 removes the update-0 push,** so the start survives longer.
- **Nothing pulls the policy back.** At E1-N, A(rotate) ≈ A(stay), the same "no restoring force" as the deviation
  diagnostic. So what is lost early is not relearned.
- **The start's 0.24 rotating share is mostly the soft start's noise.** The E1 rule itself rotates 0.131 at λ 0 in
  eval. The training share falling to about 0.13 is therefore expected. The problem is only the spillover onto the
  E1-N and O = 1 rows.

**Not decided; for Le Minh.** Two cheap diagnostics follow from this. Each is 16 train runs, about 4 h at -P 4, and
neither changes the reported learner.
1. **Sharper E1 start at λ_GAE 0.8** (a larger start logit, so P ≈ 0.02 in safe states). This removes the random
   rotations that drive the push.
2. **Critic warm-up at λ_GAE 0.8:** fit the critic for some updates with the policy frozen at E1. This removes the
   V = 0 phase. It needs a flag in a frozen copy of `community_ppo.py`.

If either keeps ≥ 12/16, the drift is a start / critic-init artifact, not evidence against E1 as a learner fixed
point.

### Sharper-start replay (added 02:50, not fixed before; `update0_push_sharp.py <logit>`)

- **Check.** The variant run at the default start logit 2 (`readings_update0_push_logit2_check.txt`) reproduces
  `readings_update0_push.txt` line for line. Only the curve-match labels differ.
- **At start logit 4** (`readings_update0_push_logit4.txt`). P(rotate) in safe states is about 0.02, and the update-0
  batch rotating share is 0.15-0.34 against 0.24-0.38 at logit 2.

| λ_GAE 0.8, update 0 | logit 2 | logit 4 |
|---|---|---|
| approx_kl | 0.00173 | 0.00032 |
| O0-low: A of rotate / stay | +0.30 / +0.39 | +0.16 / +0.37 |
| one update: ΔP at O0 N2.2 / N3.0 / N3.5 / O1 N0 | −0.045 / −0.023 / −0.019 / −0.019 | −0.007 / −0.003 / −0.002 / −0.003 |
| one update: P(O0, N3.0) drops | 16/16 runs | 12/16 runs |

- **Reading.**
  - The sharper start cuts the update-0 spillover about 8×, as the mechanism predicts: few random rotations, so little
    to cut. It does not remove it.
  - Its confound: in saturated states p is near 0 or 1, so (a − p) is small and every gradient shrinks. approx_kl is
    5× smaller, so a sharper-start "keep" would face the same inertia question as before.
  - A critic warm-up keeps the logit-2 start and removes only the V = 0 phase, so it is the cleaner test. Its own
    open point: with a fitted critic, cutting truly useless safe-state rotations could still spill over.
  - At λ_GAE 1.0 the update-0 change is ≈ 0 at both logits.

### Main session re-check (2026-12-05 03:40, from the raw files)

- Script: `verify_main_session_gae.py` -> `readings_verify_main_session_gae.txt`. It uses the repo `community_ppo.greedy_map` and the summarizer helpers, not `gae_readings.py`.
- Every number above matches:
  - keep 8/16 (λ_GAE 1.0) vs 4/16 (λ_GAE 0.8), and the same runs keep;
  - P(O0, N 3.0 / 3.5) for each run;
  - guard 8/8, with each run's approx_kl ratio equal to 2 decimals;
  - the eval table: pick, pick − E1, − λ_GAE 0.8 pick, − m1, and the rotating shares.
- The eval file's chosen run and mode equal the argmax of the 4 val files.
