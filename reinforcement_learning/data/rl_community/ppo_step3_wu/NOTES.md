# Lab notebook: critic warm-up train (step 2; Round 12, 2026-12-05)

This is a diagnostic, not the reported learner. The decision record is DECISIONS.md under 2026-12-05, "Critic warm-up
train", with the readings fixed before the run. Why it runs: the readout (`../ppo_step3_warmup/NOTES.md`, 'Result')
passed G0, and R1 said "run step 2" (calibrated E1-N gap CI above 0 in 3/4 cells). Le Minh asked Claude to launch it
in that case.

## Code

- `community_ppo_warmup.py`, sha1 747adb0482. It is the repo `community_ppo.py` (5cde135a84) plus `--critic-warmup K`:
  for the first K updates the policy lr is 0, then a fresh policy Adam runs at `--lr`.
  - Regression: with K = 0, the npz and curve are identical to the repo learner.
  - See `../ppo_step3_warmup/NOTES.md` for the tests.
- Module hashes at launch: `hashes_at_launch.txt`.
- `wu_readings.py`: the fixed readings. It writes `readings_wu.txt`.

## Runs

- **Setting C,** with the E1 start e1_m1_n2.20, `--critic-warmup 50 --updates 383` (333 policy updates). Setting I
  0.50, λ 0 / 0.025 / 0.05 / 0.1, seeds 0-3, tag `ent0b60sige1wu50`.
- **Jobs:** 16 train (`jobs_train.txt`) then 4 evaluate (`cells.txt`) at -P 4, under one caffeinate, detached with
  nohup. The command is in `cmd_launch.txt`. It was tested in scratch `dry_wu2/` with only the folder, budget and log
  swapped.
- **Expected time:** about 69 min per job, so ≈ 4.8 h in all. Launch was 11:44, so the end is about 16:30-16:45.

## Log

- **11:44:** launched by Claude. 4 train processes at 100% CPU, caffeinate holds PreventUserIdleSystemSleep.
  - Update 0 logs kl 0.0000 and EV 0.000; at λ 0 the batch payoff is 5466.43, the saved update 0.
  - It runs next to the E3 eval batch (4 processes; 14 cores).
  - Watcher: error, `chain end`, a log stalled > 25 min, or any module hash change.
- **~11:50:** the main session acknowledged. It will not edit community_rl, rl_recommender, case_signal,
  run_community_rules, community_ppo or multiday_game until this batch ends. Its E3 stage-2 eval batch (160 jobs at
  -P 4, 80/160 done at 11:44) uses the same module hashes and now expects to end about 13:00, since the two batches
  share the CPU. Once the E3 batch is gone, step 2's later waves should run a little faster.

## Result (read 17:35 by the main session; the fork did not read it)

- Chain 11:44-16:36: 16 npz, 4 eval files, no error. Readings: `wu_readings.py` (the fork's, fixed before) -> `readings_wu.txt`. Independent re-check with the main session's own code: `verify_main_session_wu.py` -> `readings_verify_main_session_wu.txt`; every count and eval number matches.
- Gates PASS: warm-up 50, 383 updates, approx_kl exactly 0 over the 50 warm-up rows, row 0 = the saved update 0.
- **Keep 4/16 (all 4 pass the inertia guard) vs 4/16 for the lambda_GAE 0.8 E1 start -> 12/16 lose -> by the fixed reading the start-up artifact (critic = 0 early) is NOT the main cause of the drift from E1.**
- Keeps sit at N >= 3.0-3.5 (P(O 0, N 3.5) 0.57-0.91), as with the other arms; the keeping seeds differ from the lambda_GAE 0.8 arm's.
- Eval, setting I 0.50, lambda 0 / 0.025 / 0.05 / 0.1, world-paired:
  - pick - E1 rule: -254 [-398, -122] / -287 [-415, -151] / -342 [-510, -166] / -317 [-489, -155];
  - pick - lambda_GAE 0.8 E1-start pick: +126 [+31, +226] / +71 [-4, +146] / -6 / -28;
  - pick - m1: +45 / +56 / +17 / +41 (CIs cover 0);
  - pick - lambda_GAE 1.0 pick: +73 / -1 / -243 [-385, -97] / -260 [-425, -101].
- Reading: a calibrated critic from the start does not make PPO hold E1. With the readout (E1-N advantage gap real but only +0.00 to +0.03 SD in PPO's units), the chain closes: pre-emption is mostly a public good, its private edge is tiny and buried in noise, so PPO drifts to m1. Not the credit split (group reward), not a cold critic (this run); the GAE horizon is a partial factor (lambda_GAE 1.0: 8/16 keeps, still -57 to -327 vs E1).
