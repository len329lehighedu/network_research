# Lab notebook: critic warm-up readout (Round 12, 2026-12-05)

This is a diagnostic of the E1 start check. It is not the reported learner, and no policy is trained. The decision
record, with the readings fixed before the run, is DECISIONS.md under 2026-12-05, "Critic warm-up readout". The
earlier steps are in `../ppo_step3_e1/NOTES.md`, `../ppo_step3_group/NOTES.md` and `../ppo_step3_gae/NOTES.md`.

## Question

Started AT E1, the D9 learner (setting C, λ_GAE 0.8) drifts back to m1. Two explanations are left (see
`../ppo_step3_gae/NOTES.md`, update-0 replay):

- **(A) A start-up artifact.** The critic starts at 0. In the first updates the λ_GAE 0.8 advantage is a ~5-day reward
  window. Cutting the soft start's random safe-state rotations then drags down the E1-N rotations too, and nothing
  pulls them back.
- **(B) A weak private incentive.** Even with a calibrated critic, the community's own advantage of pre-emptive
  rotation is too small or too noisy to hold E1. The deviation diagnostic found an own gain of only about 1-2.6 per
  pre-emptive day, with 83-91% of the benefit going to the other communities.

The readout measures the force that decides between them, without training a policy. Freeze the policy at E1 and
calibrate the critic. Then ask whether C's advantage favors rotating over staying at the E1-N states.

- **Yes:** a learner with a calibrated critic is pulled back toward E1, so the drift is (A). Then run step 2, the full
  warm-up train, about 4 h.
- **No:** (B). Skip step 2 and write it up: pre-emptive rotation is a public good whose private return is too small to
  be learned.

## Code (no repo file changed)

- `community_ppo_frozen.py`: a copy of the repo `community_ppo.py`, sha1 5cde135a84, the same file as the E1 and GAE
  batches.
- `critic_readout.py`: one job = one cell × seed.
  1. It rebuilds `train()`'s update 0 exactly: the same streams, the init, `e1_start` e1_m1_n2.20 at logit 2, batch 60.
  2. **Warm-up:** 50 `ppo_update` calls at λ_GAE 0.8, entropy 0, critic lr 3e-3 and policy lr 0. Adam with lr 0 moves
     nothing: params -= 0 · step.
  3. **Measurement:** 10 fresh batches (600 runs) with both nets frozen. It keeps the per-run, per-class sums and
     counts of A for rotate and stay decisions, for three advantages:
     - λ_GAE 0.8 raw (payoff units);
     - λ_GAE 0.8 batch-normalized (what PPO steps on);
     - λ_GAE 1.0 raw (return-to-go − V).
  4. **One real PPO step** on the first measurement batch, from copies, with a fresh policy Adam at lr 3e-3. It records
     P(rotate) at O0 N2.2 / N3.0 / N3.5 and at O1 N0, before and after.
- `readout_readings.py [dir]`: the gates and readings fixed in DECISIONS. It writes `readings_readout.txt`.
- **State classes,** from the policy input: E1-N = O 0 and N ≥ 2.20 (N is a multiple of 1/25, and N = 2.20 counts as
  E1-N, as in rule E1), O0-low = O 0 and N < 2.20, and O ≥ 1.
- **Other modules,** imported from the repo, must not be edited while this runs: `community_rl` c2e7103d25,
  `rl_recommender` 1482b5d0d0, `case_signal` a12e9dc7dd, `run_community_rules` 04e75c5969, `multiday_game` f14bc611cc.
  - Corrected 11:45. The first version of this note listed the GAE batch's hashes: `rl_recommender` faaa55c9d1 and
    `run_community_rules` e60ee828a2.
  - The E3 stage-2 session changed both files at 10:20-10:24, before this readout started at 11:00. The change is
    additive: the rule kind 'own_raised' and an `--e3-rules` flag. Its gate found 0 differing old rule rows (see
    `../e3_diag/NOTES.md`).
  - The readout's own update-0 gate passed in 16/16 jobs, so the training path is unchanged.

## Pre-run checks (Claude, 2026-12-05 ~10:55)

- **class_masks / class_stats, checked by hand.** On 5 hand-made decisions (O, N) = (0, 55/25), (0, 54/25), (1, 0),
  (0, 3), (2, 3) with actions 1 0 1 0 1 and A 1..5, the expected values worked out by hand are E1-N [1, 1, 4, 1],
  O0-low [0, 0, 2, 1], O ≥ 1 [8, 2, 0, 0]. The code gives exactly these. On the reachable grid k/25, the first E1-N
  value is k = 55 (N = 2.20).
- **Dry run** in scratch (`dry_ro/`): the exact handover command with only the folder swapped and 2 jobs at
  `--warmup 2 --measure 1`.
  - Both jobs pass the update-0 gate: the first batch equals row 0 of the saved λ_GAE 0.8 curves. Their policies are
    unchanged.
  - The files were written and `chain end` was printed. `readout_readings.py` runs on them and correctly reports G0
    incomplete.
  - About 10 s per batch, so a full job is 60 batches ≈ 10 min, and 16 jobs at -P 4 take ≈ 40-50 min.
- **Power, from the dry run's 60 runs per cell.** The λ_GAE 0.8 E1-N gap CI is about ±2.5. At 2,400 runs per cell it
  should be about ±0.4, which is enough to see a gap of the deviation diagnostic's size (+1 to +2.6). The λ_GAE 1.0 gap
  is about 15× noisier, so it is a supporting reading only.

## Runs

- **Jobs:** setting I, v = 0.0475, λ 0 / 0.025 / 0.05 / 0.1, seeds 0-3, 16 jobs (`jobs_readout.txt`) at -P 4.
  Le Minh runs them, in parallel with the E3 eval batch (4 processes; the Mac has 14 cores).
- **Log:** `log_round12_critic_readout.txt`.

### Readings (fixed before; DECISIONS)

- **G0 gates.** Every job's first batch equals the saved update 0, and its policy did not move. Critic EV over the last
  10 warm-up updates must be ≥ (the λ_GAE 0.8 E1-start runs' EV over their last 50 updates, same cell) − 0.05 in ≥ 14/16
  jobs. If G0 fails, there is no reading.
- **R1, which decides step 2.** The E1-N gap A(rotate) − A(stay) under λ_GAE 0.8 with the warmed critic, 4 seeds pooled
  per cell, 95% CI by world bootstrap (20 training worlds).
  - CI above 0 in ≥ 3/4 cells: run step 2.
  - CI covers 0 in ≥ 3/4 cells: skip step 2, and the reading is (B).
  - CI below 0 in ≥ 3/4 cells: this contradicts the deviation diagnostic, so check the critic first.
  - Otherwise: Le Minh decides.
- **R2, supporting:**
  - the λ_GAE 1.0 gap against the deviation per-day own gain (sign flipped);
  - the normalized gap;
  - the O0-low and O ≥ 1 gaps;
  - the one-step ΔP with the warmed critic against the cold replay (−0.045 / −0.023 / −0.019 / −0.019, N3.0 drops
    16/16).
- **Limit.** E1-N stays happen mostly near N = 2.2, where the soft start's P is lowest, while rotations happen at every
  N. A is measured relative to V(s), which corrects for that only as well as the critic fits.
- **Step 2, if R1 says so** (not set up yet): the E1 start with `--critic-warmup 50` in a frozen copy, then 333 updates
  as in C. 16 runs, about 4.5 h. Readings as in the GAE test.

## Log

- **~10:55:** folder, frozen copy, scripts, jobs written; checks and dry run passed. Command handed to Le Minh (STATE
  line).
- **~11:00:** Le Minh started the readout command (4 jobs at full CPU, caffeinate on). It runs alongside the E3 eval
  batch. Le Minh asked Claude to launch step 2 itself if the readout result is good ("nếu kết quả ổn thì tự chạy luôn
  batch trên máy tôi"). Claude reads that as: launch step 2 only if G0 passes and R1 says "run step 2".
- **~11:05: step 2 prepared in `../ppo_step3_wu/`** (DECISIONS "Critic warm-up train", fixed before).
  - `community_ppo_warmup.py` (sha1 747adb0482) is repo `community_ppo.py` plus `--critic-warmup K`.
  - **Regression test (scratch `dry_wu/`):**
    - with K = 0, the npz (every field) and the curve are identical to the frozen repo copy on a tiny train;
    - with K = 2, approx_kl is exactly 0 on rows 0-1 and > 0 from row 2;
    - row 0 is the same batch.
  - **Exact command test (scratch `dry_wu2/`):** only the folder, the budget (`--batch 2 --updates 3 --critic-warmup 2
    --runs 1`) and the log path were swapped, and the swap was made by `sed` on the real command text. Run detached
    with nohup from zsh, it trained 2 jobs and evaluated 2 cells, and printed `chain end`.
  - Files: `jobs_train.txt` and `cells.txt` (copied from `../ppo_step3_gae/`), and `wu_readings.py`.
- **11:43:** chain end, 16/16 npz, no error. `readout_readings.py` -> `readings_readout.txt`.
- **11:44:** by the fixed R1, Claude launched step 2 (`../ppo_step3_wu/`, `cmd_launch.txt`, log
  `log_round12_ppo_step3_wu.txt`; module hashes in `hashes_at_launch.txt`).
  - The start looks right: 4 train processes at full CPU, caffeinate holds. Update 0 logs kl 0.0000, and at λ 0 its
    batch payoff is 5466.43, the saved update 0.
  - Claude's watcher exits on error, `chain end`, a log stalled > 25 min, or any change in a module hash.
  - Claude sent the main session a note not to edit those modules until about 16:45.

## Result (read 2026-12-05 11:43 by Claude; `readings_readout.txt`)

### G0: PASS

- In 16/16 jobs the first batch equals the saved update 0 and the policy did not move.
- Critic EV over the last 10 warm-up updates is 0.94-0.95 / 0.91 / 0.87 / 0.78-0.80 (λ 0 / 0.025 / 0.05 / 0.1).
  Every job is within 0.05 of the reference: the λ_GAE 0.8 E1-start runs' last-50 EV, 0.94 / 0.91 / 0.87 / 0.79.

### R1: run step 2

E1-N gap A(rotate) − A(stay), λ_GAE 0.8, warmed critic. 4 seeds pooled, 2,400 runs per cell, 95% CI by world
bootstrap.

| λ | E1-N decisions rot / stay | R1 gap λ_GAE 0.8 | gap λ_GAE 1.0 | deviation: rotate vs skip, per pre-emptive day | gap, normalized | O0-low gap | O ≥ 1 gap |
|---|---|---|---|---|---|---|---|
| 0 | 45,814 / 18,127 | **+1.84 [+0.36, +3.28]** | +2.89 [−4.74, +11.04] | +2.34 | +0.03 [+0.00, +0.05] | −2.54 [−2.74, −2.35] | +5.91 [+4.22, +7.69] |
| 0.025 | 61,888 / 24,698 | **+1.75 [+0.88, +2.64]** | +1.77 [−2.75, +7.07] | +2.64 | +0.02 [+0.01, +0.03] | −2.10 [−2.34, −1.88] | +0.97 [−0.61, +2.59] |
| 0.05 | 77,624 / 30,779 | +0.24 [−0.54, +1.06] | +1.60 [−3.28, +7.01] | +1.00 | +0.00 [−0.01, +0.01] | −2.17 [−2.45, −1.90] | +0.16 [−1.67, +2.00] |
| 0.1 | 100,437 / 38,929 | **+0.81 [+0.17, +1.49]** | +4.90 [+0.93, +9.03] | +0.95 | +0.01 [+0.00, +0.02] | −1.67 [−1.87, −1.44] | −0.37 [−1.42, +0.59] |

- The CI is above 0 in 3/4 cells and covers 0 in 1, so by the fixed rule step 2 runs.

### R2, supporting

- **Two independent estimates agree.** The calibrated λ_GAE 0.8 gap matches the deviation diagnostic's own gain per
  pre-emptive day. That diagnostic involves no learning and no critic. The deviation value lies inside the λ_GAE 0.8
  CI in 3 cells and at its upper edge at λ 0.025 (+2.64 vs +2.64).
  - So a calibrated PPO critic sees the same private value of pre-emption that the direct simulation measures: about
    +1 to +2.6 payoff per decision.
  - With a cold critic (update-0 replay), A of rotate was −0.12 and A of stay −0.10 in normalized units, a gap of
    −0.02 SD, i.e. none.
- **The signal is real but tiny for PPO.** In batch-normalized units the gap is +0.00 to +0.03 SD. A per-decision
  advantage carries far more noise than this difference.
- **Random safe-state rotation really costs.** The O0-low gap stays negative with a calibrated critic, −1.7 to −2.5.
  Cutting those rotations is correct learning.
- **The spillover is smaller but still there.** One PPO step with the warmed critic changes P(rotate) at O0 N2.2 /
  N3.0 / N3.5 / O1 N0 by −0.017 / −0.008 / −0.006 / −0.009 (N3.0 drops in 11/16 runs). With the cold critic it was
  −0.045 / −0.023 / −0.019 / −0.019 (16/16): about 3× smaller.
- **Expectation for step 2** (written before any step-2 result; not a decision): a restoring force of about +0.02 SD
  against a smaller spillover. A partial count, like λ_GAE 1.0's 8/16, would not surprise; ≥ 12/16 keep would mean
  the small force wins over 333 updates.
