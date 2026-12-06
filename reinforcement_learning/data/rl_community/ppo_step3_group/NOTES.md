# Lab notebook: group-reward diagnostic (Round 12, 2026-12-04)

This is a diagnostic only. It is not the reported learner. The main log, with the code state, is
`../ppo_step3_e1/NOTES.md`. The decision record is in DECISIONS.md under 2026-12-04, "Group-reward experiment".

## Question

The repo PPO credits each community's decision with that community's OWN payoff. This is the Round 11
community-level credit (DECISIONS 2026-11-29). With a shared network, the update then follows each community's own
incentive given the others, not the group's.

Started AT E1, the own-reward PPO drops pre-emptive rotation in most runs (`ppo_step3_e1/`). Does it keep E1 when
every community is credited with the group's payoff? And does it find pre-emptive rotation from the neutral start?

## Code

`community_ppo_group.py` (sha1 6a926b06e2) is the repo's `community_ppo.py` (sha1 5cde135a84) plus one train option,
`--reward {own, group}`:

- `own`, the default, is the repo learner, unchanged.
- `group` replaces every column of `community_rewards(payoffs, communities)` by the row mean over communities. That is
  the day's group payoff divided by 8; the communities are equal-sized, so the critic keeps the same scale. An assert
  checks that 8 × the column equals the day's total payoff over all people.
- The npz saves `reward`.

The script was built by `make_group_variant.py` in the scratchpad. It makes exact string replacements and asserts
each one matches once. `diff` against the repo file shows only those edits and the header.

## Gate (14:31, scratch `gate_grp/`), PASS

- **GA.** `--reward own` gives byte-identical npz arrays, curve and val files to `reinforcement_learning/community_ppo.py`.
  Run settings: E1 start, signal, 2 updates × batch 2, 1 validation run per world.
- **GB.** `--reward group` plays the same update-0 batch (5360.625 for both), because play comes before the update. Its
  weights differ after the update (max |ΔW1| 0.085), and `reward` = group is saved.
- **Guard.** `--reward group` without `--tag` exits 2.
- **Dry run (scratch `dry_grp/`).** One E1-start job and one neutral job with `--updates 1 --batch 2 --runs 1`, then
  both evaluates. All files were written, with no errors.

## Runs

- **Cells:** setting I (true counts), v = 0.50 v_dom = 0.0475, λ = 0 / 0.025 / 0.05 / 0.1, flip 0.01. These are the
  four cells where E1 beats m1 by about 300 and PPO loses to E1 (D3).
- **Arms:**
  - **GE1:** E1 start (e1_m1_n2.20), tag `ent0b60sige1grp`.
  - **GN:** neutral start, tag `ent0b60siggrp`.
  - Both use seeds 0-3 and setting C otherwise: entropy 0, λ_GAE 0.8, lr 3e-3, batch 60, 333 updates, `--signal`.
- **Jobs:** 32 train jobs at -P 11, then 8 evaluates at -P 8.
- **Comparators** (same cells, same seeds, own reward):
  - for GE1: `ppo_step3_e1/` (`ent0b60sige1`);
  - for GN: `ppo_step3_sig/` (`ent0b60sig`, the night batch).

### Readings, fixed before the runs

- **Per run.** Read the update-333 greedy map. Does it rotate at O = 0 for some N ≤ 3.5 (keep / lose)? Also record
  P(rotate | O 0, follow 0.7, T 0) at N = 3.0 and 3.5. At the E1 start it is 0.85 / 0.88.
- **GE1 vs own-reward E1 start, 16 runs each.**
  - GE1 keeps in ≥ 12/16 while own keeps in ≤ 4/16: community-level credit is the cause of the drift.
  - GE1 loses in ≥ 12/16: credit is not the main cause. Look at noise, rare states and the critic.
  - Anything else: partial.
- **GN.** Does any run rotate at O = 0 for some N ≤ 3.5? The own-reward neutral learner did this in 0/16 runs of these
  cells.
- **Eval, world-paired bootstrap over the 20 eval worlds.** The pick is made over 4 seeds × greedy / sample on
  validation. Compare:
  - the pick against rule e1_m1_n2.20;
  - the pick against the own-reward pick of the same start;
  - GN against the best rule (the D3 bar).
- **Scope.** If group reward should replace community credit in the reported learner, Le Minh and the professor decide. Here it
  is only a test of the cause.

## Log

- **14:35:** NOTES written. The chain is queued to start after the deviation diagnostic (see the STATE line).
- **16:46:** chain started (the deviation diagnostic ended 16:46). 11 train processes at update 0; GE1 update-0 batch rotating share 0.237, as in the own-reward E1 start. Expected end about 20:45. Context from the deviation diagnostic (`../ppo_step3_e1/NOTES.md` section 2): group reward raises the expected signal for pre-emption 6-11x but t per run only 1.4-2.3x.
- **20:30:** chain ended. Train 16:46-20:26, evaluate 20:26-20:29. 32 npz (every one saves `reward` = group) and 8 eval
  files; no error in the log. `community_ppo_group.py` is still sha1 6a926b06e2 and the repo modules are unchanged.

## Result (Claude, 20:35)

Files in this folder:
- `readings_group.txt`, from `group_readings.py` (the readings fixed above);
- `readings_group_ev.txt`, from `group_ev.py` (critic explained variance, added after the run).

**Keep counts** (update-333 greedy map rotates at O = 0 for some N ≤ 3.5, any follow rate; 16 runs per arm):

| arm | keep | runs whose map stops rotating at O = 1 for some follow rate or N |
|---|---|---|
| GE1 (group, E1 start) | 0/16 | 7/16 |
| own E1 start (`ppo_step3_e1`) | 4/16 | 0/16 |
| GN (group, neutral start) | 0/16 | 15/16 |
| own neutral (`ppo_step3_sig`) | 0/16 | 7/16 |

In GE1, P(rotate | O 0, follow 0.7, N 3.5) is ≤ 0.03 in all 16 runs; the start value is 0.88.

**Eval** (setting I, 0.50 v_dom; 20 eval worlds × 50 runs, world-paired bootstrap; the pick is made on validation):

| λ | GE1 − E1 rule | GE1 − own E1-start pick | GE1 − m1 | GN − best rule (E1) | GN − own neutral pick | GN − m1 | rotating share GE1 / GN / E1 / m1 |
|---|---|---|---|---|---|---|---|
| 0 | −530 [−667, −396] | −151 [−259, −51] | −232 [−339, −130] | −356 [−532, −205] | −30 [−167, +116] | −57 [−189, +85] | .113 / .109 / .131 / .121 |
| 0.025 | −452 [−605, −308] | −95 [−244, +65] | −110 [−212, −15] | −564 [−739, −394] | −221 [−326, −119] | −221 [−326, −119] | .157 / .110 / .186 / .170 |
| 0.05 | −453 [−623, −302] | −118 [−229, −10] | −95 [−227, +47] | −495 [−658, −330] | −134 [−282, +7] | −137 [−310, +37] | .191 / .117 / .231 / .208 |
| 0.1 | −319 [−463, −182] | −29 [−153, +95] | +39 [−88, +162] | −467 [−609, −314] | −109 [−278, +69] | −109 [−278, +69] | .236 / .124 / .307 / .270 |

**Critic explained variance** (last 50 updates, mean of 4 seeds, λ 0 / 0.025 / 0.05 / 0.1):
- group: GE1 0.97 / 0.95 / 0.94 / 0.89; GN 0.97 / 0.95 / 0.93 / 0.88;
- own: E1 start 0.94 / 0.90 / 0.87 / 0.79; neutral 0.94 / 0.90 / 0.86 / 0.78.

**Reading (fixed before):**
- **GE1 loses in 16/16 (≥ 12/16), so community-level credit is NOT the main cause of the drift.**
- **GN:** no run rotates at O = 0 (0/16, the same as own reward).
- **The group reward makes the learner worse, not better:**
  - GE1 drops pre-emption in every run, where the own reward kept some in 4 runs.
  - The GE1 pick loses to the own-reward E1-start pick at λ0 and λ0.05 (CI below 0), and to rule m1 at λ0 and λ0.025.
  - GN loses to the own neutral pick at λ0.025 (CI below 0).
  - Rotation falls in general. GN's eval rotating share is about 0.11 in every cell (m1: 0.12-0.27), and 15/16 GN maps
    stop rotating at O = 1 somewhere.
- **The critic fits better under the group reward** (EV 0.88-0.97 vs 0.78-0.94), so a poor critic fit is not why.
  - A plausible reason, not tested: under the group reward, each community's advantage also carries the noise of the
    other 7 communities' actions and outbreaks.
  - So per decision, the signal is weaker than its expected size suggests. The whole-episode deviation estimate
    (t × 1.4-2.3) did not carry over to PPO's per-decision credit.
- **Together with the deviation diagnostic:**
  - The learner moves toward LESS rotation whenever the signal for rotating is weak or noisy: from E1 (both rewards),
    and at O = 1 under the group reward.
  - This points to a systematic bias in the learner, not to the reward split. One candidate: the cost of rotating
    comes on the same day, while its benefit (infections averted) comes later and is spread out, beyond what λ_GAE 0.8
    credits.
  - This is NOT tested. A direct test would be the E1 start with λ_GAE 0.95 or 1.0, own reward. That is new training;
    it waits for Le Minh.
- **Scope:** a diagnostic only. The reported learner keeps community credit. Nothing here argues for switching to a
  group reward.
