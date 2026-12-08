# Step 4 mechanism diagnostic (Round 13): why one rotation day at high N raises later infections

Le Minh asked on 2026-12-07, after the step 4 result. The reading was fixed in DECISIONS ('Step 4 mechanism diagnostic') before the run. The runner is `e3_mechanism.py`, scratch-style; no repo module is edited.

## Question

Step 4 (`../e3_why/`) found that at high N, one rotation day:
- saves about nothing for k in 14 days;
- raises infected person-days to day 120: k by 1.3-6.2, the others by 3-28 (CI below 0 in 3 of 4 cells).

Through which channel does one day reach later days?
- (a) The day itself. Measured exactly: expected new infections on day d.
- (b) The rule's later reaction. fb (E3 reacts) minus fx (replay of the base decisions).
- (c) Behavior: imitation, and self-deciders reacting to yesterday's actions.
- (d) The reshuffled pure-Nash draws. Noise with mean zero.

Both (c) and (d) remain in fx.

## Batch

- Same 80 jobs as step 4 (`jobs.txt`), 25 runs each, the same sampled states.
- Chain: `run_chain_mech.sh` (one caffeinate). Output: `mech_<cell>_wWW.csv`.
- Columns:
  - `dayd_*`: rotate - wait of the expected new infections on day d.
  - `fb_*` / `fx_*`: rotate - wait of each arm summary, in each design:
    - infected person-days by window w1 (d+1..d+14), w2 (d+15..d+42), w3 (d+43..120);
    - the same by week 1-8;
    - later rotation days;
    - Follower-days;
    - Followers at the end;
    - attendance;
    - group payoff.
- Gates in every job:
  - G1: fb equals the step 4 effects rows;
  - G2: replaying the base decisions gives the base run;
  - G3: fx changes exactly one decision.
- Smoke (scratch, 3 runs, I λ 0, world 0): G1-G3 PASS, about 2.5 s per run.

## Runs

- 2026-12-07 12:05 launch, `-P 4`: `nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_mech/run_chain_mech.sh 4 >> reinforcement_learning/data/rl_community/e3_why_mech/log_mech.txt 2>&1 &` (git 2010043 with uncommitted changes; hashes in `hashes_at_launch.txt`).
  - Ended 12:30: 80 files, every job G1-G3 PASS.
  - Watcher: `sh tools/watch_batch.sh run_chain_mech.sh e3_mechanism.py reinforcement_learning/data/rl_community/e3_why_mech/log_mech.txt 300`.

- Hash check at the end: FAIL for `reinforcement_learning/community_rl.py`, changed at 12:15:14 by another session (Round 13 step 2f: `community_rewards` gets `n_communities=None`; the diff against HEAD is only that function).
  - `community_rewards` is the PPO reward and is not called by `community_policy_trajectory` or by this runner.
  - All 80 jobs passed G1 (the feedback design equals the step 4 rows exactly).
  - The results are therefore not affected.
- 12:33 `count_candidates.py`: 80 jobs at -P 4, 1.5 min, `candidates_<cell>_wWW.csv`. Every sampled state is one of its run's candidates.

## Result (read 12:31-12:45; `readings_mech.txt`, `readings_ipw.txt`)

### Finding 1: the sampling of step 4 selected on the base run's future

`sample_states` draws a day uniformly among a community's O = 1-2 days 0..106, future days included. The chance of drawing a given day is 1 / (number of candidate days), which depends on the base run's FUTURE.

Base-run futures with many later infections have many later candidate days, so they are drawn less often. The correlation between the base arm's k infected person-days after d and its candidate days after d is +0.60 / +0.64 / +0.77 / +0.81 (I λ 0.1, I λ 0, II λ 0.1, II λ 0).

So the base arm's future looks better than an average future. At high N the base arm is the wait arm (E3 waits there), so rotation looked harmful later.

Fix: weight each state by its community's number of candidate days (inverse probability weighting, IPW; `ipw_readings.py`, re-checked with separate numpy code). This gives every candidate day of every run weight 1, with no selection.

Results with IPW, by cell: I λ 0.1 / I λ 0 / II λ 0.1 / II λ 0.

| Reading | Unweighted | IPW |
|---|---|---|
| Fixed reading (k saved to day 120, low N - high N) | +1.5 [-1.0, +3.9] / +8.8 [+6.0, +11.8] / +2.9 [+0.6, +5.2] / +6.2 [+3.9, +8.5]: 3 of 4 | -0.3 [-3.0, +2.5] / +3.9 [+1.0, +7.0] / +1.0 [-1.5, +3.6] / +1.5 [-1.6, +4.3]: 1 of 4 |
| 14 days, k saved, low - high | +0.56 / +0.89 / +0.56 / +0.67, CI above 0 in 4 of 4 | +0.59 [+0.26, +0.92] / +0.62 [+0.16, +1.07] / +0.47 [+0.10, +0.85] / +0.27 [-0.17, +0.75]: 3 of 4 |
| High N, k saved to day 120 | -1.3 / -6.2 / -2.5 / -3.3 | +0.4 / -1.8 / -0.9 / -0.8, all CIs cover 0 |
| High N, others saved to day 120 | -7.9 / -28.0 / -3.4 / -13.5 | -4.3 / -6.1 / -0.9 / -5.8, all CIs cover 0 |
| High N, group payoff | -153 / -507 / -74 / -251 | -65 / -134 / -18 / -99, all CIs cover 0 |
| Where E3 waits: one added rotation's group payoff, CI below 0 | 9 of 11 bins | 2 of 11 bins (II λ 0.1 low and middle); the point estimates range from -133 to +12 |

The 'later harm at high N' of the step 4 Result was mostly this selection. After the correction, rotating at high N has no detectable effect on later infections or the payoff.

### Finding 2: the fixed (replay) design is not a clean 'no rule' arm

fx replays the base run's decisions, which E3 made for the BASE path. In the forced arm the outbreak moves (the toggle, plus the reshuffled pure-Nash draws), so those decisions come at the wrong times. That penalizes the forced arm.

Signature: fx always moves the effect toward the base arm.
- High N (base = wait): fx is more negative than fb by 4-24 later person-days.
- II λ 0 low N (base = rotate, E3 waits in 0%): fx is more positive than fb (+10.4 vs +3.0 with IPW).
- Mixed bins: fx ≈ fb.

So fb - fx > 0 does not show that E3's reaction protects, and fx's harm is not harm 'without the rule'. The fixed reading R-b ('harm exists without the rule' in 4 of 4) is void.

### What stands (robust to IPW; channel (a) is exact)

**(a) Day d itself.** The expected new infections a rotation day saves in k on day d. It needs no simulation noise and no weighting (IPW gives the same numbers):

| Cell | Low N | High N |
|---|---|---|
| I λ 0.1 | +0.10 | +0.015 |
| I λ 0 | +0.10 | +0.016 |
| II λ 0.1 | +0.10 | +0.056 |
| II λ 0 | +0.08 | +0.052 |

The others gain +0.01-0.02 on day d at low N and about 0-0.01 at high N. A rotation day never raises day-d infections on average.

**14 days.** k saved, low → high N, IPW: +0.65 → +0.06, +0.68 → +0.06, +0.51 → +0.04, +0.09 → -0.18.

**To day 120.** The effect is too noisy to sign either way. One toggle reshuffles every later pure-Nash draw (channel (d)), so the group payoff swings by thousands.
