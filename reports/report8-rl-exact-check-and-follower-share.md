# Report 8 — Exact RL check, follower share, and v as a share of v_dom

**Communication log:** Reply to Report 7. Next steps: (1) plot the share of followers over 14 days under V3 for daily CE and fixed rotation; (2) check the RL result at v = 0.14 from node 4 against the lookahead gap; (3) set v as a share of v_dom on both networks and train an RL that people still follow when their beliefs come from what neighbors actually did; (4) outline comments to follow.

step 2 is settled. In the paper the lookahead is called the best recommender that sees only the number infected, not the optimum on the full state. Five main figures: (1) model diagram; (2) deviation shares against v/v* for the whole and even splits; (3) V3 follower share over 14 days plus the payoff gap, daily CE and fixed rotation; (4) daily CE, RL and the count-model bound across v; (5) the 200-person comparison. Bowtie and α regression go to the supplement. Figures hold only axis labels, tick labels, legends and panel letters; everything else goes in captions. Next: follower share (done in step 1), the 200-person rerun (step 3), and drafts of Figures 1, 2 and 4.

## Main results

**Step 1, followers under V3 (10 people).** Under the daily CE the share of followers stays near its starting 0.5; under fixed rotation it falls to about 0.2 by day 14. Daily CE − fixed rotation on day 14: +0.28 [0.27, 0.29] at v = 0, +0.19 at 0.14, +0.42 at 0.28. Following the CE is a best response, so followers earn as much as self-deciders; following the rotation often is not.

**Step 2, RL against the lookahead gap (10 people).** Evaluated exactly, the RL at v = 0.14 from node 4 is +0.75 over the daily CE on the full state (simulated +1.50 [0.30, 2.77]), and −0.17 in the count model, below the lookahead bound (+0.09). The gain is a full-state effect of a rule that sees only the count: from node 0 the same table loses 0.92. On 10 people RL approximates the daily CE and does not beat it. Settled by the professor (2026-11-23).

**Step 3, v as a share of v_dom.**

- *10 people, daily CE.* The daily CE beats fixed rotation and no recommendation at every v ∈ {0, 0.25, 0.5, 0.75} v_dom under V1 (last same phase) and V3, from both initial cases. Its lead over no recommendation shrinks with v (from node 4: +21.2 to +11.2 under V1, +15.4 to +7.5 under V3); under V3 its lead over rotation grows (+7.0 to +11.7 from node 4). Up to v = 0.5 v_dom no one's actions change from v = 0. One exception: under the schedule belief from node 4, rotation is ahead by 0.5 to 5.6 for v ≤ 0.5 v_dom.
- *10 people, RL.* RL matches the daily CE across the grid (count model: −0.05 to −0.11, never above the bound). The repaired RL, which sends only pure equilibria, equals the daily CE for v ≤ 0.5 v_dom and costs 1.09 at 0.75 v_dom when people believe the lottery. When people instead learn from what neighbors did (belief b1), at 0.75 v_dom the daily CE is followed 87% of the time and the repaired RL is 5.08 [2.71, 7.54] and 4.44 [2.01, 6.87] ahead (node 4, node 0), with 99% follow.
- *200 people, V1, belief (b1).* The repaired RL beats no recommendation and all three rotations at every v, with every 95% interval over 20 worlds above 0 (RL − no recommendation: +420, +273, +164, +60; RL − rotation even: +322, +204, +93, +25). It is followed 84–89% of the time, against about 50% for rotation. It halves infections relative to no recommendation at v = 0 at almost the same attendance.
- *200 people, V3.* The repaired RL beats no recommendation at every v and all rotations at v ≤ 0.25 v_dom. At 0.5 v_dom it ties rotation even and random; at 0.75 v_dom rotation even is ahead by 62 [47, 78]. This is the opposite of 10 people, where the daily CE's lead over rotation grows with v under V3.

**Open issue.** Under (b1) the 200-person RL is followed 84–89% of the time, not 100%. Following is complete whenever the attend/stay threshold is the same as on the look-back day and every neighbor followed then. Deviations start where prevalence crosses a threshold, and they spread when neighbors later look back to a day with a deviation.

## Inputs

Same model and runs as Report 7: the 10-person network of two five-person cliques joined by edge (4, 5), initial case node 4 (bridge) or node 0 (within group), 14 days, β = 0.04, γ = 0.20, infection cost 10 per person-day, home cost 0.05, simulation seed 123, bootstrap seed 456 with 2,000 draws. No new simulation runs were needed for steps 1 and 2; everything below is computed from saved files or exactly.

Decisions for step 3, taken without asking the professor: v_dom = β(L/γ)π(1−π) = 2π(1−π) is evaluated at the initial prevalence (π = 0.1 on 10 people, so v_dom = 0.18; π = 0.05 on 200 people, so v_dom = 0.095); and the 200-person RL is made obedient under the analog of the last-same-phase belief. A person only sees their own signal, so "same phase" means the most recent day on which they received the same signal (A or H). The person believes each neighbor repeats what that neighbor actually did on that day. If the person has not received that signal before, they believe neighbors follow their recommendations, the same fallback the rotation belief uses.

## Step 2: RL against the lookahead gap

### Same scoring, same runs

RL and daily CE are run by the same function (`compare_tables_replicates`) on the same 1,000 runs, with the same seeds and random streams. The daily CE rows of the RL files equal the saved benchmark daily CE rows run by run (maximum difference 0).

### Exact values

The saved RL tables are evaluated exactly by backward induction over the 1,024 infected sets of the full state (`evaluate_stationary_row_full_state`), with no Monte Carlo noise. The lookahead gaps are the exact values from Report 7. The count model is the lookahead's own model: the state is the number infected, and node 4 and node 0 are the same state (k = 1).

RL (μ = 0.01) − daily CE, V1:

| v | Initial case | Simulated (1,000 runs) | Exact, full state | Exact, count model | Lookahead − daily CE, full state | Lookahead − daily CE, count model |
|---|---|---:|---:|---:|---:|---:|
| 0.00 | 4 | −0.25 [−0.47, −0.07] | −0.34 | −0.07 | 0.00 | 0.00 |
| 0.00 | 0 | −0.00 [−0.00, 0.00] | −0.00 | −0.07 | 0.00 | 0.00 |
| 0.14 | 4 | +1.50 [0.30, 2.77] | +0.75 | −0.17 | +0.20 | +0.09 |
| 0.14 | 0 | −1.11 [−2.05, −0.32] | −0.92 | −0.17 | +0.25 | +0.09 |
| 0.28 | 4 | −0.30 [−1.00, 0.34] | +0.16 | −0.07 | +0.22 | +0.14 |
| 0.28 | 0 | −0.17 [−0.94, 0.54] | −0.01 | −0.07 | +0.16 | +0.14 |

- Every exact value lies inside its simulated interval. The +1.50 at v = 0.14 from node 4 is +0.75 exactly.
- The lookahead is optimal only in the count model. It is an upper bound for every recommender that sees (day, count) and is obedient there, but not for one initial infected set on the real network. In the count model RL is below the daily CE in every cell (−0.07 to −0.17), so it respects the lookahead bound.
- On the full state a rule that sees only the count can favor one initial set over another: RL gains 0.75 from the bridge node and loses 0.92 from the within-group node. Averaged over the two, RL − daily CE is −0.09, against +0.22 for the lookahead.
- With μ = 0 the picture is the same: count model −0.27 to −0.63; full state at v = 0.14, +0.70 from node 4 and −0.98 from node 0.

On 10 people RL approximates the daily CE closely and does not beat it.

<details>
<summary>Reproduce the step 2 table</summary>

```bash
PYTHONPATH=.:game .venv/bin/python -c "
import numpy as np
from multiday_game import make_two_community_graph
from reinforcement_learning.full_state_evaluation import rl_exact_gap
g, _ = make_two_community_graph()
starts = [('4', np.arange(10) == 4), ('0', np.arange(10) == 0)]
for v, tag in ((0.0, '000'), (0.14, '014'), (0.28, '028')):
    saved = np.load(f'reinforcement_learning/data/rl_scenarios_v1_v{tag}_r1000.npz')
    for r in rl_exact_gap(g, 0.04, 0.2, 10.0, 0.05, v, {k: saved[k] for k in saved}, starts):
        print(v, r['policy'], r['start'], round(r['full_state_gap'], 2), round(r['in_model_gap'], 2),
              round(r['lookahead_in_model_gap'], 2))
"
```

Simulated column: `reinforcement_learning/data/rl_scenarios_v1_v{000,014,028}_r1000_log.txt`. Lookahead full-state column: `reinforcement_learning/data/full_state_gap.csv`. Runs in about 20 seconds.

</details>

## Step 1: followers under V3

![Share of followers under V3](../figures/round07/fig2b_follower_share.png)

Lines are the mean over 2,000 runs × 2 initial cases. Bands are 95% bootstrap intervals over runs.

Share of followers on day 14 (both start at 0.5); the difference is paired by run (same initial case, same random streams):

| v | Daily CE | Fixed rotation | Daily CE − Fixed rotation |
|---|---:|---:|---:|
| 0.00 | 0.49 | 0.21 | +0.28 [0.27, 0.29] |
| 0.14 | 0.38 | 0.19 | +0.19 [0.17, 0.20] |
| 0.28 | 0.47 | 0.05 | +0.42 [0.41, 0.44] |

Under the daily CE the follower share stays near its starting value. Following is a best response, and self-deciders mostly choose what the signal says (CE follow rate 90–97%), so the two types earn about the same and imitation has little to act on. Under fixed rotation the schedule often asks for a costly action, followers earn less than self-deciders, and they switch.

### Why the rotation share first rises at v = 0 and 0.14

Fixed rotation, V3, 2,000 runs × 2 initial cases (mean per run; switches are people per run):

| v | Day | S attend | F payoff | S payoff | S→F | F→S | Followers among infected |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0 | 0.00 | −0.91 | −0.83 | 1.00 | 0.23 | 0.52 |
| 0.00 | 2 | 0.52 | −0.66 | −0.46 | 0.15 | 0.51 | 0.64 |
| 0.00 | 10 | 0.88 | −0.35 | −0.12 | 0.02 | 0.25 | 0.69 |
| 0.14 | 0 | 0.00 | −0.78 | −0.83 | 1.00 | 0.23 | 0.52 |
| 0.14 | 2 | 0.50 | −0.42 | −0.23 | 0.16 | 0.54 | 0.64 |
| 0.28 | 0 | 1.00 | −0.43 | −0.13 | 0.31 | 1.53 | 0.51 |

The rise comes from the day-0 convention:

1. On day 0 self-deciders start from "everyone attended yesterday", the same start as the no-recommendation benchmark. With five attending neighbors, attending does not pay at v = 0 or 0.14 (gain 0.05 + v·k − 0.2·k < 0, where 0.2 = β·π·L/γ at π = 0.1). So every self-decider stays home and pays the home cost 0.05. The followers told to attend mostly stay uninfected and earn 0 (v = 0) or more (v = 0.14).
2. Imitation compares one random neighbor's payoff with one's own. Most of these pairwise comparisons favor an uninfected attending follower over a self-decider at home, so about one self-decider per run becomes a follower, even though the mean payoff of followers is lower at v = 0 (a few followers are infected). The share rises from 0.50 to 0.50 + (1.00 − 0.23)/10 = 0.58, as in the figure.
3. From day 1 the self-deciders forecast from the actual, lower attendance, attend themselves and out-earn the followers. Infections also concentrate among followers (52% → 69% of the infected), and an infected person copies any neighbor. The flow turns to F→S, and the share falls.

At v = 0.28 attending pays on day 0 (0.28·k > 0.2·k). Self-deciders attend from the start and earn more than followers told to stay home. The flow is F→S from day 0, and there is no rise. The same mechanism gives the daily CE its small day-1 rise to 0.54.

<details>
<summary>Reproduce the step 1 figure and tables</summary>

```bash
# Figure 2b and the day-14 paired differences (reads the saved daily files)
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig2b_follower_share.py
# Rise diagnostic: replays the rotation runs with the benchmark seeds, about 15 seconds
PYTHONPATH=.:game:network_sis .venv/bin/python game/v3_follower_bump.py
```

Saved inputs: `game/data/multiday_v3_v{000,014,028}_r2000_daily.csv`. The diagnostic reproduces the saved day-1 follower share under rotation at v = 0 (0.577).

</details>

## Step 3: v as a share of v_dom

On 10 people v_dom = 0.18 at the initial prevalence, so v = 0, 0.045, 0.09, 0.135 (0, 0.25, 0.5, 0.75 of v_dom). Same runs, seeds and bootstrap as Report 7 (2,000 runs per initial case); v = 0 is the Report 7 data.

### 10 people: daily CE against fixed rotation and no recommendation

Group payoff differences, paired by run, 95% bootstrap intervals:

| Behavior | v | Initial case | Daily CE − Fixed rotation | Daily CE − No recommendation | Fixed rotation − No recommendation |
|---|---|---|---:|---:|---:|
| V1, last same phase | 0 | 4 | +7.87 [6.70, 9.09] | +21.22 [19.14, 23.43] | +13.35 [11.18, 15.56] |
| | 0 | 0 | +17.79 [15.86, 19.60] | +18.55 [16.74, 20.46] | +0.76 [−0.95, 2.63] |
| | 0.045 | 4 | +5.15 [3.94, 6.41] | +18.12 [15.95, 20.37] | +12.98 [10.75, 15.24] |
| | 0.045 | 0 | +15.42 [13.46, 17.30] | +15.27 [13.45, 17.23] | −0.14 [−1.93, 1.83] |
| | 0.09 | 4 | +2.42 [1.17, 3.75] | +15.02 [12.82, 17.27] | +12.60 [10.30, 14.96] |
| | 0.09 | 0 | +13.04 [11.03, 15.00] | +12.00 [10.13, 13.97] | −1.05 [−2.92, 1.00] |
| | 0.135 | 4 | +7.97 [5.82, 10.04] | +11.15 [8.97, 13.34] | +3.18 [1.17, 5.20] |
| | 0.135 | 0 | +10.51 [8.31, 12.70] | +9.06 [7.10, 11.10] | −1.45 [−3.25, 0.48] |
| V1, schedule | 0 | 4 | −0.47 [−0.49, −0.46] | +21.22 [19.14, 23.43] | +21.69 [19.70, 23.65] |
| | 0 | 0 | +13.23 [11.70, 14.76] | +18.55 [16.74, 20.46] | +5.32 [4.37, 6.32] |
| | 0.045 | 4 | −3.01 [−3.11, −2.91] | +18.12 [15.95, 20.37] | +21.13 [19.09, 23.16] |
| | 0.045 | 0 | +11.43 [9.82, 13.04] | +15.27 [13.45, 17.23] | +3.84 [2.86, 4.87] |
| | 0.09 | 4 | −5.55 [−5.73, −5.37] | +15.02 [12.82, 17.27] | +20.57 [18.49, 22.67] |
| | 0.09 | 0 | +9.63 [7.95, 11.31] | +12.00 [10.13, 13.97] | +2.37 [1.36, 3.43] |
| | 0.135 | 4 | +5.98 [4.13, 7.97] | +11.15 [8.97, 13.34] | +5.17 [4.24, 6.15] |
| | 0.135 | 0 | +7.87 [5.92, 9.97] | +9.06 [7.10, 11.10] | +1.19 [0.84, 1.57] |
| V3 | 0 | 4 | +7.01 [5.26, 8.82] | +15.36 [13.61, 17.30] | +8.35 [6.06, 10.70] |
| | 0 | 0 | +10.35 [8.52, 12.02] | +12.67 [11.13, 14.35] | +2.33 [−0.02, 4.70] |
| | 0.045 | 4 | +8.72 [6.94, 10.56] | +13.13 [11.35, 15.06] | +4.41 [2.04, 6.84] |
| | 0.045 | 0 | +12.14 [10.29, 13.83] | +10.33 [8.75, 12.03] | −1.81 [−4.24, 0.64] |
| | 0.09 | 4 | +10.42 [8.60, 12.30] | +10.90 [9.05, 12.86] | +0.48 [−1.96, 2.99] |
| | 0.09 | 0 | +13.92 [12.04, 15.72] | +7.99 [6.33, 9.71] | −5.93 [−8.45, −3.39] |
| | 0.135 | 4 | +11.73 [9.78, 13.58] | +7.45 [5.70, 9.34] | −4.28 [−6.72, −1.80] |
| | 0.135 | 0 | +14.70 [12.80, 16.56] | +5.66 [4.09, 7.36] | −9.04 [−11.47, −6.52] |

Follow rates: daily CE 100% under V1; under V3, 93.2–93.3% for v ≤ 0.09 and 90.1–90.4% at v = 0.135. Fixed rotation: 48.1% (V1, last same phase), 34.7–36.6% (V1, schedule) and 75.5–76.6% (V3) for v ≤ 0.09; 45.4–45.5%, 30.8–31.1% and 74.6% at v = 0.135.

Share of followers under V3 (mean over 2,000 runs × 2 initial cases; difference paired by run):

| v | Policy | Day 0 | 1 | 2 | 4 | 7 | 10 | 14 | Day 14, Daily CE − Fixed rotation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Daily CE | 0.50 | 0.54 | 0.49 | 0.48 | 0.49 | 0.49 | 0.49 | +0.28 [0.27, 0.29] |
| | Fixed rotation | 0.50 | 0.58 | 0.58 | 0.51 | 0.39 | 0.30 | 0.21 | |
| 0.045 | Daily CE | 0.50 | 0.54 | 0.49 | 0.48 | 0.48 | 0.47 | 0.47 | +0.26 [0.24, 0.27] |
| | Fixed rotation | 0.50 | 0.58 | 0.58 | 0.52 | 0.39 | 0.31 | 0.21 | |
| 0.09 | Daily CE | 0.50 | 0.54 | 0.49 | 0.48 | 0.48 | 0.47 | 0.47 | +0.26 [0.24, 0.27] |
| | Fixed rotation | 0.50 | 0.58 | 0.58 | 0.52 | 0.39 | 0.31 | 0.21 | |
| 0.135 | Daily CE | 0.50 | 0.55 | 0.43 | 0.38 | 0.37 | 0.36 | 0.35 | +0.16 [0.15, 0.17] |
| | Fixed rotation | 0.50 | 0.58 | 0.56 | 0.49 | 0.36 | 0.28 | 0.19 | |

What the grid shows:

- **Up to half of v_dom, v does not change what anyone does under V1.** For v = 0.045 and 0.09, every run has the same infected person-days, attendance and active edges as at v = 0, under all three policies and both rotation beliefs: the daily CE gives the same recommendations, and the no-recommendation and rotation choices are the same. Only the payoff accounting changes. Each difference moves by 2v × (difference in active edge-days). The daily CE keeps about 30 fewer active edge-days than rotation or no recommendation, so its lead shrinks by about 2.7 per 0.045 of v. Behavior first changes between v = 0.09 and 0.135. This is consistent with the four-path incentive window 0.13 < v < 0.155 found earlier. At v = 0.135 the outcomes (infections, attendance or active edges) differ from v = 0 in 59% of daily CE runs and in nearly all rotation runs.
- **V1, last same phase (main comparison).** The daily CE beats both baselines at every v. From node 0, rotation is no better than no recommendation at any v.
- **V1, schedule belief, node 4.** Fixed rotation produces exactly the same infections as the daily CE (infection savings 0.00) with more contact. So at v = 0.045 and 0.09 rotation is ahead by 3.0 and 5.6, against 0.47 at v = 0. At v = 0.135 this ends: rotation infects more people (5.43 vs 3.83 person-days), and the daily CE leads by 6.0.
- **V3 (imitation).** The daily CE's lead over rotation grows with v (+7 to +12 from node 4, +10 to +15 from node 0), while its lead over no recommendation falls (+15 to +7, +13 to +6). Rotation drops below no recommendation once v ≥ 0.09 from node 0 and at v = 0.135 from node 4. The follower share on day 14 stays near 0.5 under the daily CE through v = 0.09 and falls to 0.35 at v = 0.135. Under rotation it ends near 0.2 at every v.

<details>
<summary>Reproduce the step 3 ten-person tables</summary>

```bash
# 9 new files, about 30 minutes with 4 processes
for v in 0.045 0.09 0.135; do tag=$(printf "%04d" $(python3 -c "print(round($v*1000))")); echo "--behavior v1 --rotation-belief last_same_phase --v $v --runs 2000 --output game/data/multiday_v1_last_same_phase_v${tag}_r2000.csv"; echo "--behavior v1 --rotation-belief schedule --v $v --runs 2000 --output game/data/multiday_v1_schedule_v${tag}_r2000.csv"; echo "--behavior v3 --v $v --runs 2000 --output game/data/multiday_v3_v${tag}_r2000_daily.csv"; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game .venv/bin/python game/run_multiday_benchmark.py "$@"' _
# Payoff tables and follow rates
D=game/data; PYTHONPATH=.:game .venv/bin/python game/summarize_multiday_benchmark.py \
    $D/multiday_v1_last_same_phase_v{000,0045,0090,0135}_r2000.csv \
    $D/multiday_v1_schedule_v{000,0045,0090,0135}_r2000.csv \
    $D/multiday_v3_v{000,0045,0090,0135}_r2000_daily.csv
```

The summary script prints v with two decimals, so 0.045 shows as 0.04 and 0.135 as 0.14. The follower-share table and the same-actions check come from the `willingness_path`, `infected_person_days`, `attendance_person_days` and `active_edge_days` columns of the same files.

</details>

### 10 people: RL against the daily CE and the count-model bound

Same RL training and evaluation as Report 7 (`run_rl_benchmark.py`, V1, 1,000 runs, μ = 0 and μ = 0.01), at the new v. The exact columns use the method of step 2. The bound is the best recommender that sees only the number infected (the lookahead), minus the daily CE, in the count model.

RL (μ = 0.01) − daily CE:

| v / v_dom | v | Initial case | Simulated (1,000 runs) | Exact, full state | Exact, count model | Bound − daily CE, count model |
|---|---|---|---:|---:|---:|---:|
| 0 | 0 | 4 | −0.25 [−0.47, −0.07] | −0.34 | −0.07 | 0.000 |
| | | 0 | −0.00 [−0.00, 0.00] | −0.00 | | |
| 0.25 | 0.045 | 4 | −0.24 [−0.46, −0.06] | −0.36 | −0.06 | 0.002 |
| | | 0 | +0.02 [0.02, 0.02] | +0.01 | | |
| 0.5 | 0.09 | 4 | −0.22 [−0.45, −0.04] | −0.37 | −0.05 | 0.012 |
| | | 0 | +0.04 [0.03, 0.05] | +0.03 | | |
| 0.75 | 0.135 | 4 | +0.22 [−0.41, 0.80] | +0.20 | −0.11 | 0.077 |
| | | 0 | −0.64 [−1.35, −0.06] | −0.43 | | |

- The follow rate is 100% for the μ = 0.01 table at every v.
- In the count model RL is below the daily CE at every v (−0.05 to −0.11), so it respects the bound. The bound itself is small: the daily CE is within 0.08 of the best count-based recommender at every v on this grid (within 0.14 at v = 0.28, Report 7).
- On the full state the pattern of step 2 holds: RL loses 0.3–0.4 from node 4 and gains almost nothing from node 0 for v ≤ 0.09, while at v = 0.135 it gains 0.20 from node 4 and loses 0.43 from node 0.
- The exact values lie inside the simulated intervals, except that from node 0 at v = 0.045 and 0.09 they fall just below very narrow intervals (+0.013 vs [0.016, 0.023], +0.032 vs [0.033, 0.047]). In those cells 82% of runs have a difference of exactly 0, and the mean rests on about 180 runs.
- μ = 0 is not used. Its table is not obedient at v = 0.045 (follow rate 93%) or 0.135 (98.5%). The exact evaluation assumes everyone follows, so it does not apply there. In simulation, where people may deviate, μ = 0 − daily CE is −0.24 [−0.45, −0.07] and +0.02 [0.02, 0.02] at v = 0.045; −0.22 [−0.44, −0.05] and +0.04 [0.03, 0.05] at 0.09; and +1.46 [1.03, 1.98] and −0.09 [−0.85, 0.47] at 0.135 (node 4, node 0). The μ = 0.01 tie-breaker is there to make the table obedient.

On 10 people RL matches the daily CE closely across the whole v grid, and in the count model it never beats it.

**Repaired RL on 10 people.** The recommender used at 200 people (below) repairs each draw into a pure Nash equilibrium of the one-day game. On 10 people it was trained the same way (`run_rl_benchmark.py --mechanism repaired`), written as the lottery over profiles it actually sends, and scored with the same code and runs as the daily CE:

| v / v_dom | v | Initial case | Simulated (1,000 runs) | Exact, full state | Exact, count model | Bound − daily CE, count model |
|---|---|---|---:|---:|---:|---:|
| 0 | 0 | 4 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.000 |
| | | 0 | 0.00 [0.00, 0.00] | 0.00 | | |
| 0.25 | 0.045 | 4 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.002 |
| | | 0 | 0.00 [0.00, 0.00] | 0.00 | | |
| 0.5 | 0.09 | 4 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.012 |
| | | 0 | 0.00 [0.00, 0.00] | 0.00 | | |
| 0.75 | 0.135 | 4 | −0.08 [−1.35, 1.08] | +0.63 | −1.09 | 0.077 |
| | | 0 | −2.21 [−3.70, −0.93] | −1.84 | | |

- The follow rate is 100% at every v.
- For v ≤ 0.09 the repaired RL gives the same outcome as the daily CE in every run. At these v the daily CE also puts all its weight on pure equilibria, and in every equilibrium no two attending people are neighbors. So there is no active contact and no transmission whichever equilibrium is sent.
- At v = 0.135 insisting on pure equilibria costs 1.09 in the count model. At k = 1 (and 9) the daily CE uses a profile that is obedient only on average over its lottery, and that profile is worth 0.07 per day more than the best pure equilibrium. The repaired RL gives this up; in exchange its signals stay best responses when beliefs come from what neighbors actually did.

**The same recommenders when people learn from what neighbors did.** Same runs, with every respondent using belief (b1) instead of the lottery belief (V1 otherwise). RL (μ = 0.01) is the RL of the table above; differences are paired by run:

| v | Initial case | Follow rate: daily CE / RL (μ = 0.01) / repaired RL | Group payoff: daily CE / RL (μ = 0.01) / repaired RL | Repaired RL − daily CE | RL (μ = 0.01) − daily CE |
|---|---|---|---|---:|---:|
| 0 | 4 | 1.000 / 0.994 / 1.000 | −40.00 / −40.28 / −40.00 | 0.00 [0.00, 0.00] | −0.28 [−0.50, −0.10] |
| | 0 | 1.000 / 0.993 / 1.000 | −39.39 / −39.61 / −39.39 | 0.00 [0.00, 0.00] | −0.21 [−0.47, −0.02] |
| 0.045 | 4 | 1.000 / 0.993 / 1.000 | −22.54 / −22.81 / −22.54 | 0.00 [0.00, 0.00] | −0.27 [−0.57, −0.03] |
| | 0 | 1.000 / 0.993 / 1.000 | −21.84 / −22.04 / −21.84 | 0.00 [0.00, 0.00] | −0.20 [−0.54, 0.08] |
| 0.09 | 4 | 1.000 / 0.993 / 1.000 | −5.08 / −5.09 / −5.08 | 0.00 [0.00, 0.00] | −0.02 [−0.24, 0.17] |
| | 0 | 1.000 / 0.993 / 1.000 | −4.28 / −4.30 / −4.28 | 0.00 [0.00, 0.00] | −0.02 [−0.31, 0.22] |
| 0.135 | 4 | 0.870 / 0.891 / 0.992 | +6.89 / +9.32 / +11.97 | +5.08 [2.71, 7.54] | +2.43 [0.03, 4.93] |
| | 0 | 0.871 / 0.892 / 0.989 | +6.69 / +9.02 / +11.13 | +4.44 [2.01, 6.87] | +2.34 [0.27, 4.46] |

- For v ≤ 0.09 nothing changes: the daily CE sends only pure equilibria, so learning from neighbors' actual actions confirms the signal.
- At v = 0.135 the ranking reverses. Under the lottery belief the daily CE was 0.08 and 2.21 ahead of the repaired RL. Under (b1) it is followed 87% of the time, its payoff falls from 12.00 to 6.89 (node 4) and from 13.61 to 6.69 (node 0), and the repaired RL is 5.08 and 4.44 ahead. The repaired RL keeps 99% follow and almost all of its value (11.97 and 11.13, against 11.91 and 11.40 under the lottery belief). Its 1% of ignores come from days on which prevalence has moved since the person's last day with the same signal.
- So the daily CE is the best recommender when people believe the lottery, and the repaired recommender is the one that survives when they learn from what happened. The two coincide whenever the daily CE uses only pure equilibria.

<details>
<summary>Reproduce the repaired 10-person table</summary>

```bash
# About 15 minutes with 4 processes
for v in 0 0.045 0.09 0.135; do tag=$(printf "%04d" $(python3 -c "print(round($v*1000))")); echo "$v $tag"; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game .venv/bin/python reinforcement_learning/run_rl_benchmark.py --mechanism repaired --n-orders 200 --v $0 --runs 1000 --output reinforcement_learning/data/rl_repaired_v1_v$1_r1000.csv > reinforcement_learning/data/rl_repaired_v1_v$1_r1000_log.txt 2>&1'
# Exact columns: the rl_exact_gap command above, with rl_repaired_v1_v{0000,0045,0090,0135}_r1000.npz
# Belief (b1) table, about 75 seconds; writes rl_b1_check_v1_v{0000,0045,0090,0135}_r1000.csv
PYTHONPATH=.:game .venv/bin/python -W ignore -c "
import csv, numpy as np
from multiday_game import make_two_community_graph, paired_payoff_difference_ci
from reinforcement_learning.lookahead_ce import compare_tables_replicates, daily_ce_lottery_table
g, _ = make_two_community_graph()
for v, tag, old in ((0.0, '0000', '000'), (0.045, '0045', '0045'), (0.09, '0090', '0090'), (0.135, '0135', '0135')):
    rep = np.load(f'reinforcement_learning/data/rl_repaired_v1_v{tag}_r1000.npz')['rl_repaired']
    mu = np.load(f'reinforcement_learning/data/rl_scenarios_v1_v{old}_r1000.npz')['rl_mu001']
    tables = {'daily_ce': daily_ce_lottery_table(g, 14, 0.04, 10.0, 0.2, 0.05, v), 'rl_mu001': [mu] * 14, 'rl_repaired': [rep] * 14}
    out = []
    for case in (4, 0):
        rows = compare_tables_replicates(g, np.arange(10) == case, tables, 1000, 123, 0.04, 0.2, 10.0, 0.05, v, belief='b1')
        out += [{'initial_case': case, 'v': v, 'belief': 'b1', **r} for r in rows]
        b = np.random.default_rng(456)
        for a in ('rl_repaired', 'rl_mu001'):
            print(v, case, a, '- daily_ce', paired_payoff_difference_ci(rows, a, 'daily_ce', b, draws=2000))
    with open(f'reinforcement_learning/data/rl_b1_check_v1_v{tag}_r1000.csv', 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
"
```

</details>

<details>
<summary>Reproduce the 10-person RL table</summary>

```bash
# Training and simulation, about 5 minutes with 3 processes
for v in 0.045 0.09 0.135; do tag=$(printf "%04d" $(python3 -c "print(round($v*1000))")); echo "$v $tag"; done | caffeinate -i xargs -P 3 -L 1 sh -c 'PYTHONPATH=.:game .venv/bin/python reinforcement_learning/run_rl_benchmark.py --v $0 --runs 1000 --output reinforcement_learning/data/rl_scenarios_v1_v$1_r1000.csv > reinforcement_learning/data/rl_scenarios_v1_v$1_r1000_log.txt 2>&1'
# Exact columns and the bound
PYTHONPATH=.:game .venv/bin/python -c "
import numpy as np
from multiday_game import make_two_community_graph
from reinforcement_learning.full_state_evaluation import rl_exact_gap
g, _ = make_two_community_graph()
starts = [('4', np.arange(10) == 4), ('0', np.arange(10) == 0)]
for v, tag in ((0.0, '000'), (0.045, '0045'), (0.09, '0090'), (0.135, '0135')):
    saved = np.load(f'reinforcement_learning/data/rl_scenarios_v1_v{tag}_r1000.npz')
    for r in rl_exact_gap(g, 0.04, 0.2, 10.0, 0.05, v, {k: saved[k] for k in saved}, starts):
        print(v, r['policy'], r['start'], round(r['full_state_gap'], 2), round(r['in_model_gap'], 2),
              round(r['lookahead_in_model_gap'], 3))
"
```

Simulated column: `reinforcement_learning/data/rl_scenarios_v1_v{000,0045,0090,0135}_r1000_log.txt`.

</details>

### 200 people

**The Report 7 RL is not followed under (b1) either.** We replayed the saved Report 7 tables (v = 0 and 0.14, all 20 worlds, 50 runs each, same streams), changing only what RL respondents believe. Every other policy's rows are identical.

| v | RL respondents' belief | RL follow rate, mean [min, max over worlds] | RL − No recommendation, mean over worlds | Worlds with RL > No recommendation |
|---|---|---:|---:|---:|
| 0 | Lottery (Report 7) | 0.53 [0.48, 0.57] | +416.3 | 20/20 |
| 0 | (b1) | 0.58 [0.54, 0.60] | +368.1 | 20/20 |
| 0.14 | Lottery (Report 7) | 0.79 [0.75, 0.82] | +1.5 | 13/20 |
| 0.14 | (b1) | 0.78 [0.74, 0.82] | +3.7 | 13/20 |

The cause is the recommender, not the belief. A community-level lottery picks who is told A without regard to who is next to whom, so many people told A have neighbors also told A and do better at home. The new recommender therefore repairs each draw into a pure Nash equilibrium of the one-day game before sending it (`best_response_repair`, `train_scenarios_repaired`). Every person's signal is then a best response to their neighbors' signals today. Under (b1), people do not see today's signals; they forecast from what neighbors did on their last day with the same signal. Following therefore pays only when that past day had the same neighbors attending, which holds on 10 people (the tables there send nearly the same profile at a given count) but not always on 200 people (see below). On 10 people the daily CE is already of this kind: at every count it puts all its weight on pure equilibria, except at k = 1 and 9 for v ≥ 0.135, where its value is at most 0.07 above the best pure equilibrium.

<details>
<summary>Reproduce the (b1) replay</summary>

```bash
for v in 0 0.14; do tag=$(printf "%03d" $(python3 -c "print(round($v*100))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --rl-belief b1 --table-from reinforcement_learning/data/rl_community/rl_community_v1_v${tag}_w${ww}.npz --output-dir reinforcement_learning/data/rl_community"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py "$@"' _
```

Outputs: `reinforcement_learning/data/rl_community/rl_community_v1_b1_v{00000,14000}_wXX_from_v1_v{000,014}_wXX.csv`. Replaying a saved table with the lottery belief reproduces its Report 7 CSV exactly (checked on world 0, v = 0.14). About 5 minutes.

</details>

#### Repaired RL on 200 people, V1, (b1)

The repaired RL is trained on each world (20,000 steps × 3 seeds per count cell, training seeds disjoint from evaluation seeds) and played on the same 50 paired runs per world as every other policy. v is a share of v_dom = 0.095 at the initial prevalence 0.05. Rotation uses the last-same-phase belief. Differences are means over the 20 worlds, with 95% bootstrap CIs over worlds (paired: every policy uses the same runs in a world).

| v | v / v_dom | RL follow, mean [min, max over worlds] | RL − No recommendation | RL − Rotation (whole) | RL − Rotation (random) | RL − Rotation (even) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.89 [0.87, 0.90] | +419.6 [395.3, 445.6], 20/20 | +142.5 [131.7, 153.8], 20/20 | +317.1 [291.1, 343.7], 20/20 | +321.7 [299.6, 344.3], 20/20 |
| 0.02375 | 0.25 | 0.86 [0.83, 0.88] | +272.7 [248.7, 298.6], 20/20 | +92.5 [78.5, 106.6], 20/20 | +204.1 [183.5, 226.7], 20/20 | +203.6 [184.0, 225.1], 20/20 |
| 0.0475 | 0.5 | 0.84 [0.82, 0.88] | +164.0 [144.8, 183.4], 20/20 | +87.3 [62.3, 111.2], 19/20 | +90.8 [72.3, 109.8], 20/20 | +93.4 [71.3, 115.1], 19/20 |
| 0.07125 | 0.75 | 0.85 [0.83, 0.89] | +59.9 [44.0, 75.6], 19/20 | +63.5 [46.7, 80.8], 19/20 | +30.1 [9.8, 50.4], 14/20 | +24.6 [5.0, 45.0], 15/20 |

Each cell shows the mean difference in group payoff over 14 days, its CI, and the number of worlds where RL is ahead. Rotation is followed about half the time (0.47 to 0.54) under its belief.

- The repaired RL beats no recommendation and all three rotations at every v, and every CI excludes 0. The margin shrinks as v grows, as on 10 people, because contact value makes people attend on their own.
- At v = 0, the RL halves infections relative to no recommendation (41 vs 83 infected person-days per run) at almost the same attendance (1420 vs 1438 person-days): it keeps attendance but splits it so that fewer attendees meet (2780 vs 5671 active edge-days).
- The RL is not fully obeyed: about 15% of signals are ignored, in both directions (world 0, v = 0.0475, 10 runs: 2604 A→H and 1880 H→A of 28,000 person-days, none on day 0). The payoffs above count these deviations; the next subsection explains where they come from.

<details>
<summary>Reproduce the 200-person repaired runs</summary>

```bash
for v in 0 0.02375 0.0475 0.07125; do for w in $(seq 0 19); do echo "--v $v --world $w --mechanism repaired --rl-belief b1 --output-dir reinforcement_learning/data/rl_community"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py "$@"' _
```

Outputs: `reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v{00000,02375,04750,07125}_wXX.csv` and `.npz`. About 16 minutes per job, about 6 hours at 4 in parallel.

</details>

#### Why about 15% of signals are ignored

Whether attending pays depends only on how many neighbors attend, through a threshold set by prevalence (the attend/stay rule as a function of the number of attending neighbors). If the threshold is the same on a person's look-back day as today, and every neighbor followed their signal on the look-back day, then following is a best response under (b1), whichever equilibrium was sent on either day. That day's profile was an equilibrium, so a person told A had few enough attending neighbors for attending to pay and a person told H had too many; with the same threshold, the forecast says the same today. Ignored signals can therefore come only from the threshold having moved since the look-back day, or from a neighbor who ignored a signal on that day. The repaired RL on world 0, 30 runs, matches this:

| v | Same threshold, all neighbors followed then | Same threshold, a neighbor ignored then | Threshold moved, all neighbors followed then | Threshold moved, a neighbor ignored then |
|---|---:|---:|---:|---:|
| 0 | 0.000 (29,514) | 0.241 (17,775) | 0.153 (14,462) | 0.254 (10,540) |
| 0.0475 | 0.000 (38,071) | 0.381 (5,793) | 0.427 (14,531) | 0.250 (14,361) |

Each cell is the share of signals ignored, with the number of person-days in parentheses; first-time signals are left out. The threshold rule is compared for 0 to 15 attending neighbors.

- Prevalence crossing a threshold starts the deviations, and deviations then mislead neighbors on later days. At v = 0, one attending neighbor makes staying home pay when prevalence is above 0.025 (5 of 200 infected) and not below it; the 200-person runs move across this value.
- An exact daily CE, if it could be solved at N = 200, would be guaranteed full following only when people believe its lottery. Where it sends pure equilibria it would meet the same two causes under (b1).
- On 10 people prevalence is at least 0.1 whenever anyone is infected, so at v = 0 the threshold never moves; the same holds up to v = 0.09, where behavior is identical to v = 0. This is why the repaired RL is followed 100% there. At v = 0.135 the threshold differs between counts, and it is followed 99% of the time.

<details>
<summary>Reproduce the threshold table</summary>

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python -W ignore -c "
import numpy as np
from network_communities import build_community_world
from reinforcement_learning.rl_recommender import run_rl_trajectory
from multiday_game import deviation_gain
for v, tag in ((0.0, '00000'), (0.0475, '04750')):
    g, comms, init, _, _, _ = build_community_world(np.random.SeedSequence(2026).spawn(20)[0])
    s = np.load(f'reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v{tag}_w00.npz')
    table = {int(k): (s['weights'][i], [list(c) for c in s['components'][i]]) for i, k in enumerate(s['grid'])}
    rule = lambda pi: tuple(deviation_gain('A', k, pi, 0.04, 10.0, 0.2, 0.05, v) <= 1e-12 for k in range(16))
    cnt = {}
    for seed in range(30):
        st, pay, recs, acts = run_rl_trajectory(g, comms, init, table, 14, 0.04, 0.2, 10.0, 0.05, v, np.random.default_rng(seed),
                                                np.random.default_rng(seed + 99), belief='b1', mechanism='repaired')
        rules = [rule(k / 200) for k in st[:-1].sum(axis=1)]
        for d in range(1, 14):
            for p in g.nodes:
                back = [e for e in range(d) if recs[e][p] == recs[d][p]]
                if back:
                    e = back[-1]
                    key = (rules[e] == rules[d], all(recs[e][q] == acts[e][q] for q in g.neighbors(p)))
                    n, x = cnt.get(key, (0, 0)); cnt[key] = (n + 1, x + (recs[d][p] != acts[d][p]))
    print(v, {k: (n, round(x / n, 3)) for k, (n, x) in sorted(cnt.items())})
"
```

Keys are (same threshold, all neighbors followed then). About a minute.

</details>

#### Repaired RL on 200 people, V3

Same worlds, runs and RL tables as the V1 runs above. The tables do not depend on behavior, so they are loaded rather than retrained. On day 0 each person is a Follower with probability 0.5; rotation and RL start from the same draw. Followers take their signal; self-deciders use the no-recommendation rule on yesterday's actual actions. Each day a person copies a random neighbor's strategy if that neighbor earned strictly more. No recommendation is the same as under V1.

| v / v_dom | RL − No recommendation | RL − Rotation (whole) | RL − Rotation (random) | RL − Rotation (even) |
|---:|---:|---:|---:|---:|
| 0 | +404.7 [381.5, 429.2], 20/20 | +199.6 [185.3, 214.0], 20/20 | +73.7 [63.3, 83.4], 20/20 | +59.3 [52.3, 66.8], 20/20 |
| 0.25 | +266.5 [242.8, 291.6], 20/20 | +146.4 [130.1, 164.2], 20/20 | +64.7 [51.1, 78.9], 19/20 | +50.9 [38.5, 63.2], 20/20 |
| 0.5 | +160.0 [138.9, 181.6], 20/20 | +86.7 [66.1, 106.3], 19/20 | +16.1 [−9.2, 41.0], 11/20 | −5.5 [−22.9, 12.3], 9/20 |
| 0.75 | +61.2 [43.6, 80.2], 19/20 | −11.9 [−35.1, 12.1], 9/20 | −51.5 [−76.2, −29.2], 2/20 | −62.1 [−77.7, −47.2], 1/20 |

Follower share (mean over runs and worlds), on day 0 → day 7 → day 14:

| v / v_dom | RL | Rotation (whole) | Rotation (random) | Rotation (even) |
|---:|---:|---:|---:|---:|
| 0 | 0.50 → 0.52 → 0.49 | 0.50 → 0.79 → 0.74 | 0.50 → 0.90 → 0.82 | 0.50 → 0.91 → 0.83 |
| 0.25 | 0.50 → 0.40 → 0.35 | 0.50 → 0.71 → 0.49 | 0.50 → 0.75 → 0.42 | 0.50 → 0.74 → 0.39 |
| 0.5 | 0.50 → 0.46 → 0.47 | 0.50 → 0.51 → 0.23 | 0.50 → 0.47 → 0.14 | 0.50 → 0.46 → 0.12 |
| 0.75 | 0.50 → 0.55 → 0.57 | 0.50 → 0.28 → 0.07 | 0.50 → 0.20 → 0.03 | 0.50 → 0.19 → 0.03 |

- RL keeps its V1 payoff under V3 (for example −496 vs −481 at v = 0 and 42 vs 40 at 0.75), and its Follower share stays near one half. Its signals are close to best responses, so following earns about as much as deciding alone, and imitation moves no one.
- Rotation gains a lot under V3 (rotation even at v = 0: −803 under V1, −556 under V3). Under V1 rotation is followed only about half the time. Under V3 the followers carry it out fully, so its early days cut infections, and at low v followers earn more, so the share grows.
- At v ≥ 0.5 v_dom the order flips: rotation's followers earn less and the share falls to 0.03–0.23 by day 14, yet rotation still beats RL, because its first week, with many followers, lowers infections (86 vs 99 infected person-days at v = 0.75) and the self-deciders then attend freely. This is the opposite of 10 people, where CE − rotation grows with v under V3.
- Under V3 only self-deciders ignore signals, so RL's 15% deviation rate under V1 does not carry over. A likely reason for the flip, not yet tested: the RL profile is repaired for everyone following, which is not the best profile when half the people ignore it, while rotation's fixed plan does well with a mix of followers and free attenders.

<details>
<summary>Reproduce the 200-person V3 runs</summary>

```bash
for v in 0 0.02375 0.0475 0.07125; do tag=$(printf "%05d" $(python3 -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --behavior v3 --mechanism repaired --rl-belief b1 --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${tag}_w${ww}.npz --output-dir reinforcement_learning/data/rl_community"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py "$@"' _
```

Outputs: `reinforcement_learning/data/rl_community/rl_community_v3_repaired_b1_vXXXXX_wXX_from_v1_repaired_b1_vXXXXX_wXX.csv`.

</details>

## Step 4: outline

Waiting for the professor's comments.
