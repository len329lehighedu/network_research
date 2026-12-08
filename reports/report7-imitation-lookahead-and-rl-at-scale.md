# Report 7 — Imitation, exact lookahead, and RL at scale

**Communication log:** Reply to the Report 6 results email (pasted in chat on 2026-11-20, not yet in the PDF). The report follows the professor's next steps 1–4. The one-page outline (step 4) is at the end.

## Inputs

| Network | Initial case nodes | Days | Runs per initial case, policy and v | β | γ | Infection cost per person-day | Home cost per day | Simulation seed | Bootstrap seed | Bootstrap draws |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two five-person cliques joined by edge (4, 5) | 4 (bridge), 0 (within group) | 14 | 2,000 (1,000 for RL) | 0.04 | 0.20 | 10 | 0.05 | 123 | 456 | 2,000 |
| 8 communities of 25 (200 people) | 10 random people per world | 14 | 20 worlds × 50 runs | 0.04 | 0.20 | 10 | 0.05 | worlds `SeedSequence(2026).spawn(20)` | 4040 | 10,000 |

Contact values v ∈ {0, 0.14, 0.28}. v = 0 is the baseline requested earlier. v = 0.14 was chosen on the 4-person path at π = 0.1 so that a player wants to attend with one attending neighbor but stay home with two: 0.05 + v > d(1) = 0.18 and 0.05 + 2v < d(2) = 0.35928, i.e. 0.13 < v < 0.1546. v = 0.28 is a higher test value (twice 0.14), not a derived threshold.

Brackets are 95% paired bootstrap intervals: over runs on the 10-person network, over worlds on the 200-person network (each world's runs are averaged first).

The 2,000-run files extend the 500-run files with the same seeds; their first 500 runs match the saved 500-run files row for row (V1 last same phase at v = 0, 0.14; V1 schedule at v = 0; V3 at every v).

## Step 1: does the daily CE hold up when people imitate?

### Why the V2 rerun at willingness 0.5 is not informative

Under V2, willingness is consulted only when deviating pays (gain > 1e-12). The daily CE is obedient, so no recommendation ever has a positive deviation gain, and the CE's follow rate is 100% whatever the starting willingness. In the Report 6 runs CE and fixed rotation already shared the same Uniform[0, 1) draw. A rerun with willingness 0.5 for both would change only the rotation rows. V2 was not wrong; it cannot move the CE by construction.

### V3: imitation of strategies

To test drift by imitation, V3 gives each person a strategy instead of a probability:

| Strategy | Behavior |
|---|---|
| Follower (F) | Takes the recommendation |
| Self-decider (S) | Ignores the recommendation; best-responds to yesterday's actual actions at today's prevalence (the no-recommendation rule) |

Each run starts with each person F with probability 0.5 (same draw for CE and rotation). At the end of each day a person copies the strategy of a better-paid neighbor, as V2 copies willingness. The recommender does not know who is S. The rotation belief plays no role under V3 (the CSVs record `schedule`).

### Group payoff differences, 2,000 runs

V1, last same phase (main comparison):

| v | Initial case | Daily CE − Fixed rotation | Daily CE − No recommendation | Fixed rotation − No recommendation |
|---|---|---:|---:|---:|
| 0.00 | 4 | +7.87 [6.70, 9.09] | +21.22 [19.14, 23.43] | +13.35 [11.18, 15.56] |
| 0.00 | 0 | +17.79 [15.86, 19.60] | +18.55 [16.74, 20.46] | +0.76 [−0.95, 2.63] |
| 0.14 | 4 | +6.38 [4.23, 8.47] | +9.58 [7.32, 11.79] | +3.20 [1.18, 5.23] |
| 0.14 | 0 | +10.31 [8.10, 12.53] | +8.85 [6.88, 10.89] | −1.46 [−3.27, 0.49] |
| 0.28 | 4 | +0.76 [−0.35, 1.90] | +1.02 [−0.20, 2.29] | +0.26 [−1.17, 1.65] |
| 0.28 | 0 | +0.81 [−0.29, 1.97] | −0.48 [−1.55, 0.61] | −1.29 [−2.66, 0.01] |

V3:

| v | Initial case | Daily CE − Fixed rotation | Daily CE − No recommendation | Fixed rotation − No recommendation |
|---|---|---:|---:|---:|
| 0.00 | 4 | +7.01 [5.26, 8.82] | +15.36 [13.61, 17.30] | +8.35 [6.06, 10.70] |
| 0.00 | 0 | +10.35 [8.52, 12.02] | +12.67 [11.13, 14.35] | +2.33 [−0.02, 4.70] |
| 0.14 | 4 | +11.48 [9.66, 13.29] | +6.82 [4.98, 8.87] | −4.66 [−7.11, −2.17] |
| 0.14 | 0 | +14.58 [12.69, 16.48] | +5.14 [3.62, 6.90] | −9.44 [−11.87, −6.92] |
| 0.28 | 4 | +7.62 [5.61, 9.62] | +0.25 [−0.65, 1.21] | −7.37 [−9.24, −5.46] |
| 0.28 | 0 | +10.15 [8.30, 11.94] | −0.17 [−0.99, 0.70] | −10.32 [−11.98, −8.55] |

Follow rate (V3, 2,000 runs): daily CE 93.2–93.3% (v = 0), 90.1–90.2% (v = 0.14), 96.9–97.0% (v = 0.28); fixed rotation 75.5–76.5%, 74.6%, 59.7–59.8%. Under V3 a follow rate below 100% comes from self-deciders whose own choice differs from the signal.

### Share of followers by day under V3

Mean over 2,000 runs and both initial cases:

| v | Policy | Day 0 | 1 | 2 | 4 | 7 | 10 | 14 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | Daily CE | 0.50 | 0.54 | 0.49 | 0.48 | 0.49 | 0.49 | 0.49 |
| 0.00 | Fixed rotation | 0.50 | 0.58 | 0.58 | 0.51 | 0.39 | 0.30 | 0.21 |
| 0.14 | Daily CE | 0.50 | 0.55 | 0.44 | 0.41 | 0.39 | 0.38 | 0.38 |
| 0.14 | Fixed rotation | 0.50 | 0.58 | 0.56 | 0.49 | 0.36 | 0.28 | 0.19 |
| 0.28 | Daily CE | 0.50 | 0.49 | 0.50 | 0.49 | 0.48 | 0.48 | 0.47 |
| 0.28 | Fixed rotation | 0.50 | 0.38 | 0.31 | 0.19 | 0.11 | 0.08 | 0.05 |

Under rotation at v = 0 and 0.14 the follower share first rises to 0.58 (days 1–2) and only then falls; the cause is not yet checked.

### Daily CE − every fixed rotation version, 2,000 runs

The three rotation versions with V1 or V3 behavior. V2 is left out: its CE rows cannot move (see above).

| v | Initial case | V1, schedule | V1, last same phase | V3 |
|---|---|---:|---:|---:|
| 0.00 | 4 | −0.47 [−0.49, −0.46] | +7.87 [6.70, 9.09] | +7.01 [5.26, 8.82] |
| 0.00 | 0 | +13.23 [11.70, 14.76] | +17.79 [15.86, 19.60] | +10.35 [8.52, 12.02] |
| 0.14 | 4 | +4.39 [2.42, 6.45] | +6.38 [4.23, 8.47] | +11.48 [9.66, 13.29] |
| 0.14 | 0 | +7.66 [5.71, 9.74] | +10.31 [8.10, 12.53] | +14.58 [12.69, 16.48] |
| 0.28 | 4 | +0.49 [−0.82, 1.96] | +0.76 [−0.35, 1.90] | +7.62 [5.61, 9.62] |
| 0.28 | 0 | +1.02 [−0.32, 2.45] | +0.81 [−0.29, 1.97] | +10.15 [8.30, 11.94] |

Fixed rotation follow rate in the same runs:

| v | Initial case | V1, schedule | V1, last same phase | V3 |
|---|---|---:|---:|---:|
| 0.00 | 4 | 36.6% | 48.1% | 75.5% |
| 0.00 | 0 | 34.7% | 48.1% | 76.5% |
| 0.14 | 4 | 31.1% | 45.5% | 74.6% |
| 0.14 | 0 | 30.8% | 45.4% | 74.6% |
| 0.28 | 4 | 43.1% | 49.6% | 59.8% |
| 0.28 | 0 | 43.4% | 49.7% | 59.7% |

Daily CE follow rate: 100% under V1; 90.1–97.0% under V3.

<details>
<summary>Reproduce the step 1 tables</summary>

```bash
# 2,000-run files (V1 last same phase, V3); each takes about 10 minutes
for v in 0 0.14; do tag=$(printf "%03d" $(python3 -c "print(round($v*100))")); PYTHONPATH=.:game .venv/bin/python game/run_multiday_benchmark.py --behavior v1 --rotation-belief last_same_phase --v $v --runs 2000 --output game/data/multiday_v1_last_same_phase_v${tag}_r2000.csv; done
PYTHONPATH=.:game .venv/bin/python game/run_multiday_benchmark.py --behavior v1 --rotation-belief schedule --v 0 --runs 2000 --output game/data/multiday_v1_schedule_v000_r2000.csv
for v in 0 0.14 0.28; do tag=$(printf "%03d" $(python3 -c "print(round($v*100))")); PYTHONPATH=.:game .venv/bin/python game/run_multiday_benchmark.py --behavior v3 --v $v --runs 2000 --output game/data/multiday_v3_v${tag}_r2000_daily.csv; done
# Tables
PYTHONPATH=.:game .venv/bin/python game/summarize_multiday_benchmark.py \
    game/data/multiday_v1_last_same_phase_v000_r2000.csv game/data/multiday_v1_last_same_phase_v014_r2000.csv \
    game/data/multiday_v1_last_same_phase_v028_r2000.csv \
    game/data/multiday_v3_v000_r2000.csv game/data/multiday_v3_v014_r2000.csv game/data/multiday_v3_v028_r2000.csv
PYTHONPATH=.:game .venv/bin/python game/summarize_multiday_benchmark.py \
    game/data/multiday_v1_schedule_v000_r2000.csv game/data/multiday_v1_schedule_v014_r2000.csv \
    game/data/multiday_v1_schedule_v028_r2000.csv
```

`multiday_v3_v*_r2000_daily.csv` repeats `multiday_v3_v*_r2000.csv` with one extra column, `willingness_path` (mean willingness on days 0–14, `;`-separated); every other column is identical. `multiday_v1_schedule_v014_r2000.csv` and `_v028_r2000.csv` were run for Report 6; `_v000_r2000.csv` is new. Every 2,000-run file matches its 500-run file on the first 500 runs.

</details>

## Step 2: exact lookahead and the horizon formula

### Why three of four simulated lookahead means were below the daily CE

The lookahead LP optimizes over the same obedient set as the daily CE, so in its own count model it cannot do worse. The simulated contrasts in Report 6 were taken on the simulator, whose state is *who* is infected, not only how many. Evaluating the same tables exactly on the full state (backward induction over all 2^10 infected sets) gives:

| v | Initial case | Gap in the count model | Gap on the full state | Report 6 simulated contrast (500 runs) |
|---|---|---:|---:|---:|
| 0.00 | 4 | 0.00 | 0.00 | +0.00 [0.00, 0.00] |
| 0.00 | 0 | 0.00 | 0.00 | +0.00 [0.00, 0.00] |
| 0.14 | 4 | +0.09 | +0.20 | −0.63 [−2.50, 1.34] |
| 0.14 | 0 | +0.09 | +0.25 | +0.26 [0.18, 0.34] |
| 0.28 | 4 | +0.14 | +0.22 | −0.54 [−1.66, 0.38] |
| 0.28 | 0 | +0.14 | +0.16 | −0.61 [−1.68, 0.12] |

Gap = exact-count lookahead − daily CE, group payoff. The exact gaps are positive in every cell, so the negative simulated means are sampling noise. Only v = 0.28, case 0 lies just outside its interval (+0.16 against an upper bound of +0.12).

### Price of a new infection

The daily CE prices a new infection at L_day/γ = 50. A person infected on day t is counted infected that day and enters tomorrow's state, so the model's price is L_day + V_{t+1}(1) − V_{t+1}(2). Report 6 compared V_t(1) − V_t(2) instead, which is the cost of a person already infected at the start of day t (on the last day, L_day(1 − γ) = 8 plus transmission).

| t | Already infected, v = 0.14 | New infection, v = 0.14 | New infection, v = 0.28 | Isolated, finite horizon L_day(1 − (1 − γ)^H)/γ |
|---:|---:|---:|---:|---:|
| 0 | 50.6 | 59.9 | 68.6 | 47.8 |
| 6 | 42.2 | 49.5 | 59.2 | 41.6 |
| 9 | 32.5 | 38.0 | 49.7 | 33.6 |
| 13 | 8.6 | 10.0 | 10.0 | 10.0 |

H = 14 − t days left including today. The model's price of a new infection exceeds the CE's 50 until day 6 (v = 0.14) or day 9 (v = 0.28), so the daily CE underprices infections early on. This corrects Report 6, which said the daily CE price was close to the true cost on days 0–8.

<details>
<summary>Reproduce the step 2 tables</summary>

Saved outputs: [full_state_gap.csv](../reinforcement_learning/data/full_state_gap.csv) and [new_infection_cost.csv](../reinforcement_learning/data/new_infection_cost.csv). They were written by the script below; it refuses to overwrite, so run it in a copy or after moving the saved files. `full_state_evaluation.py` on its own runs only the checks.

```bash
PYTHONPATH=.:game .venv/bin/python - <<'PY'
import csv, numpy as np
from pathlib import Path
from multiday_game import make_two_community_graph
from reinforcement_learning.full_state_evaluation import full_state_policy_gap, new_infection_cost_by_day
g, _ = make_two_community_graph()
out = Path("reinforcement_learning/data/full_state_gap.csv"); assert not out.exists()
rows = []
for v in (0.0, 0.14, 0.28):
    for r in full_state_policy_gap(g, 0.04, 0.2, 10.0, 0.05, v, [("4", np.arange(10) == 4), ("0", np.arange(10) == 0)]):
        rows.append({"beta": 0.04, "gamma": 0.2, "L_day": 10.0, "c": 0.05, "days": 14, **r})
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
out2 = Path("reinforcement_learning/data/new_infection_cost.csv"); assert not out2.exists()
rows2 = []
for v, tag in ((0.14, "014"), (0.28, "028")):
    V = np.load(f"reinforcement_learning/data/lookahead_exact_v1_v{tag}.npz")["exact_values"]
    for r in new_infection_cost_by_day(V, 10.0, 0.2):
        rows2.append({"v": v, **r})
with out2.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows2[0])); w.writeheader(); w.writerows(rows2)
PY
```

</details>

## Step 3: RL as a scalable daily CE

### Recommender

The recommender sees only (day, number infected), like the daily CE. For each infected count it learns a scenario lottery: a hidden scenario z is drawn, then each community gets a number of A signals, and the people told A are a uniform subset of that community. People respond with V1 using the public lottery and their own signal. Training is primal-dual REINFORCE on the daily CE's one-day objective, with obedience prices and a small charge μ = 0.01 per expected ignore; the kept lottery is the one with the best estimated V1 value minus μ times the expected ignores. Product lotteries (no scenarios) cannot be obedient at π = 0.3–0.7 on the 10-person network, because obedience there needs negative correlation across the two cliques.

### 10 people: RL against the daily CE

RL (μ = 0.01) − daily CE, V1, 1,000 runs:

| v | Initial case 4 | Initial case 0 |
|---|---:|---:|
| 0.00 | −0.25 [−0.47, −0.07] | −0.00 [−0.00, 0.00] |
| 0.14 | +1.50 [0.30, 2.77] | −1.11 [−2.05, −0.32] |
| 0.28 | −0.30 [−1.00, 0.34] | −0.17 [−0.94, 0.54] |

Follow rate: RL 1.000 and daily CE 1.000 in every cell. With μ = 0, RL reaches the same payoff with a follow rate of 0.920 at v = 0 (0.995–0.999 at v = 0.14, 0.28). The daily CE rows reproduce the saved benchmark rows exactly.

### 200 people: RL against fixed rotation and no recommendation

RL is trained separately on each world for 20 infected counts (0, 2, …, 20, 24, …, 40, 50, 70, 100, 200), 20,000 steps × 3 seeds per count, training seeds disjoint from evaluation seeds. On other counts it uses the nearest trained count. People respond with V1; rotation people use the last-same-phase belief. The daily CE cannot be solved at this size.

| v | Policy | Group payoff | Infected person-days | Attendance per day | Follow rate |
|---|---|---:|---:|---:|---:|
| 0.00 | No recommendation | −901.02 [−927.48, −876.13] | 83.29 [80.81, 85.92] | 102.7 | — |
| 0.00 | Rotation, whole | −623.84 [−636.65, −610.10] | 54.65 [53.35, 55.87] | 89.5 | 0.536 |
| 0.00 | Rotation, random | −798.52 [−826.67, −771.09] | 72.17 [69.47, 74.94] | 90.3 | 0.510 |
| 0.00 | Rotation, even | −803.05 [−828.28, −778.47] | 72.63 [70.21, 75.12] | 90.3 | 0.510 |
| 0.00 | RL | −484.67 [−491.20, −478.27] | 38.38 [37.80, 38.95] | 55.8 | 0.533 |
| 0.14 | No recommendation | 780.49 [715.24, 847.19] | 181.81 [177.96, 185.38] | 172.6 | — |
| 0.14 | Rotation, whole | 776.35 [711.78, 842.08] | 182.01 [178.13, 185.66] | 172.9 | 0.500 |
| 0.14 | RL | 782.03 [718.77, 845.62] | 181.03 [177.23, 184.59] | 173.4 | 0.786 |
| 0.28 | No recommendation | 3641.67 [3533.03, 3747.61] | 246.94 [237.03, 257.17] | 196.5 | — |
| 0.28 | Rotation, whole | 3640.67 [3531.31, 3746.54] | 247.17 [237.22, 257.44] | 196.6 | 0.500 |
| 0.28 | RL | 3644.74 [3538.80, 3748.80] | 247.09 [237.16, 257.31] | 197.1 | 0.650 |

At v = 0.14 and 0.28 the random and even rotations are within 2.3 of the whole rotation in payoff.

| v | RL − No recommendation | RL − Rotation, whole | RL − Rotation, random | RL − Rotation, even |
|---|---:|---:|---:|---:|
| 0.00 | +416.35 [392.45, 441.15] | +139.17 [127.53, 150.36] | +313.85 [287.96, 340.94] | +318.38 [295.41, 341.89] |
| 0.14 | +1.54 [−11.85, 14.71] | +5.68 [−7.87, 20.45] | +7.90 [−4.70, 21.95] | +7.86 [−4.91, 22.05] |
| 0.28 | +3.07 [−0.35, 7.30] | +4.07 [−0.06, 9.46] | +4.07 [−0.06, 9.46] | +4.07 [−0.06, 9.46] |

### Two limits of the 200-person comparison

**Dominance threshold.** The attendance gain with k attending neighbors is c + kv − (L_day/γ)(1 − π)[1 − (1 − πβ)^k]. Because 1 − (1 − πβ)^k ≤ kπβ, attending pays for every k once v ≥ v_dom = β(L_day/γ)π(1 − π) = 2π(1 − π). Then no recommendation that people may ignore can keep anyone home, and every policy coincides with no recommendation. v_dom = 0.18 at the 10-person start (π = 0.1) but 0.095 at the 200-person start (π = 0.05), so v = 0.14 and 0.28 both lie above it on 200 people. (v_dom is not Report 5's welfare break-even v*.)

**RL at 200 people is not obedient.** At v = 0, RL tells about 40% of people to attend, but 99–100% of them stay home: at π ≥ 0.05 one attending neighbor already makes staying home pay. People told to stay home follow because they believe about 40% of their neighbors attend. Under V1 each person assumes the others follow the lottery, so RL gains partly from a belief that is wrong in practice, while rotation (last same phase) and no recommendation forecast from actual actions. Requiring near-obedience (at most one expected ignore per day) does not help: no checked training iterate qualifies, and even the best symmetric lottery that sends m A signals per community leaves at least 21 expected ignores per day (36 at k = 10, 80 or more at k = 2). A community-level lottery cannot tailor signals to each person's number of neighbors.

<details>
<summary>Reproduce the step 3 tables</summary>

```bash
# 10 people, one file per v (training about 4 minutes, then 1,000 runs)
PYTHONPATH=.:game .venv/bin/python reinforcement_learning/run_rl_benchmark.py --v 0 --runs 1000 \
    --output reinforcement_learning/data/rl_scenarios_v1_v000_r1000.csv
# 200 people, 60 jobs (3 v × 20 worlds), about 25 minutes each; finished jobs are skipped
mkdir -p reinforcement_learning/data/rl_community && for v in 0 0.14 0.28; do for w in $(seq 0 19); do echo "$v $w"; done; done | caffeinate -i xargs -P 4 -n 2 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --v $0 --world $1 --output-dir reinforcement_learning/data/rl_community'
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_rl_community.py \
    --input-dir reinforcement_learning/data/rl_community
```

Saved outputs: `reinforcement_learning/data/rl_scenarios_v1_v{000,014,028}_r1000.{csv,npz}` and `reinforcement_learning/data/rl_community/rl_community_v1_v{000,014,028}_w{00..19}.{csv,npz}`.

</details>

## Step 4: one-page outline

### One-page outline - main claim and figures

**Main claim:** When staying home is voluntary, a recommendation should make all the people follow. An obedient (correlated-equilibrium) recommender, which reinforcement learning can approximate at large networks where linear programs cannot solve, reduces infections compared to fixed rotation schedules, in which recommendations are ignored and losing followers over time. Recommendations only benefit when the contact value is below a dominance threshold; above that, attending is dominant and every policy is the same.

**Settings:**
- SIS model on a contact network, time unit: day, horizon: 14 days; β (transmission probability) = 0.04, γ = 0.2, L_day = 10 (cost per infected person-day), c (cost of staying home) = 0.05, v (benefit per person per active contact per day) - one active edge has benefit 2v.
- Each day, a recommender sees only days, number of infections, and privately tells each person to attend ("A") or stay home ("H"). People are free to ignore the recommendations.
- 2 Rules: rule 1: People follow a recommendation only when it pays for them; rule 2: Each person's willingness to follow changes by imitating neighbors who did better.
- Policies: no recommendation, fixed rotation (whole / random / even-splits; neighbor-based "last same phase" belief), daily CE (LP over all 2^N profiles with obedience constraints, 10 people only), Reinforcement learning (learned scenario lottery).
- Networks: two 5-person communities (10 people), 8 communities of 25 (200 people, 20 random worlds, 10 initial infections).

**1. Where a recommendation can matter**

![Figure 1](../figures/round07/fig1_dominance_threshold.png)

**2.**

![Figure 2a](../figures/round07/fig2a_ce_vs_rotation_payoff.png)

![Figure 2b](../figures/round07/fig2b_follower_share.png)

**3. RL vs daily CE on the 10-person network**

![Figure 3](../figures/round07/fig3_rl_vs_ce.png)

**4. RL on 200-person network, compared to fixed rotation and no recommendation**

![Figure 4a](../figures/round07/fig4a_community_v0.png)

![Figure 4b](../figures/round07/fig4b_community_by_v.png)

<details>
<summary>Reproduce the figures</summary>

Every figure reads saved data only.

```bash
for f in figures_code/fig*.py; do PYTHONPATH=.:game:network_sis .venv/bin/python $f; done
```

</details>
