# Report 11 — Outside cases over 120 days, simple community rules, and a per-community RL
1. Give Followers value through the dynamics, not a bonus: random outside introductions over a longer horizon (e.g. 120 days) and, under V3, a small daily chance of a random type switch.
2. Simple rules first, tuned on validation runs: always rotate, pure Nash, rotate the first T days, rotate a community while it has ≥ m cases.
3. A per-community RL that chooses rotation or pure Nash for each community each day from its case count and recent follow rate. It must beat the best tuned rule on held-out runs.
4. Two figures: (a) cumulative payoff and Follower share over time; (b) a policy map of when RL rotates.

## Main results

- **Step 2.** "Rotate a community on each day it has at least m cases" is the best rule in all 8 cells: +1144 to +2417 over pure Nash, ahead in 20/20 worlds. m1 is best in 5 cells and m2 in 3 (all at 0.75 v_dom); using m1 everywhere costs at most about 200. Always rotate and the best T stay far behind.
- **Step 2b.** Richer rules (a threshold that depends on trust, hysteresis, rotating before cases arrive) do not beat the case-count rule.
- **Step 3.** The per-community RL does not beat the best rule: 7 cells tie and 1 is 235 behind. It started at m1 and stayed close to it. Retrained from m2 it stays at m2; from a neutral start it ends 78–364 behind m2. No start beats the best rule.
- **Step 4.** At 0.5 v_dom, λ = 0.05, the case-count rule gains on pure Nash all 120 days and keeps 0.30 Followers, while always rotate stops gaining after about day 50 with 0.03 Followers. The RL's policy map is the case-count rule, and the follow rate does not change its decisions.
- **Limit.** The case-count rule needs each community's exact number infected every morning.

## Setup

Same network, epidemic, payoffs and V3 behavior as Reports 8–10:
- 200 people in 8 communities of 25, 10 infected on day 0;
- β = 0.04, γ = 0.2, L_day = 10, c = 0.05;
- v = 0.5 and 0.75 v_dom (0.0475 and 0.07125);
- Follower share 0.5 on day 0, imitation of a better-paid neighbor each day.

What is new:
- **Outside introductions.** Each person is infected from outside with probability λ/200 per day, whatever they do. So λ is the expected number of outside cases per day: 3, 6 and 12 over 120 days at λ = 0.025, 0.05 and 0.1.
- **Type flips.** After imitation, each person switches type (Follower ↔ Self-decider) with probability ε = 0.01 per day. A policy that has used up its Followers can therefore win some back.
- **Horizon** 120 days. 2 values of v × 4 values of λ (0, 0.025, 0.05, 0.1) give 8 *cells*.

**Policies.** Every policy chooses, each morning, which communities rotate that day. It sees only, for each community:
- the number infected that morning;
- yesterday's follow rate (the share of members whose action matched their signal).

Rotating communities get the even-split rotation letters. The others get a pure Nash profile given those letters (the Round 9 random pure Nash, repaired with only them movable). So "never rotate" is pure Nash and "always rotate" is rotation even, run for run.

**Evaluation.**
- Every choice is made on **validation** runs: T, m, the best rule per cell, and the RL's learning rate, seed and mode. Validation uses the 20 training worlds × 25 runs.
- The choices are then scored on the usual 20 evaluation worlds × 50 runs.
- All policies share the same random numbers in each run, so differences are paired.
- Intervals are 95% over worlds (`paired_world_mean_ci`, 10,000 draws); "k/20" counts worlds in which the first policy is ahead.

For scale, pure Nash earns a group payoff of 1078–4278 at 0.5 v_dom and 1783–4686 at 0.75 v_dom over 120 days (lower at higher λ). The standard deviation of a single run is 2000–4000.

**Checks.**
- With λ = ε = 0 the code reproduces the saved Round 10 42-day rows.
- The new random streams leave every earlier stream unchanged.
- "Never rotate" equals pure Nash and "always rotate" equals rotation even, run for run, in all 8 cells.

## Step 2: simple rules

**Rules tested:**
- always rotate;
- pure Nash, which never rotates;
- rotate every community for the first T days, T ∈ {3, 5, 7, 10, 14, 21, 30, 42, 60, 90};
- rotate a community on each day it has at least m infected that morning, m ∈ {1, 2, 3, 5, 8}.

T, m and the best rule of each cell are chosen on validation. The numbers below are from the evaluation runs, as policy − pure Nash over 120 days.

| v / v_dom | λ | Best rule | Best rule − pure Nash | Always rotate − pure Nash | Best T − pure Nash | Followers on day 120 (pure Nash / always / best T / best rule) |
|---|---|---|---|---|---|---|
| 0.5 | 0 | m1 | +1702 [+1495, +1902], 20/20 | +656 [+402, +902] | T21: +669 [+449, +885] | 0.53 / 0.02 / 0.45 / 0.44 |
| 0.5 | 0.025 | m1 | +1674 [+1554, +1793], 20/20 | +368 [+180, +560] | T21: +451 [+253, +642] | 0.56 / 0.03 / 0.45 / 0.36 |
| 0.5 | 0.05 | m1 | +1570 [+1410, +1727], 20/20 | +188 [+21, +350] | T3: +182 [+20, +331] | 0.56 / 0.03 / 0.58 / 0.30 |
| 0.5 | 0.1 | m1 | +1144 [+942, +1336], 20/20 | −130 [−254, −4] | T7: +124 [−5, +255] | 0.53 / 0.04 / 0.56 / 0.23 |
| 0.75 | 0 | m2 | +2417 [+2134, +2689], 20/20 | +870 [+675, +1071] | T60: +894 [+679, +1106] | 0.60 / 0.03 / 0.40 / 0.41 |
| 0.75 | 0.025 | m2 | +2211 [+1966, +2449], 20/20 | +537 [+368, +707] | T14: +444 [+214, +679] | 0.63 / 0.03 / 0.53 / 0.38 |
| 0.75 | 0.05 | m1 | +1760 [+1594, +1935], 20/20 | +107 [−46, +263] | T90: +95 [−58, +256] | 0.63 / 0.03 / 0.25 / 0.22 |
| 0.75 | 0.1 | m2 | +1507 [+1410, +1609], 20/20 | +69 [−87, +229] | T30: +105 [−81, +288] | 0.64 / 0.04 / 0.48 / 0.32 |

- **The case-count rule wins in every cell.** It is ahead of pure Nash in 20/20 worlds everywhere, and by far more than any other rule.
  - It rotates only where the cases are. m1 rotates on 12–27% of community-days at 0.5 v_dom and 23–38% at 0.75 v_dom.
  - It has both fewer infections and more contacts than pure Nash. At 0.5 v_dom, λ = 0.05: 346 against 450 infected person-days, and 6.54 against 6.10 active contacts per person per day.
- **Always rotate fades as λ rises:** from +656 to −130 at 0.5 v_dom, and from +870 to +69 at 0.75 v_dom.
  - It keeps only 2–4% Followers, so when cases come back later almost nobody follows the rotation.
  - The case-count rule asks for sacrifice only where there are cases, and keeps 22–44% Followers.
- **The best T jumps across cells (T3 to T90)** and stays far behind the case-count rule.
  - It often ends with more Followers than the case-count rule (0.25–0.58), because after day T it sends only pure Nash and Followers come back.
  - It never rotates again, though, so those Followers are not used when cases return.

**Conclusion of step 2.**
1. **The best rule is a case-count rule in every cell.**
   - m1 is best in 5 cells: all of 0.5 v_dom, and 0.75 v_dom at λ = 0.05.
   - m2 is best in the other 3: 0.75 v_dom at λ = 0, 0.025 and 0.1.
2. **The best single rule for all cells is m1.** It has the best average gain on validation. To measure what it costs, we compare it with each cell's best rule (best rule − m1 on the evaluation runs):
   - 0 in the 5 cells where m1 is the best rule;
   - at 0.75 v_dom:

     | λ | best rule − m1 |
     |---|---|
     | 0 | −9 [−269, +255] (m1 did slightly better on evaluation) |
     | 0.025 | +231 [−34, +475] |
     | 0.1 | +174 [+2, +347], 11/20 |

   Only the λ = 0.1 cell is clearly above 0.
3. **So no single rule is best everywhere, but the difference is small.**
   - The only change is m1 → m2 at 0.75 v_dom.
   - It is worth at most about 200, against gains of 1100–2400 over pure Nash.
   - We therefore expected little room for RL. Steps 2b and 3 test this.
4. **RL in step 3 must beat the best rule of each cell, not m1.** In three cells at 0.75 v_dom, that rule is m2.

<details>
<summary>Reproduce step 2</summary>

```bash
# 320 jobs: 2 splits x 2 v x 4 lambda x 20 worlds (about 100 s per validation job on one core)
for split in validation eval; do for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for w in $(seq 0 19); do echo "--split $split --v $v --intro-rate $lam --world $w"; done; done; done; done | caffeinate -i xargs -P 10 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py --flip-prob 0.01 "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round11_community_rules.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py
```

Output: `reinforcement_learning/data/rl_community/community_rules_{validation,eval}_vXXXXX_lamXXXX_eps010_wXX_d120.csv`, one row per (run, policy).

</details>

## Step 2b: richer rules (our extension)

Before training the RL, we checked whether rules close to the case-count rule do better. Each family is tuned on validation and compared, on evaluation, with the cell's case-count rule (m1 or m2, also picked on validation):
- **Trust-dependent m:** m = 2 when the community's follow rate yesterday is below f\*, and m = 1 otherwise; f\* ∈ {0.5, 0.55, 0.65, 0.75}. It uses only what the RL sees.
- **Hysteresis:** start rotating at ≥ m_on cases, keep rotating while there are ≥ m_off; (m_on, m_off) ∈ {(2, 1), (3, 1), (3, 2), (5, 1)}. It adds one day of memory.
- **Exposure:** rotate at ≥ 1 case, or when the community's members have ≥ e contacts with infected people in other communities; e ∈ {1, 2, 3}. It uses network information the RL does not see.

Best of each family minus the case-count rule (evaluation runs):

| v / v_dom | λ | Case-count rule | Trust-dependent m | Hysteresis | Exposure |
|---|---|---|---|---|---|
| 0.5 | 0 | m1 | f\* 0.55: −85 [−154, −15] | (2, 1): −194 [−359, −23] | e3: −16 [−156, +121] |
| 0.5 | 0.025 | m1 | f\* 0.55: −44 [−119, +28] | (2, 1): −295 [−449, −141] | e3: −72 [−230, +86] |
| 0.5 | 0.05 | m1 | f\* 0.5: −37 [−86, +10] | (2, 1): −382 [−508, −262] | e3: −71 [−188, +43] |
| 0.5 | 0.1 | m1 | f\* 0.5: +29 [−25, +87] | (2, 1): −193 [−331, −45] | e3: −117 [−283, +53] |
| 0.75 | 0 | m2 | f\* 0.75: +23 [−201, +256] | (3, 1): −1 [−229, +219] | e3: −408 [−632, −175] |
| 0.75 | 0.025 | m2 | f\* 0.75: −227 [−431, −18] | (3, 1): −247 [−469, −17] | e3: −677 [−935, −421] |
| 0.75 | 0.05 | m1 | f\* 0.5: +15 [−92, +124] | (2, 1): +100 [−128, +313] | e3: −407 [−564, −259] |
| 0.75 | 0.1 | m2 | f\* 0.75: −178 [−353, −10] | (2, 1): −111 [−253, +37] | e3: −570 [−727, −410] |

- **Nothing beats the case-count rule.** Every interval contains 0 or lies below it.
- Several picks led on validation by +16 to +188 (the largest: hysteresis (3, 1) at 0.75 v_dom, λ = 0.025). None of these leads is clearly above 0 on evaluation (that one became −247). This is the winner's curse that the validation/evaluation split guards against.
- Rotating a community before it has cases (exposure) never helps, and at 0.75 v_dom it costs 400–680.
- So we expected the RL, which sees the same two numbers, to end near the case-count rule.

<details>
<summary>Reproduce step 2b</summary>

```bash
# 320 jobs, same grid as step 2, files with the _extra suffix
for split in validation eval; do for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for w in $(seq 0 19); do echo "--split $split --v $v --intro-rate $lam --world $w"; done; done; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py --flip-prob 0.01 --extra-rules "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round11_extra_rules.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --extra
```

Output: `community_rules_{validation,eval}_vXXXXX_lamXXXX_eps010_wXX_d120_extra.csv`. The m1 rows in these files equal the step 2 m1 rows run for run (checked in all 8 cells).

</details>

## Step 3: per-community RL

**Policy.** One table θ, shared by the 8 communities. Its rows are the community's number infected that morning (0, 1, 2, 3, 4–5, 6+). Its columns are the community's follow rate yesterday (< 0.5, 0.5–0.55, 0.55–0.65, 0.65–0.75, 0.75–0.9, ≥ 0.9). The community rotates with probability sigmoid(θ) when sampled, or when θ > 0 when played greedily. Every case-count rule is such a table, so the best rule is inside the RL's policy class.

**Training.**
- REINFORCE on the 120-day payoff. Each community's decision is credited with that community's own payoff from that day on.
- 1,000 updates × 20 runs, on the training worlds with their own seeds (not the validation or evaluation runs).
- Start: the m1 table (θ = −2 at 0 cases, +2 elsewhere).
- 2 learning rates × 2 seeds per cell. The run, and whether to play it greedily or sampled, are picked on validation. Every pick was greedy.

RL on the evaluation runs:

| v / v_dom | λ | Best rule | RL − best rule | RL − pure Nash | Rotating share (RL / best rule) | Followers on day 120 (RL / best rule) |
|---|---|---|---|---|---|---|
| 0.5 | 0 | m1 | −57 [−162, +38], 7/20 | +1645 [+1410, +1873], 20/20 | 0.117 / 0.121 | 0.44 / 0.44 |
| 0.5 | 0.025 | m1 | +15 [−18, +50], 10/20 | +1689 [+1575, +1804], 20/20 | 0.169 / 0.170 | 0.36 / 0.36 |
| 0.5 | 0.05 | m1 | −32 [−71, +6], 8/20 | +1538 [+1383, +1691], 20/20 | 0.207 / 0.208 | 0.30 / 0.30 |
| 0.5 | 0.1 | m1 | +14 [−4, +34], 12/20 | +1158 [+957, +1347], 20/20 | 0.269 / 0.270 | 0.23 / 0.23 |
| 0.75 | 0 | m2 | +51 [−233, +318], 11/20 | +2468 [+2269, +2673], 20/20 | 0.231 / 0.127 | 0.34 / 0.41 |
| 0.75 | 0.025 | m2 | −95 [−328, +159], 8/20 | +2116 [+1913, +2321], 20/20 | 0.260 / 0.148 | 0.28 / 0.38 |
| 0.75 | 0.05 | m1 | +31 [−109, +171], 10/20 | +1790 [+1603, +1969], 20/20 | 0.310 / 0.319 | 0.23 / 0.22 |
| 0.75 | 0.1 | m2 | −235 [−438, −38], 7/20 | +1272 [+1086, +1459], 20/20 | 0.362 / 0.195 | 0.18 / 0.32 |

- **The RL does not beat the best rule.** 7 cells tie (the interval contains 0). At 0.75 v_dom, λ = 0.1, it is 235 behind.
- **It started at m1 and stayed close to it.** Weighted by how often each state occurs on the evaluation runs, the greedy RL decides unlike m1 on 0.02–0.54% of community-days at 0.5 v_dom and 0.10–1.78% at 0.75 v_dom. Most of these departures are in states met on < 0.1% of community-days.
- **So in the 3 cells where m2 is best, the RL plays m1.** It keeps rotating at 1 case, which is unlike m2 on 11–20% of community-days. It was already behind m2 on validation at λ = 0 and 0.1 (by 287 and 172).
- **Why training moves so little.** The 120-day payoff of one run has a standard deviation of 2000–4000. m1 and m2 differ by about 200, and only in the 1-case row.

### Start check: does the RL just stay where it starts?

Because the RL started at m1, "RL ≈ m1" could mean it never left its start. In the 3 cells where m2 is best, we retrained it from two other starts, with the same grid, number of updates and training runs:
- from the m2 table (θ = −2 at 0 and 1 case, +2 elsewhere);
- from a neutral table (θ = 0: every state is a coin flip, no rule built in).

Each start picks its own run on validation.

RL − m2 (the best rule in these cells), evaluation runs, 0.75 v_dom:

| λ | Start m1 (step 3) | Start m2 | Start neutral | Rotating share (m2 / start m1 / start m2 / start neutral) |
|---|---|---|---|---|
| 0 | +51 [−233, +318] | +9 [−71, +91] | −78 [−294, +164] | 0.127 / 0.231 / 0.126 / 0.187 |
| 0.025 | −95 [−328, +159] | +39 [−41, +125] | −274 [−443, −113] | 0.148 / 0.260 / 0.144 / 0.265 |
| 0.1 | −235 [−438, −38] | +9 [+2, +19] | −364 [−574, −156] | 0.195 / 0.362 / 0.195 / 0.306 |

- **From m2, the RL stays at m2.** Its greedy map is m2 except in a few states with 4 or more cases. At λ = 0.1 it plays exactly as m2 in 990 of the 1,000 evaluation runs; the +9 [+2, +19] comes from the other 10. Training did not improve on m2 even on validation: 7043 / 5560 / 3437, against m2's 7096 / 5585 / 3436.
- **From the neutral start, it finds only the rough shape.** It plays pure Nash at 0 cases (except two low-follow states at λ = 0.025) and rotates in most states with 1 or more cases, but with holes. It ends 78–364 behind m2, clearly below 0 at λ = 0.025 and 0.1.
- **So the RL ends near where it starts, and no start beats m2.** If the start is also chosen on validation, the picks are m2, m1 and m2 (+9 / −95 / +9 against m2).

**Conclusion of step 3.**
1. The RL does not beat the best tuned rule in any cell, from any start.
2. What it ends with depends on its start. 20,000 training runs are not enough to tell m1 from m2: they differ by about 200, against a run-to-run standard deviation of 2000–4000.
3. This matches Professor's test in step 2. One simple rule is close to the best everywhere, so the RL has little room. Within what it sees (the case count and the follow rate), no table we trained did better than "rotate a community while it has cases".

<details>
<summary>Reproduce step 3 and the start check</summary>

```bash
# Step 3: 32 training runs (about 1 hour each on one core), then 8 evaluations
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for lr in 0.5 2; do for s in 0 1; do echo "train --v $v --intro-rate $lam --lr $lr --seed-id $s"; done; done; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl.py "$@" --flip-prob 0.01' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round11_community_rl_p4.txt
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "evaluate --v $v --intro-rate $lam"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl.py "$@" --flip-prob 0.01' _ 2>&1 | tee -a reinforcement_learning/data/rl_community/log_round11_community_rl_p4.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --rl

# Start check: 24 training runs, then 6 evaluations
for lam in 0 0.025 0.1; do for init in m2 neutral; do for lr in 0.5 2; do for s in 0 1; do echo "train --v 0.07125 --intro-rate $lam --init $init --lr $lr --seed-id $s"; done; done; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl.py "$@" --flip-prob 0.01' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round11_community_rl_init.txt
for lam in 0 0.025 0.1; do for init in m2 neutral; do echo "evaluate --v 0.07125 --intro-rate $lam --init $init"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl.py "$@" --flip-prob 0.01' _ 2>&1 | tee -a reinforcement_learning/data/rl_community/log_round11_community_rl_init.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --rl-init
```

Output in `reinforcement_learning/data/rl_community/`:
- step 3: `community_rl_vXXXXX_lamXXXX_eps010_lr{0.5,2}_seed{0,1}{.npz,_curve.csv,_val.csv}` and `community_rl_eval_vXXXXX_lamXXXX_eps010_d120.csv`;
- start check: the same names with `_initm2` or `_initneutral` after `eps010`.

The `--rl-init` summary also prints the greedy map of every chosen table.

</details>

## Step 4: figures

Both figures use v = 0.5 v_dom and λ = 0.05, where the best rule is m1. The policy map also shows 0.75 v_dom at λ = 0.05.

![Paths over 120 days](../figures/round11/fig_community_rl_paths.png)

**Figure (a).** Policies over 120 days on the 200-person community network, v = 0.5 v_dom, λ = 0.05 outside cases per day, ε = 0.01. The policies are pure Nash, always rotate, rotate a community at ≥ 1 case (the best rule) and the RL.
- (a) Number infected in one example run: world 3, run 0, the run whose pure Nash infected person-days are closest to the median.
- (b) Cumulative group payoff minus pure Nash.
- (c) Share of Followers.

(b) and (c) are means over 20 evaluation worlds × 50 runs, with 95% intervals over worlds.

- In the example run, pure Nash has no infected people on days 16–29. Outside cases then restart the epidemic, with a larger wave around days 80–100 under every policy.
- The case-count rule gains on pure Nash for all 120 days: +92 / +361 / +813 / +1570 after days 14 / 30 / 60 / 120.
- Always rotate stops gaining after about day 50: +217 on day 60, +188 on day 120. Its Follower share is 0.14 on day 14 and 0.03 from day 30, so it cannot act on later waves.
- The case-count rule keeps 0.44 / 0.37 / 0.32 / 0.30 Followers on days 14 / 30 / 60 / 120 (pure Nash 0.46 → 0.56), so it can still rotate when cases return.
- The RL curve lies on the case-count rule's curve.

![Policy map](../figures/round11/fig_community_rl_policy.png)

**Figure (b).** When the RL rotates a community, against the community's number infected that morning and its follow rate yesterday, λ = 0.05. (a) 0.5 v_dom. (b) 0.75 v_dom.
- Orange: the greedy RL rotates. Purple: it plays pure Nash.
- Each number is the share of community-days in that state on the evaluation runs. Hatched: states met on < 0.1% of community-days.
- Dashed line: the best rule (rotate at ≥ 1 case).

- **The map is the case-count rule.** The RL decides unlike m1 on 0.13% (a) and 0.76% (b) of community-days.
- **The follow rate does not change the decision.** Within a row, every column gets the same decision, except in states met on < 0.1% of community-days. The only exception is in (b): pure Nash at 3–5 cases with follow 0.65–0.90 (0.76% of community-days), with no measurable payoff effect (RL − m1: +31 [−109, +171]).
- Most community-days have no cases and a follow rate ≥ 0.9 (67% and 57%).

<details>
<summary>Reproduce step 4</summary>

```bash
# Replay the chosen RL on the evaluation runs and count community-days per state (8 cells, about 3 minutes each)
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "--v $v --intro-rate $lam"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl_visits.py "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round11_community_rl_visits.txt
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_community_rl_paths.py | tee figures/round11/fig_community_rl_paths_log.txt
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_community_rl_policy.py | tee figures/round11/fig_community_rl_policy_log.txt
```

- The replay stops unless every run equals its saved evaluation row; all 8 × 1,000 runs did.
- Both figure scripts print the plotted numbers and check them against the saved rows. The day-120 values equal the step 2 and step 3 tables.

</details>

## Limits

- The case-count rule and the RL see each community's exact number infected every morning. Real counts are late and incomplete.
- Only ε = 0.01 was run.
- The start check covers only the 3 cells where m2 is the best rule.
