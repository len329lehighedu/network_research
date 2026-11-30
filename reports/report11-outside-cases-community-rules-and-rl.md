# Report 11 — Outside cases over 120 days, simple community rules, and a per-community RL
1. Give Followers value through the dynamics, not a bonus: random outside introductions over a longer horizon (e.g. 120 days) and, under V3, a small daily chance of a random type switch.
2. Simple rules first, tuned on validation runs: always rotate, pure Nash, rotate the first T days, rotate a community while it has ≥ m cases.
3. A per-community RL that chooses rotation or pure Nash for each community each day from its case count and recent follow rate. It must beat the best tuned rule on held-out runs.
4. Two figures: (a) cumulative payoff and Follower share over time; (b) a policy map of when RL rotates.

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
