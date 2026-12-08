# Report 12 — A stronger learner, neighbor and detected cases, and rules against PPO
1. A stronger learner, e.g. one neural policy shared by the communities and trained with PPO. From the neutral start it must at least match the best rule in all 8 cells.
2. Add neighbor cases and the case trend to the state. Then let the planner see only detected cases, e.g. half of the cases, 2 days late.
3. Tune the extended rules the same way (e.g. "rotate if own or neighbor cases ≥ m") on validation runs, and compare them with the RL on held-out runs, with paired intervals over worlds.
4. (a) One summary figure: gain over pure Nash per cell for pure Nash, always rotate, best T, best m rule, the extended rule and the RL. (b) A policy map of the new RL with neighbor cases on one axis.

## Main results

- **Step 1.** PPO from the neutral start matches the best rule in all 8 cells: no interval of PPO − best rule lies below 0. It finds the case-count rule by itself (31 of 32 trained networks play "rotate at ≥ 1 case", one plays "≥ 2 cases"). Started at the ≥ 2 rule instead, it moves back toward ≥ 1, so, unlike Round 11's table RL, where it ends does not depend on where it starts.

- **Step 2.** The planner now also sees neighbor pressure N (its members' expected contacts with infected people in other communities) and the 2-day trend T of its own count, in two settings: true counts (I) and half of the cases detected, 2 days late (II). On case-free days N predicts arrivals (from 0.01 to 0.12–0.15 chance of a case within 3 days in setting I); the trend predicts almost nothing. Detection hides 40% of infected community-days and costs the case-count rule 22–44% of its gain over pure Nash, but it still beats pure Nash in 20/20 worlds in every cell.

- **Step 3.** Neighbor cases help, and which way the rule should use them depends on how much contacts are worth. At 0.5 v_dom the professor's rule "rotate if own or neighbor cases are high" beats the case-count rule by +299 to +359 with true counts (all 4 cells). At 0.75 v_dom the better rule goes the other way: neighbor cases *raise* the own-case bar ("E3"), +178 to +396 over the previous best rule in 7 of 8 cells (both settings; the eighth ties). The PPO with the same information found the raised bar under detected counts (E3 was read off its policy maps), but with true counts it stayed at the case-count rule and missed both. Diagnostics point to the reason: pre-emptive rotation mostly helps the other communities, so each community's own reward barely shows it.

- **Step 4.** (a) The summary figure shows, in every cell, always rotate and the best T at most +900 over pure Nash, the case-count rule far above them, and the neighbor-aware rules (E1 at 0.5 v_dom with true counts, E3 at 0.75 v_dom) above the case-count rule. (b) The policy map shows the two directions: with detected counts PPO's bar rises with neighbor cases (E3's direction), and with true counts it is the case-count rule, with no rotation before the first case.

## Setup

Same network, epidemic, payoffs, V3 behavior, outside cases and type flips as Report 11:
- 200 people in 8 communities of 25, 10 infected on day 0;
- β = 0.04, γ = 0.2, L_day = 10, c = 0.05;
- v = 0.5 and 0.75 v_dom (0.0475 and 0.07125);
- λ = 0, 0.025, 0.05, 0.1 outside cases per day, type flips ε = 0.01, 120 days. 2 values of v × 4 of λ give 8 *cells*.

Each morning a policy chooses which communities rotate that day. Rotating communities get the even-split rotation letters; the others get a pure Nash profile given those letters. So "never rotate" is pure Nash, run for run. The rules of Report 11 are named by their parameter: *m1* = rotate a community on each day it has ≥ 1 infected that morning, *m2* = ≥ 2.

**Evaluation**, as in Report 11:
- Every choice is made on **validation** runs (20 training worlds × 25 runs): the parameter of each rule, the best rule of each cell, and the RL's training run and whether it plays greedily or samples.
- The choices are then scored on the usual 20 **evaluation** worlds × 50 runs. All policies share the same random numbers in each run, so differences are paired.
- Intervals are 95% over worlds (10,000 bootstrap draws); "k/20" counts worlds in which the first policy is ahead.


## Step 1: a stronger learner

**Learner.**
- One neural network, shared by the 8 communities, decides for each community each morning. It sees the same two numbers as Round 11's RL and the rules: the community's number infected that morning and its follow rate yesterday.
- 32 hidden units; the output is P(rotate). A second network (the critic) estimates each community's payoff still to come. It also sees the number of days left and the network's total infected, and it is used only during training.
- **Neutral start:** P(rotate) = 1/2 in every state; no rule is built in.
- **Training:** PPO (clipped ratio 0.2, GAE with λ_GAE = 0.8, Adam with learning rate 3 × 10⁻³, no entropy bonus). As in Round 11, each community's decision is credited with that community's own payoff from that day on.
- 333 updates × 60 runs = 19,980 training runs per network (Round 11's RL: 1,000 × 20 = 20,000), on the training worlds. 4 seeds per cell. The seed and the play mode are picked on validation.

**The test, fixed before the run:** on the evaluation runs, the interval of PPO − best rule contains 0 or lies above 0 in all 8 cells. We also report the share of community-days on which PPO decides as the best rule would. The best rule of each cell is Report 11's: picked on validation among always rotate, pure Nash, the first T days and m.

PPO on the evaluation runs:

| v / v_dom | λ | Best rule | PPO played | PPO − best rule | PPO − pure Nash | Decided like the best rule | Rotating share (PPO / best rule) | Followers on day 120 (PPO / best rule) |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0 | m1 | m1, sampled | −11 [−43, +23], 9/20 | +1692 [+1485, +1896], 20/20 | 100.0% | 0.121 / 0.121 | 0.44 / 0.44 |
| 0.5 | 0.025 | m1 | m1, sampled | −32 [−82, +19], 7/20 | +1643 [+1509, +1774], 20/20 | 100.0% | 0.171 / 0.170 | 0.35 / 0.36 |
| 0.5 | 0.05 | m1 | m1, sampled | −43 [−111, +24], 10/20 | +1527 [+1342, +1707], 20/20 | 99.8% | 0.208 / 0.208 | 0.30 / 0.30 |
| 0.5 | 0.1 | m1 | m1, sampled | −2 [−63, +59], 9/20 | +1142 [+944, +1333], 20/20 | 99.7% | 0.269 / 0.270 | 0.23 / 0.23 |
| 0.75 | 0 | m2 | m2, greedy | +6 [−8, +22], 9/20 | +2423 [+2142, +2691], 20/20 | 100.0% | 0.127 / 0.127 | 0.41 / 0.41 |
| 0.75 | 0.025 | m2 | m1, sampled | −172 [−440, +111], 7/20 | +2040 [+1857, +2238], 20/20 | 88.7% | 0.255 / 0.148 | 0.28 / 0.38 |
| 0.75 | 0.05 | m1 | m1, greedy | 0 (identical to m1 in every run) | +1760 [+1594, +1935], 20/20 | 100.0% | 0.319 / 0.319 | 0.22 / 0.22 |
| 0.75 | 0.1 | m2 | m1, sampled | −98 [−256, +58], 7/20 | +1409 [+1271, +1538], 20/20 | 82.6% | 0.362 / 0.195 | 0.18 / 0.32 |

"PPO played" = the greedy map of the chosen network, and how it played. "Sampled" draws each decision from P(rotate).

- **PPO passes the test in all 8 cells.** No interval lies below 0. PPO gains +1142 to +2423 over pure Nash, ahead in 20/20 worlds in every cell.
- **It finds the case-count rule by itself.** The greedy map is m1 in 31 of the 32 trained networks and m2 in one (0.75 v_dom, λ = 0, seed 2), which is also the network picked in that cell. Round 11's table RL, from the same neutral start, found only the rough shape and ended 78–364 behind m2.
- **At 0.5 v_dom, PPO plays m1, the best rule.** The picks are sampled, but the networks are almost sure: P(rotate) is 0.00 at 0 cases and 0.98–1.00 at 1 case. PPO decides as m1 on 99.7–100.0% of community-days.
- **At 0.75 v_dom, where m2 is best at λ = 0.025 and 0.1, PPO plays m1.** The picks are m1 networks played with sampling (P(rotate) at 1 case 0.77–0.83 and 0.92–0.96). They rotate on 0.255 and 0.362 of community-days, against m2's 0.148 and 0.195. PPO − m1 is +59 [−143, +261] and +77 [−57, +215]. They decide like m2 on only 88.7% and 82.6% of community-days.
- **So the test passes at 0.75 v_dom because the gap between m1 and m2 is smaller than the test can resolve.** In Report 11, m2 − m1 was +231 [−34, +475] and +174 [+2, +347] in these two cells: about 200, only in the 1-case row, against a standard deviation of 2000–4000 for a single run. The intervals of PPO − m2 there are 310–550 wide, so a PPO that plays m1 still passes. PPO recovers the case-count rule but cannot tell its two best thresholds apart.

### How the training settings were chosen

- **PPO's usual settings did not learn.** With an entropy bonus of 0.01 and λ_GAE = 0.95, P(rotate) stayed near 1/2 after 1,000 updates. Coin-flip rotations use up trust: under them Followers fell from 0.50 to 0.15 by day 20, and only 37% of community-days kept ≥ 10% Followers (m2: 78%, pure Nash: 95%). Most training decisions then hardly change the payoff, so the learner gets almost no signal.
- **Without the bonus, and with λ_GAE = 0.8, PPO learned m1 in every cell** with Round 11's budget (first attempt, table below). It stayed below m2 at 0.75 v_dom, λ = 0.1.
- **We then tried four variants in that one cell,** on validation only, with a pass mark fixed beforehand: a validation payoff ≥ 3322, midway between m1 (3209) and m2 (3436). Three entropy schedules failed. Larger batches (60 runs per update, 333 updates, no entropy bonus) passed narrowly: 3324 on average over three sampling streams. This is the setting in the table above, run in all 8 cells.
- The evaluation runs were not used in this search. They were used once per setting, for the two columns below.

PPO − best rule on the evaluation runs:

| v / v_dom | λ | Best rule | First attempt (1,000 updates × 20 runs) | Final setting (333 updates × 60 runs) |
|---|---|---|---|---|
| 0.5 | 0 | m1 | −22 [−64, +19] | −11 [−43, +23] |
| 0.5 | 0.025 | m1 | +8 [−4, +21] | −32 [−82, +19] |
| 0.5 | 0.05 | m1 | −5 [−16, +7] | −43 [−111, +24] |
| 0.5 | 0.1 | m1 | −0 [−9, +8] | −2 [−63, +59] |
| 0.75 | 0 | m2 | −35 [−305, +229] | +6 [−8, +22] |
| 0.75 | 0.025 | m2 | −116 [−287, +77] | −172 [−440, +111] |
| 0.75 | 0.05 | m1 | −1 [−6, +4] | 0 |
| 0.75 | 0.1 | m2 | −178 [−346, −8] | −98 [−256, +58] |

- The first attempt already passes in 7 of 8 cells. It fails only at 0.75 v_dom, λ = 0.1, where it plays m1 and m2 is clearly better.
- The final setting passes there, but still by playing an m1 network (with some randomness at 1 case), not by learning m2. The final setting − first attempt there is +80 [−47, +212].

### Start check: does PPO end where it starts?

Round 11's table RL stayed at m2 when started at m2, and at m1 when started at m1. We repeated that check for PPO: the final setting, started at m2 instead of neutral (P(rotate) 0.88 / 0.12 on either side of the threshold, like Round 11's start), in the three cells where Round 11 ran it.

| v / v_dom | λ | Greedy map at the end (4 seeds) | Start at m2 − m2 | Start at m2 − neutral start |
|---|---|---|---|---|
| 0.75 | 0 | m1 in 2, m2 in 1, m1 at some follow rates in 1 | +45 [−245, +300] | +39 [−250, +295] |
| 0.75 | 0.025 | m1 in 1, m1 at some follow rates in 3 | −71 [−325, +195] | +100 [−45, +244] |
| 0.75 | 0.1 | m1 in 4 | −117 [−249, +7] | −20 [−174, +134] |

- **Started at m2, PPO leaves it in 11 of 12 runs, always toward rotating at 1 case.** It ends at m1 in 7 runs and rotates at 1 case for some follow rates in 4.
- **Neither start is better on the evaluation runs.** All intervals contain 0.
- **So PPO's end does not depend on its start.** Its own learning leans to m1 at 0.75 v_dom, where m1 and m2 are about 200 apart.

**Conclusion of step 1.**
1. PPO passes the professor's test: from the neutral start it matches the best rule in all 8 cells.
2. It finds the case-count rule by itself, and it ends there from either start. It does not separate m1 from m2 at 0.75 v_dom, where they differ by about 200.
3. This learner, with the same training settings, is the RL of steps 2 and 3.

<details>
<summary>Reproduce step 1</summary>

```bash
# Final setting: 32 training runs (about 3.5 hours at 11 in parallel), then 8 evaluations.
# The code is the copy saved with the data (community_ppo_frozen.py).
D=reinforcement_learning/data/rl_community/ppo_step1_b60
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for s in 0 1 2 3; do echo "train --v $v --intro-rate $lam --seed-id $s --lr 0.003"; done; done; done | caffeinate -i xargs -P 11 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step1_b60/community_ppo_frozen.py "$@" --flip-prob 0.01 --entropy-coef 0 --gae-lambda 0.8 --batch 60 --updates 333 --tag ent0b60 --output-dir reinforcement_learning/data/rl_community/ppo_step1_b60' _ 2>&1 | tee $D/log_round12_ppo_step1_b60.txt
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "evaluate --v $v --intro-rate $lam"; done; done | caffeinate -i xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step1_b60/community_ppo_frozen.py "$@" --flip-prob 0.01 --entropy-coef 0 --gae-lambda 0.8 --batch 60 --updates 333 --tag ent0b60 --output-dir reinforcement_learning/data/rl_community/ppo_step1_b60' _ 2>&1 | tee -a $D/log_round12_ppo_step1_b60.txt

# First attempt: the same with 1,000 updates x 20 runs, tag ent0gae08, folder ppo_step1_u1000.

# Start check: the final setting started at m2, 12 training runs, then 3 evaluations
D=reinforcement_learning/data/rl_community/ppo_start_m2
for lam in 0 0.025 0.1; do for s in 0 1 2 3; do echo "train --v 0.07125 --intro-rate $lam --seed-id $s --lr 0.003"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_start_m2/community_ppo_frozen.py "$@" --flip-prob 0.01 --entropy-coef 0 --gae-lambda 0.8 --batch 60 --updates 333 --start-rule m2 --tag ent0b60m2 --output-dir reinforcement_learning/data/rl_community/ppo_start_m2' _ 2>&1 | tee $D/log_round12_ppo_start_m2.txt
for lam in 0 0.025 0.1; do echo "evaluate --v 0.07125 --intro-rate $lam"; done | caffeinate -i xargs -P 3 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_start_m2/community_ppo_frozen.py "$@" --flip-prob 0.01 --tag ent0b60m2 --output-dir reinforcement_learning/data/rl_community/ppo_start_m2' _ 2>&1 | tee -a $D/log_round12_ppo_start_m2.txt

# Share of community-days decided like the best rule: replay each chosen network on the evaluation runs (about 4 minutes per cell)
for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "--v $v --intro-rate $lam --setting C"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_ppo_visits.py "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/ppo_step1_b60/log_visits.txt

# Every table of this step
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_round12.py step1
```

Output in `reinforcement_learning/data/rl_community/ppo_step1_b60/` (final setting; `ppo_step1_u1000/` and `ppo_start_m2/` have the same names with their tags):
- `community_ppo_vXXXXX_lamXXXX_eps010_ent0b60_lr0.003_seed{0..3}{.npz,_curve.csv,_val.csv}`: the trained networks, training curves and validation scores;
- `community_ppo_eval_vXXXXX_lamXXXX_eps010_ent0b60_d120.csv`: the chosen network on the evaluation runs, one row per run;
- `community_ppo_visits_vXXXXX_lamXXXX_eps010_ent0b60_d120.csv`: community-days and rotations per number infected, from the replay.

Checks:
- With 20 runs per update, the first training batch equals Round 11's neutral batch (mean group payoff 932.16 and 1214.27 for seeds 0 and 1 at 0.75 v_dom, λ = 0.1).
- The 8-cell run of the final setting reproduces its pilot in the pilot's cell (validation 3208.6 greedy, 3391.6 sampled).
- The PPO evaluation rows pair with the rule rows run for run (the summarizer stops otherwise).
- The replay reproduces every saved evaluation run (the communities rotating each day) before counting.

</details>

## Step 2: neighbor cases, the trend, and detected cases

**What the planner sees now**, for each community each morning:
- **O**, its own case count, as before.
- **N, neighbor pressure:** N_c = Σ_{c′ ≠ c} e_cc′ · O_c′ / 25, where e_cc′ is the number of contact edges between members of c and members of c′. N is the expected number of contacts between c's members and infected people in other communities; one case in a typical other community adds 7.2 / 25 = 0.29. Every pair of communities is linked (7.2 edges on average, 1–15), so N is close to a network-wide signal.
- **T, the trend:** T = O(today) − O(2 days ago).
- Its follow rate yesterday, as before.

**Two settings.**
- **Setting I:** O is the true number infected that morning.
- **Setting II:** each infection is detected with probability 0.5, drawn once when it starts. O is the number of detected cases that were active 2 days earlier (on days 0–1, the day-0 count). N and T are computed from this O.
- Only the planner's view changes. Infections, payoffs, people's own responses (pure Nash uses the true prevalence) and the follow rate are the same in both settings. The detection draws come from a new random stream, so every policy in a run sees the same detections.
- **Checks.** Setting I reproduces every Round 11 rule row (264,000 rows). In setting II, every row that does not read cases (pure Nash, always rotate, first T days) is unchanged (204,000 rows).

**What the signal shows.** We played m1 (which ignores N and T) on 2 validation runs of each of the 20 training worlds in all 8 cells, and recorded every community-day (307,200 per setting):

| | Setting I | Setting II |
|---|---|---|
| Mean number infected per community: true / seen by the planner | 0.46 / 0.46 | 0.50 / 0.26 |
| Infected community-days that look empty (O = 0) | 0% | 40% |
| N on case-free days (O = 0): 75th / 90th / 95th / 99th percentile | 1.44 / 2.20 / 2.64 / 3.48 | 0.80 / 1.28 / 1.56 / 2.20 |
| Case-free days: chance of an own case within 3 days, N < 0.25 | 0.01 | 0.07 |
| … N 0.5–1 | 0.08 | 0.26 |
| … N 1–2 | 0.12 | 0.28 |
| … N 2–4 | 0.15 | 0.30 |
| 1 case: chance of ≥ 2 within 3 days, rising (T > 0) / not | 0.27 / 0.28 | 0.47 / 0.47 |
| 2 cases: chance of ≥ 3 within 3 days, rising / not | 0.36 / 0.33 | 0.52 / 0.50 |

- **N predicts arrivals.** On case-free days, the chance of a case within 3 days rises with N: from 0.01 to 0.12–0.15 in setting I. In setting II it rises from 0.07 to 0.26–0.30; part of this is cases that are already there but not yet seen.
- **The trend predicts almost nothing.** At 1 case, the chance of reaching 2 is the same whether the count is rising or not, in both settings. With true counts, today's count already carries what the last two days add.
- **Detection hides a lot.** The planner sees about half of the cases, and 40% of the community-days with an infected member look empty.

**What detection costs the case-count rule.** Each setting picks its own m on validation; evaluation runs, setting II − setting I paired by world:

| v / v_dom | λ | m (I / II) | m − pure Nash, setting I | m − pure Nash, setting II | II − I | Share of the gain lost | Rotating share (I / II) | Infected person-days (I / II) |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0 | m1 / m1 | +1702 [+1495, +1902] | +1242 [+1048, +1447], 20/20 | −460 [−622, −305] | 27% | 0.121 / 0.097 | 199 / 230 |
| 0.5 | 0.025 | m1 / m1 | +1674 [+1554, +1793] | +1133 [+974, +1290], 20/20 | −541 [−706, −376] | 32% | 0.170 / 0.129 | 283 / 319 |
| 0.5 | 0.05 | m1 / m1 | +1570 [+1410, +1727] | +940 [+761, +1118], 20/20 | −629 [−798, −462] | 40% | 0.208 / 0.155 | 346 / 387 |
| 0.5 | 0.1 | m1 / m1 | +1144 [+942, +1336] | +644 [+491, +794], 20/20 | −500 [−660, −340] | 44% | 0.270 / 0.190 | 450 / 481 |
| 0.75 | 0 | m2 / m1 | +2417 [+2134, +2689] | +1896 [+1637, +2140], 20/20 | −521 [−762, −276] | 22% | 0.127 / 0.177 | 451 / 482 |
| 0.75 | 0.025 | m2 / m1 | +2211 [+1966, +2449] | +1652 [+1396, +1910], 20/20 | −559 [−792, −331] | 25% | 0.148 / 0.206 | 534 / 567 |
| 0.75 | 0.05 | m1 / m2 | +1760 [+1594, +1935] | +1101 [+931, +1274], 20/20 | −659 [−849, −467] | 37% | 0.319 / 0.080 | 608 / 656 |
| 0.75 | 0.1 | m2 / m2 | +1507 [+1410, +1609] | +952 [+838, +1061], 20/20 | −555 [−670, −439] | 37% | 0.195 / 0.088 | 705 / 738 |

(Setting I is Report 11's case-count rule, run for run.)

- **Detection costs the case-count rule 460–659, or 22–44% of its gain over pure Nash.** The loss is clearly below 0 in every cell.
- **The rule still beats pure Nash in 20/20 worlds in every cell.** The finding of Report 11 survives realistic surveillance.
- **The loss comes mostly from infections.** The rule reacts to fewer, later cases: there are 31–48 more infected person-days in every cell, 59–73% of the loss. The rest is fewer contacts (−136 to −220).
- At 0.75 v_dom the picked m moves (m2 → m1 at λ = 0 and 0.025, m1 → m2 at λ = 0.05). There m1 and m2 were already close with true counts (about 200 apart, step 1).
- Pure Nash and always rotate do not read cases, so they are identical in the two settings.
- Step 3 asks how much of this N and T win back.

<details>
<summary>Reproduce step 2</summary>

```bash
# Rules on the planner's signal, both settings (640 jobs, about 3.5-4 hours at 11 in parallel). The same batch gives the extended rules of step 3.
D=reinforcement_learning/data/rl_community && for det in "" "--detect-prob 0.5 --detect-delay 2 "; do for split in eval validation; do for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for w in $(seq 0 19); do echo "$det--split $split --v $v --intro-rate $lam --world $w"; done; done; done; done; done | caffeinate -i xargs -P 11 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py "$@" --flip-prob 0.01 --signal-rules' _ 2>&1 | tee $D/log_round12_signal_rules.txt
# Gates (setting I = Round 11 rows; setting II rows that do not read cases unchanged) and the rule tables of both settings
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --signal

# What the signal shows (m1 on 2 validation runs per training world, about 2 minutes), then this step's tables
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/measure_case_signal.py
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_round12.py step2
```

Output in `reinforcement_learning/data/rl_community/`:
- `community_rules_{validation,eval}_vXXXXX_lamXXXX_eps010_wXX_d120_signal.csv` (setting I) and `..._d120_p050_lag2_signal.csv` (setting II), one row per (run, policy);
- `signal_measure/signal_vXXXXX_lamXXXX_eps010_{I,II}.npz`: O, N, T, the true count and the largest true count over the next 3 mornings, per community-day.

Checks:
- The counts behind N, T and detection are tested in `reinforcement_learning/case_signal.py` (run it as a script): hand examples, the limits p = 1 / delay 0 (true counts), and a Monte Carlo check that N is the mean number of contacts with infected people in other communities.
- The `--signal` summary prints the two gates above (0 mismatches).

</details>

## Step 3: extended rules and RL with the same information

Every rule below and the RL see the same numbers per community: O, N, T and yesterday's follow rate. As before, each rule's parameters and each cell's best rule are picked on validation and judged on evaluation, separately in each setting.

### 3a. The professor's rule and a trend rule

**Rules added** (grids fixed from the distribution of N in step 2, before any payoff was computed):
- **E1, own or neighbor cases:** rotate if O ≥ m or N ≥ n\*. m ∈ {1, 2, 3}; n\* = the 75th, 90th, 95th and 99th percentile of N on case-free days in that setting (setting I: 1.44, 2.20, 2.64, 3.48; setting II: 0.80, 1.28, 1.56, 2.20). E1 rotates *before* the virus arrives on the quiet days with the most outside exposure. 12 rules.
- **E2, trend:** rotate if O ≥ m, or if O = m − 1 and the count is rising (T ≥ 1). m ∈ {2, 3}. 2 rules.

Best E1/E2 rule minus the best case-count rule (evaluation runs):

| v / v_dom | λ | Setting I: best m | Setting I: best E1/E2 | E1/E2 − best m | Setting II: best m | Setting II: best E1/E2 | E1/E2 − best m |
|---|---|---|---|---|---|---|---|
| 0.5 | 0 | m1 | E1 (1, 2.20) | +299 [+175, +427], 16/20 | m1 | E1 (1, 1.28) | +97 [−97, +294] |
| 0.5 | 0.025 | m1 | E1 (1, 2.20) | +342 [+173, +519], 14/20 | m1 | E1 (1, 1.56) | +29 [−86, +137] |
| 0.5 | 0.05 | m1 | E1 (1, 2.20) | +359 [+207, +508], 17/20 | m1 | E1 (1, 1.56) | +96 [−38, +241] |
| 0.5 | 0.1 | m1 | E1 (1, 2.20) | +358 [+204, +521], 17/20 | m1 | E1 (1, 1.56) | +107 [+6, +211] |
| 0.75 | 0 | m2 | E1 (2, 2.64) | +20 [−290, +332] | m1 | E2 (2) | −288 [−587, −4] |
| 0.75 | 0.025 | m2 | E1 (2, 2.64) | −24 [−223, +174] | m1 | E2 (2) | −157 [−391, +73] |
| 0.75 | 0.05 | m1 | E1 (1, 2.64) | +84 [−109, +279] | m2 | E1 (1, 2.20) | +195 [+10, +391] |
| 0.75 | 0.1 | m2 | E1 (2, 2.64) | +184 [+24, +340], 14/20 | m2 | E2 (2) | +15 [−134, +170] |

E1 (m, n\*) = rotate if O ≥ m or N ≥ n\*.

- **At 0.5 v_dom with true counts, the professor's rule wins in all 4 cells, by +299 to +359** (14–17/20 worlds). This is 18–31% on top of the case-count rule's gain over pure Nash. The same rule, E1 (1, 2.20), is picked in every cell.
- **It does not win by rotating more.** It rotates on 1–4 points more community-days than m1, yet it has fewer infected person-days and *more* attendance.
- **This does not contradict Report 11,** where rotating before cases (the exposure rule: ≥ 1 case, or ≥ e contacts with infected people in other communities, e ≤ 3) never helped. That rule fires far more often: at 0.5 v_dom its best member rotates on 0.155–0.351 of community-days, against E1's 0.131–0.307 and m1's 0.121–0.270, and it is −16 to −117 against m1. Pre-emption pays only on the most exposed quiet days: E1 with n\* = 2.20 (the 90th percentile) wins, while with n\* = 3.48 (the 99th) it is about m1 (−21 to +72). Table (e) of `summarize_round12.py step3`.
- **At 0.75 v_dom it mostly ties.** The exception is λ = 0.1 (+184 [+24, +340]).
- **With detected counts the gain shrinks** to +29 to +107 at 0.5 v_dom (clearly above 0 only at λ = 0.1). At 0.75 v_dom the picks are mixed: one is clearly worse than m (−288 at λ = 0) and one clearly better (+195 at λ = 0.05, where validation still picked m2).
- **The trend rule is never better than m** in setting I, and in setting II it ties or loses. This matches step 2: the trend carries no information.

### 3b. PPO with O, N and T

**Learner.** The step 1 PPO with two more inputs: log(1 + N) and the trend (as sign(T) · log(1 + |T|)). Its critic also sees the true network total, during training only. Same neutral start, training settings, budget and seeds (4 per cell), trained separately in each setting.

PPO minus the best rule above (E1, E2, m, T, always or pure Nash, picked on validation), evaluation runs:

| v / v_dom | λ | Setting I: best rule | PPO − best rule | Setting II: best rule | PPO − best rule |
|---|---|---|---|---|---|
| 0.5 | 0 | E1 (1, 2.20) | −326 [−460, −196] | E1 (1, 1.28) | −74 [−275, +124] |
| 0.5 | 0.025 | E1 (1, 2.20) | −342 [−519, −173] | E1 (1, 1.56) | −232 [−380, −76] |
| 0.5 | 0.05 | E1 (1, 2.20) | −361 [−507, −211] | E1 (1, 1.56) | −113 [−253, +26] |
| 0.5 | 0.1 | E1 (1, 2.20) | −358 [−521, −204] | E1 (1, 1.56) | −205 [−371, −30] |
| 0.75 | 0 | m2 | −22 [−238, +207] | m1 | +60 [−217, +346] |
| 0.75 | 0.025 | E1 (2, 2.64) | +27 [−218, +277] | E2 (2) | **+443 [+195, +703]**, 15/20 |
| 0.75 | 0.05 | E1 (1, 2.64) | −48 [−243, +144] | m2 | **+390 [+191, +580]**, 16/20 |
| 0.75 | 0.1 | E1 (2, 2.64) | −288 [−471, −95] | m2 | **+191 [+59, +334]**, 15/20 |

- **With true counts (setting I), PPO plays the case-count rule.** It is identical to m1 in every run at 0.5 v_dom, λ = 0.025 and 0.1, and within 27 of the best m elsewhere at 0.5 v_dom. N and T add nothing to it: against the step 1 PPO it differs by −16 to +40 at 0.5 v_dom. None of the 64 trained networks (both settings) rotates a case-free community, whatever N (P(rotate) ≤ 0.03 for N up to 3). So it misses E1 at 0.5 v_dom (−326 to −361), and at 0.75 v_dom, λ = 0.1 (−288).
- **With detected counts (setting II), PPO beats every rule above at 0.75 v_dom** in 3 cells: +191 to +443, ahead in 15–16/20 worlds. At 0.5 v_dom it is behind E1 (−74 to −232).

**What PPO learned in setting II.** Its policy maps (figure (b) in step 4) show the opposite of E1: in 23 of 32 networks, the more neighbor cases, the *more* own cases a community needs before it rotates. A community with 1 detected case rotates when its neighbors are quiet, and waits when the virus is everywhere around it. Read off the maps, the bar is about O ≥ 0.5–0.7 + (1–1.3) · N.

### 3c. E3: the bar that rises with neighbor cases

We turned this into a rule. **E3: rotate if O ≥ m + c · N**, with m ∈ {0.5, 1, 1.5} and c ∈ {0.5, 0.75, 1, 1.25, 1.5} (15 rules; c = 0 would be the case-count rule). The grid came from the PPO maps only, before any E3 payoff was computed. E3 was then picked on validation and judged on evaluation like every other rule, in setting II and, as a separate test with its reading fixed beforehand, in setting I.

Note on order: we built E3 *after* seeing PPO beat the other rules on the setting II evaluation runs. The evaluation runs did not choose E3's form or its grid, but they did prompt the question. Setting I was not used to build it.

E3 at 0.75 v_dom, evaluation runs ("previous best" = the best of all the rules in 3a, picked on validation):

| Setting | λ | E3 pick (m, c) | Previous best | E3 − previous best | E3 − PPO | E3 − m1 | Rotating share (E3 / previous best) | Infected person-days (E3 / previous best) |
|---|---|---|---|---|---|---|---|---|
| I | 0 | (0.5, 0.75) | m2 | +377 [+141, +594], 16/20 | +399 [+100, +702] | +368 [+151, +587] | 0.118 / 0.127 | 420 / 451 |
| I | 0.025 | (0.5, 0.5) | E1 (2, 2.64) | +343 [+68, +611], 14/20 | +317 [+80, +535] | +550 [+298, +782] | 0.171 / 0.220 | 506 / 533 |
| I | 0.05 | (0.5, 1.5) | E1 (1, 2.64) | +396 [+146, +648], 16/20 | +444 [+264, +636] | +479 [+271, +680] | 0.100 / 0.382 | 577 / 600 |
| I | 0.1 | (0.5, 1.25) | E1 (2, 2.64) | +31 [−218, +293] | +319 [+143, +467] | +389 [+155, +597] | 0.131 / 0.289 | 686 / 690 |
| II | 0 | (0.5, 0.75) | m1 | +298 [+23, +566], 13/20 | +237 [+52, +411] | +298 [+23, +566] | 0.109 / 0.177 | 461 / 482 |
| II | 0.025 | (0.5, 0.75) | E2 (2) | +388 [+158, +631], 15/20 | −54 [−251, +128] | +231 [+1, +452] | 0.128 / 0.105 | 550 / 577 |
| II | 0.05 | (0.5, 0.5) | m2 | +299 [+109, +479], 15/20 | −91 [−271, +112] | +75 [−140, +292] | 0.182 / 0.080 | 632 / 656 |
| II | 0.1 | (1, 0.5) | m2 | +178 [+65, +293], 16/20 | −14 [−195, +154] | +149 [+16, +286] | 0.102 / 0.088 | 725 / 738 |

- **At 0.75 v_dom, E3 is the best rule in both settings.** It beats the previous best rule in 7 of 8 cells (+178 to +396, clearly above 0), and ties at setting I, λ = 0.1 (+31).
- **In setting II, E3 is as good as PPO where PPO beats the other rules** (λ = 0.025–0.1: −91 to −14, all intervals contain 0). There it recovers 77–93% of PPO's edge over the previous best rule with two numbers. At λ = 0 E3 is ahead of PPO (+237 [+52, +411]). **In setting I, E3 beats PPO by +317 to +444**, because there PPO never found it.
- **E3 has fewer infections.** It has fewer infected person-days than the previous best rule in all 8 cells. With true counts it rotates on 11–24 points fewer community-days than m1, and about 2/3 of its gain over m1 is fewer infections, 1/3 more contacts. (In setting II at λ > 0 it rotates a little more than the previous best rule, m2 or E2.) A possible reading, not tested: when the virus is everywhere, rotating one community protects it little, so E3 saves the Followers' trust for local outbreaks.
- **The gain does not rest on one grid point.** One fixed member, E3 (0.5, 1) = "rotate if O ≥ 0.5 + N", beats m1 by +398 to +544 in all four setting I cells at 0.75 v_dom (checked after the run; all intervals above 0).
- **At 0.5 v_dom E3 is below E1** in all 8 cells (−114 to −633): clearly with true counts, where it also loses to m1; with detected counts 3 of the 4 intervals contain 0. There the right use of N is E1's: rotate earlier, not later.
- The setting I picks sit at the edge of the grid (m = 0.5, and c = 0.5 or 1.5), so a wider grid might find a little more. We did not widen it: every added rule adds selection.

### 3d. Why the PPO misses the professor's rule with true counts

At 0.5 v_dom with true counts, E1 beats PPO by 326–361. We ran five checks in these 4 cells (16 trained networks each, the same training as PPO unless stated). "Keeps" = the final network still rotates some case-free community for N ≤ 3.5.

| Check | Question | Answer |
|---|---|---|
| Start PPO at E1 | Is it a search problem? | No. It keeps pre-emptive rotation in only 4 of 16 runs and drifts back to m1; the picked networks end 289–379 behind E1. |
| One community skips pre-emption, no learning | Does pre-emption pay the community itself? | Barely: 4–9 per run. 83–91% of the gain from its pre-emption goes to the other 7 communities. |
| Credit each community with the group payoff | Is the per-community reward the cause? | No: 0 of 16 keep; the group reward made the learner worse. |
| Longer credit window (λ_GAE 1.0) | Does the short window cut off the delayed benefit? | Partly: 8 of 16 keep. The picked networks tie E1 at λ = 0.05 and 0.1 (−99 [−204, +3], −57 [−170, +51]; +260 and +301 over m1, both intervals above 0) but stay behind at λ = 0 and 0.025 (−327, −285). |
| Warm up the critic first | Is an untrained critic the cause? | No: with a trained critic, E1 is favored by only 0.00–0.03 standard deviations of PPO's advantage; trained after the warm-up, 4 of 16 keep. |

**The reason.** The cost of a pre-emptive rotation is immediate and falls on the community that rotates: fewer contacts today and some trust spent. The benefit is small, comes later, and goes mostly to others: keeping the virus out of one community mainly keeps it from spreading to the other 7. That community gains only 4–9 per run, while one run's payoff varies by 2000–4000. PPO learns each community's decision from that community's own payoff, so it sees the cost but not the benefit, and settles on "no cases, no rotation" (m1). Crediting the group payoff counts the benefit, but also adds the noise of all 8 communities, so the signal is no clearer. It is like a vaccine: the shot hurts now, and the protection mostly goes to others.

- **What we found:** the cause (a small, mostly public benefit buried in noise), measured directly by the deviation check and the critic readout.
- **What we did not find:** a learner setting that recovers E1 in all 4 cells. Crediting the rest of the run (λ_GAE 1.0) recovers it in 2 of 4; a much larger training budget is untested.
- So with the same information, the simple rule beats the learner here. The learner was still useful as a search tool: in setting II it found E3.

### 3e. The best rule in each cell

Best rule of all families (always, first T, m, E1, E2, E3), picked on validation; evaluation runs:

| v / v_dom | λ | Best rule (I / II) | Setting I − pure Nash | Setting II − pure Nash | II − I | Share of the gain lost |
|---|---|---|---|---|---|---|
| 0.5 | 0 | E1 / E1 | +2001 [+1792, +2237] | +1339 [+1155, +1532] | −662 [−887, −462] | 33% |
| 0.5 | 0.025 | E1 / E1 | +2017 [+1824, +2220] | +1162 [+997, +1323] | −855 [−1047, −670] | 42% |
| 0.5 | 0.05 | E1 / E3 | +1928 [+1722, +2122] | +923 [+742, +1112] | −1005 [−1200, −821] | 52% |
| 0.5 | 0.1 | E1 / E1 | +1502 [+1321, +1687] | +750 [+581, +915] | −751 [−893, −602] | 50% |
| 0.75 | 0 | E3 / E3 | +2794 [+2520, +3072] | +2194 [+1924, +2474] | −600 [−849, −351] | 21% |
| 0.75 | 0.025 | E3 / E3 | +2531 [+2288, +2766] | +1883 [+1709, +2052] | −648 [−922, −377] | 26% |
| 0.75 | 0.05 | E3 / E3 | +2239 [+2077, +2402] | +1400 [+1258, +1544] | −839 [−1046, −637] | 37% |
| 0.75 | 0.1 | E3 / E3 | +1722 [+1514, +1917] | +1130 [+977, +1284] | −592 [−810, −397] | 34% |

All gains over pure Nash are ahead in 20/20 worlds.

- **The best rule uses N in every cell**, in the direction that depends on v: E1 (rotate earlier) at 0.5 v_dom, E3 (wait while the virus is everywhere) at 0.75 v_dom.
- **Detection costs the best rule 21–52% of its gain.** At 0.5 v_dom, λ = 0.05 in setting II, validation picked E3 where E1 was better on evaluation (−114 [−252, +38]); the table reports the pick.

<details>
<summary>Reproduce step 3</summary>

```bash
# 3a: the rules batch of step 2 (E1 and E2 are in it), then
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py --signal

# 3b: PPO with O, N, T, 32 networks per setting, then one evaluation per cell (code: the copy saved with the data)
P=reinforcement_learning/data/rl_community/ppo_step3_sig
for det in "" "--detect-prob 0.5 --detect-delay 2"; do for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do for s in 0 1 2 3; do echo "train --v $v --intro-rate $lam --seed-id $s --lr 0.003 $det"; done; done; done; done | caffeinate -i xargs -P 11 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_sig/community_ppo_frozen.py "$@" --flip-prob 0.01 --entropy-coef 0 --gae-lambda 0.8 --batch 60 --updates 333 --signal --tag ent0b60sig --output-dir reinforcement_learning/data/rl_community/ppo_step3_sig' _ 2>&1 | tee $P/log_round12_ppo_step3_sig.txt
for det in "" "--detect-prob 0.5 --detect-delay 2"; do for v in 0.0475 0.07125; do for lam in 0 0.025 0.05 0.1; do echo "evaluate --v $v --intro-rate $lam $det"; done; done; done | caffeinate -i xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_sig/community_ppo_frozen.py "$@" --flip-prob 0.01 --tag ent0b60sig --output-dir reinforcement_learning/data/rl_community/ppo_step3_sig' _ 2>&1 | tee -a $P/log_round12_ppo_step3_sig.txt

# 3c: E3. Setting II, validation (scratch runner) and evaluation (repo rule, --e3-rules); setting I, validation and evaluation (scratch runners)
E=reinforcement_learning/data/rl_community/e3_diag
xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_validation.py "$@"' _ < $E/jobs.txt
caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py --split eval --flip-prob 0.01 --detect-prob 0.5 --detect-delay 2 --e3-rules "$@"' _ < $E/jobs_eval.txt
caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_validation_I.py "$@"' _ < $E/jobs_I.txt
caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_eval_I.py "$@"' _ < $E/jobs_eval_I.txt

# Every table of 3a-3c and 3e (rows checked: complete, E3 and PPO rows paired with the rule rows)
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_round12.py step3
# The readings fixed before each E3 run, and the post-hoc fixed-member check
PYTHONPATH=.:game:network_sis .venv/bin/python $E/e3_eval_readings.py
PYTHONPATH=.:game:network_sis .venv/bin/python $E/e3_eval_readings_I.py
PYTHONPATH=.:game:network_sis .venv/bin/python $E/e3_eval_grid_I.py
```

3d: each check has its own folder in `reinforcement_learning/data/rl_community/` with the code, the command, the reading fixed before the run, and the result in `NOTES.md`. The E1 start check and the one-community deviation are in `ppo_step3_e1/` (with `diag_deviation/`), the group reward in `ppo_step3_group/`, the credit window in `ppo_step3_gae/`, and the critic warm-up in `ppo_step3_warmup/` and `ppo_step3_wu/`. Readings: `readings_*.txt` in each folder.

Checks:
- The E3 batches reproduce the saved rows they share (pure Nash, m1, m2) run for run (0 of 24,000 rows differ in setting II, 0 of 64,000 in setting I); the repo E3 rule equals the scratch runner's on the same runs; c = 0 reproduces m1 / m2.
- Every E3 and PPO evaluation file pairs with the saved rule rows run for run (pure Nash rows identical).
- The E1 start check, the credit-window test and the critic warm-up were re-checked from their raw files by an independent script (`verify_main_session*.py` in their folders).

</details>

## Step 4: figures

![Gain over pure Nash](../figures/round12/fig_round12_gain_over_nash.png)

**Figure (a).** Group payoff minus pure Nash over 120 days, evaluation runs, for each family's member picked on validation, with 95% intervals over worlds. (a) Setting I, true counts. (b) Setting II, half of the cases detected, 2 days late. Families: always rotate, the best T, the best m (case-count rule), the best E1/E2 (own or neighbor cases; trend), the best E3 (rotate if O ≥ m + c · N), and PPO with O, N, T. The dashed line is pure Nash. Always rotate and the best T do not read cases, so they are the same in both panels.

- **The ranking of Report 11 holds in both settings.** Always rotate and the best T stay between −130 and +900 over pure Nash. The case-count rule adds +1100 to +2400 with true counts and +600 to +1900 with detected counts.
- **The neighbor-aware rules add more on top, in the direction that depends on v.** The validation pick of all rules is E1 in 7 of 8 cells at 0.5 v_dom and E3 in all 8 at 0.75 v_dom (step 3e). With detected counts at 0.5 v_dom, E1's lead over the case-count rule is small (+29 to +107).
- **PPO sits on the case-count rule with true counts**, and with detected counts it is level with E3 at 0.75 v_dom for λ > 0 (at λ = 0 E3 is ahead).
- **Setting II lowers every case-reading rule by a fifth to a half of its gain** (step 2 and 3e). The PPO at 0.75 v_dom loses less (13–18%), which is how it draws level with E3 there.

![Minus the best case-count rule](../figures/round12/fig_round12_minus_best_m.png)

**Figure (a′).** The same, as best E1/E2, best E3 and PPO minus the best case-count rule, so the differences between the top families are visible. The numbers are the "− best m" columns of step 3.

![Policy map with neighbor cases](../figures/round12/fig_round12_policy_map.png)

**Figure (b).** When the PPO rotates a community, against its neighbor pressure N (horizontal) and its own cases O (vertical), at follow rate 0.7 and trend 0, λ = 0.1. (a) Setting I and (b) setting II at 0.75 v_dom; (c) setting I and (d) setting II at 0.5 v_dom.
- Shade: the picked network's P(rotate). Green: its P = 0.5 boundary. Purple dashed: the best E1 rule of the cell; pink dash-dot: the best E3 rule (both picked on validation).
- Hatched: states met on < 0.1% of the evaluation community-days. The network is barely trained there.

- **No panel rotates before the first case.** P(rotate) is 0.00 at O = 0 for every N in all four panels, so PPO never plays E1's pre-emptive part (step 3d).
- **With detected counts (b, d), the bar rises with N.** In (b), 1 detected case rotates when N is near 0 (P = 0.96) but not at N = 0.5 (P = 0.07); 2 cases rotate up to N ≈ 1, 3 cases up to N ≈ 2. The PPO boundary climbs like E3's staircase. Its decisions differ from the E3 pick's on 4.2% of the evaluation community-days in (b) and 5.7% in (d), against 7.1% and 11.6% for the E1 pick.
- **With true counts (a, c), PPO is the case-count rule.** In (c) it decides as m1 on every community-day. In (a) it rotates at 1 case until N ≈ 3.6, so it misses E3's raised bar: it differs from the E3 pick on 20.3% of community-days.
- The follow rate and the trend are fixed in this slice. The trend is 0 on 83–88% of community-days.

<details>
<summary>Reproduce step 4</summary>

```bash
# Which (O, N) states the picked step 3 PPO meets on the evaluation runs (4 panels, about 3 minutes each)
for det in I II; do for v in 0.0475 0.07125; do echo "--v $v --intro-rate 0.1 --setting $det"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_ppo_visits.py "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/ppo_step3_sig/log_visits.txt
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round12_summary.py | tee figures/round13/fig_summary_log.txt
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round12_policy_map.py | tee figures/round13/fig_policy_map_log.txt
```

- Since Round 13 these two scripts draw the figures without in-figure text, into `figures/round13/` (captions in `figures/round13/README.md`); their logs equal the Round 12 logs line for line. The figures and logs as sent are kept in `figures/round12/` (scripts at git 2010043).

- The replay stops unless every run reproduces its saved evaluation row; all 4 × 1,000 runs did.
- Both figure scripts check the rows before plotting (complete worlds and runs, E3 and PPO rows paired with the rule rows) and print the plotted numbers. Figure (a)'s table equals the tables of step 3.
- The rule boundaries in figure (b) are computed by the repo rule class, not redrawn by hand.

</details>

## Limits

- **N is close to a network-wide signal.** Every pair of communities is linked (7.2 contact edges on average), so "rotate before the virus arrives" is only weakly tested here. A ring-like network of communities, where the virus must pass through neighbors, would test it directly. That changes the model, so we did not do it.
- **One detection model.** Setting II uses p = 0.5 and a 2-day delay together; we did not split the loss into missed cases and delay.
- **E3 was built after seeing PPO's setting II evaluation result** (step 3c). Its grid came from PPO's maps and it was judged on evaluation runs like every rule, but the setting I picks sit at the edge of the grid.
- **The PPO misses E1 with true counts.** We found the cause; a longer credit window (λ_GAE 1.0) is a partial fix (it ties E1 in 2 of 4 cells), and a much larger training budget is untested.
- **At 0.75 v_dom, m1 and m2 differ by about 200**, less than step 1's test can resolve, so the test cannot tell them apart there.
- Only ε = 0.01, one network size (8 × 25) and 120 days were run. The professor's other idea, a cap on how many communities rotate per day, was not run.
