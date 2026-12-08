# Report 13 — The learner check, E3 on two new networks, the discovery figure, and why E3 waits
1. Check that each community's decision is trained on the payoff of all 200 people, add a small entropy bonus, and start PPO at E1. If it leaves E1, the problem is the objective; if it stays, the problem is exploration.
2. Test E3 on a second network with a different number of communities and different link densities between them, to show that the rule is not specific to this network.
3. One discovery figure: the PPO policy map, the E3 boundary drawn from it, and E3's gain over the best earlier rule in each cell.
4. A short figure or table on why E3 waits: how much one rotation lowers the community's later infections at low and at high neighbor pressure.

<!-- Main results: written last, after steps 2-4. -->

## Setup

Same model, behavior and evaluation as Report 12:
- 200 people in 8 communities of 25 (the *8×25 network*); 10 infected on day 0. Step 2 adds two networks of 10 communities of 20; they are described there.
- β = 0.04, γ = 0.2, L_day = 10, c = 0.05.
- v = 0.5 and 0.75 v_dom (0.0475 and 0.07125); λ = 0, 0.025, 0.05, 0.1 outside cases per day; type flips ε = 0.01; 120 days. 2 values of v × 4 of λ give 8 *cells*.
- Each morning a policy chooses which communities rotate that day. "Never rotate" is pure Nash, run for run.
- What the planner sees, per community: its own cases O, its neighbor pressure N (its members' expected contacts with infected people in other communities), and the 2-day trend of O. Setting I: true counts. Setting II: half of the cases detected, 2 days late.
- Rules:
  - *m1*, *m2*: rotate a community while O ≥ 1 (≥ 2);
  - *E1* (the professor's rule): rotate if O ≥ m or N ≥ n\*;
  - *E3* (the raised bar): rotate if O ≥ m + c·N.
- **Evaluation.** Every choice (a rule's parameters, the best rule of a cell, the PPO network and whether it plays greedily or samples) is made on **validation** runs (20 training worlds × 25 runs). The choices are then scored on the **evaluation** runs (20 other worlds × 50 runs). All policies share the same random numbers in each run, so differences are paired. Intervals are 95% over worlds (10,000 bootstrap draws); "k/20" counts the worlds in which the first policy is ahead.

## Step 1: does PPO keep pre-emption when it starts there?

**The question.**
- In Report 12, with true counts at 0.5 v_dom, E1 beat the case-count rule m1 by +299 to +359 in all 4 cells. PPO with the same information almost never rotated a community before its first case (P(rotate) ≤ 0.03 on case-free days for N up to 3), and ended at m1.
- The professor's two suspects:
  - (a) each community's decision is trained on that community's own payoff, so the benefit of pre-emption to the other communities is invisible;
  - (b) without an entropy bonus, PPO never tries rotating on case-free days.
- His test: train on the payoff of all 200 people, add a small entropy bonus, and start PPO at E1.

**Runs.**
- The learner is Report 12's PPO with O, N and the trend (setting I), unchanged except for the start and the bonus.
- **E1 start:** the network starts at the cell's E1 rule (m = 1, n\* = 2.20).
  - Its greedy play is exactly E1.
  - P(rotate) is about 0.88 where E1 rotates and about 0.12 elsewhere, as in Report 12's start checks.
- **Entropy bonus 0.003**, constant over training.
  - In Report 12's pilots, 0.01 kept the policy too random: coin-flip rotations used up the Followers' trust.
  - With 0.003 it still learned the case-count rule.
- **Two rewards:**
  - *own*: each community's decision is credited with that community's payoff from that day on, as in Report 12;
  - *group*: each decision is credited with the payoff of all 200 people, divided by 8.
- **Cells and seeds:** 4 cells (setting I, 0.5 v_dom, λ = 0 to 0.1) × 4 seeds = 16 trained networks per reward, 333 updates × 60 runs each.
- The same two rewards from the E1 start **without** the bonus were already run in Round 12 (Report 12, 3d). They are the comparison.

**The test, fixed before the run.**
- A network *keeps* pre-emption if its final greedy map still rotates a case-free community (O = 0) somewhere on the map: N up to 3.5, any follow rate from 0.45 to 0.95, trend 0.
- Reading, per reward:
  - keeps in ≥ 12 of 16 → exploration was the problem;
  - keeps in ≤ 4 of 16 → PPO leaves E1 even from E1: the objective is the problem;
  - 5 to 11 → partial.
- Our plan added neutral-start arms with the bonus, to run only if an arm kept E1 in ≥ 8 of 16. None did, so they were not run.

**How many networks keep pre-emption.**

| Reward | Bonus 0.003 (Round 13) | No bonus (Round 12) | Where the kept networks rotate a case-free community | Reading |
|---|---|---|---|---|
| own | 7 of 16 | 4 of 16 | from N = 2.5 in 2 networks, from 3.0 in 1, only at 3.5 in 4 | partial |
| group | 1 of 16 | 0 of 16 | from N = 3.0 | PPO leaves E1: the objective |

- **The group reward leaves E1 in 15 of 16 runs.** By the professor's own reading, the problem is the objective, not exploration.
- **The group reward keeps pre-emption less often than the own reward, not more:**
  - 1 of 16 against 7 of 16 with the bonus (Fisher's exact test, p = 0.037);
  - 1 of 32 against 11 of 32 over both bonus levels (p = 0.003).
- **The bonus has no detectable effect:** 7 against 4 of 16 (p = 0.46), and 1 against 0 (p = 1.00).
- **The bonus did act.** Over the last 20 updates, policy entropy was 0.018–0.104 (own) and 0.014–0.127 (group), against 0.007–0.067 and 0.007–0.063 without it.
- **Exploration was not missing in any arm.** At the start, P(rotate) was 0.88 for a case-free community at high N, so every network rotated in those states early in training. Most then dropped it.
- **Even the kept networks mostly move away from E1.**
  - E1 rotates from N = 2.20. Only 2 of the 7 own-reward keeps rotate from N = 2.5.
  - 4 rotate only at N = 3.5, the edge of the map.
  - So most kept networks pre-empt only far above E1's threshold.

**PPO on the evaluation runs.** In each cell, the network and its play mode are picked on validation among the 4 seeds.

| λ | Reward | Picked network | PPO − E1 rule | PPO − m1 | PPO − same reward without the bonus | Rotating share (PPO / E1 / m1) |
|---|---|---|---|---|---|---|
| 0 | own | seed 1, sampled | −277 [−413, −142], 3/20 | +21 [−100, +148], 11/20 | +102 [−24, +224], 13/20 | 0.111 / 0.131 / 0.121 |
| 0 | group | seed 3, greedy | −274 [−435, −134], 5/20 | +24 [−92, +146], 12/20 | +256 [+135, +377], 16/20 | 0.124 / 0.131 / 0.121 |
| 0.025 | own | seed 2, greedy | −319 [−486, −152], 6/20 | +23 [−12, +68], 11/20 | +38 [−124, +205], 10/20 | 0.170 / 0.186 / 0.170 |
| 0.025 | group | seed 2, greedy | −310 [−544, −93], 5/20 | +33 [−110, +176], 12/20 | +143 [−2, +296], 12/20 | 0.158 / 0.186 / 0.170 |
| 0.05 | own | seed 0, sampled | −226 [−351, −101], 5/20 | +133 [+9, +271], 11/20 | +110 [−16, +263], 13/20 | 0.214 / 0.231 / 0.208 |
| 0.05 | group | seed 0, greedy | −359 [−527, −196], 5/20 | −0 [−142, +143], 9/20 | +94 [+24, +165], 12/20 | 0.185 / 0.231 / 0.208 |
| 0.1 | own | seed 2, greedy | −240 [−414, −69], 7/20 | +118 [+33, +207], 17/20 | +49 [−57, +163], 10/20 | 0.275 / 0.307 / 0.270 |
| 0.1 | group | seed 1, greedy | −329 [−493, −178], 3/20 | +29 [−77, +138], 11/20 | −10 [−89, +67], 11/20 | 0.254 / 0.307 / 0.270 |

- **Every pick is below E1, by 226–359.** All 8 intervals lie below 0.
- **Every pick plays about like m1.**
  - Its gap to m1 is −0 to +133. The interval is above 0 only in two own-reward cells (+133, +118).
  - It rotates about as often as m1 and less than E1.
- **The bonus helps the group-reward picks a little:** +256 and +94 over the picks without it, intervals above 0. It never brings them up to E1.

**Why PPO cannot keep pre-emption.**

What one community's pre-emption is worth, measured without learning (Round 12's check, Report 12 3d). One community at a time skips its pre-emptive rotations: it rotates only when O ≥ 1, while the other 7 play E1. Each run is paired with the all-E1 run that uses the same random numbers. The table gives the mean over the 8 communities, on the validation worlds (20 × 50 runs), with world-bootstrap intervals.

| λ | Worth to the community itself, per run | Worth to the other 7, per run | Share that goes to the others | Pre-emptive rotation days per community, per run | Signal / noise per run, own payoff | Signal / noise per run, group payoff |
|---|---|---|---|---|---|---|
| 0 | +6.1 [−0.4, +12.2] | +52.0 [+25.8, +76.5] | 89% | 2.6 | 0.025 | 0.044 |
| 0.025 | +9.3 [+1.7, +17.5] | +57.8 [+12.7, +106.5] | 86% | 3.5 | 0.035 | 0.052 |
| 0.05 | +4.2 [−2.9, +11.1] | +42.7 [−0.4, +83.4] | 91% | 4.3 | 0.016 | 0.037 |
| 0.1 | +5.5 [−1.0, +11.8] | +26.2 [−11.6, +66.9] | 83% | 5.7 | 0.019 | 0.026 |

"Signal / noise per run" = the mean paired change divided by its standard deviation over runs. That standard deviation is 246–287 for the community's own payoff and 1,199–1,308 for the group payoff.

- **Pre-emption works like insurance, and it pays mostly for others.**
  - The cost comes at once and falls on the community that rotates: fewer contacts that day, and some trust.
  - The benefit is infections that do not happen later. 83–91% of it goes to the other 7 communities.
  - A community pre-empts on only 3–6 days of 120.
- **With its own payoff, a community barely sees the benefit.**
  - The benefit to itself is 4–9 per run, 0.016–0.035 of the run-to-run noise, even in this paired check. PPO's training runs are not paired: there one community's 120-day payoff varies with a standard deviation of 450–540 (the all-E1 runs of the same check).
  - Report 12 found the same inside the learner: a trained critic favored E1 by only 0.00–0.03 standard deviations of PPO's advantage.
  - So the own reward gives E1 almost no support. What then moves the networks to "no cases, no rotation" was not measured.
  - One candidate is the short credit window. Crediting the whole rest of the run (λ_GAE = 1.0) kept pre-emption in 8 of 16 runs and tied E1 in 2 of the 4 cells (Report 12).
- **The group reward counts the benefit to others, yet it kept pre-emption less often. The check above does not explain this.**
  - In the check, the group payoff shows pre-emption's value 1.4–2.3 times more clearly per run than the own payoff. The signal grows 6–11 times, the noise 4–5 times.
  - But the check holds the other 7 communities fixed at E1. In training, all 8 communities draw their actions at once. So each community's group return also moves with the other 7 communities' random choices and their outbreaks. With one shared score, the learner may not be able to tell which community's choice caused the result: a credit-assignment problem.
  - This is our reading, not a measurement.
- **So the problem is not exploration.** With either reward, the benefit of pre-emption is small against the run-to-run noise, and most of it goes to other communities. Neither fix tried here lets this learner keep it.

**Conclusion of step 1.**
1. Neither of the professor's two fixes keeps pre-emption. Started at E1 with an entropy bonus, PPO still drops it, and the group reward drops it more often. By his test, the problem is the objective, not exploration.
2. What PPO finds is unchanged: the case-count rule (Report 12) and, on the 8×25 network, the raised bar (step 2). It does not keep pre-emption, whose benefit to the deciding community is small and mostly goes to others.
3. For the paper: in this model a planner can recommend pre-emption (E1), but this learner neither finds nor keeps it by trial and error. This is shown for this PPO and this budget (333 updates × 60 runs), not in general.
4. Not run: a difference reward, i.e. the group payoff minus the group payoff had this community not rotated, from paired runs with the same random numbers. It would keep the benefit to others and remove the other communities' noise. Round 12's λ_GAE = 1.0 run was a partial fix.

<details>
<summary>Reproduce step 1</summary>

```bash
# 32 training runs (own and group reward, E1 start, entropy 0.003; about 3 h 40 at 11 in parallel), then 8 evaluations.
# The code is the frozen copy saved with the data (community_ppo_group.py, and frozen/ = every module it imports).
nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_r13_step1/run_chain_p11.sh > reinforcement_learning/data/rl_community/ppo_r13_step1/log_r13_step1_p11.txt 2>&1 &

# Every number of this step: keep counts, map rows, entropy, evaluation table (about 10 s)
PYTHONPATH=reinforcement_learning/data/rl_community/ppo_r13_step1/frozen .venv/bin/python reinforcement_learning/data/rl_community/ppo_r13_step1/r13_readings.py > reinforcement_learning/data/rl_community/ppo_r13_step1/readings_r13.txt

# Re-check from the raw files with separate code (keep counts from the saved maps, evaluation gaps)
PYTHONPATH=. .venv/bin/python reinforcement_learning/data/rl_community/ppo_r13_step1/verify_main_session.py
```

The job lists are `jobs_train.txt` and `jobs_eval.txt`. Each training line is, for example, `--v 0.0475 --intro-rate 0 --start-rule e1_m1_n2.20 --tag ent003b60sige1 --seed-id 0 --reward own`. The shared flags are `--flip-prob 0.01 --lr 0.003 --entropy-coef 0.003 --gae-lambda 0.8 --batch 60 --updates 333 --signal`. The runs without the bonus are Round 12's, in `ppo_step3_e1/` (own) and `ppo_step3_group/` (group).

The table under "Why" is Round 12's deviation check, in `ppo_step3_e1/diag_deviation/`:
- the runs are `dev_v04750_lam*_m1_n2.20_p100_lag0_w*.csv`, one row per run and deviating community, with -1 = all E1;
- worth and shares are in `summary_deviation.md`, with the sign flipped: "worth" = minus the change when the community skips;
- signal / noise is in `snr_deviation.md`, made by `e1_deviation_snr.py`;
- the main session recomputed every entry from the run files with separate code (2026-12-08), and all are equal;
- the unpaired spread (450–540) is the standard deviation of one community's payoff over the all-E1 rows (deviator -1) of the same files, computed by the main session.

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_e1/diag_deviation/e1_deviation_snr.py reinforcement_learning/data/rl_community/ppo_step3_e1/diag_deviation
```

Output in `reinforcement_learning/data/rl_community/ppo_r13_step1/` (tags `ent003b60sige1` = own, `ent003b60sige1grp` = group):
- `community_ppo_v04750_lamXXXX_eps010_<tag>_lr0.003_seed{0..3}{.npz,_curve.csv,_val.csv}`: the trained networks (with their greedy maps), training curves and validation scores;
- `community_ppo_eval_v04750_lamXXXX_eps010_<tag>_d120.csv`: the picked network on the evaluation runs, one row per run;
- `readings_r13.txt`: every number above; `NOTES.md`: the run log.

Checks:
- Without the bonus, the frozen code reproduces the first two updates of Round 12's saved training curves, own and group reward, as text.
- Its evaluation code rewrites Round 12's saved evaluation files byte for byte.
- The readings script, pointed at Round 12's runs, gives Round 12's keep counts, 4/16 and 0/16.
- A separate script recomputes the keep counts from the saved maps and every evaluation gap from the raw files. Means are equal; intervals differ by at most 5 (bootstrap draws).

</details>

## Step 2: E3 on two new networks

**The result first.**
- E3 does not replicate. On both new networks its gain over the best earlier rule is gone: its interval is above 0 in 1 of the 8 cells at 0.75 v_dom on each network, where the test fixed before the run needed 5.
- The case-count rule holds on all three networks.
- Pre-emption (E1) holds on the new network whose communities mix evenly, and not on the ring.
- PPO on the ring plays about like m1, and its maps show no new rule.

### The two networks

- Both have 10 communities of 20 people (200 people, as before). Both keep the mean degree of the 8×25 network: about 6 links inside the community and 2 outside, per person. Inside a community, two people are linked with probability 6/19.
- **Ring.** The communities sit on a ring. The link probability between two people in different communities falls by a factor 0.3 per step around the ring, so most outside links go to the two neighboring communities.
- **Uniform.** The same 10 communities of 20, but every pair of communities is linked equally.
  - We added it after the ring result. The ring changes two things at once: the number and size of the communities, and where the outside links go. The uniform network keeps the first change and undoes the second.
  - Each uniform world shares with the ring world of the same number its initial infected, its inside links and its random streams. Only the outside links differ.

| Network | Communities × people | Expected links between two communities | E1's n\* grid, setting I | E1's n\* grid, setting II | Infected person-days under pure Nash |
|---|---|---|---|---|---|
| 8×25 | 8 × 25 | 7.1 for every pair | 1.44 / 2.20 / 2.64 / 3.48 | 0.80 / 1.28 / 1.56 / 2.20 | 615 |
| Ring | 10 × 20 | 14.1 to each neighbor, then 4.2 / 1.3 / 0.4 / 0.1 at ring distance 2 / 3 / 4 / 5 | 0.80 / 1.85 / 2.65 / 4.30 | 0.50 / 1.20 / 1.70 / 2.80 | 602 |
| Uniform | 10 × 20 | 4.4 for every pair | 1.10 / 1.75 / 2.15 / 2.85 | 0.60 / 1.00 / 1.20 / 1.70 | 601 |

- On the ring, the two neighboring communities carry 70% of a community's outside links.
- **Same epidemic size.** Under pure Nash the three networks have 601–615 infected person-days (0.75 v_dom, λ = 0).
- **Unchanged:** the model, the 8 cells, both settings, the rule families, E3's 15 rules (m ∈ {0.5, 1, 1.5}, c ∈ {0.5, 0.75, 1, 1.25, 1.5}) and the validation and evaluation worlds.
- **E1's grid** uses Report 12's definition: the 75th / 90th / 95th / 99th percentile of N on case-free community-days. It was measured on each network before any rule was scored.

**The test, fixed before each batch.**
- In each setting and cell:
  - the best earlier rule is picked on validation among always rotate, pure Nash, the first T days, m, E1 and E2;
  - the E3 pick is the best of the 15 E3 rules on validation;
  - on the evaluation runs we compute E3 pick − best earlier rule, with a world-paired interval.
- Over the 8 cells at 0.75 v_dom (settings I and II):
  - E3 **holds** if the interval is above 0 in ≥ 5 cells and below 0 in none;
  - it **fails** if it is above 0 in ≤ 2;
  - otherwise it is partial.
- On 8×25, Round 12 gave 7 above and none below.
- The uniform network's reading was fixed before its batch, with this meaning: if E3 holds there, the ring's local links caused the ring result; if it fails, the number and size of communities did.

### E3 against the best earlier rule

E3 pick − best earlier rule at 0.75 v_dom, on the evaluation runs:

| Setting | λ | 8×25 (Report 12) | Ring | Uniform |
|---|---|---|---|---|
| I | 0 | +377 [+141, +594] | +208 [−41, +462] | −394 [−686, −75] |
| I | 0.025 | +343 [+68, +611] | +89 [−133, +340] | +186 [−134, +527] |
| I | 0.05 | +396 [+146, +648] | +347 [+101, +567] | +71 [−204, +351] |
| I | 0.1 | +31 [−218, +293] | +4 [−240, +243] | +263 [+92, +454] |
| II | 0 | +298 [+23, +566] | −124 [−357, +116] | −24 [−266, +205] |
| II | 0.025 | +388 [+158, +631] | −254 [−517, +8] | −4 [−222, +215] |
| II | 0.05 | +299 [+109, +479] | −137 [−350, +65] | +3 [−172, +176] |
| II | 0.1 | +178 [+65, +293] | −44 [−220, +126] | +151 [−36, +344] |
| Intervals above / covering / below 0 | | 7 / 1 / 0 | 1 / 7 / 0 | 1 / 6 / 1 |
| Reading | | holds | **fails** | **fails** |

- **E3 fails on both new networks.** By the uniform network's fixed reading, the cause is the number and size of the communities, not the ring's local links. The two 10×20 networks differ from 8×25 in community size (20 instead of 25), in number (10 instead of 8), and in links per community pair (4.4 instead of 7.1 on the uniform network). These three changes are not separated.
- **The E3 picks sit in the same place on all three networks:** m = 0.5 in 31 of the 32 cells of the new networks, with c from 0.5 to 1.5. The form of the rule carries over; its gain does not.
- **The best earlier rule** at 0.75 v_dom is m in all 8 ring cells. On the uniform network it is E1 in all 4 setting I cells and m in 3 of the 4 setting II cells.
- **At 0.5 v_dom E3 is below the best earlier rule on every network,** as on 8×25: the interval is below 0 in 3 of 8 cells on the ring and 4 of 8 on the uniform network (8×25: 5 of 8).

**Does any E3 rule beat m1?** The test above judges the rule picked on validation. To see whether good E3 rules exist at all, we compared each of the 15 E3 rules with m1 at 0.75 v_dom. Each rule's gap is averaged over the 4 cells of a setting, with a world bootstrap interval. This is not a valid pick, because it looks at the evaluation runs; it only asks whether good rules exist.

| Setting | | 8×25 | Ring | Uniform |
|---|---|---|---|---|
| I | E3 rules above / below m1 (of 15) | 10 / 0 | 0 / 6 | 3 / 3 |
| I | best E3 rule − m1 | m 0.5, c 0.5: +467 [+298, +627] | m 0.5, c 1.25: +89 [−79, +292] | m 0.5, c 0.5: +359 [+196, +523] |
| II | E3 rules above / below m1 (of 15) | 2 / 5 | 0 / 11 | 0 / 7 |
| II | best E3 rule − m1 | m 0.5, c 0.75: +246 [+79, +414] | m 0.5, c 0.5: −35 [−175, +93] | m 0.5, c 0.75: +116 [−35, +266] |

- **With true counts, the uniform network lies between the other two.**
  - Its m = 0.5 rules gain +120 to +359 over m1 (8×25: +391 to +467), and 3 of them have intervals above 0.
  - The validation pick missed them. At λ = 0 it picked m = 1, c = 1.25: +339 over m1 on validation, −292 on evaluation.
  - With 20 worlds per split, gains below about 200 cannot be pinned down by a pick.
- **With detected counts, no E3 rule beats m1 on either new network.** This is the setting in which E3 was found on 8×25.
- **On the ring, no E3 rule beats m1 in either setting.**

**How E3 differs from m1.** E3 pick vs m1 at 0.75 v_dom, means over the evaluation runs (λ = 0 / 0.025 / 0.05 / 0.1, or the range over λ):

| Network | Setting | E3 − m1, payoff | Rotating share, m1 → E3 | E3 − m1, infected person-days | Followers on day 120, m1 → E3 |
|---|---|---|---|---|---|
| 8×25 | I | +368 / +550 / +479 / +389 | 0.23–0.38 → 0.10–0.17 | −27 / −37 / −31 / −25 | 0.18–0.34 → 0.33–0.41 |
| 8×25 | II | +298 / +231 / +75 / +149 | 0.18–0.26 → 0.10–0.18 | −21 / −17 / −6 / −8 | 0.23–0.36 → 0.30–0.40 |
| Ring | I | +33 / +89 / +116 / +4 | 0.17–0.29 → 0.07–0.10 | +1 / −4 / −7 / −1 | 0.26–0.40 → 0.40–0.46 |
| Ring | II | −124 / −254 / −137 / −44 | 0.13–0.21 → 0.08–0.12 | +10 / +19 / +12 / +2 | 0.30–0.41 → 0.38–0.46 |
| Uniform | I | −292 / +188 / +201 / +239 | 0.18–0.30 → 0.06–0.12 | +22 / −14 / −12 / −16 | 0.23–0.38 → 0.37–0.47 |
| Uniform | II | −24 / −4 / +3 / +56 | 0.14–0.21 → 0.12–0.16 | +2 / −0 / −1 / −3 | 0.27–0.38 → 0.32–0.40 |

- **On 8×25, E3's gain comes from three things at once:** it rotates less than m1 (often half as much), keeps more Followers, and has fewer infections in every cell.
- **On the ring, the first two remain, but the infection saving is gone:** about 0 with true counts, and 2–19 more infected person-days with detected counts. Step 4 measures why.
- **On the uniform network,** with true counts E3 saves 12–16 person-days in 3 of 4 cells (8×25: 25–37). With detected counts the picks behave almost like m1.

### What the neighbor signal adds before the first case

Best E1 − best m at 0.5 v_dom, on the evaluation runs (each family's member picked on validation):

| Setting | λ | 8×25 (Report 12) | Ring | Uniform |
|---|---|---|---|---|
| I | 0 | +299 [+175, +427] | +82 [+19, +146] | +371 [+239, +506] |
| I | 0.025 | +342 [+173, +519] | +40 [−32, +108] | +540 [+390, +690] |
| I | 0.05 | +359 [+207, +508] | +37 [−39, +119] | +347 [+218, +455] |
| I | 0.1 | +358 [+204, +521] | +18 [−50, +89] | +438 [+336, +542] |
| II | 0 | +97 [−97, +294] | −51 [−250, +132] | +5 [−124, +132] |
| II | 0.025 | +29 [−86, +137] | −6 [−61, +48] | −3 [−99, +92] |
| II | 0.05 | +96 [−38, +241] | −43 [−114, +25] | +90 [+18, +161] |
| II | 0.1 | +107 [+6, +211] | +22 [−41, +87] | +3 [−87, +102] |

- **With true counts, pre-emption pays on 8×25 and on the uniform network (4 of 4 cells each), not on the ring (1 of 4).**
  - On the ring the picked E1 uses n\* = 4.30, the top of its grid, so it pre-empts least.
  - The ring and the uniform network differ only in where the outside links go. So local links are what remove pre-emption. Why was not measured.
- **With detected counts, pre-emption adds little on any network:** an interval above 0 in 1 of 4 cells on 8×25 and on the uniform network, and in none on the ring.

### What holds: the case-count rule

Best m rule − pure Nash, on the evaluation runs (range over λ):

| Setting, v | 8×25 (Report 12) | Ring | Uniform |
|---|---|---|---|
| I, 0.5 v_dom | +1144 to +1702 | +1278 to +1627 | +1363 to +1709 |
| I, 0.75 v_dom | +1507 to +2417 | +1704 to +2514 | +1767 to +2647 |
| II, 0.5 v_dom | +644 to +1242 | +829 to +1303 | +823 to +1192 |
| II, 0.75 v_dom | +952 to +1896 | +1322 to +2211 | +1311 to +2130 |

- **Every one of the 48 intervals lies above 0.** On the new networks the best m rule is ahead of pure Nash in 20 of 20 worlds in all 32 cells.
- **The gain is about the same on all three networks,** a little larger on the 10×20 ones.

### PPO on the ring

- **Why it was run.** In Report 12, PPO with detected counts beat the best rule then known in 3 cells at 0.75 v_dom, and its maps led to E3. This asks whether PPO finds such a rule on another network.
- **Learner.** Report 12's PPO with O, N and the trend: neutral start, no entropy bonus, 4 seeds per cell. It was trained in all 16 cells (8 cells × 2 settings), and the network and play mode were picked on validation.
- **The test, fixed before the run.** At 0.75 v_dom, PPO *beats* the ring's best rule in a cell if:
  - the interval of PPO − best rule lies above 0, and
  - PPO − m1 is above 0 in mean.

  The best rule is picked on validation among all rules, E3 included. The second condition stops a PPO that only equals m1 from "beating" a validation pick that falls below m1.
- **Reading.** ≥ 3 of 8 cells → PPO finds more on the ring; ≤ 1 → nothing beyond the simple rules.
- **Why the ring's best rule is E3, although E3 fails.** On validation the E3 pick is ahead of the best earlier rule (m) in all 8 cells, by +167 to +668. On the evaluation runs that gap is −254 to +347, the failure shown above. The best of 15 rules on 20 validation worlds carries luck.

| Setting | λ | Best rule, E3 included | PPO − it | Best rule without E3 | PPO − it | PPO − m1 |
|---|---|---|---|---|---|---|
| I | 0 | E3 (0.5, 1.25) | +59 [−145, +278] | m2 | +267 [+52, +504] | +92 [−116, +302] |
| I | 0.025 | E3 (0.5, 1.25) | −151 [−325, +21] | m1 | −61 [−306, +178] | −61 [−305, +172] |
| I | 0.05 | E3 (0.5, 1.25) | −66 [−274, +139] | m2 | +281 [+30, +532] | +51 [−129, +237] |
| I | 0.1 | E3 (0.5, 1.5) | −69 [−297, +175] | m1 | −66 [−230, +84] | −66 [−236, +82] |
| II | 0 | E3 (0.5, 1) | +72 [−211, +347] | m1 | −52 [−293, +219] | −52 [−290, +211] |
| II | 0.025 | E3 (0.5, 1.5) | +206 [−42, +415] | m1 | −49 [−280, +183] | −49 [−293, +176] |
| II | 0.05 | E3 (0.5, 1.5) | +47 [−118, +231] | m1 | −90 [−243, +53] | −90 [−241, +52] |
| II | 0.1 | E3 (0.5, 1) | +15 [−176, +214] | m1 | −29 [−165, +96] | −29 [−165, +99] |

- **By the test fixed before the run, PPO beats the ring's best rule in 0 of 8 cells: nothing beyond the simple rules.** All 8 intervals cover 0.
- **This count alone does not separate the two networks.** Report 12's 3 cells were counted against the best rule without E3, because E3 did not exist yet. Counted both ways (cells where PPO's interval lies above 0, of 8):

  | Best rule PPO is compared with | 8×25 (Report 12) | Ring |
  |---|---|---|
  | Without E3 (Report 12's test) | 3, all with detected counts | 2, both with true counts |
  | With E3 (the ring's fixed test) | 0 | 0 |

  Without E3, the ring gives 2 cells, which the fixed thresholds would read as partial.
- **What separates them is how far PPO gets past m1, and its maps.**
  - On 8×25, in the 3 cells PPO led the best earlier rule by +191 to +443 and m1 by +163 to +285 (intervals covering 0). Its maps showed the bar rising with N in 23 of 32 networks, and E3, read off them, held on the evaluation runs.
  - On the ring, the 2 cells are those where validation picked m2, which falls below m1 on the evaluation runs. PPO there plays about like m1: +92 and +51 over it, intervals covering 0. Against m1, all 8 intervals cover 0 (−90 to +92).
  - Its maps show the bar rising with N in 0 of 32 networks with true counts and 10 of 32 with detected counts (8×25: 2 and 23). There is no new rule to read off.
- **At 0.5 v_dom it does not pre-empt.** No network rotates a case-free community, and PPO's interval lies below 0 against the best rule or m1 in 5 of 8 cells, as on 8×25 (step 1).

**Conclusion of step 2.**
1. E3 is specific to the 8×25 network. It fails the test fixed before the run on both 10×20 networks.
2. By the control network's fixed reading, the number and size of communities caused this, not the ring's local links. Which of community size, number of communities, and links per pair matters was not separated.
3. The rule-by-rule check grades the failure:
   - with true counts on the uniform network, some E3 rules still gain over m1, but the validation pick does not find them;
   - with detected counts, no E3 rule gains on either new network;
   - on the ring, no E3 rule gains in either setting.
4. Pre-emption needs outside links that are spread out: it holds on 8×25 and on the uniform network, not on the ring.
5. The case-count rule gains about as much over pure Nash on all three networks. Of the rules tested, it is the robust result.
6. PPO on the ring finds nothing beyond the simple rules by the test fixed before the run (0 of 8 cells). It plays about like m1, and its maps show no new rule. Counted like Report 12 (best rule without E3), it gives 2 cells, both against a validation pick below m1.

<details>
<summary>Reproduce step 2</summary>

```bash
# Network check, E1's n* grid on each new network (measured before any rule payoff; settings I and II)
for net in ring10 uniform10; do for s in I II; do PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e1_neighbor_quantiles.py --network $net --setting $s; done; done

# Rules on the ring and on the uniform network: 640 validation + 640 evaluation jobs each, frozen code saved with the data
# (about 7-7.5 hours each at 11 in parallel; 'after' waits for the previous chain)
nohup caffeinate -i sh reinforcement_learning/data/rl_community/ring10/run_chain_ring10.sh after 11 > reinforcement_learning/data/rl_community/ring10/log_r13_ring10.txt 2>&1 &
nohup caffeinate -i sh reinforcement_learning/data/rl_community/uniform10/run_chain_uniform10.sh after 11 > reinforcement_learning/data/rl_community/uniform10/log_r13_uniform10.txt 2>&1 &

# PPO on the ring: 64 training runs + 16 evaluations (about 7.5 hours at 11 in parallel)
nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_ring10/run_chain_ppo_ring10.sh 11 > reinforcement_learning/data/rl_community/ppo_ring10/log_r13_ppo_ring10.txt 2>&1 &

# Readings fixed before each batch, and the three-network table (pre-emption, E3 vs m1 behaviour, epidemic size)
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ring10/ring10_readings.py > reinforcement_learning/data/rl_community/ring10/readings_ring10.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/uniform10_readings.py > reinforcement_learning/data/rl_community/uniform10/readings_uniform10.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/three_networks.py > reinforcement_learning/data/rl_community/uniform10/three_networks.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_ring10/ppo_ring10_readings.py > reinforcement_learning/data/rl_community/ppo_ring10/readings_ppo_ring10.txt

# Checks after the readings (saved data only): every E3 rule against m1, and the m rule's gain over pure Nash with intervals
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/main_session_e3_family_three_nets.py
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/main_session_m_gain_three_nets.py
# PPO on the ring against the best rule with and without E3; E3 pick - best earlier rule on validation and eval
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_ring10/main_session_comparators.py > reinforcement_learning/data/rl_community/ppo_ring10/main_session_comparators.txt

# Re-checks of the readings from the raw files with separate code
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ring10/verify_main_session.py
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/verify_main_session.py
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_ring10/verify_main_session.py
```

Output:
- In `reinforcement_learning/data/rl_community/ring10/` and `uniform10/`:
  - `community_rules_<net>_<split>_vXXXXX_lamXXXX_eps010_wXX_d120[_p050_lag2]_{signal,e3}.csv`: one row per run and rule, with a `network` column;
  - `e1_neighbor_signal_<net>_set{I,II}.npz`: N on case-free community-days, used for the n\* grid.
- In `ppo_ring10/`: the trained networks, their curves and validation scores, and `community_ppo_eval_..._ring10[_p050_lag2]_d120.csv`.
- Each folder has a `NOTES.md` with the run log, the gates and the fixed reading.

Checks:
- **Network code.** With the new code, the 8×25 network equals the saved Round 12 worlds, and the rules runner reproduces saved Round 12 rows (runs 0–1, every column, both settings). On the new networks the link counts per person and per community pair match the design. For the uniform network, 200 sampled graphs give 60.0 links inside each community and 4.40–4.54 per community pair at every ring distance.
- **Batches.** Every batch is complete: 20 worlds × 25 or 50 runs in every cell. The E3 files pair with the rule files run for run. "Never rotate" equals pure Nash in every run.
- **PPO.** With the network option, the PPO code reproduces Round 12's first 3 training updates on 8×25, every column. A fixed m1 network reproduces the ring's m1 rows run for run, in both settings.
- **Re-checks.**
  - The readings (E3 against the best earlier rule on both networks; PPO on the ring) were recomputed from the raw files by separate code in another session. Means are equal; intervals differ by at most 14 (bootstrap draws).
  - The behaviour and pre-emption tables were computed by two scripts written in different sessions, and they agree.
  - The rule-by-rule table and the m-rule gains come from one script each, on the saved data.
  - In the PPO table, the columns "Best rule, E3 included" and "PPO − m1" are the fixed reading's; the column "Best rule without E3" and the validation gaps come from `main_session_comparators.py`, which also recomputes the first column (same means, intervals within 12, bootstrap draws).
  - The 8×25 columns are Report 12's published values. The 8×25 count with E3 included uses Report 12's E3 − PPO with its sign flipped, since E3 is the best rule of all families in all 8 cells at 0.75 v_dom (Report 12, 3e).

</details>

## Step 3: the discovery figure

![Discovery figure](../figures/round13/fig_discovery.png)

**Figure.** How PPO led to E3, and what E3 gains, on the 8×25 network.
- **(a)** The PPO policy map in the cell where PPO beat every earlier rule and where E3 was read off:
  - the cell: setting II (half of the cases detected, reported 2 days late), v = 0.75 v_dom, λ = 0.1, ε = 0.01;
  - the slice: follow rate 0.7, trend 0;
  - the axes: O is the community's own cases and N its neighbor cases, both as the planner sees them, so detected cases.
- What (a) shows:
  - Shade: P(rotate) of the network picked on validation (seed 2 of the cell's 4 training seeds, sampled play).
  - Green solid: that network's P = 0.5 boundary.
  - Green dotted: the P = 0.5 boundaries of the other three seeds trained in the same cell.
  - Pink dash-dot: the E3 rule picked on validation in this cell, rotate if O ≥ 1 + 0.5·N.
  - Hatched: states met on < 0.1% of the evaluation community-days, where the networks are barely trained.
- **(b)** E3 minus the best earlier rule: group payoff over 120 days on the evaluation runs (20 worlds × 50 runs), with 95% world-paired bootstrap intervals, in all 16 cells.
  - Filled: setting I (true case counts). Open: setting II.
  - Top axis: v = 0.5 and 0.75 v_dom. Bottom axis: the outside introduction rate λ.
  - Best earlier rule: in each cell, the validation pick among always rotate, pure Nash, rotate for the first T days, m, E1 and E2.
  - E3: the validation pick among its 15 rules.
- **Build order.**
  - E3's form came from the setting II PPO maps of Round 12, after PPO had beaten the earlier rules on the setting II evaluation runs.
  - The 15-rule grid was fixed from the maps before any E3 payoff was computed.
  - Every E3 member was picked on validation runs only.
  - Setting I was not used to build E3.

**What the figure shows.**
- **In (a), all 4 seeds trained in the cell need more own cases to rotate as N grows.** The picked network rotates at O ≥ 1 when N = 0, and needs O ≥ 4 at N = 3. The E3 pick matches it up to N = 1 and lies below it beyond (O ≥ 3 at N = 3). On the evaluation runs, the picked network and the E3 pick decide differently on 4.2% of community-days.
- **In (b), E3 is above the best earlier rule in 7 of 8 cells at 0.75 v_dom** (the eighth covers 0), and below it in 5 of 8 cells at 0.5 v_dom. There the useful way to use N is E1's: rotate earlier, not later.
- **The figure shows 8×25 only.** On the two 10×20 networks E3 does not replicate, and PPO on the ring shows no such map (step 2).

<details>
<summary>Reproduce step 3</summary>

```bash
# The figure and its log (every plotted number); reads saved data only
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round13_discovery.py | tee figures/round13/fig_discovery_log.txt
```

Output: `figures/round13/fig_discovery.png`, the log `figures/round13/fig_discovery_log.txt`, and the caption in `figures/round13/README.md`.

Checks (in the script):
- The 8 cells at 0.75 v_dom of (b) equal Report 12's table 3c: picks, means and intervals.
- Every cell is complete (20 × 25 validation and 20 × 50 evaluation runs), and the E3 files pair with the rule files run for run.
- The picked network in (a) is Round 12's, and it differs from the E3 pick on 4.16% of community-days (Report 12: 4.2%).

</details>

## Step 4: why E3 waits

**The measurement.**
- In a run of the cell's E3 pick, take a day d and a community k that shows 1–2 cases that morning. In one arm k rotates on day d, in the other it waits. Everything else is the same: the same random numbers, and E3 for every other community and for k from day d + 1 on.
- 5,859–9,534 such states per cell on 8×25, from the 20 validation worlds × 25 runs. Each state is drawn without looking past day d.
- Cells: 0.75 v_dom (where E3 wins), settings I and II, λ = 0.1 and 0. The states are split into terciles of N, with cut points fixed before any forced run.
- **The reading, fixed before the run:** k's infected person-days saved over the next 14 days, low N minus high N, world-paired. "The benefit falls with N" if its interval lies above 0.

### 4a. Why E3 waits on 8×25

One extra rotation: k's infected person-days saved over 14 days, by neighbor pressure (world-paired intervals):

| Setting | λ | High N means | Saved, low N | Saved, high N | Low − high | k's contacts cut, low → high N |
|---|---|---|---|---|---|---|
| I | 0.1 | N > 2.00 | +0.43 [+0.26, +0.59] | +0.06 [−0.09, +0.19] | **+0.37 [+0.14, +0.61]** | 22 → 7 |
| I | 0 | N > 1.96 | +0.62 [+0.37, +0.90] | −0.05 [−0.27, +0.16] | **+0.67 [+0.30, +1.06]** | 17 → 7 |
| II | 0.1 | N > 0.96 | +0.50 [+0.35, +0.65] | +0.32 [+0.16, +0.49] | +0.18 [−0.05, +0.42] | 20 → 19 |
| II | 0 | N > 0.96 | +0.47 [+0.28, +0.66] | +0.32 [+0.12, +0.53] | +0.15 [−0.11, +0.42] | 10 → 18 |

- **With true counts, a rotation at high N saves about 0.** At high N about half of k's members already stay home, so the rotation cuts only 7 of their contacts over 14 days (17–22 at low N). Waiting there costs almost nothing.
  - Why they are home: when k waits, its members get the pure-Nash recommendation, which responds to the infected share of the whole network. On 8×25 every community pair is linked, so high N mostly means the virus is everywhere. At the high-N states where E3 waits, k's members attend at 0.54–0.56 (a check after the reading).
- **With detected counts, the drop has the same direction but is not significant.** Here "high N" (N > 0.96) is low in true terms. E3 was found in this setting, so the mechanism is shown for true counts, and only in part for detected counts.

### 4b. On the two new networks

Setting I (true counts), the same measurement with each network's own E3 pick and terciles:

| Network | λ | Saved, low N | Saved, high N | Saved at N above 8×25's high cut point | k's contacts cut at high N |
|---|---|---|---|---|---|
| 8×25 | 0.1 | +0.43 [+0.26, +0.59] | +0.06 [−0.09, +0.19] | (the same states) | 7 |
| 8×25 | 0 | +0.62 [+0.37, +0.90] | −0.05 [−0.27, +0.16] | (the same states) | 7 |
| Ring | 0.1 | +0.38 [+0.21, +0.55] | **+0.39 [+0.20, +0.59]** | **+0.36 [+0.17, +0.56]** | 15 |
| Ring | 0 | +0.67 [+0.50, +0.82] | **+0.37 [+0.16, +0.56]** | **+0.38 [+0.16, +0.60]** | 15 |
| Uniform | 0.1 | +0.56 [+0.38, +0.73] | +0.09 [−0.07, +0.26] | +0.02 [−0.20, +0.24] | 9 |
| Uniform | 0 | +0.55 [+0.39, +0.73] | **+0.31 [+0.11, +0.52]** | +0.13 [−0.11, +0.39] | 4 |

- **On the ring, a rotation at high N still saves about 0.4 person-days,** also at the N levels of 8×25. Waiting there gives up real protection, which fits E3's failure on the ring.
- **On the uniform network, at the N levels of 8×25, it saves about 0, as on 8×25.** So this measurement does not explain E3's failure there.

<details>
<summary>Reproduce step 4</summary>

```bash
# 8x25: states (past-only draw), N terciles, then the paired forced runs; 80 + 80 jobs, about 25 minutes at 4 in parallel
nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_v2/run_chain_e3_why_v2.sh 4 >> reinforcement_learning/data/rl_community/e3_why_v2/log_e3_why_v2.txt 2>&1 &
# The two 10x20 networks, the same method; 160 + 160 jobs, about 50 minutes at 4 in parallel
nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_net/run_chain_e3_why_net.sh 4 >> reinforcement_learning/data/rl_community/e3_why_net/log_e3_why_net.txt 2>&1 &

# Readings fixed before each run
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_v2/readings_v2.py | tee reinforcement_learning/data/rl_community/e3_why_v2/readings_e3_why_v2.txt
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/readings_net.py | tee reinforcement_learning/data/rl_community/e3_why_net/readings_e3_why_net.txt

# Check after the reading: attendance and infected shares at the states where E3 waits
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/diag_wait_arm.py | tee reinforcement_learning/data/rl_community/e3_why_net/diag_wait_arm.txt

# Re-checks from the raw files with separate code
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_v2/verify_main_session.py
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/verify_main_session.py > reinforcement_learning/data/rl_community/e3_why_net/verify_main_session.txt
```

Output: in `reinforcement_learning/data/rl_community/e3_why_v2/` (8×25) and `e3_why_net/ring10/`, `e3_why_net/uniform10/`:
- `states_v07125_lamXXXX_set{I,II}_wXX.csv`: the drawn states, one row per (run, day, community);
- `effects_..._wXX.csv`: the same rows with the rotate − wait effects (k's infections, the others' infections, contacts, Followers and group payoff over 14 days and to day 120, and the exact day-d infections);
- `n_cut_points.csv`: the N terciles, written once before any forced run.

Other measures in the same files (8×25 unless named):
- **Day d itself.** The expected new infections in k on day d fall with N in all 4 cells (low − high +0.033 to +0.085, every interval above 0).
- **To day 120,** the low − high intervals all cover 0. After a toggle, every later pure-Nash draw is reshuffled, so over this window the intervals are about 8 times wider than over 14 days.
- **Group payoff over the 14 days.** With true counts, a rotation raises it by +6.8 and +8.3 at low N (intervals above 0), and by +3.1 and +1.4 at high N (intervals covering 0).
- **Ring − 8×25 at high N, paired by world** (setting I, λ = 0.1 / 0): k saved +0.33 [+0.15, +0.52] / +0.42 [+0.11, +0.75].
- **The wait arm on the new networks** (check after the reading). At the high-N states where E3 waits, k's members attend at 0.70–0.74 on the ring and 0.55–0.57 on the uniform network (8×25: 0.54–0.56), and 3.9–4.1% of the ring is infected (8×25 and uniform: 4.5–4.6%). Our reading: on the ring, high N means an outbreak in a neighboring community while the rest of the network is quieter, so pure Nash keeps fewer of k's members home.
- **With detected counts,** a rotation at high N saves 0.26–0.55 person-days on every network, 8×25 included, so that setting does not separate the networks.
- **Not explained.** In the middle tercile on 8×25, an extra rotation raises the other communities' 14-day infections in 3 of 4 cells (−0.36 to −0.40 person-days saved; interval below 0 in 2).

Checks:
- **Gates in the runs.** Every base run equals the saved E3 rows of the same seed. In every forced run, only k's decision on day d changes, and every morning up to day d is equal in the two arms. The module hashes did not change during the runs.
- **Re-checks.** From the raw files with separate code (pandas and numpy only):
  - the effects rows equal the states rows, every state has 1–2 cases and day ≤ 106, and the base E3 decision equals O ≥ m + c·N in every state;
  - on the 10×20 networks the base rule is the validation pick over the 15 E3 rules;
  - the N terciles equal the saved cut points;
  - every mean of the readings is equal, and the intervals differ by at most 0.02 (bootstrap draws).
- **The attendance check** comes from one script. Its states per tercile equal the readings' states.
- **History.** The first version of step 4 drew its states using the base run's future, which can bias the estimate. An inverse-probability reanalysis of that run gave the same direction (low − high +0.59, +0.62, +0.47, +0.27). The past-only run above replaces it.

</details>
