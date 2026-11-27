# Report 9 — Pure Nash benchmark, planning for self-deciders, and Figure 5

**Communication log:** Reply to the Report 8 results email (pasted 2026-11-26, not yet in the PDF). Next steps: (1) check the v values on the 200-person network and the identical rotation follower shares; (2) add a pure Nash benchmark without RL, under V1 and V3; (3) under V3, let the recommender use past behavior to guess who is a Self-decider, repair the draw into an equilibrium among the likely Followers with the others' likely actions taken as given, and see whether this closes the gap at high v; (4) draft Figure 5.

## Main results

**Step 1, v checks.** v enters the payoffs people compare: imitation compares realized daily payoffs, which include +v per active contact. On 10 people the rotation follower paths at 0.25 and 0.5 v_dom are identical run by run, because (i) no action changes for v ≤ 0.5 v_dom and (ii) imitation uses only the sign of a payoff difference, and that sign is the same for every v > 0 in this range. They differ from v = 0 in 41% of runs, where attenders with different contact counts tie. On 200 people every 0.75 v_dom run used v = 0.07125; the 0.135 in the Round 8 email was a typo in the email.

**Step 2, pure Nash benchmark.** A recommender that draws a fair-coin profile each day and repairs it into a pure Nash equilibrium, with no learning, does as well as RL at every v under V1 and V3. RL − random pure Nash ranges from −7 to +9 and every interval contains 0 except V3 at v = 0 (−4 [−8, −1]). So the gain over no recommendation and rotation comes from sending a pure equilibrium, not from the learned lottery.

**Step 3, planning for self-deciders (V3).** Labeling people from past behavior, fixing likely self-deciders at their predicted actions and repairing among the rest does not close the gap. It equals random pure Nash at every v (all intervals contain 0), and at 0.75 v_dom rotation even is still ahead by 71 [52, 92] (as specified) and 66 [43, 88] (labels expire after one day). The labels are accurate (91–97% of fixed person-days are true self-deciders when labels expire after one day), and infections are unchanged (99 person-days against 86 under rotation even). Misidentifying self-deciders is therefore not why rotation wins.

**Step 4, Figure 5.** Drafted below: RL minus each comparison under V1 and V3 with world intervals, and the Follower share over time under V3.

**Exploration (not requested; kept apart from steps 1–4).** Rotation wins at high v under V3 because it cuts contact early, while Followers still obey and prevalence is highest, and the equilibrium recommenders cannot do this: they never ask anyone to act against their interest, and the one-day objective prices a new case at L/γ without its onward cases. A recommender that drops both limits (after the equilibrium repair it keeps switching people while that raises the group's one-day payoff, with the price of a new case doubled, κ = 2) beats rotation even by 40 [27, 54] at 0.75 v_dom and by 43 [24, 61] at 0.5 v_dom. Like rotation, it uses up the Followers: their share is near 0 by day 6.

## Inputs

Same network, worlds and runs as Report 8: 200 people in 8 communities of 25, 20 worlds from `np.random.SeedSequence(2026).spawn(20)`, 50 paired runs per world, 14 days, 10 people infected on day 0, β = 0.04, γ = 0.2, infection cost 10 per person-day, home cost 0.05. v = 0, 0.02375, 0.0475, 0.07125 (0 to 0.75 of v_dom = 0.095 at the initial prevalence 0.05). RL is the Report 8 repaired RL with belief (b1); its V1 tables are replayed (`--table-from`), not retrained. Rotation uses the last-same-phase belief. Intervals are 95% over worlds: runs are averaged within each world, then worlds are resampled (`paired_world_mean_ci`, seed 4040, 10,000 draws). "k/20" is the number of worlds in which the first policy is ahead.

Each new policy draws from its own random stream, appended to the run's `SeedSequence(seed).spawn(...)`, so every other row equals the Round 8 run of the same seed. Checked: all 40,000 shared rows (V1 and V3) are identical to the Report 8 files.

## Step 1: v checks

The imitation step compares `realized_daily_payoffs`: −10 if infected, −0.05 if at home, +v × (attending neighbors) if attending. So v enters what people compare.

Ten-person rotation, V3, follower share (Report 8 runs, 2,000 per initial case):

| v / v_dom | Day 7 | Day 14 | Runs with the same path as v = 0 |
|---|---:|---:|---:|
| 0 | 0.3860 | 0.2091 | 100% |
| 0.25 | 0.3912 | 0.2139 | 59% |
| 0.5 | 0.3912 | 0.2139 | 59% |
| 0.75 | 0.3614 | 0.1926 | 38% |

- 0.25 and 0.5 v_dom give the same path in every run, under all three policies (daily CE: 0.4684 on day 14 at both). Two facts make this exact. No action changes for v ≤ 0.5 v_dom (Report 8). And imitation copies a neighbor only if that neighbor earned strictly more, so only the sign of a payoff difference matters. For any v > 0 that sign is fixed: an uninfected attender (+vk) beats anyone at home (−0.05); an infected attender (−10 + vk) beats an infected person at home (−10.05); two attenders compare by the sign of v(k₁ − k₂).
- v = 0 differs because two attenders with different contact counts then tie, so neither copies the other. The paths agree to two decimals (0.21 on day 14) but differ in 41% of runs.
- 200 people: every row at 0.75 v_dom has v = 0.07125 (5,000 V1 and 5,000 V3 rows in the Report 8 files).

## Step 2: pure Nash benchmark without RL

**Random pure Nash.** Each day: draw a profile in which each person is told A with probability 0.5, then repair it into a pure Nash equilibrium of today's game at today's prevalence (`best_response_repair`, the repair the RL uses). It is sent the same way as RL: same belief (b1), same behavior, same worlds and SIS draws. There is no table and no learning.

V1:

| v / v_dom | Follow: RL / random pure Nash | RL − random pure Nash | Random pure Nash − no rec | Random pure Nash − rotation whole | Random pure Nash − rotation random | Random pure Nash − rotation even |
|---|---|---:|---:|---:|---:|---:|
| 0 | 0.89 / 0.88 | +1 [−3, 5], 13/20 | +419 [395, 443], 20/20 | +142 [131, 151], 20/20 | +316 [291, 342], 20/20 | +321 [299, 343], 20/20 |
| 0.25 | 0.86 / 0.86 | −2 [−10, 7], 10/20 | +275 [251, 300], 20/20 | +95 [82, 107], 20/20 | +206 [184, 230], 20/20 | +206 [185, 228], 20/20 |
| 0.5 | 0.84 / 0.85 | −7 [−16, 2], 8/20 | +171 [151, 192], 20/20 | +94 [69, 118], 18/20 | +98 [79, 117], 20/20 | +100 [76, 124], 19/20 |
| 0.75 | 0.85 / 0.85 | +9 [−7, 21], 14/20 | +51 [34, 68], 18/20 | +55 [38, 72], 18/20 | +22 [7, 36], 15/20 | +16 [5, 28], 16/20 |

V3:

| v / v_dom | Follow: RL / random pure Nash | RL − random pure Nash | Random pure Nash − no rec | Random pure Nash − rotation whole | Random pure Nash − rotation random | Random pure Nash − rotation even |
|---|---|---:|---:|---:|---:|---:|
| 0 | 0.86 / 0.86 | −4 [−8, −1], 6/20 | +409 [386, 433], 20/20 | +204 [189, 220], 20/20 | +78 [68, 88], 20/20 | +64 [58, 70], 20/20 |
| 0.25 | 0.87 / 0.87 | −3 [−10, 4], 8/20 | +270 [249, 293], 20/20 | +150 [135, 165], 20/20 | +68 [57, 79], 20/20 | +54 [45, 63], 20/20 |
| 0.5 | 0.90 / 0.90 | −7 [−14, 1], 9/20 | +167 [147, 187], 20/20 | +93 [75, 111], 20/20 | +23 [−1, 46], 13/20 | +1 [−15, 17], 10/20 |
| 0.75 | 0.93 / 0.93 | +5 [−8, 17], 10/20 | +57 [43, 71], 19/20 | −17 [−38, 4], 7/20 | −56 [−78, −35], 3/20 | −67 [−85, −50], 1/20 |

- The learned lottery adds nothing measurable. Follow rates and infections are the same (for example V1 at v = 0: 41.2 and 41.3 infected person-days).
- The one interval that excludes 0, V3 at v = 0, favors the benchmark by 4.
- Random pure Nash reproduces the whole Report 8 pattern on its own, including the loss to rotation random and even at 0.75 v_dom under V3.
- In a 10-person exploration in Round 8, trivial tables (a fixed share told A, then repaired) also scored the same as the trained table. So in the paper the 200-person recommender can be described as a pure Nash (equilibrium-repaired) recommender; the RL table only chooses where the repair starts.

<details>
<summary>Reproduce the step 2 runs</summary>

```bash
# 160 jobs (V1 and V3 x 4 v x 20 worlds), each replays the saved Report 8 V1 table
for b in v1 v3; do for v in 0 0.02375 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--behavior $b --v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done; done | xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --rl-belief b1 --mechanism repaired --random-ne --output-dir reinforcement_learning/data/rl_community "$@"' _
```

Output: `rl_community_{v1,v3}_repaired_b1_vXXXXX_wXX_from_v1_repaired_b1_vXXXXX_wXX_with_random_ne.csv`. The tables in this report are computed by the script at the end.

</details>

## Step 3: planning for self-deciders (V3)

**Design.** Choices agreed with Le Minh before any run (2026-11-26):

- *What the recommender sees.* Each person's signal and actual action on past days, and the self-decider rule. It predicts what each person would do today as a self-decider (`predicted_self`: the no-recommendation rule on yesterday's actual actions at today's prevalence), exactly the rule true self-deciders use. This is more than RL sees (day and prevalence only), and it makes the prediction of a self-decider's action exact, so the step is a favorable test.
- *Who is a likely self-decider.* A day tests a person only if their signal differs from `predicted_self`; on other days both types do the same thing. After a test the person is labeled Follower if they did what the signal said, Self-decider otherwise. Untested people are unknown and treated like Followers.
- *Repair.* Draw a fair-coin profile, set each likely self-decider's signal to their predicted action, and repair the rest into a pure Nash equilibrium with those actions held fixed (`best_response_repair` with only Followers and unknown people allowed to switch).
- *Label expiry.* Imitation changes types every day, and a fixed person is never tested again (their signal equals their predicted action). So, besides the version as specified (labels never expire), three versions let an S label lapse 1, 2 or 3 days after the test that set it. The expiries were chosen before any run, and all four are reported.

Payoff differences (95% world intervals, k/20 = worlds ahead):

| v / v_dom | Version | − random pure Nash | − rotation even | Share of person-days fixed | True S among fixed | Infected person-days |
|---|---|---:|---:|---:|---:|---:|
| 0 | as specified | 0 [−6, 5], 10/20 | +63 [56, 71], 20/20 | 0.40 | 0.84 | 42.1 |
| | expiry 1 day | +1 [−4, 5], 12/20 | +65 [58, 72], 20/20 | 0.11 | 0.97 | 41.9 |
| | expiry 2 days | +2 [−2, 7], 11/20 | +66 [59, 73], 20/20 | 0.17 | 0.94 | 41.8 |
| | expiry 3 days | +0 [−5, 6], 10/20 | +64 [57, 71], 20/20 | 0.22 | 0.92 | 42.0 |
| 0.25 | as specified | −4 [−11, 4], 7/20 | +51 [38, 63], 19/20 | 0.46 | 0.79 | 53.4 |
| | expiry 1 day | +5 [−2, 12], 10/20 | +59 [48, 70], 20/20 | 0.11 | 0.95 | 52.9 |
| | expiry 2 days | +4 [−3, 11], 13/20 | +59 [46, 70], 19/20 | 0.17 | 0.92 | 52.8 |
| | expiry 3 days | +1 [−6, 9], 11/20 | +56 [45, 67], 20/20 | 0.22 | 0.90 | 52.9 |
| 0.5 | as specified | −11 [−22, 1], 7/20 | −10 [−28, 8], 9/20 | 0.47 | 0.70 | 73.0 |
| | expiry 1 day | 0 [−11, 9], 10/20 | +1 [−14, 15], 9/20 | 0.09 | 0.94 | 72.1 |
| | expiry 2 days | −3 [−14, 8], 8/20 | −2 [−19, 14], 9/20 | 0.15 | 0.89 | 72.3 |
| | expiry 3 days | −5 [−18, 8], 9/20 | −4 [−21, 13], 11/20 | 0.20 | 0.85 | 72.3 |
| 0.75 | as specified | −4 [−14, 6], 7/20 | −71 [−92, −52], 1/20 | 0.41 | 0.59 | 99.8 |
| | expiry 1 day | +1 [−10, 12], 11/20 | −66 [−88, −43], 2/20 | 0.06 | 0.91 | 99.3 |
| | expiry 2 days | +1 [−10, 11], 11/20 | −66 [−87, −45], 2/20 | 0.11 | 0.82 | 99.2 |
| | expiry 3 days | +2 [−11, 14], 11/20 | −65 [−86, −44], 1/20 | 0.15 | 0.76 | 99.2 |

Rotation even has 48.1, 51.9, 63.2 and 86.0 infected person-days at the four v; random pure Nash has 42.0, 53.3, 72.5 and 99.4.

- No version differs from random pure Nash at any v: every interval contains 0.
- Labels that never expire go stale. At 0.75 v_dom 41% of person-days are fixed, and only 59% of those are true self-deciders, because imitation turns many of them into Followers after the label is set. With a one-day expiry, 91–97% of fixed person-days are true self-deciders, yet the payoff does not move.
- Infections do not move either (99 person-days at 0.75 v_dom against 86 under rotation even).
- So at high v the gap to rotation is not caused by the recommender failing to know who will ignore it.

<details>
<summary>Reproduce the step 3 runs</summary>

```bash
# 80 jobs (V3 x 4 v x 20 worlds); each file also has the random_ne row
for v in 0 0.02375 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done | xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --rl-belief b1 --mechanism repaired --random-ne --follower-ne --output-dir reinforcement_learning/data/rl_community "$@"' _
```

Output: `rl_community_v3_..._with_random_ne_with_follower_ne.csv`, rows `follower_ne`, `follower_ne_m1`, `_m2`, `_m3`, with columns `label_coverage`, `label_accuracy`, `fixed_share`, `fixed_accuracy`.

</details>

## Step 4: Figure 5

![Figure 5](../figures/outline/fig5_community_comparison.png)

**Figure 5.** The 200-person community network. 8 communities of 25 people, 20 random worlds, 50 paired runs per world, 14 days, 10 people infected on day 0, β = 0.04, γ = 0.2, L = 10, c = 0.05. v is shown as a share of v_dom = 0.095, the contact value at which attending pays for everyone at the initial prevalence 0.05. RL is the Nash-repaired lottery with the b1 belief, trained under V1. Random pure Nash draws a fair-coin profile each day and repairs it into a pure Nash equilibrium (no learning). Rotation follows a fixed two-group schedule (whole, random or even split); people use the last-same-phase belief. (a) V1, people follow only when it pays. (b) V3, Followers take their signal and Self-deciders use the no-recommendation rule; everyone imitates a better-paid neighbor each day (Follower share 0.5 on day 0). Points are RL minus each comparison in group payoff over 14 days; bars are 95% intervals from resampling worlds (runs averaged within each world first). (c) V3, share of Followers on days 0 to 14 under rotation even and RL, at v / v_dom = 0 and 0.75; bands are 95% world intervals. Random pure Nash stays within 0.006 of RL on every day at every v (not drawn). At v / v_dom = 0.25 and 0.5 (not drawn) the Follower share on day 14 is 0.39 and 0.12 under rotation even, 0.35 and 0.47 under RL.

- Panels (a) and (b) are the Report 8 tables plus the random pure Nash contrast of step 2.
- Panel (c): under rotation even the Follower share rises to about 0.9 at v = 0 and falls to 0.03 by day 14 at 0.75 v_dom. Under RL it stays near 0.5 at every v.

<details>
<summary>Reproduce Figure 5</summary>

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig5_community_comparison.py
```

Reads the step 2 files only and prints every plotted number and the caption. Checked against an independent pandas computation: the 40 plotted means agree to 1e-13, and the day-14 Follower shares equal the `final_mean_willingness` column.

</details>

## Exploration: why rotation wins at high v under V3

Not requested; reported separately from steps 1–4. Two limits are shared by every recommender in steps 2 and 3: it sends only pure equilibria, so it never asks anyone to act against their own interest, and it judges a day by the one-day objective, which prices a new case at L/γ = 50, its own sick days only. Rotation has neither limit: it tells half of each community to stay home whatever that costs them, and Followers obey. The tests below remove the limits one at a time, starting from the step-3 recommender, all under V3 on the same runs (ninth random stream).

- **Group repair (κ = 1).** After the equilibrium repair, keep switching any person whose switch raises the group's one-day payoff (the daily CE objective) until no single switch helps. The result is usually not an equilibrium; it relies on Followers obeying. Run with S labels (expiry 1 day) and with no labels.
- **Price of a case (κ > 1).** The same group repair with the price of a new case set to κ L/γ in the group objective only (payoffs and everyone's decisions keep the true L). κ = 2 was set before any run as one onward generation: at 0.75 v_dom an infected person has about 6.4 attending neighbors and attends 83% of days, so R ≈ 0.83 × 0.04 × 6.4 / 0.2 ≈ 1.06. The first planned grid was κ = 2 and 4. A one-run look showed that every κ ≥ 2 sends the same profiles (about 50–60 people told A, almost no two of them neighbors), so κ = 4 was dropped. κ = 1.25 and 1.5 were added to cover the transition, which starts near κ ≈ (c + v) / ((L/γ)(1 − π)πβ) ≈ 1.28 at π = 0.05.

At 0.75 v_dom (world intervals; the 0.5 v_dom row of κ = 2 is +43 [24, 61], 17/20 against rotation even):

| Recommender | Payoff | Infected person-days | Active edge-days | Followers on day 14 | − rotation even | − group repair (κ = 1) |
|---|---:|---:|---:|---:|---:|---:|
| Rotation even | 103.8 | 86.0 | 7017 | 0.03 | | |
| Random pure Nash | 37.1 | 99.4 | 7449 | 0.57 | −67 [−85, −50], 1/20 | −20 [−35, −5], 6/20 |
| Step 3, expiry 1 day | 38.3 | 99.3 | 7451 | 0.56 | −66 [−88, −43], 2/20 | −19 [−33, −5], 5/20 |
| Group repair, S labels | 49.6 | 96.7 | 7371 | 0.25 | −54 [−76, −32], 2/20 | −8 [−14, 0], 3/20 |
| Group repair (κ = 1) | 57.4 | 96.5 | 7405 | 0.25 | −46 [−65, −28], 1/20 | |
| κ = 1.25 | 96.9 | 93.7 | 7494 | 0.06 | −7 [−29, 13], 12/20 | +40 [25, 52], 18/20 |
| κ = 1.5 | 117.6 | 91.7 | 7497 | 0.03 | +14 [−3, 31], 13/20 | +60 [45, 77], 20/20 |
| κ = 2 | 143.8 | 89.2 | 7509 | 0.01 | +40 [27, 54], 16/20 | +86 [70, 104], 20/20 |

All v (− rotation even):

| v / v_dom | Group repair (κ = 1) | κ = 1.25 | κ = 1.5 | κ = 2 |
|---|---:|---:|---:|---:|
| 0 | +58 [52, 65], 20/20 | +58 [52, 65], 20/20 | +57 [50, 64], 20/20 | +57 [50, 64], 20/20 |
| 0.25 | +55 [45, 65], 20/20 | +61 [51, 70], 20/20 | +66 [56, 75], 20/20 | +66 [56, 75], 20/20 |
| 0.5 | −9 [−24, 7], 6/20 | +18 [−4, 40], 13/20 | +33 [12, 54], 17/20 | +43 [24, 61], 17/20 |
| 0.75 | −46 [−65, −28], 1/20 | −7 [−29, 13], 12/20 | +14 [−3, 31], 13/20 | +40 [27, 54], 16/20 |

Group payoff split into its three parts at 0.75 v_dom (mean over worlds and runs; the parts add up to the payoff exactly):

| | Infection cost | Home cost | Contact value | Payoff |
|---|---:|---:|---:|---:|
| Rotation even | −860 | −36 | +1000 | 104 |
| Group repair (κ = 1) | −965 | −33 | +1055 | 57 |
| κ = 2 | −892 | −34 | +1070 | 144 |

Daily paths at 0.75 v_dom (20 worlds × the first 10 runs of each):

| Day | 0 | 1 | 2 | 4 | 6 | 9 | 13 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infected, rotation even | 10.0 | 8.2 | 7.7 | 6.3 | 5.7 | 5.4 | 5.5 |
| Infected, κ = 1 | 10.0 | 8.0 | 7.8 | 7.0 | 6.7 | 6.5 | 6.3 |
| Infected, κ = 2 | 10.0 | 8.0 | 7.2 | 5.9 | 5.9 | 6.3 | 6.4 |
| Attending, rotation even | 51 | 134 | 116 | 147 | 157 | 174 | 173 |
| Attending, κ = 1 | 39 | 157 | 138 | 160 | 166 | 170 | 170 |
| Attending, κ = 2 | 30 | 118 | 124 | 173 | 173 | 165 | 163 |
| Followers, rotation even | 0.50 | 0.62 | 0.54 | 0.40 | 0.25 | 0.09 | 0.02 |
| Followers, κ = 1 | 0.50 | 0.57 | 0.47 | 0.41 | 0.37 | 0.32 | 0.27 |
| Followers, κ = 2 | 0.50 | 0.55 | 0.37 | 0.13 | 0.04 | 0.01 | 0.01 |
| Payoff that day, rotation even | −82.0 | −29.6 | −30.4 | 2.8 | 18.7 | 37.2 | 37.7 |
| Payoff that day, κ = 1 | −87.4 | −14.6 | −14.3 | 9.7 | 17.1 | 22.8 | 26.6 |
| Payoff that day, κ = 2 | −88.2 | −41.8 | −22.0 | 27.9 | 31.7 | 27.0 | 23.9 |

What this shows:

- **Asking Followers to sacrifice for one day is not enough.** The group repair at κ = 1 closes about 30% of the gap at 0.75 v_dom (from −67 for random pure Nash to −46): it is still 46 [28, 65] behind rotation even, with 96.5 against 86.0 infected person-days.
- **Timing is what rotation gets right.** Rotation even has about the same attendance as the group repair (2,083 against 2,138 person-days) but cuts it on days 1–3, when prevalence is highest and Followers still obey. Prevalence then stays about one person lower for the rest of the horizon, and its daily payoff is higher from day 6 on, as Followers run out.
- **Pricing the onward cases reverses the ranking.** With κ = 2 the recommender cuts harder on days 0–2 and chooses who stays home, so attenders rarely meet each other. It keeps more contact than rotation (7,509 against 7,017 active edge-days; +70 in contact value) at slightly more infection (+32 in infection cost), and is ahead by 40 [27, 54]. Against κ = 1 it has about the same contact (+15) and 72 less infection cost: contact moved from dangerous days to safe ones.
- **Obedience is used up.** Every recommender that beats the equilibrium ones does it by spending Followers: under κ = 2 their share is 0.04 by day 6, under rotation 0.02 by day 13. After that the recommender has no one to steer.
- **Limits.** These profiles are not equilibria, so they only work under V3, where Followers obey whatever it costs them (as rotation does). κ is a constant set by hand; a horizon-aware price or a lookahead would be the principled version. The κ grid was changed after the one-run look, as described above.

<details>
<summary>Reproduce the exploration</summary>

```bash
# Group repair (rows social_ne_m1, social_ne_nolabels), 80 jobs; also repeats random_ne and the step 3 rows
for v in 0 0.02375 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done | xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --rl-belief b1 --mechanism repaired --random-ne --follower-ne --social-ne --output-dir reinforcement_learning/data/rl_community "$@"' _
# Price of a case (rows social_ne_k1.25, social_ne_k1.5, social_ne_k2), 80 jobs: same loop with only --social-price
for v in 0 0.02375 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done | xargs -P 8 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --rl-belief b1 --mechanism repaired --social-price --output-dir reinforcement_learning/data/rl_community "$@"' _
```

Outputs: `..._with_random_ne_with_follower_ne_with_social_ne.csv` and `..._with_social_price.csv`. Joined on (v, world, run, policy), the 20,000 shared rows of the two sets are identical, and the `_with_social_ne` files repeat the step 3 rows exactly. The payoff split uses the saved columns: infection cost = −10 × `infected_person_days`, home cost = −0.05 × (2,800 − `attendance_person_days`), contact value = 2v × `active_edge_days`.

The daily paths replay the runs with the same streams (about one minute):

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python - <<'EOF'
import numpy as np
from network_communities import build_community_world
from multiday_game import (fixed_rotation_actions, initial_willingness, run_fixed_rotation_trajectory)
from reinforcement_learning.rl_recommender import run_rl_trajectory
beta, gamma, L_day, c, v, days = 0.04, 0.2, 10.0, 0.05, 0.07125, 14
P = dict(beta=beta, gamma=gamma, L_day=L_day, c=c, v=v)
rng = np.random.default_rng
acc = {p: {"inf": [], "att": [], "F": [], "pay": []} for p in ("rotation_even", "kappa1", "kappa2")}
for w, ws in enumerate(np.random.SeedSequence(2026).spawn(20)):
    graph, comm, initial, rot, _c, sim = build_community_world(ws)
    sv = np.load(f"reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v07125_w{w:02d}.npz")
    table = {int(k): (sv["weights"][i], [list(x) for x in sv["components"][i]]) for i, k in enumerate(sv["grid"])}
    n = graph.number_of_nodes()
    for child in sim.spawn(10):
        s = np.random.SeedSequence(int(child.generate_state(1, dtype=np.uint64)[0])).spawn(9)
        will = initial_willingness(n, "v3", rng(s[5]))
        d = rng(s[0]); sh = dict(infection_draws_by_day=d.random((days, n)), recovery_draws_by_day=d.random((days, n)))
        out = {}
        st, pay, act, wh = run_fixed_rotation_trajectory(graph, initial, fixed_rotation_actions(rot["even"], days), will, **P,
            decision_rng=rng(s[1]), sis_rng=rng(s[0]), imitation_rng=rng(s[2]), belief="last_same_phase", use_strategies=True, **sh)
        out["rotation_even"] = (st, pay, act, wh)
        for name, kappa in (("kappa1", 1.0), ("kappa2", 2.0)):
            st, pay, rec, act, wh, _l, _f = run_rl_trajectory(graph, comm, initial, table, days, beta, gamma, L_day, c, v,
                rng(s[8]), rng(s[0]), **sh, belief="b1", mechanism="social_repaired", strategies=will,
                imitation_rng=rng(s[2]), label_expiry=0, case_price_scale=kappa)
            out[name] = (st, pay, act, wh)
        for p, (st, pay, act, wh) in out.items():
            acc[p]["inf"].append(np.asarray(st)[:days].sum(1)); acc[p]["att"].append([a.count("A") for a in act])
            acc[p]["F"].append(np.asarray(wh)[:days].mean(1)); acc[p]["pay"].append(np.asarray(pay).sum(1))
for key in ("inf", "att", "F", "pay"):
    for p, a in acc.items():
        print(key, p, " ".join(f"{x:.2f}" for x in np.mean(a[key], 0)))
EOF
```

</details>

<details>
<summary>Compute the tables of this report</summary>

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python - <<'EOF'
import glob, pandas as pd
from network_communities import paired_world_mean_ci
D = "reinforcement_learning/data/rl_community/"
def load(pattern): return pd.concat(pd.read_csv(f) for f in glob.glob(D + pattern))
def cell(w, v, a, b):
    x, y = w.loc[(v, a)].values, w.loc[(v, b)].values
    m, (lo, hi) = paired_world_mean_ci(x, y)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}], {(x > y).sum()}/20"
sets = {"step 2 V1": load("rl_community_v1_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne.csv"),
        "step 2 V3": load("rl_community_v3_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne.csv"),
        "step 3": load("rl_community_v3_repaired_b1_v*_with_random_ne_with_follower_ne.csv")}
social = load("rl_community_v3_repaired_b1_v*_with_social_ne.csv")
price = load("rl_community_v3_repaired_b1_v*_with_social_price.csv")
sets["exploration"] = pd.concat([social, price[price.policy.str.startswith("social_ne_k")]])
for name, df in sets.items():
    w = df.groupby(["v", "policy", "world"]).group_payoff.mean()
    base = "random_ne" if name.startswith("step 2") else "rotation_even"
    print(f"\n{name}: policy - {base}")
    for v in sorted(df.v.unique()):
        for p in sorted(df.policy.unique()):
            if p != base:
                print(f"  v/v_dom {v / 0.095:.2f} {p:20s} {cell(w, v, p, base)}")
    print(df.groupby(["v", "policy"])[[c for c in ("follow_rate", "infected_person_days", "attendance_person_days",
          "active_edge_days", "final_mean_willingness", "fixed_share", "fixed_accuracy") if c in df]].mean().round(3).to_string())
EOF
```

</details>
