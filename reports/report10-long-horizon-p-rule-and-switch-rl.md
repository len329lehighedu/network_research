# Report 10 — 42-day horizon, the p-rule, RL that sends people home, and the figures

**Communication log:** Wayne's reply to the Round 9 results email, pp. 53–54 of the log PDF (copy (4)). Next steps:
1. Under V3 on 200 people, at v/v_dom = 0.5 and 0.75, run rotation and pure Nash for 42 days; plot the cumulative payoff gap and the Follower share over time. Does rotation's lead fade once its Followers leave?
2. Add a p-rule: start from the day's pure Nash profile and tell each person who was told to attend to stay home instead with probability p, for p from 0 to 1 (p = 0 is pure Nash).
3. Train RL that sees the day, the number infected and the recent follow rate and chooses how many attenders to switch to home, on the 42-day V3 payoff. It must beat the best fixed p.
4. A new figure of infected person-days against active contacts (one point per policy and v); redo Figure 2 on the 14-day setting with v/v_dom; simplify Figure 5. Also check the RL Follower share at 0.25 v_dom.

## Main results

**Step 1, 42 days.**
- Rotation's lead over pure Nash does not fade. It grows to +227 [172, 282] at 0.5 v_dom and +211 [132, 292] at 0.75 v_dom by day 42.
- Rotation pays first: it is 47 behind after day 8 (0.5) and day 5 (0.75), because its Followers give up contacts. It catches up after day 15 and day 10.
- It loses its Followers by about day 20, and after that its daily recommendations change nothing. The lead still grows, because rotation is ahead on both infections and contact value net of home costs for the rest of the horizon. The growth slows at 0.75 v_dom as the two prevalences converge.
- Over 42 days the contacts net out; almost all of the lead is in infections.

**Step 2, p-rule.**
- At 0.5 v_dom, no p > 0 beats pure Nash over 42 days (p = 0.1: +1 [−47, 47]), and larger p are worse (p = 1: −143).
- At 0.75 v_dom, every p > 0 gains about +65 to +92 (p = 1: +92 [35, 148]).
- Every p stays 118–371 behind rotation even over 42 days. The p-rule spends the Followers much faster than rotation and, at 0.5 v_dom, buys no infection reduction.
- Over the first 14 days the ranking is different: at 0.75 v_dom, p = 1 is +111 [93, 128] ahead of pure Nash and +43 [23, 68], 16/20 ahead of rotation even.
- Unlike rotation's, the p-rule's lead fades once its Followers are gone (p = 1 at 0.5 v_dom: +14 after day 14, −143 after day 42).

**Step 3, RL.**
- RL does not beat the best fixed rule.
  - At 0.5 v_dom, the best fixed p (chosen on validation runs) is p = 0. RL picked a constant share 0.2 when it switches random attenders (−21 [−76, 27] on the evaluation worlds), and exactly 0 when it switches the attenders with the most contacts.
  - At 0.75 v_dom, the best fixed p is 1. RL picked a constant 1 (contacts) or a two-level rule (random), the latter +32 [−47, 114] over the best p.
- Training barely moved the policy. One 42-day run has a payoff standard deviation of about 1,100–1,300, against policy differences of 10–90, so the gradient is mostly noise.
- A diagnostic grid shows why the p-rule family has little room. Over (p, last day of switching, who is switched), the best rule gains about +7 at 0.5 v_dom and +92 at 0.75 v_dom.
- Rotation's lead comes from something the p-rule cannot do: rotation for the first T days and pure Nash afterwards keeps 52–57% of the lead with T = 7 and all of it with T = 21. At T = 21 this is the same as rotation, because by then rotation has no Followers left.
- At 0.5 v_dom, rotation for 5 days then pure Nash beats pure Nash by +63 [24, 104] and ends with more Followers (0.67 against 0.48).

**Step 4, figures.**
- Figure 2 is redone at β = 0.04, 14 days, v/v_dom, from the saved archive of the same 20 worlds.
- Figure 5 now shows pure Nash against the other policies, with RL as one small comparison.
- Figure 6 (new) plots infected person-days against active contacts. Pure Nash lies on the lowest curve: no other policy has fewer infections for the same contacts.
- Figures 2–6 keep one panel per row. The Round 9 email said "horizontal" where it meant this vertical layout.

**RL Follower share at 0.25 v_dom.**
- It is not the learning: random pure Nash has the same dip (day 14: 0.353, RL 0.349).
- A replay of 100 runs shows the cause. A Self-decider who is told to stay home but attends gets the home cost back, plus contact value when v > 0, and out-earns the Follower next to them, who is then copied away.
- This channel is largest at 0.25 v_dom:
  - at v = 0, two attenders tie, so the extra contact value is missing;
  - at 0.5 and 0.75 v_dom the equilibrium tells most people to attend, so fewer "stay home" signals can be ignored.

## Inputs

Same network, worlds and runs as Reports 8 and 9:
- 200 people in 8 communities of 25;
- 20 worlds from `np.random.SeedSequence(2026).spawn(20)`, 50 paired runs per world;
- 10 people infected on day 0, β = 0.04, γ = 0.2, infection cost 10 per person-day, home cost 0.05.

Steps 1–3 use V3 (Followers and Self-deciders, imitation of a better-paid neighbor, Follower share 0.5 on day 0), 42 days, v = 0.0475 and 0.07125 (0.5 and 0.75 of v_dom = 0.095).
- "Pure Nash" is the Round 9 random pure Nash: a fair-coin draw each day, repaired into a pure Nash equilibrium of that day's game.
- RL in step 1 is the Round 9 repaired lottery (b1 belief, V1 table replayed).
- Rotation uses the last-same-phase belief.

Intervals are 95% over worlds: runs are averaged within each world, then the 20 worlds are resampled (`paired_world_mean_ci`, seed 4040, 10,000 draws). "k/20" counts worlds in which the first policy is ahead.

Random streams: each new policy draws from its own stream. The p-rule's switch uniforms are a new tenth child of `SeedSequence(seed).spawn(10)`, so every earlier row is unchanged. Checks done:
- the 42-day day-14 gap (+68 [45, 87] at 0.75 v_dom) matches Report 9's 14-day value (+67) within noise (the 42-day runs draw new SIS numbers);
- `switch_p0.0` equals `random_ne` in all 40 files;
- `sched_random_p*_Tall` equals `switch_p*`;
- `rot_then_ne_Tall` equals `rotation_even` run for run;
- the fixed-rule rows of the step 3b evaluation equal the saved step 2/3a rows run for run.

## Step 1: rotation and pure Nash over 42 days

![Long horizon](../figures/sub_fig/fig_long_horizon_v3.png)

Cumulative group payoff, policy minus pure Nash:

| v / v_dom | Policy | After day 14 | After day 21 | After day 42 |
|---|---|---:|---:|---:|
| 0.5 | Rotation even | −1 [−18, 17], 11/20 | +88 [63, 113], 18/20 | +227 [172, 282], 19/20 |
| 0.5 | Rotation random | −15 [−35, 6], 8/20 | +61 [30, 94], 16/20 | +222 [165, 276], 17/20 |
| 0.5 | Rotation whole | −88 [−109, −68], 1/20 | −62 [−95, −28], 3/20 | +56 [−17, 126], 13/20 |
| 0.5 | RL (Round 9) | +4 [−6, 13], 12/20 | +10 [−7, 25], 13/20 | +17 [−15, 48], 11/20 |
| 0.75 | Rotation even | +68 [45, 87], 18/20 | +141 [110, 169], 19/20 | +211 [132, 292], 18/20 |
| 0.75 | Rotation random | +61 [45, 79], 19/20 | +126 [98, 156], 20/20 | +188 [98, 276], 17/20 |
| 0.75 | Rotation whole | +4 [−16, 24], 11/20 | +63 [32, 96], 16/20 | +117 [47, 186], 15/20 |
| 0.75 | RL (Round 9) | −4 [−14, 7], 9/20 | +9 [−9, 26], 11/20 | +23 [−19, 64], 13/20 |

Follower share (days 7 / 14 / 21 / 42), infected person-days and active contacts per person per day over 42 days:

| v / v_dom | Policy | Followers d7 / d14 / d21 / d42 | Infected person-days | Active contacts |
|---|---|---|---:|---:|
| 0.5 | Rotation even | 0.47 / 0.13 / 0.03 / 0.00 | 147 | 5.76 |
| 0.5 | Pure Nash | 0.45 / 0.46 / 0.47 / 0.48 | 171 | 5.77 |
| 0.5 | No recommendation | — | 212 | 5.77 |
| 0.75 | Rotation even | 0.19 / 0.03 / 0.00 / 0.00 | 244 | 6.01 |
| 0.75 | Pure Nash | 0.56 / 0.57 / 0.59 / 0.63 | 263 | 5.96 |
| 0.75 | No recommendation | — | 287 | 5.96 |

- At 0.5 v_dom the 14-day tie becomes a large lead. At 0.75 v_dom the lead keeps growing after the Followers are gone, but more slowly (prevalence on day 42: 5.4 against 5.5 infected).
- Over 42 days rotation even has as many active contacts as pure Nash, or more, yet 24 (0.5) and 19 (0.75) fewer infected person-days.

Where the gap comes from. Group payoff = −10 × infected person-days − 0.05 × home person-days + v × 2 × active edge-days. This identity holds to 1e-12 in every run, so each day's payoff splits into an infection part (−10 × infected at the end of the day) and the rest (contact value minus home cost). The table gives means over runs:

| v / v_dom | Days | Rotation even − pure Nash | Infection part | Contacts and home part | Infected at the end of the day (rotation / pure Nash) |
|---|---|---:|---:|---:|---|
| 0.5 | 1–14 | −1 | +91 | −92 | day 14: 3.1 / 4.3 |
| 0.5 | 15–21 | +89 | +64 | +25 | day 21: 3.1 / 3.7 |
| 0.5 | 22–42 | +139 | +83 | +56 | day 42: 2.7 / 2.9 |
| 0.75 | 1–14 | +68 | +125 | −58 | day 14: 5.7 / 6.5 |
| 0.75 | 15–21 | +73 | +37 | +36 | day 21: 5.7 / 6.1 |
| 0.75 | 22–42 | +70 | +27 | +43 | day 42: 5.4 / 5.5 |

- In the first two weeks rotation's Followers give up contact value (−92 / −58), and the lower prevalence pays it back (+91 / +125). At 0.5 v_dom the two cancel by day 14, which is the 14-day tie.
- After its Followers are gone, rotation stays ahead on both parts. The contacts-and-home part turns positive: people attend more under rotation than under pure Nash late in the horizon. This analysis does not separate the two possible reasons, the lower prevalence under rotation and the fact that nobody follows a recommendation any more.
- The epidemic also dies out more often under rotation: 0 infected on day 42 in 47% of runs at 0.5 v_dom (pure Nash 36%), and 23% at 0.75 (17%).

<details>
<summary>Reproduce the step 1 runs and figure</summary>

```bash
# 40 jobs (2 v x 20 worlds), V3, 42 days; each file has no_recommendation, the three rotations, RL and random_ne
for v in 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done | caffeinate -i xargs -P 10 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --days 42 --rl-belief b1 --mechanism repaired --random-ne --output-dir reinforcement_learning/data/rl_community "$@"' _
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_long_horizon.py
```

Output: `rl_community_v3_repaired_b1_vXXXXX_wXX_from_v1_repaired_b1_vXXXXX_wXX_with_random_ne_d42.csv`. Each row stores the daily group payoff (`payoff_path`), the end-of-day infected count (`infected_path`) and the daily Follower share (`willingness_path`).

</details>

## Step 2: the p-rule

Each day: draw and repair the pure Nash profile as in step 1. Then each person told A is told H instead with probability p, using a fresh uniform for each person and day. p = 0 is pure Nash. The uniforms are shared across p (common random numbers), so the p grid is paired.

| p | 0.5 v_dom: − pure Nash, 42 d | first 14 d | − rotation even, 42 d | Followers d42 | 0.75 v_dom: − pure Nash, 42 d | first 14 d | − rotation even, 42 d | Followers d42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | +1 [−47, 47], 10/20 | −4 [−13, 7] | −227 [−277, −177] | 0.04 | +70 [15, 122], 15/20 | −4 [−16, 8] | −140 [−231, −48] | 0.07 |
| 0.2 | −21 [−76, 27], 10/20 | +3 [−8, 15] | −249 [−306, −193] | 0.00 | +85 [17, 149], 15/20 | +13 [−1, 29] | −126 [−204, −45] | 0.00 |
| 0.3 | −5 [−52, 36], 12/20 | +12 [3, 20] | −233 [−279, −185] | 0.00 | +65 [13, 121], 15/20 | +32 [16, 49] | −145 [−231, −58] | 0.00 |
| 0.4 | −28 [−77, 19], 9/20 | +15 [5, 24] | −256 [−311, −199] | 0.00 | +69 [−7, 137], 14/20 | +46 [29, 62] | −142 [−202, −77] | 0.00 |
| 0.5 | −56 [−107, −3], 7/20 | +16 [5, 27] | −284 [−351, −216] | 0.00 | +73 [5, 138], 13/20 | +61 [48, 75] | −138 [−214, −58] | 0.00 |
| 0.6 | −69 [−119, −19], 6/20 | +18 [6, 30] | −296 [−372, −222] | 0.00 | +66 [−5, 135], 13/20 | +79 [65, 92] | −145 [−223, −58] | 0.00 |
| 0.7 | −93 [−138, −44], 4/20 | +18 [8, 29] | −320 [−392, −249] | 0.00 | +71 [9, 132], 15/20 | +83 [69, 97] | −139 [−205, −71] | 0.00 |
| 0.8 | −81 [−125, −38], 6/20 | +21 [11, 32] | −309 [−379, −242] | 0.00 | +73 [14, 131], 14/20 | +100 [84, 116] | −137 [−209, −58] | 0.00 |
| 0.9 | −119 [−172, −63], 3/20 | +18 [4, 32] | −346 [−417, −275] | 0.00 | +81 [24, 136], 16/20 | +105 [89, 119] | −129 [−199, −55] | 0.00 |
| 1.0 | −143 [−200, −86], 4/20 | +14 [1, 28] | −371 [−439, −301] | 0.00 | +92 [35, 148], 16/20 | +111 [93, 128] | −118 [−186, −49] | 0.00 |

- "First 14 d" is the cumulative payoff over days 0–13 of the same 42-day runs.
- Pure Nash keeps 0.48 (0.5 v_dom) and 0.63 (0.75 v_dom) Followers on day 42; rotation even keeps 0.00.
- The p-rule loses its Followers much faster than rotation. Every switch asks a Follower to stay home on a day when attending is their best response, so the Self-deciders around them earn more and are copied.

  | Follower share on day 3 / 7 / 14 | 0.5 v_dom | 0.75 v_dom |
  |---|---|---|
  | Rotation even | 0.67 / 0.47 / 0.13 | 0.48 / 0.19 / 0.03 |
  | Pure Nash | 0.49 / 0.45 / 0.46 | 0.55 / 0.56 / 0.57 |
  | p = 0.1 | 0.46 / 0.35 / 0.24 | 0.50 / 0.43 / 0.31 |
  | p = 0.3 | 0.40 / 0.18 / 0.04 | 0.41 / 0.20 / 0.04 |
  | p = 0.5 | 0.34 / 0.08 / 0.00 | 0.32 / 0.07 / 0.00 |
  | p = 1 | 0.20 / 0.01 / 0.00 | 0.13 / 0.00 / 0.00 |

- At 0.5 v_dom the p-rule buys no reduction in infections: 169–185 infected person-days, against 171 under pure Nash and 147 under rotation even.
- Split of p-rule minus pure Nash with group payoff = −L·I + v·E − c·H. Here I is infected person-days, E is active contacts (each counted for both people) and H is home person-days; values are means over runs.

  | v / v_dom | p | Days | p-rule − pure Nash | −L·I | v·E − c·H | Infected at the end (p-rule / pure Nash) |
  |---|---|---|---:|---:|---:|---|
  | 0.5 | 1 | 1–14 | +14 | −9 | +23 | day 14: 4.7 / 4.3 |
  | 0.5 | 1 | 15–21 | −41 | −36 | −6 | day 21: 4.2 / 3.7 |
  | 0.5 | 1 | 22–42 | −116 | −98 | −18 | day 42: 3.4 / 2.9 |
  | 0.5 | 0.5 | 1–14 | +16 | +12 | +4 | day 14: 4.4 / 4.3 |
  | 0.5 | 0.5 | 22–42 | −58 | −64 | +5 | day 42: 3.4 / 2.9 |
  | 0.75 | 1 | 1–14 | +111 | +90 | +21 | day 14: 6.4 / 6.5 |
  | 0.75 | 1 | 15–21 | +5 | −6 | +11 | day 21: 6.2 / 6.1 |
  | 0.75 | 1 | 22–42 | −23 | −34 | +11 | day 42: 5.6 / 5.5 |

  - At 0.5 v_dom, even p = 1 gains over the first 14 days only through contacts (+23), not infections (−9).
  - At 0.75 v_dom, p = 1 cuts early infections (+90 in −L·I over days 1–14).
  - Once the Followers are gone, the p-rule falls behind on infections. This happens even at 0.75 v_dom, where prevalence on day 21 is about the same as under pure Nash (6.2 against 6.1), so a world of Self-deciders has more infections than pure Nash with about half its people following.
  - Rotation reaches the same all-Self-decider state with lower prevalence (3.1 against 3.7 on day 21 at 0.5 v_dom, 5.7 against 6.1 at 0.75), and stays ahead.
- The p-rule's lead does fade. With p = 1 it is +111 / +116 / +92 after days 14 / 21 / 42 at 0.75 v_dom, and +14 / −28 / −143 at 0.5 v_dom (see the split above).

![p-rule](../figures/sub_fig/fig_switch_grid_v3.png)

<details>
<summary>Reproduce the step 2 runs and figure</summary>

```bash
# 40 jobs; rows switch_p0.0 ... switch_p1.0 next to the step 1 rows
for v in 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "--v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done | caffeinate -i xargs -P 10 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --days 42 --rl-belief b1 --mechanism repaired --random-ne --switch-grid --output-dir reinforcement_learning/data/rl_community "$@"' _
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_switch_grid.py
```

Output: `..._with_random_ne_with_switch_grid_d42.csv`.

</details>

## Step 3: RL that switches attenders home

### 3a. How much room is there? A grid over p, timing and who

Before training, the p-rule was widened in two directions:
- **Timing:** switch only on days before T, for T ∈ {3, 7, 10, 14, all}.
- **Who is switched:**
  - "random" is the step 2 rule;
  - "contacts" switches the same number of people, n = #{told A with u < p}, but chooses them greedily by the most attending neighbors (ties broken by the smaller uniform).

Each cell below is the best p for that (who, T), picked on these same runs, so the cells are optimistic.

| Who | T | 0.5 v_dom: best p, − pure Nash | Followers d42 | 0.75 v_dom: best p, − pure Nash | Followers d42 |
|---|---|---|---:|---|---:|
| random | 3 | p 0.1: −10 [−29, 9] | 0.43 | p 1.0: +44 [−26, 117] | 0.13 |
| random | 7 | p 0.2: −12 [−61, 34] | 0.26 | p 1.0: +90 [31, 146] | 0.00 |
| random | 10 | p 0.2: −10 [−70, 45] | 0.18 | p 1.0: +92 [35, 148] | 0.00 |
| random | all | p 0.1: +1 [−47, 47] | 0.04 | p 1.0: +92 [35, 148] | 0.00 |
| contacts | 3 | p 0.1: +7 [−24, 36] | 0.41 | p 1.0: +44 [−26, 117] | 0.13 |
| contacts | 7 | p 0.1: −9 [−52, 31] | 0.18 | p 1.0: +90 [31, 146] | 0.00 |
| contacts | 10 | p 0.1: −13 [−62, 33] | 0.10 | p 1.0: +92 [35, 148] | 0.00 |
| contacts | all | p 0.1: +5 [−48, 54] | 0.00 | p 1.0: +92 [35, 148] | 0.00 |

- No rule comes near rotation even (+227 / +211 over pure Nash). T matters little, because for large p the Followers are gone by day 7.
- Targeting the people with the most contacts is worse than random: averaged over the 50 cells, −11 at 0.5 v_dom and −32 at 0.75 v_dom. They stop following sooner (Follower share on day 7, averaged over the grid: 0.11 against 0.14 at 0.5 v_dom, 0.09 against 0.16 at 0.75), probably because they have the most attending neighbors to compare themselves with. Infections do not fall (179 against 178 and 263 against 259 infected person-days).

### Mechanism checks: what does rotation do that the p-rule does not?

| Rule (V3, 42 days) | 0.5: − pure Nash | − rotation even | 0.75: − pure Nash | − rotation even |
|---|---:|---:|---:|---:|
| Pure Nash repaired from today's rotation schedule (`cohort_ne`) | −5 [−39, 30] | −233 [−291, −172] | +2 [−38, 44] | −209 [−301, −123] |
| Pure Nash, then the rotation home half is switched home (alternating, `cohort_alt_p1.0`) | −68 [−120, −17] | −295 [−335, −252] | +70 [6, 135] | −141 [−182, −101] |
| Same, with a fixed home half (`cohort_fixed_p1.0`) | −21 [−52, 14] | −248 [−312, −183] | +158 [105, 217] | −53 [−139, 34] |
| **Rotation for T days, then pure Nash** | see below | | | |

- Repairing rotation's schedule into an equilibrium erases it: at these prevalences an equilibrium lets attenders have only about 0–2 attending neighbors.
- Adding only the home side of rotation on top of pure Nash gets little.
- `cohort_fixed_p1.0` at 0.75 v_dom is the best of about 120 rules tried, so its +158 is optimistic.

Rotation for the first T days, then pure Nash (T fixed before the run):

| T | 0.5 v_dom: − pure Nash | Share of rotation's lead | Followers d42 | Same payoff as rotation | 0.75 v_dom: − pure Nash | Share of rotation's lead | Followers d42 | Same payoff as rotation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | +24 [−12, 63], 13/20 | 0.11 | 0.74 | 0% | +41 [−24, 99], 14/20 | 0.19 | 0.57 | 0% |
| 5 | +63 [24, 104], 12/20 | 0.28 | 0.67 | 0% | +116 [58, 177], 17/20 | 0.55 | 0.37 | 0% |
| 7 | +117 [65, 171], 16/20 | 0.52 | 0.52 | 0% | +120 [48, 195], 14/20 | 0.57 | 0.23 | 1% |
| 10 | +175 [111, 238], 19/20 | 0.77 | 0.31 | 5% | +179 [109, 258], 18/20 | 0.85 | 0.09 | 25% |
| 14 | +200 [143, 257], 19/20 | 0.88 | 0.14 | 32% | +205 [128, 286], 18/20 | 0.97 | 0.03 | 66% |
| 21 | +230 [175, 284], 19/20 | 1.01 | 0.03 | 78% | +210 [131, 292], 18/20 | 1.00 | 0.00 | 91% |

- Pure Nash ends with 0.48 (0.5 v_dom) and 0.63 (0.75 v_dom) Followers.
- "Same payoff as rotation" is the share of runs in which the hybrid's 42-day payoff equals rotation even's exactly.
- Rotation's lead is built while it still has Followers. A Self-decider ignores the recommendation, so once rotation's Followers are gone, switching from rotation to pure Nash changes no one's action. Rotation has no Followers by day 14 in 31% (0.5) and 64% (0.75) of runs, and by day 21 in 77% and 90%. So T = 21 is rotation itself, and the 1.00 is mechanical, not a finding.
- Short T is a trade-off between payoff and the Followers left at the end. At 0.5 v_dom, T = 5 beats pure Nash on both: +63 [24, 104] and 0.67 Followers on day 42 against 0.48. A few days of rotation raise the Follower share (0.50 to 0.67 by day 3), and pure Nash then keeps them.
- At 0.75 v_dom, every T trades Followers for payoff.
- T was chosen from a grid fixed before the run, but the comparison uses the same runs, so T = 5 is an observation, not a held-out result.

<details>
<summary>Reproduce the 3a and mechanism runs</summary>

```bash
# Same 40-job loop as step 2 with one flag replaced:
#   --switch-schedule  (rows sched_{random,contacts}_p{p}_T{3,7,10,14,all})        -> ..._with_switch_schedule_d42.csv
#   --cohort           (rows cohort_ne, cohort_alt_p{p}, cohort_fixed_p{p})           -> ..._with_cohort_d42.csv
#   --rotation-hybrid  (rows rot_then_ne_T{3,5,7,10,14,21,all})                      -> ..._with_rotation_hybrid_d42.csv
for flag in --switch-schedule --cohort --rotation-hybrid; do for v in 0.0475 0.07125; do vt=$(printf "%05d" $(.venv/bin/python -c "print(round($v*100000))")); for w in $(seq 0 19); do ww=$(printf "%02d" $w); echo "$flag --v $v --world $w --table-from reinforcement_learning/data/rl_community/rl_community_v1_repaired_b1_v${vt}_w${ww}.npz"; done; done; done | caffeinate -i xargs -P 10 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py --behavior v3 --days 42 --rl-belief b1 --mechanism repaired --random-ne --output-dir reinforcement_learning/data/rl_community "$@"' _
```

</details>

### 3b. RL

**Policy.**
- Each day the policy sees the day t, the number infected k and yesterday's follow rate f (the share of yesterday's actions equal to the signals; 1 on day 0).
- It chooses a share q ∈ {0, 0.1, …, 1}. Each person told A by the day's pure Nash profile is switched to H with probability q.
- With a constant q this is exactly the p-rule, so the fixed rules are nested in the policy class.
- There is one q for all communities. "How many in each community" is the expected-count form: q times the community's attenders.
- The policy is a softmax over the 11 levels, linear in (1, t/42, k/10, f).
- Both who-rules are trained: random, and most attending contacts first.

**Training.** REINFORCE on the 42-day V3 group payoff, with a per-day running baseline and normalized advantages.
- 20 training worlds (`SeedSequence([1010, i])`) separate from the 20 evaluation worlds;
- 1,000 updates × 50 episodes;
- learning rate {0.01, 0.05} × 3 seeds, for each v and who-rule.

**Selection and evaluation.**
- Each trained policy is scored greedy and sampled on 500 validation runs (training worlds, new seeds `SeedSequence([5050, i, j])`). The best of the 12 candidates is kept.
- The best fixed p and the best (p, T) are chosen on the same validation runs.
- All three are then played on the 20 evaluation worlds × 50 runs with the same SIS draws as steps 1–2.

| v / v_dom | Who | Chosen RL | Best fixed p | RL − best p | RL − best (p, T) | RL − pure Nash | RL − rotation even |
|---|---|---|---|---:|---:|---:|---:|
| 0.5 | random | q = 0.2 every day | 0 | −21 [−76, 27], 10/20 | −21 [−76, 27] | −21 [−76, 27] | −249 [−306, −193] |
| 0.5 | contacts | q = 0 every day | 0 | 0 | 0 | 0 | −227 [−282, −172] |
| 0.75 | random | q = 0.1, then 0.7 once k ≤ about 5 | 1.0 | +32 [−47, 114], 11/20 | +35 [−44, 117] | +125 [67, 178], 18/20 | −86 [−187, 15], 7/20 |
| 0.75 | contacts | q = 1 every day | 1.0 | 0 | +3 [−1, 7] | +92 [35, 148] | −118 [−186, −49] |

The best (p, T) is p = 0 at 0.5 v_dom and p = 1.0 with T = 7 at 0.75 v_dom.

- RL does not beat the best fixed rule in any cell. The only positive point estimate (+32 at 0.75 v_dom, random) has an interval that contains 0.
- **The policy hardly learned.**
  - After 1,000 updates every weight is below 0.12 in absolute value.
  - With learning rate 0.01 the sampled policy still has mean q ≈ 0.5, nearly uniform.
  - With learning rate 0.05 at 0.5 v_dom, q falls to 0.1–0.3. That is the right direction (the best p is 0), but it does not reach it.
  - The greedy policies are argmaxes of almost equal scores. Picking the best of 12 on validation is close to a random search over near-constant rules. The two-level rule at 0.75 v_dom comes from score differences of about 0.04 and should not be read as a strategy.
- **Why.** The payoff of one 42-day run has a standard deviation of 1,070–1,290, because the epidemic either dies out or takes off. Differences between policies are 10–90.
  - Running two policies on the same seed helps only partly: the standard deviation of the difference is still 690–1,210 (p-rule against pure Nash, p = 0.1 to 1), because the paths split as soon as one action differs.
  - With 50 episodes per update the gradient is mostly noise. Separating a 30-point difference (two standard errors) needs (2 × sd / 30)² ≈ 2,000–6,500 paired runs.
- **What the grid already shows.** Within this action space the best fixed rule is p = 0 (0.5) or p = 1 (0.75), and a grid search finds it. The room that exists (rotation's +211–227) needs "rotation" as an action, not a share of attenders sent home.

<details>
<summary>Reproduce step 3b (about 6 hours on 4 cores)</summary>

```bash
( for v in 0.0475 0.07125; do for t in random contacts; do echo "validate-fixed --v $v --target $t"; done; done; for v in 0.0475 0.07125; do for t in random contacts; do for lr in 0.01 0.05; do for s in 0 1 2; do echo "train --v $v --target $t --lr $lr --seed-id $s"; done; done; done; done ) | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/switch_policy_rl.py "$@"' _ 2>&1 | tee reinforcement_learning/data/rl_community/log_round10_switch_rl.txt && for v in 0.0475 0.07125; do for t in random contacts; do echo "evaluate --v $v --target $t"; done; done | caffeinate -i xargs -P 4 -L 1 sh -c 'PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/switch_policy_rl.py "$@"' _ 2>&1 | tee -a reinforcement_learning/data/rl_community/log_round10_switch_rl.txt
```

Outputs in `reinforcement_learning/data/rl_community/`:
- `switch_rl_{who}_v{vt}_lr{lr}_seed{s}.npz` (weights), `_curve.csv` (training curve), `_val.csv` (validation);
- `switch_rl_fixed_{who}_v{vt}_val.csv` (fixed rules on validation);
- `switch_rl_eval_{who}_v{vt}.csv` (evaluation runs, with the daily q path).

</details>

## Step 4: figures

Figures 2–6 keep one panel per row (the Round 9 email said "horizontal" by mistake). Figures 3 and 4 are unchanged.

### Figure 2, redone at β = 0.04, 14 days, v/v_dom

![Figure 2](../figures/outline/fig2_deviation_shares.png)

**Figure 2.** Profitable deviations from rotation on the 200-person community network. Source: the saved archive at β = 0.04 (the same 20 worlds as Figures 5 and 6, 50 runs per world, 10 people infected on day 0), first 14 days, daily switching, rotation obeyed. v is shown as a share of v_dom = 0.095. (a) Home days with at least one attending neighbor: share for whom attending pays. (b) Attendance days: share for whom staying home pays. Whole: each community attends as a block; even: half of each community attends each day.

| v / v_dom | Whole (a) | Whole (b) | Even (a) | Even (b) |
|---|---:|---:|---:|---:|
| 0 | 0.301 | 0.948 | 0.208 | 0.766 |
| 0.25 | 0.530 | 0.759 | 0.494 | 0.487 |
| 0.5 | 0.780 | 0.539 | 0.694 | 0.290 |
| 0.75 | 0.937 | 0.276 | 0.874 | 0.119 |
| 1 | 0.989 | 0.060 | 0.993 | 0.006 |

- Home days with no attending neighbor always prefer attending (c > 0). They are left out of (a): 31.5% of home days under whole, 1.1% under even.
- At 0.75 v_dom, 87% of the people even rotation sends home (with an attending neighbor) would rather attend. At v = 0, 77% of its attenders would rather stay home. These are expected one-day incentives under full obedience, while Followers leave through imitation of realized payoffs. So the figure matches, but does not by itself explain, how fast rotation loses its Followers at high v.
- Check: in world 0, the threshold counts equal a direct recount by the sign of each person's attendance gain at v/v_dom = 0, 0.5 and 1.

### Figure 5, simplified

![Figure 5](../figures/outline/fig5_community_comparison.png)

**Figure 5.** The 200-person community network. 8 communities of 25 people, 20 random worlds, 50 paired runs per world, 14 days, 10 people infected on day 0, β = 0.04, γ = 0.2, L = 10, c = 0.05. v is shown as a share of v_dom = 0.095, the contact value at which attending pays for everyone at the initial prevalence 0.05.
- The pure Nash recommendation draws a fair-coin profile each day, repairs it into a pure Nash equilibrium of that day's game and sends each person their action.
- Rotation follows a fixed two-group schedule (whole or even split); people use the last-same-phase belief.
- (a) V1: people follow only when it pays.
- (b) V3: Followers take their signal and Self-deciders use the no-recommendation rule; everyone imitates a better-paid neighbor each day (Follower share 0.5 on day 0).
- In (a) and (b), filled points are pure Nash minus each comparison in group payoff over 14 days. Small hollow diamonds are RL (the learned lottery over repaired profiles) minus pure Nash. Bars are 95% intervals from resampling worlds (runs averaged within each world first).
- Rotation with a random split stays within 22 of the even split at every v and is not drawn.
- (c) V3: share of Followers on days 0 to 14 under rotation even and pure Nash, at v / v_dom = 0 and 0.75. Bands are 95% world intervals.

The plotted numbers are the Report 9 step 2 tables: the pure Nash − comparison columns and the RL − random pure Nash column.

### Figure 6, new: infections against contacts

![Figure 6](../figures/outline/fig6_infection_contacts.png)

**Figure 6.** Infections against contacts on the 200-person community network (the setting of Figure 5).
- Each point is one policy at one contact value.
  - x is the mean number of active contacts per person per day (a contact is active when both people attend).
  - y is the infected person-days over the 14 days.
- Marker shape gives v / v_dom. The points of one policy are joined in order of v.
- (a) V1, (b) V3. Bars are 95% intervals from resampling worlds.
- RL (small hollow markers) sits on top of the pure Nash recommendation. Rotation with a random split is not drawn.

| v / v_dom | Policy | V1: contacts | V1: infected | V3: contacts | V3: infected |
|---|---|---:|---:|---:|---:|
| 0 | No recommendation | 4.05 | 83.3 | 4.05 | 83.3 |
| 0 | Rotation whole | 2.62 | 54.7 | 2.96 | 62.2 |
| 0 | Rotation even | 3.43 | 72.6 | 1.77 | 48.1 |
| 0 | Pure Nash | 1.98 | 41.3 | 1.97 | 42.0 |
| 0.25 | No recommendation | 4.33 | 84.5 | 4.33 | 84.5 |
| 0.25 | Rotation whole | 3.76 | 62.8 | 3.37 | 65.6 |
| 0.25 | Rotation even | 3.98 | 74.9 | 2.70 | 51.9 |
| 0.25 | Pure Nash | 3.56 | 53.0 | 3.57 | 53.3 |
| 0.5 | No recommendation | 4.89 | 91.9 | 4.89 | 91.9 |
| 0.5 | Rotation whole | 4.67 | 81.7 | 4.10 | 73.9 |
| 0.5 | Rotation even | 4.74 | 82.9 | 3.94 | 63.2 |
| 0.5 | Pure Nash | 4.59 | 72.2 | 4.59 | 72.5 |
| 0.75 | No recommendation | 5.45 | 106.6 | 5.45 | 106.6 |
| 0.75 | Rotation whole | 5.39 | 106.2 | 4.92 | 88.8 |
| 0.75 | Rotation even | 5.42 | 103.0 | 5.01 | 86.0 |
| 0.75 | Pure Nash | 5.34 | 100.3 | 5.32 | 99.4 |

- **Pure Nash lies on the lowest curve.** For a given number of contacts, no other policy has fewer infections.
- Under V3 at 0.75 v_dom, rotation even has fewer contacts than pure Nash (5.01 against 5.32) and fewer infections (86.0 against 99.4). It sits close to the pure Nash curve (about 88 at 5.01 contacts by interpolation). Over 14 days, its gain is mainly fewer contacts.
- Over 42 days (step 1) rotation even has the same contacts as pure Nash and fewer infections, so the early cut buys a lower prevalence that lasts.
- Under V3 at v = 0, rotation even has fewer contacts than pure Nash but more infections: it keeps half of every community attending together.

<details>
<summary>Reproduce Figures 2, 5 and 6</summary>

```bash
PYTHONPATH=.:network_sis .venv/bin/python figures_code/fig2_deviation_shares.py
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig5_community_comparison.py
PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig6_infection_contacts.py
```

- Figure 2 reads `network_sis/data/beta0040_20w50r.npz` (84-day paths, cut to days 0–14).
- Figures 5 and 6 read the Round 9 step 2 files (`..._with_random_ne.csv`). Each script prints every plotted number and the caption.
- The dark gray for "no recommendation" (#3d3d3d, was #7a7a7a) keeps it apart from the pure Nash purple.
- Rotation random is printed, not drawn. No color for it stays apart from both other rotations under the palette validator.

</details>

## RL Follower share at 0.25 v_dom

Follower share on day 14 (V3, 14 days):

| v / v_dom | Rotation even | Pure Nash | RL |
|---|---:|---:|---:|
| 0 | 0.827 | 0.495 | 0.494 |
| 0.25 | 0.391 | 0.353 | 0.349 |
| 0.5 | 0.116 | 0.466 | 0.469 |
| 0.75 | 0.025 | 0.570 | 0.570 |

The dip at 0.25 v_dom is in pure Nash too, so it comes from the equilibria, not from the learning.

**Mechanism.**
- Imitation: each day every person samples one neighbor and copies the neighbor's type if the neighbor earned strictly more that day.
- For each pair of neighbors of different types in 100 replayed pure Nash runs (worlds 0–4, runs 0–19; each replay equals the saved run), the expected flow is P(sample) × [other earned more]. The table splits the net Follower loss by case.
- Comparisons involving an infected person add less than 0.001 per person-day, so the flow is decided between healthy people on one day's payoff.

| Net Follower loss per person-day | v = 0 | 0.25 | 0.5 | 0.75 |
|---|---:|---:|---:|---:|
| S told H but attends (beats an F at home, and at v > 0 an F attending with fewer contacts) | +0.0145 | +0.0193 | +0.0137 | +0.0070 |
| S told A but stays home (loses to an F who attends) | −0.0029 | −0.0039 | −0.0042 | −0.0045 |
| Both follow their signals | −0.0111 | −0.0041 | −0.0064 | −0.0085 |
| **Total** | **+0.0004** | **+0.0112** | **+0.0032** | **−0.0059** |

Over 14 days, +0.011 per day is about −0.15 in Follower share (0.50 → 0.35), and −0.006 per day is about +0.08 (0.50 → 0.57), matching the table above.

The loss channel is a Self-decider who ignores a "stay home" signal:
- At v = 0, two attenders tie, so that Self-decider beats only Followers at home.
- At v > 0 they also beat a Follower who attends with fewer attending neighbors.
- As v rises, the equilibrium tells more people to attend (Followers attend 65% of days at 0.25, 82% at 0.75), and Self-deciders agree with the signal more often (77% to 85%). Fewer "stay home" signals are left to ignore.

0.25 v_dom is where ignoring a "stay home" signal is both common and profitable.

<details>
<summary>Reproduce the 0.25 v_dom check (about 2 minutes)</summary>

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python - <<'EOF'
import numpy as np
from collections import defaultdict
from network_communities import build_community_world
from reinforcement_learning.switch_policy_rl import switch_rule_trajectory   # switch_prob = 0 replays random_ne
for v in (0.0, 0.02375, 0.0475, 0.07125):
    net, denom = defaultdict(float), 0
    for w, ws in enumerate(np.random.SeedSequence(2026).spawn(20)[:5]):
        graph, comm, initial, _g, _c, sim = build_community_world(ws)
        deg = np.array([graph.degree(i) for i in range(graph.number_of_nodes())])
        edges = np.array(list(graph.edges())); pairs = np.vstack([edges, edges[:, ::-1]])
        for child in sim.spawn(50)[:20]:
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            states, payoffs, recs, actions, strat = switch_rule_trajectory(graph, comm, initial, 14, seed, v)
            states, payoffs, strat = np.asarray(states), np.asarray(payoffs), np.asarray(strat, dtype=bool)
            for d in range(14):
                a = np.array([x == "A" for x in actions[d]]); r = np.array([x == "A" for x in recs[d]])
                pay, F = payoffs[d], strat[d]; denom += len(F)
                for i, j in pairs:                       # i copies j with prob 1/deg(i) if j earned more
                    if F[i] == F[j] or not pay[j] > pay[i]:
                        continue
                    s = j if F[i] else i
                    case = "S follows" if a[s] == r[s] else ("S told H attends" if a[s] else "S told A stays home")
                    net[case] += (1.0 if F[i] else -1.0) / deg[i]
    print(f"v/v_dom {v / 0.095:.2f}: " + ", ".join(f"{k} {x / denom:+.4f}" for k, x in net.items())
          + f", total {sum(net.values()) / denom:+.4f}")
EOF
```

</details>

## Code changes this round (uncommitted)

`game/multiday_game.py`: `summarize_trajectory` also stores `payoff_path` (daily group payoff) and `infected_path` (end-of-day infected count).

`reinforcement_learning/rl_recommender.py`:
- Helper functions:
  - `switch_attenders_home` (p-rule);
  - `switch_attenders_by_contacts` (greedy by attending neighbors);
  - `rotation_home_mask` and `switch_attenders_in_group` (cohort rules).
- `run_rl_trajectory` mechanisms: `switched_repaired`, `cohort_repaired`, `cohort_switched` and `rotation_then_ne`.
- `run_rl_trajectory` arguments: `switch_prob`, `switch_rng`, `switch_days`, `switch_target`, `cohort_groups`, `cohort_alternate`, `rotation_days`, and `switch_policy` (a callable (day, k, follow rate) → q).
- `compare_world_once`: `SeedSequence(seed).spawn(10)`, where stream 10 is the switch uniforms, plus flags `include_switch_grid`, `include_switch_schedule`, `include_cohort` and `include_rotation_hybrid`.

`reinforcement_learning/run_rl_community_benchmark.py`:
- the output name gets `_d{days}` when days ≠ 14;
- flags `--switch-grid`, `--switch-schedule`, `--cohort` and `--rotation-hybrid` (V3 only).

`reinforcement_learning/switch_policy_rl.py` (new): step 3b training, fixed-rule validation and evaluation.

`figures_code/`:
- `fig2_deviation_shares.py` redone (β = 0.04, 14 days, v/v_dom);
- `fig5_community_comparison.py` simplified;
- `fig6_infection_contacts.py` new;
- `fig_long_horizon.py` and `fig_switch_grid.py` new;
- `common.py`: no recommendation color.

<details>
<summary>Compute the step 1–3 tables of this report</summary>

```bash
PYTHONPATH=.:game:network_sis .venv/bin/python - <<'EOF'
import glob, numpy as np, pandas as pd
from network_communities import paired_world_mean_ci
D = "reinforcement_learning/data/rl_community/"
def load(vt, kind):
    files = sorted(glob.glob(D + f"rl_community_v3_repaired_b1_v{vt}_w??_from_v1_repaired_b1_v{vt}_w??_with_random_ne{kind}_d42.csv"))
    assert len(files) == 20
    return pd.concat(pd.read_csv(f) for f in files)
def path_sum(df, col, upto): return df[col].map(lambda s: sum(float(x) for x in s.split(";")[:upto]))
def share(df, day): return df.willingness_path.map(lambda s: float(s.split(";")[day]) if isinstance(s, str) else np.nan)
def wm(df, values): return pd.Series(values.values, index=df.world.values).groupby(level=0).mean().sort_index().values
def cell(a, b):
    m, (lo, hi) = paired_world_mean_ci(a, b)
    return f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}], {(a > b).sum()}/20"
for v, vt in {0.0475: "04750", 0.07125: "07125"}.items():
    base, grid, sched, coh, hyb = (load(vt, k) for k in ("", "_with_switch_grid", "_with_switch_schedule", "_with_cohort", "_with_rotation_hybrid"))
    rows = pd.concat([base, grid[grid.policy.str.startswith("switch_p")], sched[sched.policy.str.startswith("sched_")],
                      coh[coh.policy.str.startswith("cohort")], hyb[hyb.policy.str.startswith("rot_then")]])
    P = {p: g.sort_values(["world", "run"]) for p, g in rows.groupby("policy")}
    pay = {p: {d: wm(g, path_sum(g, "payoff_path", d)) for d in (14, 21, 42)} for p, g in P.items()}
    print(f"\n== v/v_dom {v / 0.095:.2f}")
    for p in sorted(P):
        if p != "random_ne":
            g = P[p]
            print(f"{p:24s} - pure Nash d14 {cell(pay[p][14], pay['random_ne'][14])} | d21 {cell(pay[p][21], pay['random_ne'][21])} | "
                  f"d42 {cell(pay[p][42], pay['random_ne'][42])} | - rotation even d42 {cell(pay[p][42], pay['rotation_even'][42])} | "
                  f"Followers d7/14/21/42 " + "/".join(f"{share(g, d).mean():.2f}" for d in (7, 14, 21, 42))
                  + f" | infected {g.infected_person_days.mean():.0f} | contacts {2 * g.active_edge_days.mean() / (200 * 42):.2f}"
                  + f" | same payoff as rotation even {np.isclose(g.group_payoff.values, P['rotation_even'].group_payoff.values).mean():.2f}")
    for who in ("random", "contacts"):
        ev = pd.read_csv(D + f"switch_rl_eval_{who}_v{vt}.csv").sort_values(["world", "run"])
        E = {r: wm(g, g.group_payoff) for r, g in ev.groupby("role")}
        print(f"3b {who}: chosen " + ", ".join(f"{r} {g.policy.iloc[0]}" for r, g in ev.groupby("role")))
        for name, ref in (("best p", E["best_p"]), ("best (p,T)", E["best_pT"]), ("pure Nash", pay["random_ne"][42]),
                          ("rotation even", pay["rotation_even"][42])):
            print(f"   RL - {name}: {cell(E['rl'], ref)}")
EOF
```

</details>
