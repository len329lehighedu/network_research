# Round 13 data synthesis (working document, not the report)

2026-12-07, Claude (main session); ending added 2026-12-08. All data are in: steps 1, 2e, 2f (PPO on the ring), 3,
4, and the explore 1 control network.
Every number below comes from saved files, read by readings that were fixed before each run. The main session
re-checked the forks' key numbers from the raw files with its own code (scripts and outputs are listed at the end).
All of them match, apart from one detail of step 1, now corrected.
This document is the basis for Report 13, its figures and the email. It is not sent to the professor.
**Status 2026-12-08: Round 13 closed, email sent by Le Minh.** Report 13 holds the final wording of every step; where
this document and the report differ, the report wins (later corrections: F4b comparator, F2 middle tercile).

How to read the numbers:
- **Payoff** is the group payoff over 120 days: 2v per active edge-day for contacts, minus c per day at home, minus
  L_day per infected person-day.
- **Picks and CIs.** Each rule family's member is picked on the validation runs (20 worlds x 25 runs) and judged on
  the evaluation runs (20 new worlds x 50 runs). [lo, hi] is a world-paired 95% bootstrap interval. A star marks a CI
  above 0, a minus sign a CI below 0.
- **Settings.** In setting I the planner sees true case counts. In setting II it sees half of the cases, 2 days late.
- **Rules.**
  - m (the case-count rule): rotate a community while its own cases O >= m.
  - E1 (pre-emption): rotate if O >= m or N >= n*.
  - E3 (the raised bar): rotate iff O >= m + c N.
  - N is the community's neighbor pressure.
  - Old best: the best of always rotate, first T days, m, E1 and E2.
- **Networks.**
  - 8x25: 8 communities of 25 people. Every community pair is linked by about 7 edges.
  - Ring: 10 communities of 20 people on a ring. The link probability between two communities falls by 0.3 per ring
    step, so the two adjacent communities carry about 70% of a community's outside links: about 14 edges per adjacent
    pair, and almost none across the ring.
  - Uniform 10x20 (`uniform10`, the control): the ring's 10 communities of 20, but every community pair is linked,
    about 4.4 edges per pair. It differs from the ring only in where the outside links go.
  - All three networks have the same mean degree: about 6 links inside the community and 2 outside, per person.

## The story

The professor asked, in effect, whether the Round 12 findings were luck. Three networks now give the answer: the
case-count rule is not luck; the two neighbor-signal refinements depend on the network, each for its own reason; and
RL's discovery was real on the network where it was found, but it does not carry over.

**1. The case-count rule is the robust core.**
- Under pure Nash the three networks have the same epidemic: 601-615 infected person-days (0.75 v_dom, lambda 0).
- On all three, the best m rule gains about +1500 to +2650 over pure Nash at 0.75 v_dom with true counts. The gain is
  slightly larger on the two 10x20 networks (F3, F3b).

**2. Pre-emption (E1) needs outside links that are spread out.**
- At 0.50 v_dom with true counts, E1 beats the best m rule in 4 of 4 cells on 8x25 (+299 to +359) and on uniform10
  (+347 to +540). On the ring it does so in only 1 of 4 (+18 to +82).
- Uniform10 and the ring differ only in locality, so locality is what removes pre-emption. Why is not measured.

**3. E3 (the raised bar) is specific to 8x25.**
- On 8x25 it holds, and it has a mechanism.
  - It beats the old best in 7 of 8 cells at 0.75 v_dom.
  - It rotates less, keeps more Followers, AND has fewer infections: a double dividend.
  - With true counts, a rotation at high neighbor pressure saves the community about nothing over 14 days, because it
    removes few contacts there (step 4).
  - Setting I was not used to build E3, and there 10 of the 15 E3 rules beat m1 on eval. On this network the gain is
    not a lucky pick.
- By the readings fixed before each batch, E3 fails on both 10x20 networks: CI above 0 in 1 of 8 cells on each,
  where 5 were needed.
- By the control's fixed reading, the cause is the number and size of communities (with thinner links per community
  pair), not the ring.
- The diagnostics after the reading grade the failure (main-session check, F3b).
  - With true counts on uniform10, 3 of the 15 E3 rules still beat m1 (+289 to +359, mean over lambda; 8x25: 10 of
    15; ring: 0 of 15). The validation pick does not find them reliably.
  - With detected counts, no E3 rule beats m1 on either 10x20 network.
  - So E3's gain shrinks with 10x20 and vanishes with locality or with noisy counts.

**4. RL found E3 on 8x25, never learned pre-emption, and found nothing on the ring.**
- Step 1. Started AT E1 with an entropy bonus, PPO still leaves pre-emption: the own reward keeps it in 7 of 16 runs,
  the group reward in 1 of 16. Every pick plays about like m1. The cause is signal-to-noise, not exploration and not
  the per-community reward.
- Step 2f. On the ring, PPO beats the ring's best rule in 0 of 8 cells at 0.75 v_dom and plays about like m1. Its maps
  show the rising bar in only 10 of 32 networks in setting II (8x25: 23 of 32) and in none in setting I. There is no
  new rule to distill. (Correction 2026-12-08: the 0 of 8 counts against the best rule WITH E3; against the best
  rule without E3, as Round 12 counted its 3, the ring gives 2 of 8, both where validation picked m2. See F4b.)
- So the RL claim narrows (D-d). PPO is a useful generator of candidate rules, but candidates must be tested on other
  networks: its one find was specific to the network. It cannot learn a delayed benefit shared with other
  communities.

**The ending, in one line.** Recommending rotation by a community's own case count sustains compliance on every
network we tried. Using neighbor information helps only on some networks: pre-emption needs well-mixed outside links,
and the raised bar needed the original network. RL found that network's refinement but nothing general.

## Findings

### F1. E3 on 8x25: the gain and how it is made (Round 12 data, behaviour read in Round 13)
- E3 pick - old best at 0.75 v_dom (Report 12 table 3c; discovery figure (b)):
  - setting I: +377 / +343 / +396 / +31;
  - setting II: +298 / +388 / +299 / +178;
  - CI above 0 in 7 of 8 cells, below 0 in none.
- At 0.50 v_dom E3 loses to E1: -633 to -114 (CI below 0 in 5 of 8 cells).
- How E3 beats m1, on eval at 0.75 v_dom (run means; m1 -> E3 pick):

| network | setting | E3 - m1 payoff (lambda 0 / .025 / .05 / .1) | rotating share | infected person-days | final follow rate |
|---|---|---|---|---|---|
| 8x25 | I | +368 / +550 / +479 / +389 | 0.23-0.38 -> 0.10-0.17 | -26 / -37 / -31 / -26 | 0.18-0.34 -> 0.33-0.41 |
| 8x25 | II | +298 / +231 / +75 / +149 | 0.18-0.26 -> 0.10-0.18 | -21 / -17 / -6 / -8 | 0.23-0.36 -> 0.30-0.40 |
| ring | I | +33 / +89 / +116 / +4 | 0.17-0.29 -> 0.07-0.10 | +1 / -4 / -7 / -1 | 0.26-0.40 -> 0.40-0.46 |
| ring | II | -124 / -254 / -137 / -44 | 0.13-0.21 -> 0.08-0.12 | +10 / +19 / +11 / +2 | 0.30-0.41 -> 0.38-0.46 |

- On 8x25, E3 rotates less, keeps a higher follow rate and has fewer infections: the waiting pays twice.
- On the ring the first two effects remain, but the infection saving is 0 in setting I and turns into a cost in
  setting II.

### F2. Why E3 waits: one extra rotation is worth less at high neighbor pressure (step 4, standard method)
- **Design.** In a base E3 run, community k is made to rotate or to wait on one day d at which it shows 1-2 cases. The
  two arms are paired with the same seed, and E3 plays everywhere else and afterwards.
- **States.** 5,859-9,534 per cell, drawn past-only.
- **Cells.** 0.75 v_dom x settings I and II x lambda 0.1 and 0, on validation worlds 0-19 x 25 runs.
- **N terciles.** Fixed from the base runs before any forced run.
- **Reading (fixed before the run).** k's infected person-days saved over the next 14 days, low N minus high N, with a
  world-paired CI. "The benefit falls with N" holds iff that CI is above 0.

| cell | k saved, low N | k saved, high N | low - high | day d saving, low - high | k contacts lost, low -> high |
|---|---|---|---|---|---|
| I, lambda 0.1 | +0.43 [+0.26, +0.59] | +0.06 [-0.09, +0.19] | +0.37 [+0.14, +0.61]* | +0.085* | 22 -> 7 |
| I, lambda 0 | +0.62 [+0.37, +0.90] | -0.05 [-0.27, +0.16] | +0.67 [+0.30, +1.06]* | +0.074* | 17 -> 7 |
| II, lambda 0.1 | +0.50 [+0.35, +0.65] | +0.32 [+0.16, +0.49] | +0.18 [-0.05, +0.42] | +0.043* | 20 -> 19 |
| II, lambda 0 | +0.47 [+0.28, +0.66] | +0.32 [+0.12, +0.53] | +0.15 [-0.11, +0.42] | +0.033* | 10 -> 18 |

- **True counts.** The benefit falls with N in both cells, to about 0 at high N. At high N a rotation takes away far
  fewer of k's contacts (7 instead of 17-22 over 14 days), so it can prevent little. Why the members are already
  home at high N (fewer Followers left, or Nash attendance already low) was not measured.
- **Detected counts.** The benefit falls in the same direction, but the drop is not significant, and a rotation at high
  N still saves about 0.3 person-days. Note that setting II's "high N" is low in true terms: its cut points are 0.48
  and 0.96, against 1.2-1.24 and 1.96-2.0 in setting I. This is the setting in which E3 was discovered, so the
  mechanism is shown for true counts and only partly for detected counts.
- **Day-d saving.** The exact saving on day d itself (expected new infections in k) falls with N in all 4 cells.
- **Day 120.** All 4 CIs cover 0. After a toggle the later pure-Nash draws are reshuffled, so this window is about 8x
  noisier than the 14-day one.
- **History (for the report's details only).** The first step 4 sampler picked days using the base run's future, which
  biases the estimate. An inverse-probability reanalysis gave the same direction: +0.59 / +0.62 / +0.47 / +0.27. The
  past-only run above replaces it (DECISIONS 'Step 4 CORRECTION' and 'STANDARD METHOD').
- **Unexplained, keep out of the email.** In the MIDDLE N tercile, an extra rotation in k raises the other communities'
  14-day infections in 3 of 4 cells: -0.36 to -0.40 person-days saved, CI below 0 in 2 of 4 (setting II lambda 0.1:
  -0.03). (Corrected 2026-12-08 from 'all 4 cells, CI below 0 in 3 of 4', checked against `readings_e3_why_v2.txt`.)
  This does not happen in the low or the high tercile.

### F3. Second network: E3 fails; pre-emption shrinks; the case-count rule holds (steps 2d-2e)
- **n\* on the ring.** Same D8 definition (percentiles of N on case-free days):
  - setting I: 0.80 / 1.85 / 2.65 / 4.30;
  - setting II: 0.50 / 1.20 / 1.70 / 2.80.
  - N is more local on the ring: it is exactly 0 on about half of the case-free community-days.
- **E3 pick - old best on eval** (CI above / covering / below 0):

  | setting | ring | 8x25 |
  |---|---|---|
  | I | 1 / 5 / 2 | 3 / 1 / 4 |
  | II | 0 / 7 / 1 | 4 / 3 / 1 |

- **At 0.75 v_dom** (lambda 0 / .025 / .05 / .1):
  - setting I: +208 / +89 / +347* / +4;
  - setting II: -124 / -254 / -137 / -44;
  - so CI above 0 in 1 of 8 cells and below 0 in none: **fails** by the fixed reading (holds: at least 5; fails: at
    most 2).
- **Where the picks land.** The E3 picks sit in the same region as on 8x25 (m 0.5, c 0.5-1.5): the shape carries over,
  the gain does not.
- **Old best at 0.75.** It is m1 or m2 in all 8 ring cells; on 8x25 it was E1 in 3 of the setting I cells.
- **Not a pick effect.**
  - The whole E3 family falls from validation to eval on the ring. Mean of the 15 E3 rules minus m1: setting I +97
    -> -188, setting II -133 -> -393.
  - On 8x25 the same numbers are +207 -> +236 and -9 -> -47.
  - Pooled over all 40 worlds, the ring's E3 family is about m1 in setting I (about -50) and below it in setting II.
  - In setting II, no E3 rule beats m1 on eval, even when it is chosen on eval.
- **What the neighbor signal adds over the best m rule** (eval, world-paired):

| setting, v | 8x25: best E1 - best m | ring: best E1 - best m | ring: E3 pick - best m |
|---|---|---|---|
| I, 0.50 | +299* / +342* / +359* / +358* | +82* / +40 / +37 / +18 | -207- / -120 / -100 / -106 |
| II, 0.50 | +97 / +29 / +96 / +107* | -51 / -6 / -43 / +22 | -139 / -160 / -108 / -98 |
| I, 0.75 | +20 / -24 / +84 / +184* | -168- / -515- / -147- / -160 | +208 / +89 / +347* / +4 |
| II, 0.75 | +23 / -116 / +195* / -71 | -80 / -67 / -27 / -166- | -124 / -254 / -137 / -44 |

- **The best m rule's gain over pure Nash** (lambda 0 / .025 / .05 / .1):

  | setting, v | 8x25 | ring |
  |---|---|---|
  | I, 0.75 | +2417 / +2211 / +1760 / +1507 | +2489 / +2514 / +2016 / +1704 |
  | II, 0.75 | +1896 / +1652 / +1101 / +952 | +2211 / +1963 / +1744 / +1322 |
  | I, 0.50 | +1702 / +1674 / +1570 / +1144 | +1627 / +1547 / +1565 / +1278 |
  | II, 0.50 | +1242 / +1133 / +940 / +644 | +1303 / +1187 / +1045 / +829 |

  The gain is larger on the ring in 13 of 16 cells.
- **Same epidemic size.** Under pure Nash the ring has 602 infected person-days and 8x25 has 615 (0.75, lambda 0). On
  the ring m1 rotates less (0.17-0.29 vs 0.23-0.38 of community-days, setting I 0.75) and earns more.

### F3b. Control network: E3 fails at 10x20 without the ring; pre-emption comes back (explore 1, D-a)
- **The network.** `uniform10` is 10x20, made by the ring generator with decay 1.0.
  - Every pair of communities is linked, about 4.4 edges per pair (8x25: 7.1).
  - Degrees are 6 inside and 2 outside, as on the other two networks.
  - Its worlds share the ring worlds' initial infected, splits, run streams and inside edges; only the outside edges
    differ.
  - Its n* grid: setting I 1.10 / 1.75 / 2.15 / 2.85, setting II 0.60 / 1.00 / 1.20 / 1.70.
  - The same 640 + 640 jobs as 2e, run 22:51-06:17. The reading was fixed in DECISIONS before the batch.
- **Three networks** (eval; picks made on validation; world-paired CI; * CI above 0, - below):

| quantity | 8x25 | ring | uniform10 |
|---|---|---|---|
| E3 pick - old best, 0.75, setting I (lambda 0 / .025 / .05 / .1) | +377* / +343* / +396* / +31 | +208 / +89 / +347* / +4 | -394- / +186 / +71 / +263* |
| E3 pick - old best, 0.75, setting II | +298* / +388* / +299* / +178* | -124 / -254 / -137 / -44 | -24 / -4 / +3 / +151 |
| 0.75 cells: CI above / covering / below 0 (of 8) | 7 / 1 / 0 | 1 / 7 / 0 | 1 / 6 / 1 |
| **main verdict** (holds: >= 5 above, none below; fails: <= 2 above) | **holds** | **fails** | **fails** |
| old best family at 0.75 | E1, E2, m | m | E1 (setting I), m |
| S1: best E1 - best m, 0.50, setting I | +299* / +342* / +359* / +358* | +82* / +40 / +37 / +18 | +371* / +540* / +347* / +438* |
| S1 reading (CI above 0, of 4) | 4: pre-emption | 1: little | 4: pre-emption |
| S2: E3 pick - m1 infected person-days, 0.75, setting I | -27 / -37 / -31 / -25 | +1 / -4 / -7 / -1 | +22 / -14 / -12 / -16 |
| S2: same, setting II | -21 / -17 / -6 / -8 | +10 / +19 / +12 / +2 | +2 / -0 / -1 / -3 |
| S2 reading (fewer infections, of 8) | 8: dividend | 3: none | 6: dividend (setting II within 3) |
| best m gain over pure Nash, 0.75, setting I | +2417 / +2211 / +1760 / +1507 | +2489 / +2514 / +2016 / +1704 | +2647 / +2177 / +2064 / +1767 |
| infected person-days under never (0.75, lambda 0) | 615 | 602 | 601 |

- **By the fixed reading, the cause is size, not locality.**
  - E3 fails on uniform10, so the number and size of communities (with thinner links per pair) are enough to stop it.
  - The ring's locality is not needed for the fail.
- **But the neighbor signal's other use comes back.**
  - E1 pre-empts at 0.50 on uniform10 as on 8x25, by +347 to +540 over the best m, 4 of 4 cells.
  - So the ring's loss of pre-emption (F3, "what N adds") is a locality effect.
  - Two parts of F3 have two causes: E3's gain needs more than 10x20 uniform mixing; E1's pre-emption needs non-local
    links.
- **Where E3 stands on uniform10, by setting** (diagnostics after the reading, `uniform10/diagnostics_uniform10.txt`):
  - **Setting I sits between the two other networks.**
    - E3 pick - m1 at 0.75 is +188 / +201 / +239 in three cells (8x25: +368 to +550; ring: +4 to +116).
    - The eval-best E3 rule is above the old best in 4 of 4 cells. This is an oracle, not a valid pick (ring: 2 of 4).
    - The one 'below' cell (lambda 0) is a validation pick, e3_m1_c1.25, that drops from +227 on validation to -394
      on eval.
    - The old best here is E1, which is strong on uniform10.
  - **Setting II is like the ring.**
    - No E3 rule beats m1 on eval in any 0.75 cell (0 of 15).
    - The E3 family is below m1 on validation and on eval.
    - The validation picks have c = 0.5 and behave almost like m1: rotating share 0.14-0.21 -> 0.12-0.16, infected
      person-days within 3.
    - So S2's "6 of 8" is three setting I cells (-12 to -16) plus three setting II differences under 3 person-days.
- **The whole E3 family against m1** (main session, 2026-12-08, after the reading; not a valid pick, a check of
  whether good E3 rules exist; `uniform10/main_session_e3_family_three_nets.py`).
  - Each of the 15 E3 rules minus m1 at 0.75 v_dom, eval, averaged over the 4 lambda cells per world, world
    bootstrap CI. The table shows the count of rules with CI above 0 / below 0, and the best rule.

  | setting | 8x25 | ring | uniform10 |
  |---|---|---|---|
  | I | 10 / 0; m0.5 c0.50 +467 [+298, +627] | 0 / 6; m0.5 c1.25 +89 [-79, +292] | 3 / 3; m0.5 c0.50 +359 [+196, +523] |
  | II | 2 / 5; m0.5 c0.75 +246 [+79, +414] | 0 / 11; m0.5 c0.50 -35 [-175, +93] | 0 / 7; m0.5 c0.75 +116 [-35, +266] |

  - Setting I: uniform10 lies between the other two. Its m = 0.5 rules gain +120 to +359 over m1 (8x25: +391 to
    +467). The failure there is partly the pick: on validation the same rules gave +131 to +283. In the lambda 0 cell the
    pick (m1 c1.25) was +339 over m1 on validation and -292 on eval (D4 of the diagnostics).
  - Setting II: no E3 rule beats m1 on either 10x20 network. This is where E3 was discovered (8x25, PPO maps).
  - Validation and eval disagree more on the 10x20 networks than on 8x25 (ring setting I, m = 0.5 rules: +289 to
    +437 on validation, -5 to +89 on eval). With 20 worlds per split, gains under about 200 cannot be pinned down.
- **Same epidemic.** Under pure Nash the three networks have 601-615 infected person-days, and the best m rule gains
  about as much on each.
- **For Report 13.**
  - The Limits line "locality / size confound until D-a" becomes this result.
  - Q1 is answered: "both, for different parts".
  - Lead with the fixed verdict (size), then S1 (locality removes pre-emption).

### F4. The learner: PPO cannot keep pre-emption; the group reward makes it worse (step 1)
- **Setup.** E1 start, entropy 0.003, setting I 0.50 v_dom, 4 cells x 4 seeds. "Keep" means the final greedy map
  still rotates at O = 0 for some N <= 3.5.

| arm | keep, entropy 0.003 | keep, entropy 0 (Round 12) | fixed verdict |
|---|---|---|---|
| own reward | 7/16 | 4/16 | partial |
| group reward (the 200-person payoff / 8) | 1/16 | 0/16 | leaves E1 -> the objective |

- **Kept runs mostly sit at the grid edge.** Of the 7 own-reward keeps, 4 keep pre-emption only at N = 3.5 and 1 from
  N = 3.0. Only 2 keep it from N = 2.5, near E1's n* of 2.20.
- **Entropy effect:** not detectable (7/16 vs 4/16, p 0.46).
- **Group vs own:** the group reward keeps less (pooled 1/32 vs 11/32, p 0.003). This goes against "the per-community
  reward hides the benefit to others".
- **Eval.**
  - Every pick is below the E1 rule: own -277 / -319 / -226 / -240, group -274 / -310 / -359 / -329 (all 8 CIs below 0).
  - Every pick is about at m1: own +21 / +23 / +133* / +118*, group +24 / +33 / -0 / +29.
- **Neutral-start arms:** not run (no arm kept E1 in 8 or more runs, D13-2).
- **Reading.** Pre-emption is like insurance. The cost (contacts, today, in this community) is certain. The benefit (an
  outbreak that does not happen, later, often elsewhere) is rare and drowned in noise. A group reward adds the other 7
  communities' luck to every decision, so the noise grows.
  - **Correction 2026-12-08 (main session).** Round 12's paired deviation check (`ppo_step3_e1/diag_deviation/
    snr_deviation.md`, recomputed) shows that the group payoff shows pre-emption's value 1.4-2.3x MORE clearly per run
    than the own payoff (signal 6-11x, noise 4-5x). So "the group reward makes the signal weaker" is not supported. Why
    the group reward kept less stays a reading: in training the other 7 communities sample their actions at once, and
    the check holds them fixed at E1 (credit assignment). Report 13 step 1 now says so, with the check as a table. The text Le Minh liked is in the step 1 NOTES, 'Reading for
  the report and email'.

### F4b. PPO on the ring: nothing beyond the simple rules (step 2f)
- **Run.** The Round 12 PPO setup (signal state O, N, trend; 4 seeds per cell; the pick made on validation), on the ring,
  16 cells. Batch 15:21-22:51 on 12-07 at -P 11; 64 networks, 16 eval files, no errors.
- **Reading (fixed before the run, with its amendment).** At 0.75 v_dom, count the cells where PPO "beats" the ring's
  best rule: the CI of PPO - best rule above 0 AND PPO - m1 above 0 in mean. At least 3: PPO finds more; at most 1:
  nothing beyond the simple rules.
- **Result** (eval, world-paired; lambda 0 / .025 / .05 / .1). The ring's best rule at 0.75 is the E3 pick in all 8
  cells.

  | setting, v | PPO - ring's best rule | PPO - m1 |
  |---|---|---|
  | I, 0.75 | +59 / -151 / -66 / -69 | +92 / -61 / +51 / -66 |
  | II, 0.75 | +72 / +206 / +47 / +15 | -52 / -49 / -90 / -29 |
  | I, 0.50 | -61- / -105- / 0 / -13 | +20 / -65 / 0 / +4 |
  | II, 0.50 | -93 / -113- / -75 / -105 | -144- / -120- / -118- / -83 |

  - Beats in 0 of 8 cells at 0.75: **nothing beyond the simple rules on the ring**. All 16 CIs at 0.75 cover 0. PPO
    plays about like m1.
  - In setting II, PPO's mean is above the E3 pick only because that pick falls below m1 on eval. The amendment was
    written for exactly this case.
  - At 0.50, PPO does not pre-empt: no network rotates at O = 0 (0 of 32 per setting), and its CI is below 0 against the best
    rule or m1 in 5 of 8 cells. This is as on 8x25 (F4).
- **Maps.** The bar rises with N in 0 of 32 networks in setting I and 10 of 32 in setting II (Round 12 on 8x25: 2 and
  23 of 32). There is no map to distill into a new rule.
- **CORRECTION 2026-12-08 (main session, at Le Minh's question "why is the ring's best rule E3 when E3 fails?").**
  The fixed reading compares PPO with the best rule picked on validation over ALL rules, E3 included. Round 12's
  3 cells on 8x25 were counted against the best rule WITHOUT E3 (E3 did not exist yet). So "0 of 8 on the ring vs 3 of
  8 on 8x25" mixes two comparators. `ppo_ring10/main_session_comparators.py` (-> `.txt`) puts both networks on both:
  - without E3: 8x25 3 of 8 (setting II), ring 2 of 8 (setting I, lambda 0 and 0.05: +267 [+52, +504], +281 [+30,
    +532]; both where validation picked m2, which falls below m1 on eval; PPO - m1 there +92 / +51, CIs cover 0), which
    the fixed thresholds would read as partial;
  - with E3: 8x25 0 of 8 (minus Report 12 3c's E3 - PPO; E3 is the best rule of all families at 0.75, 3e), ring 0 of 8.
  - Why the ring's best rule is E3: on validation the E3 pick leads the best earlier rule (m) in all 8 cells by +167
    to +668; on eval by -254 to +347 (the E3 failure).
  - The fixed reading stays 0 of 8. What separates the networks is how far PPO gets past m1 (8x25 setting II +163 to
    +285, CIs covering 0; ring -90 to +92) and the maps (23 vs 10 of 32 in setting II). Report 13 step 2 says this.
- **Check.** The explore 1 session checked the 16 PPO - m1 values against the chain log and the ring diagnostics (within
  1). The main session recomputed every number in the table from the raw eval files with its own code (means equal, CIs within 10,
  bootstrap seed; `ppo_ring10/verify_main_session.py`).

### F5. The discovery figure (step 3)
- **File.** `figures/round13/fig_discovery.png`, caption in `figures/round13/README.md`.
- **(a)** The PPO map (setting II, 0.75 v_dom, lambda 0.1), with the E3 pick's line O = 1 + 0.5 N.
  - The bar rises with N in all 4 seeds.
  - The picked network differs from the E3 pick on 4.2% of community-days.
- **(b)** E3 - old best in all 16 cells (8x25).
- **To do.** Add the ring and uniform10 cells (see D-f). With them, the figure shows the discovery and its
  replication test together.
- The three Round 12 figures are redrawn without in-figure text (`figures/round13/`).

## Pending (no new data needed)
Closed 2026-12-08: 4e became tables (Report 13, 4a / 4b; no figure); the discovery figure stays 8x25 only (D-f);
Report 13 steps 1-4, the Sheet and the email are done and sent (the cross-review in a new session was skipped).
Still open: Report 13's Main results, Limits and `reports/README.md` row (see STATE.md).

## What the professor will ask next
Answered by the data already in:
- **"Is it the number of communities or the ring?"** Both, for different parts: number / size stops E3 (fixed reading),
  locality stops pre-emption (F3b).
- **"Is the 10x20 fail just a noisy pick?"** Partly, in setting I on uniform10 only: good E3 rules exist there, but
  the validation pick misses them. In setting II, and on the ring, no E3 rule beats m1 even when chosen on eval (F3b).
- **"Did PPO find anything on the ring?"** No (F4b).

Still open. Each has a cheap check or is a stated limit:
- **Q2. "Why does waiting stop paying on 10x20?"** Step 4's toggle explains why waiting pays on 8x25: at high N a
  rotation saves almost nothing. If on the 10x20 networks a rotation at high N still saves infections, waiting there
  gives up real protection. That would link step 4 to step 2 with the same measurement.
  - Cost: step 4's runner with a network option (small code change and the same gates), 4 cells per network, about
    25-30 min per network at -P 4. -> D-b.
- **Q5. "Which network feature does E3 need?"** The two 10x20 networks differ from 8x25 at once in community size
  (20 vs 25), number (10 vs 8) and links per community pair (4.4 vs 7.1). A fourth network, e.g. 8x20 or 10x25 with
  uniform mixing, would separate part of this. It costs another night batch (n* pre-pass, gates, about 7.5 h). -> D-e.
- **Q6. "Why does locality remove pre-emption?"** Not measured. One guess is that on the ring, high N mostly means an
  adjacent outbreak that has already crossed the 14 links. A toggle at O = 0 (pre-emptive rotation) by N tercile on
  the ring vs uniform10 would test it, with step 4's machinery and a new state filter. Proposal: name it as the next
  step, do not run it now.
- **Q3. "Why only with true counts?"** Unchanged. Step 4's drop is significant only in setting I, and E3 was found in
  setting II. Partial answer: setting II's high-N tercile is mostly low true pressure (cut points 0.48 / 0.96).
  Stated as a limit.

## Decisions for Le Minh (proposals)
- **D-a. Control network.** DONE (explore 1, F3b).
- **D-b. Step 4 toggle on the two 10x20 networks (Q2).** DONE 2026-12-08 (Report 13, 4b). Proposal was: yes, by day, before the report. It is the one check
  that turns "E3 fails on 10x20" into "E3 fails on 10x20 because ...". The reading must be fixed first (the same as
  step 4's: low N minus high N, 14-day saving). About 1 h for both networks, plus gates.
- **D-c. Framing.** USED in Report 13 step 2. Lead step 2 with the plain result: "E3 does not replicate on either 10x20 network; the case-count
  rule does, and pre-emption does wherever outside links are spread out." Then the control network, then the
  graded diagnostics. Do not soften it: the professor said step 2 matters most because a reviewer will ask.
- **D-d. The paper's RL claim.** USED in the review of the email. Confirmed by 2f: "PPO generated a candidate rule that held on its own network and
  not on others; it could not learn a delayed, shared benefit (pre-emption)". The professor wrote "This is the RL
  result the paper needs" before he saw the 10x20 results; say plainly that the claim is now narrower.
- **D-e. A fourth network (Q5).** Not run; whether the sent email offered it is unknown (see STATE.md). Proposal: no, not before Report 13. Offer it in the email as one of the next steps
  and let the professor choose.
- **D-f. Discovery figure with three networks.** DECIDED 2026-12-08 by Le Minh: no extra panels; the figure stays 8x25 only. Old proposal: keep (a), the 8x25 PPO map, and show E3 - old best as
  three stacked panels: (b) 8x25, (c) ring, (d) uniform10, with the same axes. That follows the vertical-panel rule.

## Report 13 outline (follows the professor's order; Main results lead with step 2)
1. Main results: 5 bullets, in the order of "The story" (case-count rule; pre-emption; E3; RL; step 4).
2. Setup: the two new networks (generator, decay 0.3 and 1.0, degrees, n* grids), and what stays the same.
3. Step 1: the learner (F4). One table: the keep counts plus eval.
4. Step 2: the new networks (F3, F3b, F4b, with F1's behaviour table). Tables:
   - E3 - old best on three networks (the F3b table, main rows);
   - what N adds (pre-emption at 0.50);
   - the m-rule gain over pure Nash;
   - the E3 family against m1 (F3b);
   - PPO on the ring (F4b).
5. Step 3: the discovery figure (F5), with the two 10x20 networks (D-f).
6. Step 4: why E3 waits (F2), and on 10x20 if D-b runs. One table or figure: the 14-day saving by N tercile.
7. Limits:
   - three networks of the same mean degree; which feature E3 needs is not separated (Q5);
   - why locality removes pre-emption is not measured (Q6);
   - step 4 shown for true counts only;
   - the step 4 correction;
   - the middle-tercile spillover;
   - 20 worlds per split cannot pin down gains under about 200;
   - PPO budget and seeds.

## Sources and main-session re-checks (2026-12-07; outputs saved next to each script)
- **Step 1.** Run `PYTHONPATH=. .venv/bin/python reinforcement_learning/data/rl_community/ppo_r13_step1/verify_main_session.py`.
  - Keeps are recomputed from the saved greedy maps, and eval gaps from the eval and rule CSVs.
  - Everything equals `readings_r13.txt`.
  - Correction: of the 7 own keeps, 4 rotate only at N = 3.5 (not 5); NOTES and STATE are fixed.
- **Step 2e.** Run `reinforcement_learning/data/rl_community/ring10/verify_main_session.py`.
  - It re-picks on validation and re-bootstraps on eval.
  - Picks and means equal `readings_ring10.txt`; CIs differ by at most 5 (bootstrap seed); counts 1/5/2 and 0/7/1.
- **F1 behaviour table.** `ring10/main_session_e3_vs_m1_behaviour.py`. **What N adds.** `ring10/main_session_what_n_adds.py`.
  - Both read saved data only, both networks.
- **Step 4.** Run `reinforcement_learning/data/rl_community/e3_why_v2/verify_main_session.py`.
- **D-b (step 4 on the 10x20 networks).** Run `reinforcement_learning/data/rl_community/e3_why_net/verify_main_session.py`
  (-> `.txt`; pandas + numpy only, no repo module). Effects rows = states rows, O in 1-2, day <= 106, base E3 decision =
  O >= m + c N in every state, 10x20 base rule = validation pick over the 15 E3 rules, terciles = saved cut points;
  every R1 / R2 / matched-N / 10x20 - 8x25 mean equal to the readings, CIs within 0.02; 0 checks failed (2026-12-08).
  The attendance diagnostic (`diag_wait_arm.txt`) was not recomputed; its E3-wait states per tercile equal the
  effects files in all 6 network x cell blocks.
  - Terciles are recomputed from the states (equal to `n_cut_points.csv`); the primary readings equal
    `readings_e3_why_v2.txt`.
- **Step 3.** The fork's own checks: the 0.75 cells equal Report 12 table 3c, and the picked network equals Round 12's.
  The 0.50 range (-633 to -114) matches `ring10/diagnostics_ring10.txt` (8x25 rows).

## Main-session re-checks, 2026-12-08 (explore 1 and step 2f)
- **Explore 1.** Run `PYTHONPATH=. .venv/bin/python reinforcement_learning/data/rl_community/uniform10/verify_main_session.py`.
  - It re-picks on validation and re-bootstraps on eval, from the raw uniform10 CSVs.
  - Picks and means equal `readings_uniform10.txt` and `three_networks.txt`. CIs differ by at most 14 (bootstrap
    seed). Counts at 0.75: setting I 1 / 2 / 1, setting II 0 / 4 / 0, so 1 above and 1 below of 8: fails. S1 (E1 - m
    at 0.50, setting I) is above 0 in 4 of 4; the S2 infection differences are equal.
- **Step 2f.** Run `reinforcement_learning/data/rl_community/ppo_ring10/verify_main_session.py`.
  - The best rule is re-picked on validation over all ring rules (the E3 pick in all 8 cells at 0.75). PPO - best and
    PPO - m1 come from the raw eval files.
  - Every mean equals `readings_ppo_ring10.txt`; CIs differ by at most 9. Beats: 0 of 4 and 0 of 4 at 0.75.
- **The E3 family on three networks** (new, F3b). `uniform10/main_session_e3_family_three_nets.py`, output `.txt`
  next to it. Saved data only.
