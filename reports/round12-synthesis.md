# Round 12 data synthesis (working document, not the report)

2026-12-05, Claude. All Round 12 data are in. Every number below was read from saved files by readings fixed before
each run (sources at the end of each section), and the fork's experiments were re-verified from raw files.
This is the basis for the step 4 figures, Report 12 and the email; it is not itself sent to the professor.

How to read the numbers: payoff = group payoff over 120 days (contacts 2v per active edge-day, minus c per day at
home, minus L_day per infected person-day). "Gain over NE" = minus pure Nash (never rotate), run for run.
Rules and PPO are both policies; each family's member is PICKED on validation (20 training worlds x 25 runs) and
JUDGED on eval (20 new worlds x 50 runs, same seeds for every policy). [lo, hi] = world-paired 95% bootstrap CI.
Setting I = the planner sees true case counts; setting II = half of the episodes detected, 2 days late.
Cells: v = 0.50 / 0.75 v_dom x lambda (outside cases per day) 0 / 0.025 / 0.05 / 0.1.

## The story

PPO now learns the case-count rule from a neutral start (the professor's gate). Then, with neighbor cases N in the state,
the best rule depends on how much contacts are worth: at 0.50 v_dom, neighbor pressure should LOWER the bar
(pre-empt, E1); at 0.75 it should RAISE the own-case bar (wait, keep contacts and trust, E3). This holds with true
and with detected counts. Imperfect detection costs a quarter to a half of the gain, but the rules beat pure Nash
in every world. RL is a useful discovery tool but not a reliable optimizer: under detected counts PPO found the
raised bar, and a two-parameter rule written from its map recovers its whole edge; with true counts PPO found
neither E1 nor E3, and a chain of diagnostics says why (pre-emption is mostly a public good, so each community's
private signal for it is tiny against the noise).

## Five findings

**F1. The learner (the professor's request 1): PPO from the neutral start matches the best rule in 8/8 cells.**
- PPO - best rule on eval, CI upper >= 0 everywhere (0.50: -11 / -32 / -43 / -2; 0.75: +6 / -172 / +0 / -98).
- It learns m1 (31/32 networks). At 0.75 m1 vs m2 is inside the noise on eval except lambda 0.1 (+174 [+2, +347]).
- Started at m2, it returns to m1 in 11/12 runs: its end point does not depend on its start (Round 11's table
  learner's did).

**F2. Detected cases cost 22-50% of the gain over pure Nash, but the rules still win in every world.**
- Best rule, setting II - setting I: -521 to -892, CIs below 0 in 8/8 cells (e.g. 0.50 / lambda 0.1:
  +1502 -> +750 over NE). The gain stays positive in 20/20 worlds in every cell.

**F3. Neighbor cases help, and the direction depends on the value of contacts.**
- 0.50 v_dom: E1 "rotate if own cases >= m OR neighbor pressure >= n*" beats the best m rule by +299 to +359 in all
  4 setting I cells (CIs above 0, the same pick everywhere): +18-31% on top of the m rule's gain over NE.
  It does not rotate more: fewer infections and MORE attendance.
- 0.75 v_dom: E3 "rotate iff own cases >= m + c x neighbor pressure" beats the previous best rule:
  setting I +377 / +343 / +396 / +31 (CI above 0 in 3/4), setting II +298 / +388 / +299 / +178 (4/4).
  E3 rotates LESS than m1 (setting I: -0.11 to -0.24 of community-days), keeps compliance higher, and has fewer
  infections (about 2/3 of the gain is infection, 1/3 contact); setting II shows the same pattern.
- One fixed member, E3 (0.5, 1) "rotate iff O >= 0.5 + N", beats m1 by +398 to +544 in all four setting I 0.75
  cells (post-hoc, CIs above 0): the result is a family, not one lucky grid point.
- The earlier reading "raise the bar only under imperfect surveillance" is dropped (D10-I eval, fixed reading).

**F4. RL with the same information: a discovery tool, not a reliable optimizer.**
- Setting II, 0.75: PPO beat the best D8 rule by +191 to +443 (3 cells, CIs above 0). 23/32 networks raised the
  own-case bar with N. E3, written from those maps, recovers 77-93% of PPO's edge; E3 - PPO II CIs cover 0.
- Setting I: PPO plays m1. It misses E1 at 0.50 (-326 to -361) and E3 at 0.75 (E3 - PPO I +317 to +444), all CIs
  clear of 0. N and the trend add nothing to PPO in setting I.
- This matches the professor's principle: once the rules get the same information, RL's edge becomes a rule.

**F5. Why PPO does not find pre-emption (setting I, 0.50): the private signal is tiny.**

| check | question | answer |
|---|---|---|
| E1 start | started AT E1, does PPO keep pre-emption? | No: 24/28 runs drift back to m1 (pick - E1 -289 to -379) |
| deviation (no learning) | does skipping pre-emption pay for one community? | No, but 83-91% of the loss falls on the other 7: mostly a public good |
| group reward | is the per-community credit the cause? | No: 0/16 keep; group reward makes PPO worse |
| lambda_GAE 1.0 | does the short credit window cut the delayed benefit? | Partly: 8/16 keep (vs 4/16), still -57 to -327 vs E1 |
| critic warm-up readout | with a calibrated critic, is E1 favored? | Yes, but only +0.00 to +0.03 SD in PPO's units |
| critic warm-up train | is the cold critic at the start the cause? | No: 4/16 keep, same as without warm-up; pick - E1 -254 to -342 |

## Master table: eval gain over pure Nash per family (= Fig 4a data)

Family pick on validation in brackets after the CI. "best of all" = the best rule of every family on validation.

Setting I (true counts)

| v | lambda | always | best T | best m | best E1/E2 | E3 | PPO | best of all |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 0 | +656 | +669 | +1702 [+1495, +1902] m1 | +2001 [+1792, +2237] e1_m1_n2.20 | +1539 | +1676 [+1477, +1866] | E1 +2001 |
| 0.50 | 0.025 | +368 | +451 | +1674 [+1554, +1793] m1 | +2017 [+1824, +2220] e1_m1_n2.20 | +1447 | +1674 [+1554, +1793] | E1 +2017 |
| 0.50 | 0.05 | +188 | +182 | +1570 [+1410, +1727] m1 | +1928 [+1722, +2122] e1_m1_n2.20 | +1295 | +1567 [+1400, +1730] | E1 +1928 |
| 0.50 | 0.1 | -130 | +124 | +1144 [+942, +1336] m1 | +1502 [+1321, +1687] e1_m1_n2.20 | +1004 | +1144 [+942, +1336] | E1 +1502 |
| 0.75 | 0 | +870 | +894 | +2417 [+2134, +2689] m2 | +2437 [+2147, +2752] e1_m2_n2.64 | +2794 [+2520, +3072] m0.5_c0.75 | +2396 [+2116, +2656] | E3 +2794 |
| 0.75 | 0.025 | +537 | +444 | +2211 [+1966, +2449] m2 | +2187 [+1939, +2424] e1_m2_n2.64 | +2531 [+2288, +2766] m0.5_c0.50 | +2214 [+2017, +2410] | E3 +2531 |
| 0.75 | 0.05 | +107 | +95 | +1760 [+1594, +1935] m1 | +1843 [+1633, +2056] e1_m1_n2.64 | +2239 [+2077, +2402] m0.5_c1.50 | +1796 [+1655, +1940] | E3 +2239 |
| 0.75 | 0.1 | +69 | +105 | +1507 [+1410, +1609] m2 | +1691 [+1544, +1836] e1_m2_n2.64 | +1722 [+1514, +1917] m0.5_c1.25 | +1403 [+1276, +1528] | E3 +1722 |

Setting II (half detected, 2-day delay; always and best T do not read cases, so they equal setting I)

| v | lambda | always | best T | best m | best E1/E2 | E3 | PPO | best of all |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 0 | +656 | +669 | +1242 [+1048, +1447] m1 | +1339 [+1155, +1532] e1_m1_n1.28 | +1141 | +1265 [+1069, +1471] | E1 +1339 |
| 0.50 | 0.025 | +368 | +451 | +1133 [+974, +1290] m1 | +1162 [+997, +1323] e1_m1_n1.56 | +963 | +930 [+751, +1106] | E1 +1162 |
| 0.50 | 0.05 | +188 | +182 | +940 [+761, +1118] m1 | +1037 [+832, +1222] e1_m1_n1.56 | +923 | +923 [+761, +1097] | E3 +923 (val pick) |
| 0.50 | 0.1 | -130 | +124 | +644 [+491, +794] m1 | +750 [+581, +915] e1_m1_n1.56 | +627 | +545 [+423, +669] | E1 +750 |
| 0.75 | 0 | +870 | +894 | +1896 [+1637, +2140] m1 | +1608 [+1272, +1938] e2_m2 | +2194 [+1924, +2474] m0.5_c0.75 | +1957 [+1747, +2166] | E3 +2194 |
| 0.75 | 0.025 | +537 | +444 | +1652 [+1396, +1910] m1 | +1495 [+1290, +1700] e2_m2 | +1883 [+1709, +2052] m0.5_c0.75 | +1937 [+1743, +2141] | E3 +1883 |
| 0.75 | 0.05 | +107 | +95 | +1101 [+931, +1274] m2 | +1295 [+1077, +1513] e1_m1_n2.20 | +1400 [+1258, +1544] m0.5_c0.50 | +1491 [+1311, +1650] | E3 +1400 |
| 0.75 | 0.1 | +69 | +105 | +952 [+838, +1061] m2 | +967 [+834, +1101] e2_m2 | +1130 [+977, +1284] m1_c0.50 | +1144 [+1052, +1243] | E3 +1130 |

Read across a row: always rotating and the best start day T barely beat pure Nash; case-count rules add +1000 to
+2400; neighbor-aware rules add more on top (E1 at 0.50, E3 at 0.75). Source: scratch `master_table.py` over the
fixed readings' data. The step 4 figure script `figures_code/fig_round12_summary.py` recomputes it in the repo
(log `figures/round12/fig_round12_summary_log.txt`; its table is identical to the one above, checked by diff 2026-12-05).

## Figures (step 4, 2026-12-05)

- Fig 4a `figures/round12/fig_round12_gain_over_nash.png`: the master table as dots with world CIs, settings I and II
  stacked on one y scale. Zoom `figures/round12/fig_round12_minus_best_m.png`: E1/E2, E3, PPO minus the best m rule.
- Fig 4b `figures/round12/fig_round12_policy_map.png`: PPO P(rotate) over (N, O) at follow 0.7, T 0, at lambda 0.1,
  0.75 and 0.50 v_dom, both settings, with the PPO P = 0.5 boundary and the E1 / E3 picks' boundaries; rare states
  hatched (from the visits replay, `ppo_step3_sig/community_ppo_visits_*`). Log `figures/round12/fig_round12_policy_map_log.txt`.
- What 4b shows: in setting II the PPO's bar rises with N (E3's direction, the opposite of E1's), at both v; in setting
  I the PPO is the m1 rule (exactly at 0.50; at 0.75 it rotates at O = 1 until N about 3.6). Share of eval
  community-days where the PPO's decision differs from the E3 pick / E1 pick: II 0.75 4.2% / 7.1%, II 0.50 5.7% /
  11.6%, I 0.75 20.3% / 22.6%, I 0.50 8.2% / 5.3%.

## The professor's requests: status

| # | The professor asked | Status |
|---|---|---|
| 1 | A stronger learner that matches the best rule from the neutral start in all 8 cells | Done (F1) |
| 2 | Neighbor cases and trend in the state; then detected cases (half, 2-day delay) | Done: settings I and II (F2) |
| 3 | Tune the extended rules the same way; compare with RL on held-out runs | Done, plus E3 (F3, F4, F5) |
| 4 | (a) Summary figure, gain over NE per cell; (b) policy map with N on one axis | Done (Figures section) |
| - | Mentioned, not a step: cap on rotating communities per day | Not run |

## Detail (for the report's sections)

### Step 1 (sources: STATE 'Step 1 coverage list'; `ppo_step1_b60/`, `ppo_start_m2/`)

| v/v_dom | lambda | best rule | PPO - best rule (eval) |
|---|---|---|---|
| 0.50 | 0 / 0.025 / 0.05 / 0.1 | m1 | -11 [-43, +23] / -32 [-82, +19] / -43 [-111, +24] / -2 [-63, +59] |
| 0.75 | 0 | m2 | +6 [-8, +22] |
| 0.75 | 0.025 | m2 | -172 [-440, +111] |
| 0.75 | 0.05 | m1 | +0 [+0, +0] |
| 0.75 | 0.1 | m2 | -98 [-256, +58] |

Learner: one MLP policy shared by the 8 communities, PPO + GAE; setting C = entropy 0, lambda_GAE 0.8, lr 3e-3,
batch 60 episodes, 333 updates. Path: the 1,000-update run failed D3 at 0.75 / lambda 0.1 (-178 [-346, -8]);
pilots 1-4 found that coin-flip exploration spends the trust that makes rotation matter, and batch 60 fixed it.

### Extended rules vs the best m rule (source: `summarize_community_rules.py --signal`; gates R1 0/264,000, R2 0/204,000)

| setting | 0.50, lambda 0 / 0.025 / 0.05 / 0.1 | 0.75, lambda 0 / 0.025 / 0.05 / 0.1 |
|---|---|---|
| I: best E1/E2 - best m | +299 / +342 / +359 / +358 (CIs above 0) | +20 / -24 / +84 / +184 [+24, +340] |
| II: best E1/E2 - best m | +97 / +29 / +96 / +107 [+6, +211] | -288 [-587, -4] / -157 / +195 [+10, +391] / +15 |

### PPO with (O, N, T) vs the best D8 rule (source: `ppo_step3_sig/readings_step3.txt`)

| v/v_dom | lambda | I: PPO - best rule | II: PPO - best rule |
|---|---|---|---|
| 0.50 | 0 | -326 [-460, -196] | -74 [-275, +124] |
| 0.50 | 0.025 | -342 [-519, -173] | -232 [-380, -76] |
| 0.50 | 0.05 | -361 [-507, -211] | -113 [-253, +26] |
| 0.50 | 0.1 | -358 [-521, -204] | -205 [-371, -30] |
| 0.75 | 0 | -22 [-238, +207] | +60 [-217, +346] |
| 0.75 | 0.025 | +27 [-218, +277] | +443 [+195, +703] |
| 0.75 | 0.05 | -48 [-243, +144] | +390 [+191, +580] |
| 0.75 | 0.1 | -288 [-471, -95] | +191 [+59, +334] |

D3 bar (CI upper >= 0): setting I 3/8, setting II 6/8. PPO II - PPO I: -259 to -744 (CIs below 0 in 8/8).

### E3 (sources: `rl_community/e3_diag/NOTES.md`, `readings_e3_eval.txt`, `readings_e3_eval_I.txt`, post-hoc `readings_e3_eval_grid*.txt`)

E3 grid: m {0.5, 1, 1.5} x c {0.5, 0.75, 1, 1.25, 1.5}, fixed from the setting II PPO maps before any E3 payoff; c = 0
is the m rule. Every family re-picked on validation with E3 added; judged on eval.

| setting | v/v_dom | lambda | E3 pick | E3 - previous best | E3 - PPO | E3 - m1 |
|---|---|---|---|---|---|---|
| I | 0.75 | 0 | m0.5_c0.75 | +377 [+141, +594] | +399 [+100, +702] | +368 [+151, +587] |
| I | 0.75 | 0.025 | m0.5_c0.50 | +343 [+68, +611] | +317 [+80, +535] | +550 [+298, +782] |
| I | 0.75 | 0.05 | m0.5_c1.50 | +396 [+146, +648] | +444 [+264, +636] | +479 [+271, +680] |
| I | 0.75 | 0.1 | m0.5_c1.25 | +31 [-218, +293] | +319 [+143, +467] | +389 [+155, +597] |
| II | 0.75 | 0 | m0.5_c0.75 | +298 [+23, +566] | +237 [+52, +411] | +298 [+23, +566] |
| II | 0.75 | 0.025 | m0.5_c0.75 | +388 [+158, +631] | -54 [-251, +128] | +231 [+1, +452] |
| II | 0.75 | 0.05 | m0.5_c0.50 | +299 [+109, +479] | -91 [-271, +112] | +75 [-140, +292] |
| II | 0.75 | 0.1 | m1_c0.50 | +178 [+65, +293] | -14 [-195, +154] | +149 [+16, +286] |
| I / II | 0.50 | all | m0.5_c0.50 | E1 stays best (one miss: II lambda 0.05, -114 [-252, +38]) | | below m1 |

Caveats: the setting I picks sit on the grid edges (m 0.5, c 0.5 and 1.5), not bracketed; the post-hoc whole-row
result (the m 0.5 row beats m1 in every 0.75 cell) means the gain does not hinge on one point.

## What we did not run, and why

| item | status | reason |
|---|---|---|
| Pilot 5 (one-hot case input) | parked by Le Minh | D3 passed with C |
| 300-update robustness run | not run | budget covered by pilot 2 (300) and C (60 x 333) |
| E3 grid beyond its edges | not run | more rules add selection; whole-row result instead |
| Neutral start with lambda_GAE 1.0; sharper E1 start trained | not run | the GAE test was only partial; would have to pass step 1 again |
| E3 mechanism ("why does raising the bar pay at high v?") | not run | decomposition answers part (less rotation, more trust, fewer infections) |
| Cap on rotating communities per day | not run | The professor mentioned it outside his steps |
| Repo summarizers for every table | partly scratch | needed for the report's reproduction commands (with step 4) |
| Step 2b (exposure rule, Round 11) | done in Round 11 | not in the sent email; mention it in the Round 12 email |

## Candidate questions for the professor

1. Is "neighbor pressure lowers the bar at low contact value and raises it at high value" a main result next to the
   case-count rule?
2. RL as a discovery tool (its edge becomes a rule) vs. pushing for a learner that finds pre-emption, which would
   need a model change (e.g. a planner trained on the group payoff, which our group-reward test did not support).
3. Next: the cap on rotating communities, or the E3 mechanism?

## Experiment index (since the professor's Round 11 reply)

| # | dates | experiment | question | size | result | role | data |
|---|---|---|---|---|---|---|---|
| 1 | Dec 1-2 | PPO pilots 1-4 | how does PPO learn from neutral? | 4 runs each, 0.75 / lambda 0.1 | entropy bonus stuck at P 1/2; batch 60 works | path to F1 | `ppo_pilot*/` |
| 2 | Dec 1-2 | step 1, 1,000 updates | D4 budget | 32 runs | m1 everywhere, D3 fails 1 cell | superseded | `ppo_step1_u1000/` |
| 3 | Dec 2 | step 1, setting C | the gate, 8 cells | 32 runs | D3 8/8 | F1 (main) | `ppo_step1_b60/` |
| 4 | Dec 2-3 | start at m2 | does the end depend on the start? | 12 runs | back to m1 in 11/12 | F1 (support) | `ppo_start_m2/` |
| 5 | Dec 2 | N / trend measurement | grids for E1 / E2, trend value | saved m1 runs | n* grids; trend has no value | design | scratch `d8/` |
| 6 | Dec 3 | rules, settings I and II | rules with O, N, T | 640 files | E1 at 0.50; setting II costs 22-50% | F2, F3 (main) | `community_rules_*_signal.csv` |
| 7 | Dec 3-4 | PPO with O, N, T | RL vs rules, both settings | 64 runs | I = m1; II beats D8 at 0.75, raises the bar | F4 (main) | `ppo_step3_sig/` |
| 8 | Dec 4 | E1 start | does PPO keep E1? | 28 runs | no, drifts to m1 | F5 | `ppo_step3_e1/` |
| 9 | Dec 4 | deviation | does pre-emption pay privately? | no learning | barely; public good | F5 | `ppo_step3_e1/diag_deviation/` |
| 10 | Dec 4 | group reward | per-community credit the cause? | 32 runs | no | F5 | `ppo_step3_group/` |
| 11 | Dec 4-5 | lambda_GAE 1.0 | short credit window the cause? | 16 runs | partly | F5 | `ppo_step3_gae/` |
| 12 | Dec 5 | warm-up readout | calibrated critic favors E1? | 16 jobs, no training | yes, tiny | F5 | `ppo_step3_warmup/` |
| 13 | Dec 5 | warm-up train | cold critic the cause? | 16 runs | no | F5 | `ppo_step3_wu/` |
| 14 | Dec 5 | E3 setting II, validation | can PPO II's map be a rule? | 160 jobs | screen 3/3 | F3, F4 | `e3_diag/*_p050_lag2.csv` |
| 15 | Dec 5 | E3 setting II, eval | judge E3 | repo rule + 160 jobs | best at 0.75, = PPO II | F3, F4 (main) | `community_rules_eval_*_e3.csv` |
| 16 | Dec 5 | E3 setting I, validation | does it pay with true counts? | 160 jobs | screen 3/3 | F3 | `e3_diag/e3_validation_*_setI.csv` |
| 17 | Dec 5 | E3 setting I, eval | judge E3 | 160 jobs | best at 0.75 (3/4), beats PPO I | F3, F4 (main) | `e3_diag/e3_eval_*_setI.csv` |
| 18 | Dec 5 | PPO visits replay | which (O, N) states the picked PPO meets | 4 jobs, no learning | 4 x 1000 runs reproduced | Fig 4b (rare hatching) | `ppo_step3_sig/community_ppo_visits_*` |

Every decision and reading rule is in DECISIONS.md (Round 12 setup); each folder has a NOTES.md lab notebook.
