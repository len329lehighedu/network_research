# Round 13 figures (Report 13)

## The Round 12 figures, redrawn without in-figure text

The professor asked in Round 13 to move text such as the setting names above each panel, and the lines of details above each policy-map panel, into the captions. These are the same figures with the same numbers: the logs equal the Round 12 logs line for line. Inside the figures there are now only axis labels, tick labels, legends and panel letters. In (a) and (a′) the label "v = 0.50 / 0.75 v_dom" over each half became a top tick axis.

Scripts: `figures_code/fig_round12_summary.py` (log `fig_summary_log.txt`) and `figures_code/fig_round12_policy_map.py` (log `fig_policy_map_log.txt`; it prints each panel's caption line). The versions as sent are in `../round12/`.

### Figure (a): gain over pure Nash

![Gain over pure Nash](fig_gain_over_nash.png)

**Figure (a).** Group payoff minus pure Nash over 120 days on the 200-person community network (8 communities × 25 people), ε = 0.01.
- Each family's member is picked on the validation runs (20 worlds × 25 runs) and shown on the evaluation runs (20 worlds × 50 runs). Bars are 95% intervals from the world-paired bootstrap.
- (a) Setting I: true case counts. (b) Setting II: half of the cases detected, reported 2 days late.
- Axes: in each panel the left half is v = 0.5 v_dom and the right half v = 0.75 v_dom (top axis). The bottom axis is the outside introduction rate λ.
- O is a community's own cases and N its neighbor cases. Families:
  - always rotate;
  - best T: rotate on days 1..T;
  - best m: rotate a community while it has ≥ m own cases;
  - best E1/E2: E1 rotates if O ≥ m or N ≥ n*, E2 is the trend rule;
  - best E3: rotate if O ≥ m + c·N;
  - PPO: reads O, N and the trend; the network picked on validation.
- Dashed line: pure Nash.
- Always rotate and the best T do not read cases, so they are the same in both panels.

### Figure (a′): minus the best case-count rule

![Minus the best case-count rule](fig_minus_best_m.png)

**Figure (a′).** The same runs, picks, panels and axes as (a), shown as best E1/E2, best E3 and PPO minus the cell's best m rule (dashed line), with world-paired 95% intervals. This makes the differences between the top families visible.

### Figure (b): PPO policy map with neighbor cases

![Policy map with neighbor cases](fig_policy_map.png)

**Figure (b).** When the PPO rotates a community, at follow rate 0.7, trend 0, λ = 0.1 and ε = 0.01.
- Axes: neighbor cases N (horizontal), the expected contacts with infected people in other communities. Own cases O (vertical).
- Panels. "Sampled play": the network draws its action from P(rotate). "Greedy play": it rotates when P(rotate) > 0.5.

  | Panel | Setting | v | PPO network | Best E1 | Best E3 |
  |---|---|---|---|---|---|
  | (a) | I, true counts | 0.75 v_dom | seed 1, sampled play | m 2, n* 2.64 | m 0.5, c 1.25 |
  | (b) | II, half detected, 2 days late | 0.75 v_dom | seed 2, sampled play | m 2, n* 2.20 | m 1, c 0.5 |
  | (c) | I | 0.5 v_dom | seed 1, greedy play | m 1, n* 2.20 | m 0.5, c 0.5 |
  | (d) | II | 0.5 v_dom | seed 1, greedy play | m 1, n* 1.56 | m 0.5, c 0.5 |

- Shade: the picked network's P(rotate).
- Green solid: its P = 0.5 boundary, which is its greedy play.
- Purple dashed: the cell's best E1 rule, rotate if O ≥ m or N ≥ n*.
- Pink dash-dot: the cell's best E3 rule, rotate if O ≥ m + c·N.
- Both rules are the cell's picks on validation.
- Hatched: states met on < 0.1% of the evaluation community-days. The network is barely trained there.

## Step 3: the discovery figure

The professor asked for one figure with the PPO policy map, the E3 boundary drawn from it, and E3's gain over the best earlier rule in each cell (DECISIONS D13-6). Script: `figures_code/fig_round13_discovery.py`. The log `fig_discovery_log.txt` holds every plotted number, and the script checks the 0.75 v_dom cells against Report 12's table 3c. The ring network's results (step 2) are to be added to (b) only after step 2 has been read.

![Discovery figure](fig_discovery.png)

**Figure.** How PPO led to E3, and what E3 gains.
- **(a)** The PPO policy map in the cell where PPO beat every earlier rule and where E3 was read off:
  - the cell: setting II (half of the cases detected, reported 2 days late), v = 0.75 v_dom, λ = 0.1, ε = 0.01;
  - the slice: follow rate 0.7, trend 0;
  - the axes: O is the community's own cases and N its neighbor cases (the expected contacts with infected people in other communities), both as the planner sees them, so detected cases.
- What (a) shows:
  - Shade: P(rotate) of the network picked on validation (seed 2 of the cell's 4 training seeds, sampled play).
  - Green solid: that network's P = 0.5 boundary.
  - Green dotted: the P = 0.5 boundaries of the other three seeds trained in the same cell.
  - Pink dash-dot: the E3 rule picked on validation in this cell, rotate if O ≥ 1 + 0.5·N.
  - Hatched: states met on < 0.1% of the evaluation community-days, where the networks are barely trained.
- **(b)** E3 minus the best earlier rule: group payoff over 120 days on the evaluation runs (20 worlds × 50 runs), with 95% world-paired bootstrap intervals, in all 16 cells.
  - Filled: setting I (true case counts). Open: setting II.
  - Top axis: v = 0.5 and 0.75 v_dom. Bottom axis: the outside introduction rate λ.
  - Best earlier rule: in each cell, the validation pick among always rotate, pure Nash, rotate for the first T days, the case-count rule (m), E1 (rotate if O ≥ m or N ≥ n*) and E2 (the trend rule).
  - E3: the validation pick among the 15 rules O ≥ m + c·N, with m ∈ {0.5, 1, 1.5} and c ∈ {0.5, 0.75, 1, 1.25, 1.5}.
- **Build order.**
  - E3's form came from the setting II PPO maps of Round 12, after PPO had beaten the earlier rules on the setting II evaluation runs.
  - The 15-rule grid was fixed from the maps before any E3 payoff was computed.
  - Every E3 member was picked on validation runs only.
  - Setting I was not used to build E3.

## Coming in Round 13

- Step 4: why E3 waits (D13-7).
