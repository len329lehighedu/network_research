# Round 12 figures (Report 12), as sent

These are the three figures attached to the Round 12 email, kept unchanged. They break the figure text rule: each panel has the setting name, and in (b) a line of details, above it. The professor asked in Round 13 to move that text into the captions. The redrawn versions are in `../round13/`.

Logs: `fig_round12_summary_log.txt` and `fig_round12_policy_map_log.txt`. Code as sent: `figures_code/fig_round12_summary.py` and `figures_code/fig_round12_policy_map.py` at git 2010043. Those scripts now draw the Round 13 versions. The captions are Report 12's.

## Figure (a): gain over pure Nash

![Gain over pure Nash](fig_round12_gain_over_nash.png)

**Figure (a).** Group payoff minus pure Nash over 120 days, evaluation runs, for each family's member picked on validation, with 95% intervals over worlds.
- (a) Setting I, true counts. (b) Setting II, half of the cases detected, 2 days late.
- Families: always rotate, the best T, the best m (case-count rule), the best E1/E2 (own or neighbor cases; trend), the best E3 (rotate if O ≥ m + c · N), and PPO with O, N, T.
- The dashed line is pure Nash.
- Always rotate and the best T do not read cases, so they are the same in both panels.

## Figure (a′): minus the best case-count rule

![Minus the best case-count rule](fig_round12_minus_best_m.png)

**Figure (a′).** The same, as best E1/E2, best E3 and PPO minus the best case-count rule, so the differences between the top families are visible.

## Figure (b): PPO policy map with neighbor cases

![Policy map with neighbor cases](fig_round12_policy_map.png)

**Figure (b).** When the PPO rotates a community, against its neighbor pressure N (horizontal) and its own cases O (vertical), at follow rate 0.7, trend 0 and λ = 0.1.
- (a) Setting I and (b) setting II at 0.75 v_dom. (c) Setting I and (d) setting II at 0.5 v_dom.
- Shade: the picked network's P(rotate). Green: its P = 0.5 boundary.
- Purple dashed: the cell's best E1 rule. Pink dash-dot: its best E3 rule. Both were picked on validation.
- Hatched: states met on < 0.1% of the evaluation community-days. The network is barely trained there.
