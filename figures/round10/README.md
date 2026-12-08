# Round 10 figures (Report 10)

Report 10 drew these two figures without captions. The captions below were written from the scripts (`figures_code/fig_long_horizon.py`, `figures_code/fig_switch_grid.py`) on 2026-12-07. Report 10 also redid the paper's Figures 2, 5 and 6, which are in `../outline/`.

## Rotation against pure Nash over 42 days

![Long horizon](fig_long_horizon_v3.png)

**Figure.** Does rotation's lead over pure Nash fade once its Followers leave? (Round 10, step 1.)
- Setting: V3 on the 200-person community network, 42 days, v / v_dom = 0.5 and 0.75, 20 worlds × 50 paired runs. Every policy shares the SIS draws and the imitation stream within a run.
- (a), (b) Cumulative group payoff after day d, rotation even − random pure Nash and RL − random pure Nash, at 0.5 and 0.75 v_dom.
- (c), (d) Share of Followers on days 0–42 under rotation even, random pure Nash and RL, at 0.5 and 0.75 v_dom.
- Bands: 95% intervals over worlds (runs averaged within each world first).
- Rotation random is not drawn: its color is too close to rotation even's. Its numbers are in Report 10, step 1.

## The p-rule between pure Nash and sending every attender home

![p-rule](fig_switch_grid_v3.png)

**Figure.** The p-rule (Round 10, step 2). Each day it draws the random pure Nash profile, then tells each person who was told to attend to stay home instead with probability p. p = 0 is pure Nash.
- Setting: V3 on the 200-person community network, v / v_dom = 0.5 and 0.75, 20 worlds × 50 paired runs.
- (a), (b) 14-day group payoff minus random pure Nash against p, at 0.5 and 0.75 v_dom.
- (c), (d) The same over 42 days.
- Points: the p-rule. Zero line: random pure Nash. Brown line and band: rotation even.
- Bars and bands: 95% intervals over worlds.
