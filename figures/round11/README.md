# Round 11 figures (Report 11)

The professor asked for these two figures in Round 11: payoff and Follower share over time with the waves visible, and a policy map of when RL rotates a community. The captions are Report 11's. Logs: `fig_community_rl_paths_log.txt` and `fig_community_rl_policy_log.txt`. Scripts: `figures_code/fig_community_rl_paths.py` and `figures_code/fig_community_rl_policy.py`.

## Figure (a): policies over 120 days

![Paths over 120 days](fig_community_rl_paths.png)

**Figure (a).** Policies over 120 days on the 200-person community network, v = 0.5 v_dom, λ = 0.05 outside cases per day, ε = 0.01.
- Policies: pure Nash, always rotate, rotate a community at ≥ 1 case (the best rule), and the RL.
- (a) Number infected in one example run: world 3, run 0. Its pure Nash infected person-days are the closest to the median.
- (b) Cumulative group payoff minus pure Nash.
- (c) Share of Followers.
- (b) and (c) are means over 20 evaluation worlds × 50 runs, with 95% intervals over worlds.

## Figure (b): when the RL rotates a community

![Policy map](fig_community_rl_policy.png)

**Figure (b).** When the RL rotates a community, against the community's number infected that morning and its follow rate yesterday, λ = 0.05.
- (a) 0.5 v_dom. (b) 0.75 v_dom.
- Orange: the greedy RL rotates. Purple: it plays pure Nash.
- Each number is the share of community-days in that state on the evaluation runs. Hatched: states met on < 0.1% of community-days.
- Dashed line: the best rule (rotate at ≥ 1 case).
