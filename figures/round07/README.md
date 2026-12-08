# Round 7 figures (Report 7)

These figures were made for Report 7, before the paper's numbering. Their numbers are Report 7's own, so they are not the paper's Figures 1–4 in `outline/`. Report 7 put them under section headings without captions. The captions below were written from the scripts (`figures_code/fig1_dominance_threshold.py` … `fig4b_community_by_v.py`) on 2026-12-07.

They also came before the figure text rule, so some panels carry titles. Reuse a panel only after redrawing it under the rules in `../README.md`.

## Figure 1: where a recommendation can matter

![Figure 1](fig1_dominance_threshold.png)

**Figure 1.** The dominance threshold v_dom.
- (a) The attendance gain c + kv − (L_day/γ)(1 − π)[1 − (1 − πβ)^k], against the number k of attending neighbors, at the 10-person starting prevalence π = 0.1, for several v. Below zero, staying home pays. Above zero, attending pays.
- (b) The threshold v_dom(π) = β(L_day/γ)π(1 − π). For v ≥ v_dom attending is dominant, so no recommendation that people may ignore can keep anyone home. The grid values of v and the starting prevalences are marked.

## Figure 2a: obedient recommendations beat rotation

![Figure 2a](fig2a_ce_vs_rotation_payoff.png)

**Figure 2a.** Ten people: paired payoff differences with 95% bootstrap intervals by run (2,000 runs).
- Contrasts: daily CE − rotation, daily CE − no recommendation, rotation − no recommendation.
- Behaviors: V1 (people switch whenever switching pays) and V3 (strategy imitation, followers against self-deciders).
- Cells: v ∈ {0, 0.14, 0.28}, both start nodes.

## Figure 2b: under imitation, CE keeps its followers and rotation loses them

![Figure 2b](fig2b_follower_share.png)

**Figure 2b.** Ten people, V3: the follower share on days 0–14, daily CE against fixed rotation, one panel per v.
- Lines: mean over 2,000 runs × 2 start nodes. Bands: 95% bootstrap intervals, resampling runs.
- The panel titles give the day-14 paired difference CE − rotation. Under today's rule that number would go in the caption.
- Also used in Report 8.

## Figure 3: RL is a faithful stand-in for the daily CE

![Figure 3](fig3_rl_vs_ce.png)

**Figure 3.** Ten people, for each v ∈ {0, 0.14, 0.28} and start node (4, 0), three differences on one axis:
- RL − daily CE: RL with μ = 0.01, V1, 1,000 runs, paired bootstrap by run.
- Lookahead − daily CE: exact full-state backward induction, no sampling error.
- Daily CE − rotation: V1, last same phase, 2,000 runs, shown for scale.

RL follows at rate 1.000 in every cell, like the CE.

## Figure 4a: at 200 people, RL beats every rotation where the conflict exists (v = 0)

![Figure 4a](fig4a_community_v0.png)

**Figure 4a.** The 200-person community network at v = 0: mean group payoff (left) and infected person-days (right) per policy.
- 20 worlds × 50 runs, with RL trained separately on each world.
- Runs are averaged within each world, and the 95% intervals resample worlds.

## Figure 4b: the same gap for every v

![Figure 4b](fig4b_community_by_v.png)

**Figure 4b.** RL − best rotation (whole) and RL − no recommendation for each v, with one dot per world behind the interval.
- Two panels, each on its own linear scale: v = 0 (gaps of hundreds) and v ∈ {0.14, 0.28} (gaps of a few units).
