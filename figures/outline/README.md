# The paper's Figures 1–6

These figures use the professor's numbering. Figures 1–5 were planned in Round 8, and Figure 6 was added in Round 10. The same images, with these captions, are in the figures draft document. Scripts are `figures_code/fig<N>_*.py`.

Where the captions come from:
- Figures 1, 3 and 4: the Round 8 draft captions (`archive/handoff-round8.md`).
- Figures 2, 5 and 6: Report 10, which holds the versions redone at β = 0.04, 14 days and v / v_dom.

## Figure 1

![Figure 1](fig1_model_diagram.png)

**Figure 1. The model.**
- (a) Ten people in two five-person groups joined by one contact (the bridge), on day 0 with one infected person at the bridge. Each day a recommender privately tells each person to attend (A) or stay home (H). Shown: the daily correlated equilibrium (CE) at contact value v = 0.5 v_dom. At the initial prevalence it sends one attender to each group with probability 1.
- (b) The same day under fixed rotation, where one whole group attends. A contact is active only when both people attend. An active contact gives each end a benefit v and a chance of infection.
- (c) The daily loop over 14 days. The recommendation depends only on today's prevalence. People choose whether to follow. Infection (β = 0.04 per active contact with an infected person) and recovery (γ = 0.2) then give tomorrow's prevalence.
- (d) The gain from attending rather than staying home, c + kv − (L/γ)(1 − π)[1 − (1 − πβ)^k], against the number k of attending neighbors. Here π = 0.1, the home cost c = 0.05 and the infection cost L = 10 per day.
  - A person told to attend follows if the gain is at least zero at the attendance they expect. A person told to stay home follows if it is at most zero.
  - At v ≥ v_dom = β(L/γ)π(1 − π), attending pays for every k, so no recommendation can keep anyone home.

## Figure 2

![Figure 2](fig2_deviation_shares.png)

**Figure 2.** Profitable deviations from rotation on the 200-person community network.
- Source: the saved archive at β = 0.04, the same 20 worlds as Figures 5 and 6, 50 runs per world, 10 people infected on day 0. First 14 days, daily switching, rotation obeyed.
- v is shown as a share of v_dom = 0.095.
- (a) Home days with at least one attending neighbor: the share for whom attending pays.
- (b) Attendance days: the share for whom staying home pays.
- Whole: each community attends as a block. Even: half of each community attends each day.

## Figure 3

![Figure 3](fig3_follower_share_payoff.png)

**Figure 3. Under imitation, people keep following the daily CE but abandon fixed rotation, and the CE's lead grows with v.**
- Ten-person network under V3. Each person is either a follower, who does what the signal says, or a self-decider, who best-responds to what neighbors did the previous day. Half are of each type on day 0. Each day a person copies a random neighbor's type if that neighbor earned more.
- 2,000 runs per initial case, 14 days. v_dom = 0.18 at the initial prevalence.
- (a) Share of followers at v = 0 (solid) and v = 0.75 v_dom (dashed): mean over 2,000 runs × 2 initial cases, with 95% bootstrap bands.
  - At 0.25 and 0.5 v_dom the paths stay within 0.02 of those at v = 0.
  - The day-1 rise is a day-0 convention: self-deciders start from "everyone attended yesterday" and stay home.
- (b) Group payoff of the daily CE minus fixed rotation, paired by run, with 95% bootstrap intervals. Filled: from the bridge node. Open: from a within-group node.

## Figure 4

![Figure 4](fig4_ce_rl_bound.png)

**Figure 4. The daily CE is close to the best recommender that sees only the number infected, and RL matches it.**
- Ten-person network, 14 days, β = 0.04, γ = 0.2, infection cost 10 per person-day, home cost 0.05. v is a share of v_dom = 0.18, its value at the initial prevalence.
- RL is trained by policy gradient with an obedience tie-breaker (μ = 0.01) and is followed 100% of the time.
- (a) Count model, exact: the state is the number infected, with one initial case. Shown: the payoff of the bound (the best recommender that sees only the number infected) and of RL, each minus the daily CE.
- (b) On the network, from the bridge node (circles) and a within-group node (squares):
  - filled: RL minus the daily CE, simulated on 1,000 paired runs with 95% paired bootstrap intervals;
  - open: the exact full-state value.

## Figure 5

![Figure 5](fig5_community_comparison.png)

**Figure 5.** The 200-person community network.
- Setup: 8 communities of 25 people, 20 random worlds, 50 paired runs per world, 14 days, 10 people infected on day 0, β = 0.04, γ = 0.2, L = 10, c = 0.05.
- v is shown as a share of v_dom = 0.095, the contact value at which attending pays for everyone at the initial prevalence 0.05.
- The pure Nash recommendation draws a fair-coin profile each day, repairs it into a pure Nash equilibrium of that day's game and sends each person their action.
- Rotation follows a fixed two-group schedule (whole or even split). People use the last-same-phase belief.
- (a) V1: people follow only when it pays.
- (b) V3: Followers take their signal and Self-deciders use the no-recommendation rule. Everyone imitates a better-paid neighbor each day. The Follower share is 0.5 on day 0.
- In (a) and (b):
  - filled points: pure Nash minus each comparison in group payoff over 14 days;
  - small hollow diamonds: RL (the learned lottery over repaired profiles) minus pure Nash;
  - bars: 95% intervals from resampling worlds, with runs averaged within each world first.
- Rotation with a random split stays within 22 of the even split at every v and is not drawn.
- (c) V3: share of Followers on days 0 to 14 under rotation even and pure Nash, at v / v_dom = 0 and 0.75. Bands are 95% world intervals.

## Figure 6

![Figure 6](fig6_infection_contacts.png)

**Figure 6.** Infections against contacts on the 200-person community network, in the setting of Figure 5.
- Each point is one policy at one contact value.
  - x: the mean number of active contacts per person per day. A contact is active when both people attend.
  - y: the infected person-days over the 14 days.
- Marker shape gives v / v_dom. The points of one policy are joined in order of v.
- (a) V1. (b) V3. Bars are 95% intervals from resampling worlds.
- RL (small hollow markers) sits on top of the pure Nash recommendation. Rotation with a random split is not drawn.
