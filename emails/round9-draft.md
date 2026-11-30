Subject: Results for steps 1–4 (pure Nash benchmark, self-deciders, Figure 5)

Dear Professor Wayne,

Thank you for your feedback. Here are the results for steps 1–4. Each 200-person cell gives the mean over 20 worlds (50 paired runs each), the 95% CI over worlds, and the number of worlds in which the first policy is ahead.

1. v checks

v enters the payoffs people compare. Imitation compares realized daily payoffs, which include +v per active contact.

On 10 people, the rotation paths at 0.25 and 0.5 v_dom are identical run by run. This has two causes. First, no one's action changes for v up to 0.5 v_dom. Second, a person copies a neighbor only if that neighbor earned strictly more, so only the sign of a payoff difference matters, and that sign is the same for every v > 0 in this range. At v = 0 the paths differ in 41% of runs, because two attenders with different numbers of contacts then tie. The means agree only to two decimals (0.21 on day 14).

On 200 people, every run at 0.75 v_dom used v = 0.07125. The 0.135 in my last email was a typo.

2. Pure Nash benchmark without RL

Each day, the benchmark tells each person A with probability 0.5 and repairs that profile into a pure Nash equilibrium of today's game. This is the same repair the RL uses, and the profile is sent the same way: same belief, same worlds and runs. There is no learning.

V1:
v/v_dom | RL − Random NE | Random NE − No rec | Random NE − Rotation (even)
0    | +1 [−3, 5], 13/20  | +419 [395, 443], 20/20 | +321 [299, 343], 20/20
0.25 | −2 [−10, 7], 10/20 | +275 [251, 300], 20/20 | +206 [185, 228], 20/20
0.5  | −7 [−16, 2], 8/20  | +171 [151, 192], 20/20 | +100 [76, 124], 19/20
0.75 | +9 [−7, 21], 14/20 | +51 [34, 68], 18/20    | +16 [5, 28], 16/20

V3:
v/v_dom | RL − Random NE | Random NE − No rec | Random NE − Rotation (even)
0    | −4 [−8, −1], 6/20  | +409 [386, 433], 20/20 | +64 [58, 70], 20/20
0.25 | −3 [−10, 4], 8/20  | +270 [249, 293], 20/20 | +54 [45, 63], 20/20
0.5  | −7 [−14, 1], 9/20  | +167 [147, 187], 20/20 | +1 [−15, 17], 10/20
0.75 | +5 [−8, 17], 10/20 | +57 [43, 71], 19/20    | −67 [−85, −50], 1/20

The learned lottery adds nothing measurable. RL and the random pure Nash have the same follow rates (0.84–0.93) and the same infections, and every interval of RL − Random NE contains 0 except V3 at v = 0, where the benchmark is ahead by 4. The whole gain over no recommendation and rotation comes from sending a pure equilibrium. Should we then call the 200-person recommender an "equilibrium-repaired recommender" rather than RL?

3. Planning for Self-deciders (V3)

The recommender sees each person's past signals and actions, and it knows the Self-decider rule, so it can predict what each person would do today as a Self-decider. A day tells the two types apart only when someone's signal differs from that prediction. After such a day, the person is labeled a Follower if they followed the signal and a Self-decider otherwise. Each day, likely Self-deciders are sent their predicted action and held fixed, and the draw is repaired into an equilibrium among the rest, treating the Self-deciders' predicted actions as given.

Difference from rotation (even):
v/v_dom | Random NE (step 2) | Step 3
0    | +64 [58, 70], 20/20  | +63 [56, 71], 20/20
0.25 | +54 [45, 63], 20/20  | +51 [38, 63], 19/20
0.5  | +1 [−15, 17], 10/20  | −10 [−28, 8], 9/20
0.75 | −67 [−85, −50], 1/20 | −71 [−92, −52], 1/20

Step 3 does not close the gap. Step 3 minus Random NE has a CI containing 0 at every v, and infections at 0.75 v_dom stay at 99.8 person-days (86.0 under rotation even).

4. Figure 5

Figure 5 is in the figure document. (a) V1 and (b) V3 show RL minus each comparison (no recommendation, three rotations, random pure Nash) against v/v_dom, with world CIs. (c) shows the Follower share over 14 days under V3 for rotation even and RL, at v/v_dom = 0 and 0.75. Under rotation, Followers rise to about 0.9 at v = 0 but fall to 0.03 by day 14 at 0.75 v_dom. Under RL they stay near 0.5 at every v.

Additional exploration (beyond the steps)

(a) Are the labels the problem? A person held fixed is never tested again, while imitation keeps changing types, so labels go stale: at 0.75 v_dom only 59% of fixed person-days are true Self-deciders. I therefore also ran versions in which a Self-decider label lapses after 1, 2 or 3 days (chosen before any run). With a one-day lapse, 91–97% of fixed person-days are true Self-deciders, but the result is the same: −66 [−88, −43], 2/20 against rotation even at 0.75 v_dom. So rotation's lead is not because the recommender misjudges who will ignore it.

(b) Why rotation wins at high v. Every recommender in steps 2 and 3 has two limits. It sends only equilibria, so it never asks anyone to act against their interest. It also judges each day by the one-day objective, which prices a new case at L/γ and ignores the cases it causes later. Rotation has neither limit. When I drop only the first limit (after the equilibrium repair, keep switching people while that raises the group's one-day payoff), the recommender is still 46 [28, 65] behind rotation even at 0.75 v_dom. When I also double the price of a new case, it is 40 [27, 54] ahead (16/20 worlds), and 43 [24, 61] ahead at 0.5 v_dom.

The daily paths show that rotation's edge is timing. It cuts attendance on days 1–3, when prevalence is highest and Followers still obey, and prevalence then stays lower for the rest of the horizon. The doubled price makes the recommender do the same, while also choosing who stays home. Like rotation, it uses up the Followers (0.04 by day 6). These profiles are not equilibria, so they rely on Followers obeying, as rotation does. The factor 2 is set by hand, as about one onward generation (R is about 1 here). Is this worth developing, for example with a case price that depends on the days left?

Two more items:
- Figure 2 uses the saved 200-person archive at β = 0.085, while everything else uses β = 0.04 (at β = 0.04, v* is about 0.02). Should I keep it or redo it at 0.04?
- In a literature search I found no paper that combines private, incentive-compatible recommendations on a contact network with partial compliance and imitation. The closest are Shah, Amin and Jaillet (information design for hybrid work under infection risk, arXiv 2312.04073), whose planner sends public signals about the risk level with no network, and Meidan et al. (alternating quarantine, arXiv 2004.01453), who study rotation as a fixed intervention. Should we cite both?

Full tables and reproduction commands are in Report 9.

Let me know what you think and what the next steps are.

Thank you.
Best regards,
Le Minh
