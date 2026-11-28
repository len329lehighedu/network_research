Subject: Results for steps 1–4 (42 days, the p-rule, RL, figures)

Dear Professor Wayne,

Thank you for your feedback. Here are the results for steps 1–4. Steps 1–3 use V3 on the 200-person network, 42 days, v/v_dom = 0.5 and 0.75. Each cell gives the mean over 20 worlds (50 paired runs each), the 95% CI over worlds, and the number of worlds in which the first policy is ahead. "Pure Nash" is the random pure Nash recommendation from my last email.

1. Rotation and pure Nash over 42 days

Rotation (even) minus pure Nash, cumulative group payoff:
v/v_dom | after day 14 | after day 21 | after day 42
0.5  | −1 [−18, 17], 11/20 | +88 [63, 113], 18/20  | +227 [172, 282], 19/20
0.75 | +68 [45, 87], 18/20 | +141 [110, 169], 19/20 | +211 [132, 292], 18/20

Follower share on days 7 / 14 / 21 / 42:
- Rotation: 0.47 / 0.13 / 0.03 / 0.00 at 0.5, and 0.19 / 0.03 / 0.00 / 0.00 at 0.75.
- Pure Nash: 0.45 / 0.46 / 0.47 / 0.48 at 0.5, and 0.56 / 0.57 / 0.59 / 0.63 at 0.75.

The cumulative gap and the Follower share over the 42 days are plotted in the figure document.

Rotation's lead does not fade. Rotation pays first: it is 47 behind after day 8 (0.5) and day 5 (0.75), because its Followers give up contacts. It catches up after day 15 (0.5) and day 10 (0.75), once prevalence is lower (3.1 vs 4.3 infected on day 14 at 0.5). By about day 20 its Followers are gone, so the schedule no longer changes anyone's action. The lead still keeps growing, because rotation is now ahead on both parts of the payoff. Over days 22–42 at 0.5, it has fewer infections (+83 of the gap) and more contact value net of home costs (+56); at 0.75 these are +27 and +43. Over the 42 days the contacts net out (5.76 vs 5.77 active contacts per person per day at 0.5; 6.01 vs 5.96 at 0.75), and almost all of the lead is infections (147 vs 171 and 244 vs 263 infected person-days).

2. The p-rule

Each day I draw and repair the pure Nash profile as before, then tell each person told A to stay home instead with probability p. The draws are shared across p, so the grid is paired.

p-rule minus pure Nash:
p   | 0.5, 42 days          | 0.75, 42 days        | 0.75, first 14 days
0.1 | +1 [−47, 47], 10/20   | +70 [15, 122], 15/20 | −4 [−16, 8], 8/20
0.3 | −5 [−52, 36], 12/20   | +65 [13, 121], 15/20 | +32 [16, 49], 15/20
0.5 | −56 [−107, −3], 7/20  | +73 [5, 138], 13/20  | +61 [48, 75], 20/20
0.7 | −93 [−138, −44], 4/20 | +71 [9, 132], 15/20  | +83 [69, 97], 20/20
1.0 | −143 [−200, −86], 4/20 | +92 [35, 148], 16/20 | +111 [93, 128], 20/20

- Over 42 days, every p stays 118–371 behind rotation.
- The p-rule loses its Followers much faster than rotation. At 0.5 the Follower share on day 7 is 0.08 with p = 0.5 and 0.01 with p = 1, against 0.47 under rotation. Every switch asks a Follower to stay home on a day when attending is their best response, so the Self-deciders around them earn more and are copied.
- At 0.5 it buys no reduction in infections: 169–185 infected person-days, against 171 under pure Nash and 147 under rotation. Even p = 1 has slightly more infections than pure Nash in the first 14 days (−9 in −L·I); its +14 comes from contacts (+23 in v·E − c·H).
- Over the first 14 days, p = 1 at 0.75 is ahead of rotation by 43 [23, 68], 16/20. Over 42 days that ranking reverses.
- Unlike rotation's, the p-rule's lead fades. With p = 1 it is +111 / +116 / +92 after days 14 / 21 / 42 at 0.75, and +14 / −28 / −143 at 0.5. Once its Followers are gone, everyone uses the Self-decider rule, while pure Nash still has about half its people following an equilibrium, and that leaves fewer infections. In days 22–42 with p = 1, −L·I is −98 at 0.5 and −34 at 0.75, from about the same prevalence on day 21 at 0.75 (6.2 vs 6.1 infected). Rotation also ends with no Followers, but it enters that phase with lower prevalence (3.1 vs 3.7 at 0.5, 5.7 vs 6.1 at 0.75), so it stays ahead.

3. RL

Setup:
- Each day the RL sees the day, the number infected and yesterday's follow rate (the share of yesterday's actions that matched the signals).
- It chooses a share q in {0, 0.1, ..., 1}. Each person told A by the day's pure Nash profile is switched to H with probability q.
- There is one q for all communities, so "how many in each community" is the expected count, q times the community's attenders. A constant q is exactly the p-rule, so every fixed p is inside the RL's policy class.
- I trained two versions: one switches attenders at random, and one switches first the attenders with the most attending neighbors.
- Training is REINFORCE on the 42-day V3 payoff, on 20 separate training worlds: 1,000 updates × 50 runs, for 2 learning rates × 3 seeds.
- The best RL, the best fixed p and the best (p, last switching day) were all chosen on held-out validation runs, then played on the usual 20 worlds × 50 runs.

RL minus each comparison over 42 days:
v/v_dom | who is switched | RL − best fixed p    | RL − pure Nash        | RL − rotation
0.5     | random          | −21 [−76, 27], 10/20 | −21 [−76, 27], 10/20  | −249 [−306, −193], 0/20
0.5     | most contacts   | 0 (RL chose q = 0)   | 0                     | −227 [−282, −172], 1/20
0.75    | random          | +32 [−47, 114], 11/20 | +125 [67, 178], 18/20 | −86 [−187, 15], 7/20
0.75    | most contacts   | 0 (RL chose q = 1)   | +92 [35, 148], 16/20  | −118 [−186, −49], 6/20

The best fixed p is 0 at 0.5 and 1 at 0.75.

RL does not beat the best fixed p. The one positive estimate has a CI that contains 0. The training also barely moved the policy, for a clear reason: the 42-day payoff of a single run has a standard deviation of about 1,100–1,300 (the epidemic either dies out or takes off), against differences between policies of 10–90. Running two policies on the same draws helps only partly: the standard deviation of the difference is still 690–1,210, because the paths split as soon as one action differs. Telling apart a 30-point difference takes about 2,000–6,500 paired runs, while each update uses 50, so the gradient is mostly noise. By your criterion, a grid search is enough for this action space.

Before training I also checked how much room the p-rule family has:
- Switching only during the first T days (T = 3, 7, 10, 14) changes little. The best rule gains about +7 at 0.5 and +92 at 0.75, still far behind rotation.
- Switching the attenders with the most contacts is worse than switching at random: −11 at 0.5 and −32 at 0.75 on average. They stop following sooner (Follower share on day 7, averaged over the grid: 0.11 vs 0.14 at 0.5, 0.09 vs 0.16 at 0.75), probably because they have the most attending neighbors to compare themselves with. Infections do not fall (179 vs 178 and 263 vs 259 infected person-days).

The room is in rotation's timing. Running rotation for the first T days and pure Nash afterwards gives (minus pure Nash, Followers left on day 42):

T  | 0.5                         | 0.75
3  | +24 [−12, 63], Followers 0.74  | +41 [−24, 99], Followers 0.57
5  | +63 [24, 104], Followers 0.67  | +116 [58, 177], Followers 0.37
7  | +117 [65, 171], Followers 0.52 | +120 [48, 195], Followers 0.23
10 | +175 [111, 238], Followers 0.31 | +179 [109, 258], Followers 0.09
14 | +200 [143, 257], Followers 0.14 | +205 [128, 286], Followers 0.03
21 | +230 [175, 284], Followers 0.03 | +210 [131, 292], Followers 0.00

Pure Nash ends with 0.48 Followers at 0.5 and 0.63 at 0.75.

- T = 21 is rotation itself: by day 21 rotation has no Followers left in 77% (0.5) and 90% (0.75) of runs.
- Shorter T trades payoff for Followers kept. At 0.5, five days of rotation beat pure Nash on both counts: +63 [24, 104], with more Followers left on day 42 (0.67 vs 0.48), because a few days of rotation raise the Follower share and pure Nash then keeps them.
- T was fixed before the run, but this is the same set of runs, so I treat it as an observation.

4. Figures

All figures are in the figure document.
- Figure 2 is redone in the setting of Figures 5 and 6 (β = 0.04, 14 days, v/v_dom), from saved runs on the same 20 worlds, with rotation obeyed by everyone. Under the even split, 77% of attenders would rather stay home at v = 0. At 0.75 v_dom, 87% of those sent home (with an attending neighbor) would rather attend, which matches how fast rotation loses its Followers there.
- Figure 5 now shows pure Nash minus each other policy, with RL minus pure Nash as one small comparison. Panel (c) shows rotation and pure Nash. Rotation with a random split is no longer drawn: it stays within 22 of the even split at every v, and no color kept it apart from the other two rotations. Its numbers are in Report 10.
- Figure 6 is new: infected person-days against active contacts, one point per policy and v, under V1 and V3. Pure Nash lies on the lowest curve: no other policy has fewer infections for the same number of contacts. So at high v, what pure Nash lacks is fewer contacts, not a better choice of who meets whom. At 0.75 v_dom under V3, rotation has both fewer contacts and fewer infections, close to the pure Nash curve, so over 14 days its gain is mainly fewer contacts.
- On the layout: my last email said "horizontal" where I meant vertical. I stacked the panels one per row on purpose, so that each one prints large, and I kept that layout. Please let me know if you prefer them side by side.

5. RL Follower share at 0.25 v_dom

It is not the learning: pure Nash has the same dip on day 14 (0.353, RL 0.349; 0.495, 0.466 and 0.570 at 0, 0.5 and 0.75).

I replayed 100 runs and split the imitation flows. The main loss is a Self-decider who is told to stay home but attends. That person saves the home cost and, when v > 0, gains contact value, so they out-earn the Follower next to them, and that Follower is copied away. This channel is largest at 0.25:
- at v = 0, two attenders tie, so it works only against Followers at home;
- at 0.5 and 0.75, the equilibrium tells most people to attend (Followers attend 65% of days at 0.25 and 82% at 0.75), so fewer "stay home" signals can be ignored.

The net Follower loss per person-day is 0.000, 0.011, 0.003 and −0.006 at the four v, which matches the day-14 shares.

Two questions for the next step:
- Should the Followers left at the end count, for example through a longer horizon or a value on the final Follower share? With a fixed 42-day payoff and no such value, spending all the Followers early, as rotation does, is the best use of them. Any RL that chooses between rotation and pure Nash would then learn rotation.
- If they should count, my plan is an RL whose daily action is "rotation or pure Nash" (in each community, which needs the infected count per community as an input). Given the noise above, I would first compare it with a simple rule such as "rotate for T days". Does that fit what you had in mind?

Full tables and reproduction commands are in Report 10.

Let me know what you think and what the next steps are.

Thank you.
Best regards,
Le Minh
