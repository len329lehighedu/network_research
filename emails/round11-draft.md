Subject: Results for steps 1–4 (outside cases, 120 days, community rules, RL)

Dear Professor Wayne,

Thank you for your guidance. Here is what I found:
(1) The rule "rotate a community while it has at least m cases" beats pure Nash by 1,100–2,400 over 120 days in every setting, far more than any other rule.
(2) One rule, m = 1, is close to the best everywhere.
(3) The per-community RL does not beat the best rule. It ends near the case-count rule it starts from.

Setup. Same network and V3 as before: 200 people in 8 communities, 10 infected on day 0, v/v_dom = 0.5 and 0.75, now over 120 days.
- Outside cases: each person is infected from outside with probability λ/200 per day, with λ = 0, 0.025, 0.05 or 0.1 (0 to 12 outside cases over 120 days).
- Type switches: after imitation, each person switches type with probability 0.01 per day.
- Each morning a policy chooses which communities rotate. It sees only each community's number infected and its follow rate yesterday. The other communities get pure Nash.
- T, m, the best rule and the RL were all chosen on validation runs (the 20 training worlds × 25 runs), then played on the usual 20 worlds × 50 runs.
- Intervals are 95% over worlds; k/20 counts the worlds in which the first policy is ahead.

1. Simple rules (minus pure Nash, 120 days)

v/v_dom | λ | best rule | best rule | always rotate | best T | Followers on day 120 (pure Nash / always / best T / best rule)
0.5  | 0     | m1 | +1702 [+1495, +1902], 20/20 | +656 [+402, +902] | T21: +669 [+449, +885] | 0.53 / 0.02 / 0.45 / 0.44
0.5  | 0.025 | m1 | +1674 [+1554, +1793], 20/20 | +368 [+180, +560] | T21: +451 [+253, +642] | 0.56 / 0.03 / 0.45 / 0.36
0.5  | 0.05  | m1 | +1570 [+1410, +1727], 20/20 | +188 [+21, +350]  | T3: +182 [+20, +331]   | 0.56 / 0.03 / 0.58 / 0.30
0.5  | 0.1   | m1 | +1144 [+942, +1336], 20/20  | −130 [−254, −4]   | T7: +124 [−5, +255]    | 0.53 / 0.04 / 0.56 / 0.23
0.75 | 0     | m2 | +2417 [+2134, +2689], 20/20 | +870 [+675, +1071] | T60: +894 [+679, +1106] | 0.60 / 0.03 / 0.40 / 0.41
0.75 | 0.025 | m2 | +2211 [+1966, +2449], 20/20 | +537 [+368, +707] | T14: +444 [+214, +679] | 0.63 / 0.03 / 0.53 / 0.38
0.75 | 0.05  | m1 | +1760 [+1594, +1935], 20/20 | +107 [−46, +263]  | T90: +95 [−58, +256]   | 0.63 / 0.03 / 0.25 / 0.22
0.75 | 0.1   | m2 | +1507 [+1410, +1609], 20/20 | +69 [−87, +229]   | T30: +105 [−81, +288]  | 0.64 / 0.04 / 0.48 / 0.32

- The case-count rule wins everywhere. It rotates a community only while it has cases (12–27% of community-days at 0.5, 23–38% at 0.75). It has both fewer infections and more contacts than pure Nash: at 0.5, λ = 0.05, 346 vs 450 infected person-days and 6.54 vs 6.10 active contacts per person per day.
- Always rotate fades as λ rises (+656 down to −130 at 0.5). It keeps only 2–4% Followers, so when outside cases start a new wave almost nobody follows the rotation. The case-count rule keeps 22–44%.
- The best T jumps across settings (T3 to T90). It often keeps more Followers, but it never rotates again after day T, so they are not used when cases return.

Is one rule best everywhere? Almost. m1 is best in 5 settings and m2 in the other 3 (0.75 at λ = 0, 0.025 and 0.1). m1 is also the best single rule on validation. In those 3 settings, m2 minus m1 is −9 [−269, +255], +231 [−34, +475] and +174 [+2, +347]. Only the last is clearly above 0, and all are small next to the 1,100–2,400 gain over pure Nash. By your test, this leaves little room for RL.

I also tried richer rules: m depending on the follow rate, hysteresis (start at more cases than needed to keep rotating), and rotating a community when its members have contacts with infected people in other communities. None beat the case-count rule on the held-out runs.

2. Per-community RL

Setup:
- One table shared by the 8 communities. Its rows are the community's number infected (0, 1, 2, 3, 4–5, 6+) and its columns its follow rate yesterday (6 bins). Each entry gives the probability of rotating. Every case-count rule is such a table.
- REINFORCE on the 120-day payoff. Each community's decision is credited with that community's own payoff from that day on.
- 1,000 updates × 20 runs on the training worlds, starting from the m1 table, for 2 learning rates × 2 seeds. The best run was picked on validation.

v/v_dom | λ | best rule | RL − best rule | RL − pure Nash
0.5  | 0     | m1 | −57 [−162, +38], 7/20   | +1645 [+1410, +1873], 20/20
0.5  | 0.025 | m1 | +15 [−18, +50], 10/20   | +1689 [+1575, +1804], 20/20
0.5  | 0.05  | m1 | −32 [−71, +6], 8/20     | +1538 [+1383, +1691], 20/20
0.5  | 0.1   | m1 | +14 [−4, +34], 12/20    | +1158 [+957, +1347], 20/20
0.75 | 0     | m2 | +51 [−233, +318], 11/20 | +2468 [+2269, +2673], 20/20
0.75 | 0.025 | m2 | −95 [−328, +159], 8/20  | +2116 [+1913, +2321], 20/20
0.75 | 0.05  | m1 | +31 [−109, +171], 10/20 | +1790 [+1603, +1969], 20/20
0.75 | 0.1   | m2 | −235 [−438, −38], 7/20  | +1272 [+1086, +1459], 20/20

The RL does not beat the best rule: 7 settings tie, and at 0.75, λ = 0.1 it is 235 behind. It started at m1 and stayed close to it: it decides unlike m1 on at most 1.8% of community-days. So in the 3 settings where m2 is best, it still plays m1.

To check that it is not just stuck at its start, I retrained it in those 3 settings from the m2 table and from a neutral table (every state a coin flip):

RL − m2, 0.75 v_dom
λ     | start m1          | start m2         | start neutral
0     | +51 [−233, +318]  | +9 [−71, +91]    | −78 [−294, +164]
0.025 | −95 [−328, +159]  | +39 [−41, +125]  | −274 [−443, −113]
0.1   | −235 [−438, −38]  | +9 [+2, +19]     | −364 [−574, −156]

- From m2 it stays at m2. At λ = 0.1 it plays exactly as m2 in 990 of the 1,000 runs.
- From the neutral start it finds the rough shape (no rotation at 0 cases, rotation at most counts above 0), but with holes, and it ends behind.
- So the RL ends near where it starts. The reason is the same as last time: the 120-day payoff of one run has a standard deviation of 2,000–4,000, while m1 and m2 differ by about 200.

3. Figures (attached), v/v_dom = 0.5, λ = 0.05

- Figure (a) shows the infections in one example run (with the waves), the cumulative payoff minus pure Nash, and the Follower share.
  - The case-count rule gains for all 120 days: +92 / +361 / +813 / +1,570 after days 14 / 30 / 60 / 120.
  - Always rotate stops gaining after about day 50, once its Followers are gone (0.03 from day 30).
  - The case-count rule still has 0.30 Followers on day 120. The RL curve lies on top of it.
- Figure (b) is the RL's policy map at 0.5 and 0.75 v_dom. It rotates at 1 case or more and plays pure Nash at 0. The follow rate barely changes the decision: the map differs from m1 on 0.13% and 0.76% of community-days.

How I read this: pure Nash keeps the Followers but never asks anyone to stay home against their interest. Rotation asks for that sacrifice but uses up the Followers. The best policy asks for it only where there are cases. With the same information, RL found nothing better than this simple rule.

One caveat: the rule assumes that each community's exact number infected is known every morning.

Two questions:
1. Since the case-count rule is the main result, should the next step test it with realistic information, for example counts that arrive a few days late or miss some cases? An RL that also reads the follow rate may matter more there.
2. Or should I first run the robustness checks (a bonus per Follower left at the end, other switch probabilities)?

Full tables and reproduction commands are in Report 11.

Let me know what you think.

Thank you.
Best regards,
Le Minh
