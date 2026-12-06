Subject: Results for steps 1–4 (PPO, neighbor and detected cases, extended rules)

Dear Professor,

I hope you are doing well. Thank you for your detailed guidance. Here is what I found. All tables are in this [spreadsheet](https://docs.google.com/spreadsheets/d/1iuewysBGcmzz6FHRcu5N9Bz95TsUKYczxCdz8t5tK5g/edit?gid=0#gid=0), one sheet per step; the figures are attached.

1. A stronger learner ([Step 1 sheet](https://docs.google.com/spreadsheets/d/1iuewysBGcmzz6FHRcu5N9Bz95TsUKYczxCdz8t5tK5g/edit?gid=0#gid=0))
- One neural network, shared by the 8 communities, sees each community's number infected and yesterday's follow rate, and outputs P(rotate). It starts neutral: P(rotate) = 1/2 in every state. Training: PPO (clipped ratio 0.2, λ_GAE = 0.8, Adam with learning rate 3 × 10⁻³, no entropy bonus), 19,980 training runs per network (Round 11's RL: 20,000), 4 seeds per cell; the seed and the play mode are picked on validation.
- The test, fixed before the run: on the evaluation runs, the interval of PPO − best rule contains 0 or lies above 0. PPO passes in all 8 cells, and beats pure Nash by +1142 to +2423 (20/20 worlds).
- It finds the case-count rule by itself: the greedy map is m1 in 31 of the 32 trained networks and m2 in one. At 0.5 v_dom it plays m1, the best rule (the same decision on 99.7–100% of community-days).
- At 0.75 v_dom, λ = 0.025 and 0.1, it plays m1 where m2 is best. It still passes because the m1–m2 gap (about 200) is smaller than the test can resolve there: PPO − m2 is −172 [−440, +111] and −98 [−256, +58].
- Start check: started at m2, PPO leaves it in 11 of 12 runs, always toward rotating at 1 case. So, unlike Round 11's table RL, where it ends does not depend on where it starts.

2. Neighbor cases, trend, and detected cases ([Step 2 sheet](https://docs.google.com/spreadsheets/d/1iuewysBGcmzz6FHRcu5N9Bz95TsUKYczxCdz8t5tK5g/edit?gid=1680941217#gid=1680941217))
The planner now sees, for each community each morning:
- O: its own case count;
- N, neighbor pressure: N_c = Σ_{c′ ≠ c} e_cc′ · O_c′ / 25, where e_cc′ is the number of contact edges between members of c and members of c′. N is the expected number of contacts between c's members and infected people in other communities; one case in a typical other community adds 7.2 / 25 = 0.29. Every pair of communities is linked (7.2 edges on average, 1–15), so N is close to a network-wide signal;
- T, the trend: O(today) − O(2 days ago);
- yesterday's follow rate.
Two settings:
- Setting I: O is the true number infected that morning.
- Setting II: each infection is detected with probability 0.5, drawn once when it starts; O is the number of detected cases that were active 2 days earlier (on days 0–1, the day-0 count). N and T are computed from this O.
What the signal shows (table "Signal"): N predicts arrivals. On case-free days the chance of a case within 3 days rises with N, from 0.01 to 0.12–0.15 in setting I (from 0.07 to 0.26–0.30 in setting II, partly cases that are already there but not yet seen). The trend predicts almost nothing. Detection hides a lot: the planner sees about half of the cases, and 40% of the community-days with an infected member look empty.
What detection costs (table "Cost of detection on case-count rule"): 22–44% of the case-count rule's gain over pure Nash, but the rule still beats pure Nash in 20/20 worlds in every cell. The loss is mostly infections: 31–48 more infected person-days in every cell, 59–73% of the loss; the rest is fewer contacts.

3. Extended rules and RL ([Step 3 sheet](https://docs.google.com/spreadsheets/d/1iuewysBGcmzz6FHRcu5N9Bz95TsUKYczxCdz8t5tK5g/edit?gid=65770406#gid=65770406))
Every rule and the RL see O, N, T and yesterday's follow rate. Each rule is tuned on validation and judged on evaluation, separately in each setting. The rules added:
- E1, own or neighbor cases: rotate if O ≥ m or N ≥ n*; m ∈ {1, 2, 3}; n* = the 75th, 90th, 95th and 99th percentile of N on case-free days in that setting (setting I: 1.44, 2.20, 2.64, 3.48; setting II: 0.80, 1.28, 1.56, 2.20). 12 rules.
- E2, trend: rotate if O ≥ m, or if O = m − 1 and the count is rising (T ≥ 1); m ∈ {2, 3}. 2 rules.
Results:
- At 0.5 v_dom with true counts, your rule E1 beats the best case-count rule in all 4 cells, by +299 to +359 (14–17/20 worlds). It does not win by rotating more (1–4 points more community-days than m1): it has fewer infected person-days and more attendance. With detected counts the gain shrinks to +29 to +107.
- At 0.75 v_dom E1 mostly ties; the exception is λ = 0.1 (+184 [+24, +340]). The trend rule E2 never beats the case-count rule.
- Not in my last email (Report 11, step 2b): a looser pre-emptive rule, rotate at ≥ 1 case or at ≥ e contacts with infected people in other communities (e ≤ 3), never helped (−16 to −117 at 0.5 v_dom, 400–680 worse at 0.75 v_dom). It fires much more often than E1: pre-emption pays only on the most exposed quiet days.
PPO with O, N and T (two more inputs: log(1 + N) and sign(T) · log(1 + |T|)):
- Setting I: PPO plays the case-count rule. None of the 64 trained networks (both settings) rotates a case-free community, whatever N. So it misses E1 at 0.5 v_dom (−326 to −361) and at 0.75 v_dom, λ = 0.1 (−288).
- Setting II: at 0.75 v_dom PPO beats every rule above in 3 cells (+191 to +443, 15–16/20 worlds); at 0.5 v_dom it is behind E1. In 23 of 32 networks, the more neighbor cases, the more own cases a community needs before it rotates.
New rule E3, read off those maps: rotate if O ≥ m + c · N, with m ∈ {0.5, 1, 1.5} and c ∈ {0.5, 0.75, 1, 1.25, 1.5} (15 rules; c = 0 is the case-count rule). Its form and grid came from the PPO maps only, before any E3 payoff was computed, and it was tuned on validation and judged on evaluation like every other rule. To be transparent: I built it after seeing PPO's setting II evaluation result, so setting I is the cleaner test (its reading was fixed before the run).
- At 0.75 v_dom, E3 is the best rule in both settings: it beats the previous best rule in 7 of 8 cells (+178 to +396) and ties in the eighth.
- With detected counts it is as good as PPO where PPO beats the other rules (λ > 0). With true counts it beats PPO by +317 to +444, because there PPO never found it.
- It has fewer infected person-days than the previous best rule in all 8 cells. With true counts it rotates on 11–24 points fewer community-days than m1, and about 2/3 of its gain over m1 is fewer infections. One possible reading, not tested: when the virus is everywhere, rotating one community protects it little, so E3 saves the Followers' trust for local outbreaks.
- At 0.5 v_dom E3 is below E1: there the right use of N is to rotate earlier.
Why PPO misses E1 with true counts (5 checks): the cost of a pre-emptive rotation is immediate and falls on the community that rotates (fewer contacts today, some trust spent). The benefit is small, comes later, and goes mostly (83–91%) to the other 7 communities. PPO credits each community with its own payoff, so it sees the cost but hardly the benefit. Crediting the whole rest of the run (λ_GAE = 1.0) recovers E1 in 2 of 4 cells; a much larger budget is untested.
Best rule of all families (last table): it uses N in every cell, in a direction that depends on v: E1 (rotate earlier) at 0.5 v_dom, E3 (wait while the virus is everywhere) at 0.75 v_dom. Detection costs the best rule 21–52% of its gain.

4. Figures (attached)
- (a) Gain over pure Nash per cell for each family (always rotate, best T, best m, best E1/E2, best E3, PPO), setting I above, setting II below. (a′) The same minus the best case-count rule, to show the differences at the top.
- (b) PPO's P(rotate) against neighbor cases N and own cases O (follow rate 0.7, trend 0, λ = 0.1), with the best E1 and E3 rules drawn on it. With detected counts the PPO's bar rises with N, like E3; with true counts it is the case-count rule. No panel rotates before the first case.

Two questions on where to go next:
1. Should I keep PPO as a discovery tool (here it found E3, now the best rule at 0.75 v_dom), or push for a learner that finds pre-emption? A longer credit window gets part of the way; a group-level planner or a much larger budget are untested.
2. Which model step first: a ring-like network of communities (the virus must pass through neighbors, which tests "rotate before it arrives" directly), a cap on how many communities rotate per day, or splitting the detection loss into missed cases and delay?

Best regards,
Le Minh
