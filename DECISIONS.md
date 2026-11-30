# DECISIONS — append only

One entry per model, parameter, baseline or wording decision. Never edit or delete an entry. If a decision changes, add a new entry that says which one it replaces.
Format: date · round · decision · why · who decided.

Entries before 2026-11-29 were collected from earlier session notes and the reports. Their dates are when the decision was recorded.

## Units and parameters
- 2026-11 (Rounds 4–5) · Time unit = day. `v` = benefit per person, per active contact, per day (one active edge = 2v). `c` = cost of staying home, excluding contact benefit. `L_day` = cost per infected person-day. In the one-day game a new infection costs about `L_day/gamma`. The game and the simulation use the same beta. · Agreed with Wayne by email.
- 2026-11 (Round 4) · Contact values v = 0, 0.14, 0.28. v = 0 is Wayne's baseline. v = 0.14 comes from the 4-person path at pi 0.1, beta 0.04, L_day 10, gamma 0.2, c 0.05: attending pays with 1 attending neighbor but not with 2, giving the window 0.13 < v < 0.15464. v = 0.28 = 2 x 0.14 is a test value with no derivation; it lies above v_dom = 0.18, so it acts as a no-conflict control. · Le Minh. If Wayne asks, quote this window.
- 2026-11-22 · Round 8 · v is set as a share of v_dom = 2 pi (1 - pi) at the INITIAL prevalence. 10 people: pi 0.1, v_dom 0.18, v = 0, 0.045, 0.09, 0.135. 200 people: pi 0.05, v_dom 0.095, v = 0, 0.02375, 0.0475, 0.07125. · Le Minh, not asked to Wayne; do not re-ask.

## Behavior rules
- 2026-11-17 · Round 6 · V1 = follow a recommendation only when it pays. V2 = willingness drifts by imitating better-paid neighbors, starting Uniform[0,1). All three policies use the same rule. · Wayne.
- 2026-11-20 · Round 7 · V3 = strategy imitation between Followers and Self-deciders, starting at 50% Followers, with the same draw for every policy. This is OUR extension, not Wayne's; say so when reporting. Wayne's literal "constant willingness 0.5" rerun was not run. · Le Minh.

## Recommenders and RL
- 2026-11-18 · Round 6 · RL sees only what daily CE sees, (day, prevalence), so the comparison is fair. Action = a lottery over attendance profiles; people respond with the unchanged rule. Reward = daily group payoff; objective = undiscounted sum. · Le Minh.
- 2026-11-18 · Round 6 · Lookahead CE objective = expected realized payoff today + E[V_{t+1}(k')]. Daily CE already prices a new case at L/gamma, so adding V would double-count. Do NOT write "daily CE is the special case V = 0". · Le Minh.
- 2026-11-22 · Round 8 · The RL belief at 200 people (b1) is the analog of last_same_phase: the most recent day this person got the same signal; neighbors are believed to repeat what they actually did that day. If there is no such day, fall back to believing neighbors follow. · Le Minh.
- 2026-11-23 · Round 8 · Wording: call the lookahead "the best recommender that sees only the number infected", never the full-state optimum. Inside figures keep only axis labels, ticks, legends and panel letters; everything else goes in captions. · Wayne.
- 2026-11-23 · Round 8 · Nash-repaired recommender: draw signals, then run best-response repair at today's pi to a pure Nash equilibrium, so every sent profile is ex post obedient. · Le Minh ("most robust result, cost does not matter").
- 2026-11-24 · Round 8 · Training RL on 14-day rollouts with b1/V3 responses in the loop is EXPLORATION, kept in separate files and report sections. · Le Minh.
- 2026-11-26 · Round 9 · The kappa case-price runs (social repair with kappa L/gamma) are exploration, not step results. kappa = 2 was pre-set; 1.25 and 1.5 were added after a one-run look. · Le Minh.
- 2026-11-27 · Round 10 · Step 3 options all approved: the switch RL picks a Bernoulli share q (a constant q is exactly the p-rule; call it the expected-count form). Who is switched: random and contact-targeted, each with its own baselines. Best fixed p and best (p, T) are chosen on training/validation runs only. · Le Minh ("thử hết").
- 2026-11-27 · Round 10 · The 42-day runs use new SIS draws (they do not replay the 14-day runs); the day-14 gap agrees statistically with Report 9. · Le Minh.

## Round 11 setup
- 2026-11-29 · Round 11 · Outside introductions: each person independently with probability lambda/N per day, whatever they do; added to the end-of-day state, charged L that day, seen the next morning. Grid lambda in {0, 0.025, 0.05, 0.1}. · Proposed by Claude; Le Minh ran this grid.
- 2026-11-29 · Round 11 · Type flips F <-> S with probability eps = 0.01 per person per day, applied after imitation. · Proposed by Claude; Le Minh ran it.
- 2026-11-29 · Round 11 · v grid = 0.5 and 0.75 v_dom; horizon 120 days. · Same as above.
- 2026-11-29 · Round 11 · Splits: validation = the 20 training worlds (SeedSequence([1010, i])) x 25 runs (SeedSequence([5050, i, j])), the same 500 runs as Round 10; eval = SeedSequence(2026).spawn(20) worlds x 50 runs. T, m and the single rule (best average validation gain over pure Nash) are chosen on validation only. CIs bootstrap over worlds. · Le Minh.
- 2026-11-29 · Round 11 · Step 2b (follow-dependent m, hysteresis, exposure) is our extension, used to measure the ceiling before training RL. Exposure uses cross-community information, outside the RL's information set. · Le Minh.
- 2026-11-29 · Round 11 · Community RL design: one tabular logistic policy shared by all communities, theta[6 case bins x 6 follow bins], where the observation is the community's own count and yesterday's follow rate. Training: REINFORCE with community-level credit (return-to-go), a per-cell mean step, start at the m1 rule (theta +/-2), advantages divided by the batch std, a running per-day baseline. Grid: lr {0.5, 2} x seeds {0, 1} per cell. The best (lr, seed, greedy/sample) is picked on validation, then played on eval. · Le Minh ("make sense + align với ông giáo").
- 2026-11-30 · Round 11 · Start check for the community RL, run before concluding: retrain at 0.75 v_dom, lambda in {0, 0.025, 0.1} (the cells where m2 is the best rule), from m2 (theta +/-2) and from neutral (theta = 0), with the same grid, updates, batch and training episodes as step 3 (the master stream does not depend on the start). Each start is picked on validation among its own 4 runs, then played on eval. · Reason: started at m1, the RL stayed near m1 and missed m2, so "RL ~ m1" could be anchoring rather than learning. · Le Minh.

## Presentation
- 2026-11-28 · Round 10 · Multi-panel figures stay vertical, one panel per row (Figure 1 stays 2x2). Wayne's "still vertical" remark answered a typo in the Round 9 email. · Le Minh.
- 2026-11-28 · Round 10 · Payoff decomposition is written -L·I + v·E - c·H. d(k) is reserved for the one-day infection cost. · Claude, accepted.
