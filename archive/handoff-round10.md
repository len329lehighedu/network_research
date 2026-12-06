# Handoff — Round 10 (state on 2026-11-28)

Read this first in a new session, together with `CLAUDE.md`, `reports/report10-long-horizon-p-rule-and-switch-rl.md` and `email-round10-draft.md`.

## Where we are

- The professor's Round 10 email (his reply to the Round 9 results email; log PDF copy (4), pp. 53–54) asked for four steps. **All four are done.** The question about the RL Follower share at 0.25 v_dom is also answered.
- **Everything is committed.** Le Minh committed all of it himself in `c2caf1c report 10`: code, data, logs, figures, Report 10 and `email-round10-draft.md`. The working tree was clean afterwards.
  - The heading "Code changes this round (uncommitted)" in Report 10 is now stale. It has not been edited.
- **Report 10 is written:** `reports/report10-long-horizon-p-rule-and-switch-rl.md`. It has a row in `reports/README.md`.
- **Email.** `email-round10-draft.md` is my full draft. Le Minh wrote his own version in his email client, based on it.
  - Whether it has been sent is unknown. **Ask Le Minh** before working on it.
  - In my last review of his pasted version, every table number matched. The fixes below were still open.
- **Figure document shared with the professor.** Le Minh still has to update Figures 2, 5 and 6 and add the step 1 and step 2 figures, with the new captions. These are in Report 10, step 4.

### Open fixes for Le Minh's email (from my last review)

1. **Step 1:** define the payoff parts before the small table:
   > Group payoff = −L·I + v·E − c·H, where I = infected person-days, E = active contacts (each counted for both people) and H = home person-days. The table shows rotation minus pure Nash.
2. **Step 3:** his version is missing three paragraphs that are in the draft:
   - one shared q (expected-count form, so a constant q is the p-rule), REINFORCE, and the 20 separate training worlds;
   - why RL learned so little (the noise paragraph);
   - the intro to the hybrid table ("switching only in the first T days / by contacts does not help … what does help is rotation itself in the first days") and its reading (T = 21 is rotation; T = 5 at 0.5 beats pure Nash on both payoff and Followers left).
3. **Step 3 notation:** "picks a share p" should be "q". p is kept for the fixed rule.
4. **Placement:** the 0.25 v_dom paragraph sat right after "Here are what I found:". It should move to the end as item 5, and the phrase should read "Here is what I found".
5. **TL;DR** at the top:
   > In short: (1) rotation's lead over pure Nash does not fade over 42 days; (2) the p-rule never comes close to rotation, and its own lead fades; (3) RL does not beat the best fixed p. The room is in rotation's timing, not in sending some attenders home.
6. **Attachments:** attach the step 1 figure (`figures/sub_fig/fig_long_horizon_v3.png`) and the step 2 figure (`figures/sub_fig/fig_switch_grid_v3.png`), not only Figures 2, 5 and 6.

## The professor's Round 10 requests (summary)

1. **Step 1.** Under V3 on 200 people, at 0.5 and 0.75 v_dom, run rotation and pure Nash for 42 days. Plot the cumulative payoff gap and the Follower share over time. Does rotation's lead fade once its Followers leave?
2. **Step 2.** The p-rule: take the day's pure Nash profile, and switch each person told A to H with probability p, for p in [0, 1].
3. **Step 3.** An RL that sees (day, infected count, recent follow rate) and chooses how many attenders per community to switch to H. It is trained on the 42-day V3 payoff and must beat the best fixed p.
4. **Step 4.** Figures:
   - a new figure of infected person-days against active contacts;
   - Figure 2 redone at β = 0.04, 14 days, with x = v/v_dom;
   - Figure 5 simplified (pure Nash as the main policy, RL as a small comparison);
   - why RL's Follower share is 0.35 at 0.25 v_dom.
   - He also wrote "make the panels horizontal". This came from Le Minh's own typo in the Round 9 email, which said "horizontal" for vertical. **Keep the figures vertical**, one panel per row (Le Minh confirmed).

## Results

All of these are in Report 10. The setting is 200 people, 20 worlds × 50 paired runs and world bootstrap CIs. k/20 is the number of worlds in which the first policy is ahead.

### Step 1 (42 days)
- Rotation (even) minus pure Nash:
  - after day 14: −1 [−18, 17] at 0.5 and +68 [45, 87] at 0.75;
  - after day 21: +88 and +141;
  - after day 42: **+227 [172, 282], 19/20** at 0.5 and **+211 [132, 292], 18/20** at 0.75.
- Rotation pays first: it is −47 after day 8 (0.5) and day 5 (0.75), and catches up after day 15 and day 10.
- Rotation's Followers are gone by about day 20. The lead keeps growing anyway. Over days 22–42 at 0.5, rotation is ahead on infections (+83) and on contacts net of home costs (+56); at 0.75 these are +27 and +43.
- Over 42 days the contacts net out (5.76 vs 5.77 contacts per person per day at 0.5). Almost all of the lead is infections: 147 vs 171 and 244 vs 263 infected person-days.

### Step 2 (p-rule)
- Over 42 days at 0.5 v_dom, no p > 0 helps (p = 1: −143). At 0.75, every p > 0 gains +65 to +92.
- Every p stays 118–371 behind rotation.
- The p-rule spends Followers much faster than rotation: the Follower share on day 7 at 0.5 is 0.01 with p = 1, against 0.47 under rotation. At 0.5 it buys no reduction in infections.
- Its lead fades. With p = 1 it is +111 / +116 / +92 after days 14 / 21 / 42 at 0.75, and +14 / −28 / −143 at 0.5. The reason: pure Nash keeps about half its people following an equilibrium.
- Over 14 days at 0.75, p = 1 beats rotation by +43 [23, 68]. Over 42 days the ranking reverses.

### Step 3
- **3a, diagnostic grid** over p × last switching day T × who (random vs most attending neighbors). The best rule gains about +7 at 0.5 and +92 at 0.75.
- **Contact targeting is worse than random:** −11 at 0.5 and −32 at 0.75 on average.
- **Mechanism checks** with fixed cohorts (alternating or fixed) found no hidden trick.
- **Hybrid** `rot_then_ne_T` (rotation for T days, then pure Nash) is the decisive finding:
  - Rotation's lead is built in its first 2–3 weeks.
  - T = 21 is rotation itself.
  - At 0.5, T = 5 beats pure Nash on both counts: +63 [24, 104], with 0.67 Followers left on day 42 against 0.48.
  - It is a frontier between payoff and Followers kept.
- **3b, REINFORCE switch RL.**
  - Setup: softmax over q ∈ {0, 0.1, …, 1}; features (1, t/42, k/10, f); 20 training worlds; selection on validation runs.
  - It does **not** beat the best fixed p:
    - at 0.5, best p = 0; RL is −21 [−76, 27] (random) and q = 0 (contacts);
    - at 0.75, best p = 1; RL is +32 [−47, 114] (random) and q = 1 (contacts).
  - Cause: one 42-day run has a payoff sd of about 1,100–1,300, against policy differences of 10–90. The paired-difference sd is still 690–1,210. Separating a 30-point difference needs 2,000–6,500 paired runs, while each update uses 50.

### Step 4
- **Figure 2** at v = 0.75 v_dom: 87% of those sent home who have an attending neighbor would rather attend (even split, panel (a)).
- **Figure 6:** pure Nash is the lowest infections-vs-contacts curve. Under V3 at 0.75, rotation sits close to that curve, so over 14 days its gain is mainly fewer contacts.
- **The 0.25 v_dom dip** comes from the equilibria, not from learning: random pure Nash is 0.353 and RL 0.349 on day 14.
  - A Self-decider told H who attends out-earns the neighboring Follower, who is then copied away.
  - Net Follower loss per person-day: 0.0004, 0.0112, 0.0032 and −0.0059 at the four v.

## Questions sent to the professor (the next direction depends on his answers)

1. **Should the Followers left at the end count?** For example through a longer horizon or a value on the final Follower share. With a fixed 42-day payoff and no such value, spending all Followers early, as rotation does, is optimal. Any RL choosing between rotation and pure Nash would then learn rotation.
2. **If they count:** the plan is an RL whose daily action is "rotation or pure Nash" in each community. This needs the infected count per community as an input. Because of the noise, it would first be compared with simple rules such as "rotate for T days".

**Still not shown to the professor:** the Round 9 κ = 2 case-price exploration (+40 [27, 54] at 0.75). It was left out of both the Round 9 and the Round 10 emails.

## Code (all committed in `c2caf1c`; details in Report 10, "Code changes")

- `game/multiday_game.py`: `summarize_trajectory` stores `payoff_path` and `infected_path`.
- `reinforcement_learning/rl_recommender.py`:
  - helper functions `switch_attenders_home`, `switch_attenders_by_contacts`, `rotation_home_mask` and `switch_attenders_in_group`;
  - mechanisms `switched_repaired`, `cohort_repaired`, `cohort_switched` and `rotation_then_ne`;
  - a `switch_policy` hook in `run_rl_trajectory`;
  - `compare_world_once` uses `SeedSequence(seed).spawn(10)`, where stream 10 = switch uniforms;
  - flags `include_switch_grid`, `include_switch_schedule`, `include_cohort` and `include_rotation_hybrid`.
- `reinforcement_learning/run_rl_community_benchmark.py`:
  - `_d{days}` suffix when days ≠ 14;
  - CLI flags `--switch-grid`, `--switch-schedule`, `--cohort` and `--rotation-hybrid` (V3 only).
- `reinforcement_learning/switch_policy_rl.py` (new): modes train / validate-fixed / evaluate. Le Minh filled `returns_to_go` and `grad_log_pi`.
- `figures_code/`:
  - `fig_long_horizon.py` and `fig_switch_grid.py` (new; output in `figures/sub_fig/`);
  - `fig2_deviation_shares.py` redone, from `network_sis/data/beta0040_20w50r.npz` cut to 14 days; run with `PYTHONPATH=.:network_sis`;
  - `fig5_community_comparison.py` simplified;
  - `fig6_infection_contacts.py` new;
  - `common.py`: the no-recommendation color is now `#3d3d3d`.

## Data (in `reinforcement_learning/data/rl_community/`; never overwrite)

- `*_with_random_ne_d42.csv/.npz`: step 1, 40 jobs.
- `*_with_random_ne_with_switch_grid_d42.*`: step 2.
- `*_with_switch_schedule_d42.*`: 3a.
- `*_with_cohort_d42.*`: mechanism checks.
- `*_with_rotation_hybrid_d42.*`: hybrid.
- `switch_rl_*`: 3b training, validation and evaluation, including `switch_rl_eval_{random,contacts}_v{04750,07125}.csv`.
- Logs: `log_round10_{d42,switch_grid,switch_schedule,cohort,rotation_hybrid,switch_rl}.txt`.

## Pitfalls met this round

- The saved Round 9 RL row is called `rl`. Do not confuse it with the new switch RL; use distinct names in tables (`switch_RL` / `R9_RL`).
- `willingness_path` is NaN for `no_recommendation`, so guard for it before taking shares.
- The symbol d(k) = (L/γ)(1−π)[1−(1−πβ)^k] is the one-day infection cost. Do not reuse it for the payoff decomposition: write −L·I and v·E − c·H.
- Rotation with a random split is not drawn in Figures 5 and 6: no color passed the palette validator's normal-vision floor against the other two rotations. Its numbers are printed in Report 10.
- When quoting numbers in the email, use the exact output of the report's own commands. One earlier table matched only after rounding.

## Conventions to keep

- Le Minh writes the core lines: a skeleton with 1–2 `...` blanks, and sanity checks derived by hand. For figures and reports he lets me write the code, as long as the numbers cross-check.
- Long runs: give Le Minh the command to run in his terminal.
- Chat in Vietnamese; everything in the repo in English.
- Ask before changing definitions, parameters or baselines. Do not commit without consent.
