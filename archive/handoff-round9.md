# Handoff — Round 9 (state on 2026-11-27)

Read this first in a new session, together with `CLAUDE.md`, `reports/report9-pure-nash-benchmark-and-self-deciders.md` and `email-round9-draft.md`.
Not committed. Le Minh commits himself; nothing from Round 8 or 9 is committed yet.

## Where we are

- The professor's Round 9 email (reply to the Round 8 results email, pasted 2026-11-26) asked for four steps. All four are done, plus an exploration of why rotation wins at high v.
- **Report 9 is written:** `reports/report9-pure-nash-benchmark-and-self-deciders.md`. `reports/README.md` now has rows for Reports 8 and 9.
- **Figures 1–5 are in `figures/outline/`.**
  - Figures 2–5 have one panel per row. Figure 5 is 10 × 11 inches.
  - Figure 1 stays 2 × 2, at Le Minh's request.
  - Every script saves straight to `figures/outline/`.
  - The old PNGs are backed up in the session scratchpad only. The old `figures/fig3_follower_share_payoff.png` at the top level is left in place.
- **Email draft:** `email-round9-draft.md`, at the repo root and untracked. Le Minh is still editing it. Proposed text not yet applied is in "Pending email edits" below.
- **Next:** finish the email (step 3 and exploration wording, step 2 setup wording, Figure 5 caption), add Figure 5 to the figure document shared with the professor, then send.

## The professor's Round 9 requests (verbatim summary)

1. Check the v values on the 200-person network (0.75 v_dom = 0.07125, not 0.135) and the identical rotation follower shares at v/v_dom = 0, 0.25, 0.5; confirm v enters the payoffs people compare.
2. Add a pure Nash benchmark without RL (pick a pure NE each day, e.g. at random, send it the same way), under V1 and V3.
3. Under V3, let the recommender use past behavior to guess who is a Self-decider; repair the draw into an equilibrium among likely Followers, treating the others' likely actions as given; see whether this closes the gap at high v. ("If step 3 works, it gives the paper a clear message: a recommender has to plan for the people who ignore it.")
4. Draft Figure 5: V1 and V3 panels of RL minus each comparison vs v/v_dom with world intervals, plus a panel of the 200-person V3 Follower share over time.

## Results (all in Report 9; 200 people = 20 worlds × 50 runs, world CIs, k/20 worlds ahead)

- **Step 1.**
  - v enters the imitation payoffs (+v per active contact).
  - On 10 people, the rotation paths at 0.25 and 0.5 v_dom are identical run by run, for two reasons. No action changes for v ≤ 0.5 v_dom: at k = 1 and π = 0.1, attending needs c + v > 0.18 = v_dom, i.e. v > 0.13. And imitation copies only when a neighbor earned strictly more, so only the order of payoffs matters, and for every v > 0 the only v-dependent comparison (two attenders) is decided by the sign of k₁ − k₂.
  - v = 0 differs from v > 0 in 41% of runs, because attenders tie at v = 0. This 41% is the evidence that v reaches the comparison; the email table matched only after rounding (0.2091 vs 0.2139 on day 14).
  - The 0.135 was a typo in Le Minh's own Round 8 email; the runs used 0.07125.
- **Step 2.**
  - Random pure Nash (fair-coin draw, then the same `best_response_repair`, sent the same way) equals RL at every v. RL − Random NE runs from −7 to +9, and every CI contains 0 except V3 at v = 0 (−4 [−8, −1]).
  - The learned lottery adds nothing measurable. Naming question for the professor: call it an "equilibrium-repaired recommender"?
- **Step 3.**
  - The recommender knows the S rule (`predicted_self`) and labels people on informative days (signal ≠ predicted_self). S labels are held fixed and the rest are repaired.
  - Variants: as specified (labels never lapse), plus labels lapsing after 1, 2 or 3 days (chosen before any run).
  - None differs from Random NE. At 0.75 v_dom vs rotation even: −71 [−92, −52] (as specified) and −66 [−88, −43] (1-day lapse).
  - Labels are accurate with a 1-day lapse (91–97% of fixed person-days are true S), and infections stay at 99 vs 86.
  - H1 (misjudging S) is rejected. The reason is that every equilibrium has many people attending at high v.
- **Step 4.** Figure 5 is drafted (`figures_code/fig5_community_comparison.py`). The numbers were cross-checked independently (40 means agree to 1e-13; day-14 shares equal `final_mean_willingness`).
- **Exploration (V3; kept separate):**
  - Group repair (κ = 1): after the NE repair, switch people while the group's one-day payoff rises. Against rotation even at 0.75: −46 [−65, −28].
  - Case price κ·L/γ in the group objective only. κ = 2 (pre-set, ≈ one onward generation, R ≈ 1.06) gives +40 [27, 54], 16/20 at 0.75 and +43 [24, 61], 17/20 at 0.5.
  - κ = 1.25 / 1.5 give −7 / +14 at 0.75. They were added after a one-run look showed κ ≥ 2 saturates (a near independent set, so κ = 4 is identical); this is disclosed.
  - Mechanism is timing. Rotation and κ = 2 cut attendance on days 0–3 while Followers obey and prevalence is high, and both use up the Followers (κ = 2: 0.04 by day 6).
  - Payoff split at 0.75 (infection / home / contact): rotation −860 / −36 / +1000; κ = 1: −965 / −33 / +1055; κ = 2: −892 / −34 / +1070.
  - Caveats: these profiles are not equilibria (V3 only), and κ is set by hand.
- **Literature (closest):** Shah, Amin & Jaillet, information design for hybrid work (arXiv 2312.04073): public risk signals, no network. Meidan et al., alternating quarantine (arXiv 2004.01453): rotation as a fixed intervention. Others: Bayesian persuasion for SIS (2410.20303, 2312.04182, 2207.11578), Díaz & Mitsche mediator for inoculation, Maitra–Paarporn–Eksin 2610.03173 (well-mixed, no planner). No paper combines private CE-style recommendations on a network with partial compliance and imitation.

## Code changes this round (uncommitted)

`reinforcement_learning/rl_recommender.py`:
- `draw_random_pure_nash` (fair coin, then `best_response_repair`). `best_response_repair(..., movable=None)`.
- `UNKNOWN_TYPE`, `update_type_labels`.
- `social_switch_gain` and `social_repair` (group one-day payoff repair, with `movable`).
- `run_rl_trajectory`:
  - mechanisms `random_repaired`, `follower_repaired` and `social_repaired`;
  - `label_expiry` (0 = nobody fixed);
  - `case_price_scale` (κ, which scales L_day in the `social_repair` call only).
- `compare_world_once`:
  - flags `include_random_ne`, `include_follower_ne`, `include_social_ne`, `include_social_price`;
  - `SeedSequence(seed).spawn(9)`: stream 8 = random_ne, stream 9 = all labeling rows (follower_ne, social_ne, κ);
  - rows `random_ne`, `follower_ne[_m1/_m2/_m3]`, `social_ne_m1`, `social_ne_nolabels`, `social_ne_k1.25/k1.5/k2`;
  - constants `FOLLOWER_LABEL_EXPIRIES = (None, 1, 2, 3)` and `SOCIAL_CASE_PRICE_SCALES = (1.25, 1.5, 2)`.

`reinforcement_learning/run_rl_community_benchmark.py`:
- CLI `--random-ne`, `--follower-ne`, `--social-ne`, `--social-price` (the last three V3 only), with suffixes `_with_random_ne`, `_with_follower_ne`, `_with_social_ne`, `_with_social_price`.
- The CSV writer unions columns.

`figures_code/`:
- `fig5_community_comparison.py` is new.
- `fig1`–`fig4` save to `outline/`. Figures 2–4 are stacked vertically.
- Figure 2 runs with `PYTHONPATH=.:network_sis` (not `game`).

Pairing checks done:
- The step 2 files reproduce all 40,000 Round 8 rows exactly.
- The `_with_social_ne` files reproduce the step 3 rows.
- `_with_social_price` and `_with_social_ne` share 20,000 identical rows.

## Data (new, in `reinforcement_learning/data/rl_community/`, never overwrite)

- `rl_community_{v1,v3}_repaired_b1_vXXXXX_wXX_from_v1_repaired_b1_vXXXXX_wXX_with_random_ne.csv/.npz`: 160 jobs.
- `rl_community_v3_..._with_random_ne_with_follower_ne.csv`: 80 jobs.
- `..._with_random_ne_with_follower_ne_with_social_ne.csv`: 80 jobs.
- `..._with_social_price.csv`: 80 jobs.
- Logs: `log_round9_random_ne.txt`, `log_round9_follower_ne.txt`, `log_round9_social_ne.txt`, `log_round9_social_price.txt`.

## Pending email edits (proposed, not yet applied to `email-round9-draft.md`)

1. **Step 1:** add the 41% evidence sentence, e.g. "v does reach the comparison: at v = 0 the paths differ from v > 0 in 41% of runs (0.2091 vs 0.2139 on day 14); the table agreed only after rounding."
2. **Step 2 setup (short):** "Each day, a fair coin tells each person A or H. This draw is then repaired into a pure Nash equilibrium of that day's game with the same repair step the RL uses, and sent the same way: same belief, same behavior (V1 or V3), same worlds and runs. The only difference from RL is where the draw comes from: a coin instead of the learned lottery. So RL − benchmark measures what the learned lottery adds."
3. **Step 3 (latest proposal):**
   - Setup, with a "testing" example: someone who would stay home on their own is told A; attending means Follower, staying home means Self-decider. Then the lapse versions are motivated by stale labels.
   - One table with three columns: Random NE (step 2), Step 3 as specified, Step 3 with a 1-day lapse, each minus rotation even, at all four v.
   - "Result": no CI moves, labels 91–97% right, infections 99 vs 86.
   - "Why": still an equilibrium, so no one is asked to act against their interest. At high v every equilibrium has many attenders, while rotation keeps half home and Followers obey. "The exploration below tests this directly."
4. **Exploration:**
   - Drop item (a) "Are the labels the problem?", which is now covered in step 3.
   - Keep: two limits; dropping the first gives −46 [−65, −28]; dropping both (κ = 2) gives +40 [27, 54] at 0.75 and +43 [24, 61] at 0.5.
   - Then timing, Followers used up, caveats, and the question "worth developing (horizon-aware case price)?".
5. **Figure 5 caption (new, with a bold title sentence; not yet in Report 9 or the script):** "Figure 5. On 200 people, sending a pure Nash equilibrium beats no recommendation and rotation, except under imitation at high v, where rotation wins while it loses its Followers." The rest follows the script's caption, plus a sentence on the (b1) belief for RL and random pure Nash.
6. **Other questions in the email:** naming, β = 0.085 in Figure 2 (at β = 0.04, v* ≈ 0.02), and citing Shah–Amin–Jaillet and Meidan et al.

## Conventions to keep

- Le Minh writes core lines (skeleton with 1–2 `...` blanks; he fills; hand-derived sanity checks).
- For figures and reports he asked me to write the code myself, as long as the numbers cross-check.
- Long runs: give Le Minh the command to run in his terminal.
- Chat in Vietnamese; repo text in English.
- Email tables must match the report: run the regex check of the email's "mean [CI]" cells against Report 9 after every email edit.
