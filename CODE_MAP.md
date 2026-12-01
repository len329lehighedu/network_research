# CODE_MAP — where things live and what bites (long-lived; add 1–2 lines per round)

Run everything from the repo root: `PYTHONPATH=.:game:network_sis .venv/bin/python <script>`. Long batches go to Le Minh's terminal (`caffeinate -i xargs -P 4`, `tee` to a log). Each report's `<details>` block holds the exact commands behind its tables.

## Layout
| Path | What |
|---|---|
| `STATE.md` / `DECISIONS.md` / `CODE_MAP.md` | current round + checklist / append-only decisions / this map |
| `game/` | one-day games, CE LPs, the atlas, the multi-day game (`multiday_game.py`) and its 10-person benchmark |
| `network_sis/` | SIS simulation, community networks (`network_communities.py`), obedience curves |
| `reinforcement_learning/` | recommenders on 10 and 200 people: lookahead CE, RL, rules, runners and summarizers |
| `reports/` | `reportN-*.md`, one per email round, tables match the emails |
| `emails/` | email drafts `roundN-draft.md` |
| `figures_code/` → `figures/outline/` (main figures), `figures/sub_fig/` (panels) | paper figures; `common.py` holds colors |
| `graphs/`, `pdfs/` | Round 1–2 SIS figures; derivations (payoffs, thresholds, contact value) |
| `tools/comm_log_text.py` | turns the Google Doc log (JSON from the Docs connector) into plain text / the last emails |
| `archive/` | old per-round handoff notes (replaced by STATE.md) |
| `*/data/` | saved results; never overwrite, new results get new names |

## Core functions
- `game/multiday_game.py`
  - `run_one_day`: SIS step plus payoffs; `introductions` are OR-ed into the end-of-day state before payoffs.
  - `realized_daily_payoffs`: −L_day per infected person-day, v per active contact, −c per home day.
  - `deviation_gain`, `conditional_deviation_gain`: one-day incentives.
  - `initial_willingness`, `update_willingness` (imitation) and `random_type_flips` (Round 11) implement V1/V2/V3.
  - `daily_event_mask`: pre-drawn daily Bernoulli masks (introductions, flips).
  - `summarize_trajectory`: per-run summary, including `payoff_path` and `infected_path`. Needs >= 8 days, because it reads `willingness_history[7]`.
  - `paired_payoff_difference_ci`: paired CIs for the 10-person benchmark.
- `game/game.py`, `game/network_game.py`: one-day games, pure Nash, best CE LP, contact-value versions (`*_with_contact_value`).
- `network_sis/network_communities.py`
  - `build_community_world(SeedSequence)` returns `(graph, communities, initial, groups, controls, sim_sequence)`. 8 x 25 people, P_IN 0.25, P_OUT 2/175.
  - `paired_world_mean_ci`: world-bootstrap CI for paired means.
- `reinforcement_learning/rl_recommender.py`
  - `run_rl_trajectory`: one 200-person run for any mechanism, including `"community_rotation"` (Round 11), which takes a `community_rule(day, counts, follow, exposure=None)`.
  - `best_response_repair`, `draw_random_pure_nash`: pure-Nash recommenders.
  - `CommunityRotationRule`: kinds always, never, first_days, min_cases, follow_cases, hysteresis, exposure.
  - `compare_world_once(...)`: plays every policy on one seed with common random numbers. Flags: `include_random_ne`, `include_switch_*`, `include_rotation_hybrid`, `include_community_rules`, `include_extra_rules`, `intro_rate`, `flip_prob`. `rl_table=None` skips the Round 9 RL row.
- `reinforcement_learning/run_community_rules.py`: Round 11 rules runner. `world_and_seeds(split, world)` defines the validation and eval splits.
- `reinforcement_learning/summarize_community_rules.py`: step 2 (default), `--extra` (2b), `--rl` (step 3), `--rl-init` (start check: each start against the best rule and the m1-start RL, plus the greedy map of each chosen table).
- `reinforcement_learning/community_rl.py`: per-community REINFORCE. Modes `train` and `evaluate`; outputs `rl_community/community_rl_*`. `--init m1|m2|neutral` (start check): m1 keeps the step 3 names; other starts write `community_rl_<tag>_init<name>_lr*` and `community_rl_eval_<tag>_init<name>_d120.csv` (rows `community_rl_init<name>`), which the step 3 globs and the `--rl` summarizer regex skip.
- `reinforcement_learning/community_rl_visits.py`: replays the chosen community RL on the eval runs (stops unless every run equals its saved row) and counts community-days per state cell, for the policy map.
- `figures_code/fig_community_rl_paths.py` (`load_cell`, `pick_example_run`) and `fig_community_rl_policy.py`: Round 11 figures (a) and (b); both print the plotted numbers and cross-checks.
- `reinforcement_learning/switch_policy_rl.py`: the Round 10 switch RL.
- `reinforcement_learning/lookahead_ce.py`, `full_state_evaluation.py`: the 10-person lookahead checks of Rounds 6–7.

## Random streams (common random numbers)
- `compare_world_once` unpacks `SeedSequence(seed).spawn(12)` in this order:
  1. sis, 2. decision, 3. imitation, 4. recommendation, 5. revision, 6. willingness, 7. shuffle, 8. random_ne, 9. follower_ne, 10. switch (Round 10), 11. introductions (Round 11), 12. flips (Round 11).
- A new stream goes at the END with a larger spawn count. Child i is the same for any count, so old rows reproduce exactly.
- SIS uniforms, introduction masks and flip masks are pre-drawn and shared by every policy.
- Each pure-Nash and community-rule row starts its own `rng(random_ne_seed)`. So `rule_never` == `random_ne` and `rule_always` == `rotation_even` run for run; these equalities are the pairing checks.
- RL training seeds `SeedSequence([6060, seed_id, v, lambda, eps])` are disjoint from validation (`[5050, i, j]`) and eval (`SeedSequence(2026)`).

## Pitfalls (add one line whenever something bites)
- `willingness_path` is NaN for `no_recommendation`: guard before taking shares.
- The saved Round 9 RL row is called `rl`. Keep it apart from the Round 10 switch RL and the Round 11 community RL in tables (`R9_RL`, `switch_RL`, `community_RL`).
- d(k) is the one-day infection cost. Write the payoff split as −L·I + v·E − c·H.
- Picking the best of many rules on the same runs inflates it (winner's curse). Always pick on validation and judge on eval; 2b's validation gains of +16..+188 vanished on eval.
- One 42- or 120-day run has a payoff sd of about 1,100+, against policy effects of 10–100. Plain REINFORCE barely moves unless the batch or the credit assignment fixes that.
- Quote numbers in emails from the report's own commands; one earlier table matched only after rounding.
- Rotation with a random split has no colour that passes the palette check next to the other two rotations, so it is left out of Figures 5 and 6 and only reported in tables.
- The Google Docs connector returns ~2.3M characters of JSON, so do not read it raw. Run `tools/comm_log_text.py` on the saved result file.
- macOS `xargs -P` cannot change while running: stop the batch and restart it. Runners skip files that already exist.
- Community RL: `mean_return` in `*_curve.csv` is the sampled (stochastic) policy. It rises mostly because |theta| grows and the policy samples fewer off-rule actions, not because the greedy rule improves (sampled play is 300–700 below greedy on validation). Judge training by greedy validation, and judge cells with |theta - start| > 5 as possibly just rarely visited.
- Panel x axes count days elapsed: `infected_path[d]` is the end of day d (x = d + 1), `willingness_path[d]` the start of day d (x = d, 121 entries), cumulative payoff gets a 0 at x = 0.
