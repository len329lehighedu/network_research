# Handoff — Round 8 (state on 2026-11-25)

Read this first in a new session, together with `CLAUDE.md` and `reports/report8-rl-exact-check-and-follower-share.md`.
Not committed. Le Minh decides whether to keep or commit this file.

## Where we are

- The professor's Round 8 steps 1–3 are done. Results are in Report 8, which is uncommitted.
- On 2026-11-25 Le Minh emailed the professor about steps 1–2 (tables plus short notes). Figure drafts (step 3) are to go to the professor in a separate document, linked from the email.
- Waiting on the professor's reply. Two questions are open:
  1. Is 84–89% RL follow at 200 people acceptable, given the threshold explanation below?
  2. Under V3 at ≥ 0.5 v_dom, rotation beats RL. The email gives an untested reason.
- Two more questions belong in the figure document or a later email:
  - β = 0.085 in Figure 2.
  - Whether to call the 200-person recommender "RL" or an "equilibrium-repaired recommender" (see Exploration).

## Model and parameters (unchanged)

- β = 0.04, γ = 0.2, L_day = 10, c = 0.05, 14 days.
- 10 people: two 5-cliques joined by the bridge (4, 5). Initial case is node 4 (bridge) or node 0 (within group). 2000 runs per case for the benchmark, 1000 for RL. Simulation seed 123, bootstrap seed 456.
- 200 people: 8 communities × 25, 20 worlds from `SeedSequence(2026)`, 50 paired runs per world. RL training seeds come from `SeedSequence([7070, world])`.
- The v grid is a share of v_dom = β(L/γ)π(1−π), evaluated at the INITIAL prevalence. This choice is only for setting v; every recommender sees today's prevalence.
  - 10 people: π = 0.1, v_dom = 0.18, so v ∈ {0, 0.045, 0.09, 0.135}.
  - 200 people: π = 0.05, v_dom = 0.095, so v ∈ {0, 0.02375, 0.0475, 0.07125}.
- Behaviors:
  - V1: anyone may ignore a signal when that pays.
  - V3: followers and self-deciders, half each on day 0, with imitation of a random neighbor.
- Beliefs:
  - Rotation uses last_same_phase.
  - RL at 200 people uses (b1): the person assumes neighbors repeat what they did on the last day this person got the same signal. If there is no such day, they assume neighbors follow.
- 200-person recommender ("repaired"): draw a profile from the learned lottery, then run best-response repair at today's π until it reaches a pure Nash equilibrium, then send it.
- Wording agreed with the professor: the lookahead is "the best recommender that sees only the number infected", never "the full-state optimum".

## Results (numbers as in Report 8 and the email)

- **Step 1.** Under V3, the follower share stays near 0.5 for the daily CE up to 0.5 v_dom (0.35 at 0.75) and falls to about 0.2 by day 14 under rotation. Day-14 CE − rotation is +0.28, +0.26, +0.26, +0.16.
- **Step 2** (settled by the professor). RL at v = 0.14 from node 4 is +0.75 exact on the full state. In the count model it is −0.17, under the bound of +0.09. On 10 people, RL approximates the daily CE.
- **Step 3, 10 people.** The daily CE beats rotation and no-rec at every v under V1 and V3. Under V3, CE − rotation grows: +7.0 → +11.7 from node 4, +10.4 → +14.7 from node 0. In the count model RL − CE is −0.05 to −0.11, and bound − CE is ≤ 0.08.
- **Step 3, 200 people, V1, repaired RL.** It beats no-rec and all rotations at every v (RL − no-rec: +420, +273, +164, +60). Follow is 0.84–0.89.
- **Step 3, 200 people, V3.** RL loses to rotation even/random at ≥ 0.5 v_dom; at 0.75 v_dom, even is ahead by 62 [47, 78].
- **Why follow is about 85%** (Report 8, "Why about 15% of signals are ignored"). Deviation is exactly 0 when the attend/stay threshold (a function of π) equals the one on the look-back day and all neighbors followed then. Deviations start when π crosses a threshold and spread through neighbors. On 10 people the threshold does not move for v ≤ 0.09 (follow 100%, 99% at 0.135). Only an exact CE under the lottery belief is guaranteed 100%.

## Exploration (removed from Report 8 on purpose; outside the professor's steps)

- Sticky repair (per-cell memory) gave a null result. The data `rl_community_{v1,v3}_sticky_b1_*` is kept.
- 14-day rollout REINFORCE gave no gain. Pilot data is in `reinforcement_learning/data/rollout_pilot/`; the 20-world run was stopped. The code (`rollout_training.py`, `run_rollout_pilot.py`) was deleted.
- Sending non-Nash lottery profiles cost about −50.
- Trivial tables (x% told A, then repaired) scored the same as the trained table within noise (+19 to +32, CI about ±50). The repair does the work, not the learning. This is the basis for the naming question.
- Le Minh's rule: exploration stays apart from step results. Plan before coding.

## Figures (the professor's five main figures)

The professor's rules: inside a figure, only axis labels, ticks, legends and panel letters. Everything else goes in captions. Scripts read saved data only and save to `figures/`. Le Minh has since moved PNGs by hand: drafts go to `figures/outline/`, old outline figures to `figures/sub_fig/`. The scripts still write to `figures/`.

| Fig | Script (`figures_code/`) | Content | Status |
|---|---|---|---|
| 1 | `fig1_model_diagram.py` | (a) day-0 CE profile at 0.5 v_dom (one attender per clique, probability 1); (b) rotation whole; (c) daily loop; (d) gain vs k at π = 0.1 | draft |
| 2 | `fig2_deviation_shares.py` | Report 5 deviation shares vs v/v*, whole vs even, daily switching, β = 0.085 archive, v* = 0.4564; asserts the 10 Report 5 points | draft; β question open (at β = 0.04, v* ≈ 0.02) |
| 3 | `fig3_follower_share_payoff.py` | (a) V3 follower share at 0 and 0.75 v_dom with bands (0.25 and 0.5 are within 0.021 of v = 0, asserted); (b) CE − rotation payoff vs v/v_dom by start | draft (not requested by the professor); PNG still in `figures/` |
| 4 | `fig4_ce_rl_bound.py` | (a) count model, exact: bound − CE and RL − CE; (b) network: RL − CE simulated with paired CI, plus exact full-state values | draft |
| 5 | — | 200-person comparison | not started; wait for the professor's answers |

Run commands:
- Figures 1, 3, 4: `PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/<script>`.
- Figure 2: `PYTHONPATH=.:network_sis .venv/bin/python figures_code/fig2_deviation_shares.py`. Adding `game` to the path breaks the `game.` import.

Draft captions are under "Draft captions" at the end of this file. They need to go into the figure document.

## Next steps

1. Make the figure document for the professor: Figures 1–4 with captions plus the β question. Le Minh pastes its link into or after the email.
2. Wait for the professor's reply, then draft Figure 5 (200 people: RL, rotations and no-rec, V1 and V3, by v/v_dom).
3. Optionally add a short figures section to Report 8 so the report matches what was sent.
4. Commit when Le Minh agrees. Many Round 8 files are untracked, among them `reports/report8-*.md`, `figures_code/fig{1,2,3,4}_*.py`, new `game/data` and `reinforcement_learning/data` files, and 720 `rl_community` files.
5. Delete the sticky or rollout_pilot data only if Le Minh asks.

## Working conventions (also in CLAUDE.md and memory)

- Chat is in Vietnamese. The repo (code, comments, reports, commits) is in English.
- Core code: skeleton with 1–2 `...` blanks plus hints, unless Le Minh says "fill luôn".
- Expected outputs are derived independently.
- Long runs: hand Le Minh one command with `caffeinate`, `xargs -P 10` and `tee`, plus the expected duration. Never run them myself.
- Never overwrite saved data. Ask before changing a definition, parameter or baseline. No commits without consent.

## Draft captions

**Figure 1. The model.** (a) Ten people in two five-person groups joined by one contact (the bridge), on day 0 with one infected person at the bridge. Each day a recommender privately tells each person to attend (A) or stay home (H). Shown: the daily correlated equilibrium (CE) at contact value v = 0.5 v_dom, which at the initial prevalence sends one attender to each group with probability 1. (b) The same day under fixed rotation, where one whole group attends. A contact is active, giving each end a benefit v and a chance of infection, only when both people attend. (c) The daily loop over 14 days. The recommendation depends only on today's prevalence; people choose whether to follow, then infection (β = 0.04 per active contact with an infected person) and recovery (γ = 0.2) give tomorrow's prevalence. (d) The gain from attending rather than staying home, c + kv − (L/γ)(1 − π)[1 − (1 − πβ)^k], against the number k of attending neighbors, at prevalence π = 0.1, home cost c = 0.05 and infection cost L = 10 per day. A person told to attend follows if the gain is at least zero at the attendance they expect; a person told to stay home follows if it is at most zero. At v ≥ v_dom = β(L/γ)π(1 − π), attending pays for every k, so no recommendation can keep anyone home.

**Figure 2. Fixed rotation asks people to act against their own interest, and more so as contacts become more valuable.** Two-hundred-person community network (8 communities of 25), fixed rotation switching daily, 20 networks × 50 runs, 84 days, β = 0.085, γ = 0.2, infection cost 10 per person-day, home cost 0.05. Whole: whole communities rotate. Even: each community is split in half. v* = 0.456 is the contact value at which whole and even give equal welfare. Schedules and epidemic paths are held fixed as v varies, so each curve counts unilateral incentives given everyone else's scheduled attendance. (a) Home days with at least one attending neighbor: share for whom attending pays. Home days with no attending neighbor always favor attending (c > 0); they are 31.5% of home days under whole and 1.1% under even. (b) Attendance days: share for whom staying home pays.

**Figure 3. Under imitation, people keep following the daily CE but abandon fixed rotation, and the CE's lead grows with v.** Ten-person network, V3: each person is a follower (does what the signal says) or a self-decider (best-responds to what neighbors did the previous day), half each on day 0, and each day a person copies a random neighbor's type if that neighbor earned more. 2,000 runs per initial case, 14 days; v_dom = 0.18 at the initial prevalence. (a) Share of followers at v = 0 (solid) and v = 0.75 v_dom (dashed), mean over 2,000 runs × 2 initial cases with 95% bootstrap bands. At 0.25 and 0.5 v_dom the paths stay within 0.02 of those at v = 0. The day-1 rise is a day-0 convention: self-deciders start from "everyone attended yesterday" and stay home. (b) Group payoff of the daily CE minus fixed rotation, paired by run, with 95% bootstrap intervals, from the bridge node (filled) and a within-group node (open).

**Figure 4. The daily CE is close to the best recommender that sees only the number infected, and RL matches it.** Ten-person network, 14 days, β = 0.04, γ = 0.2, infection cost 10 per person-day, home cost 0.05; v is a share of v_dom = 0.18, its value at the initial prevalence. RL is trained by policy gradient with an obedience tie-breaker (μ = 0.01) and is followed 100% of the time. (a) Count model (state = number infected, one initial case), exact: payoff of the bound (the best recommender that sees only the number infected) and of RL, minus the daily CE. RL stays below the daily CE (−0.05 to −0.11) and the bound is at most 0.08 above it. (b) On the network, from the bridge node (circles) and a within-group node (squares): RL minus the daily CE, simulated on 1,000 paired runs with 95% paired bootstrap intervals (filled), and the exact full-state value (open). On the network a rule that sees only the count can favor one initial case over another, so RL can sit slightly above the daily CE from one start and below it from the other.
