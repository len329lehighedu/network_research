# STATE — current round (overwrite; keep ~60 lines)

Last updated: 2026-11-30 (Round 11 email sent) · Round 11 closed, WAITING for Wayne's reply · last commit `5af68c0` · uncommitted: see the last checklist item.
Read at the start of every session. Durable choices are in [DECISIONS.md](DECISIONS.md); code layout and pitfalls in [CODE_MAP.md](CODE_MAP.md); emails in the Google Doc log (see CLAUDE.md).

## Next session starts here
- Nothing is running. Round 11 is done and its email was sent on 2026-11-30 (Le Minh pasted it into the Google Doc log).
- When Le Minh says Wayne replied:
  1. Read his email (`read_doc` on the log, then `tools/comm_log_text.py <file> --last 1`).
  2. Move Round 11 into a short "Previous round" note.
  3. Replace "Wayne's latest request" with his new requests and write a new step checklist (Round 12).
  4. Only then start work.
- The log is the source of truth for what Wayne saw. `emails/round11-draft.md` is Claude's draft; Le Minh rewrote it before sending.

## Wayne's latest request (Round 11, reply to the Round 10 email), all answered
- Give Followers value through the dynamics, not a bonus: random outside introductions over a longer horizon (e.g. 120 days); under V3 a small daily chance of a random type switch. A per-Follower bonus is only a robustness check.
- Simple rules first, tuned on validation runs: always rotate, pure Nash, rotate the first T days, rotate a community while it has >= m cases. "If no single rule is best across v and introduction rates, RL likely has room."
- Per-community RL: each community, each day, rotation or pure Nash from its infected count and recent follow rate. Must beat the best tuned rule on held-out runs, paired intervals over worlds.
- Two figures: (a) cumulative payoff + Follower share over time for RL, best rule, always rotate, pure Nash, waves visible; (b) policy map of when RL rotates vs case count and follow rate.

## What the sent Round 11 email contains (so follow-up questions can be answered)
- In it:
  - the setup (lambda, eps, 8 cells, the validation/eval split);
  - the step 2 table plus bullets, ending "best single rule is m1, RL will have less room";
  - the RL table, with one sentence on what the RL sees and "in the main run, the table starts as the m1 rule";
  - the start-check table (RL - m2 for starts m1 / m2 / neutral), numbers only;
  - the two figures, attached and added to the figures draft with captions (the policy map is Figure 8 there).
  - It asks no questions; it ends with "let me know ... what are the next steps".
- Only in Report 11, not in the email:
  - step 2b;
  - how the RL is trained;
  - the reading of the start check (from m2 it stays at m2, 990/1000 runs identical at lambda .1; from neutral only the rough shape);
  - the noise explanation (run SD 2000-4000 vs m1/m2 gap ~200);
  - the perfect-surveillance caveat.
- Known slips in the sent RL table:
  - lambda is written "25" instead of 0.025 in two rows (0.5 and 0.75);
  - positive values lack "+".
  - If Wayne is confused by them, correct them in the next email.

## Checklist (Round 11)
- [x] Step 1: outside introductions (lambda) + type flips (eps) in `game/multiday_game.py` and `compare_world_once`; lambda = eps = 0 reproduces the saved d42 rows.
- [x] Step 2: simple rules, 320 files `community_rules_{validation,eval}_*_d120.csv`; `summarize_community_rules.py`.
- [x] Step 2b (our extension): follow-dependent m, hysteresis, exposure; 320 files `*_d120_extra.csv`; `--extra`.
- [x] Step 3: `reinforcement_learning/community_rl.py`, 32 train runs + 8 eval files, log `rl_community/log_round11_community_rl_p4.txt`; `--rl`.
- [x] Step 3 start check: `--init m2|neutral` at 0.75 v_dom, lambda 0 / .025 / .1; 24 train runs + 6 eval files `*_init{m2,neutral}*`, log `rl_community/log_round11_community_rl_init.txt`; `--rl-init`.
- [x] Step 4 figures (0.5 v_dom, lambda 0.05; the policy map also at 0.75): `figures_code/fig_community_rl_paths.py`, `fig_community_rl_policy.py` (visits from `community_rl_visits.py`); plotted numbers in `figures/fig_community_rl_*_log.txt`.
- [x] Report 11 complete + row in `reports/README.md`. Email sent 2026-11-30.
- [ ] Le Minh commits Round 11. Uncommitted:
  - `community_rl.py` (`--init`) and `summarize_community_rules.py` (`--rl-init`);
  - the start-check data and log in `reinforcement_learning/data/rl_community/`;
  - Report 11 (sections after Step 2) and `reports/README.md`;
  - `STATE.md`, `CODE_MAP.md`, `emails/round11-draft.md`;
  - `.gitignore`: it no longer lists `CODE_MAP.md` / `DECISIONS.md` / `STATE.md`. They are already tracked, so nothing changes in practice, but they ARE pushed (see the open item on whether the repo is public).

## Round 11 results (details and commands in Report 11)
Setting: V3, 200 people, 120 days, beta 0.04, gamma 0.2, L_day 10, c 0.05, eps 0.01, v = 0.5 / 0.75 v_dom, lambda in {0, 0.025, 0.05, 0.1}. Eval = 20 worlds x 50 paired runs, world-bootstrap CIs; every choice made on validation (20 training worlds x 25 runs).
- Step 2: "rotate a community while it has >= m cases" wins every cell, +1144..+2417 over pure Nash, 20/20 worlds. Both fewer infections and more contacts. m1 best in 5 cells, m2 in 3 (0.75 at lambda 0 / .025 / .1). m1 as the single rule costs -9 / +231 / +174 there. Always rotate fades with lambda (2-4% Followers left); best T is erratic.
- Step 2b: no richer rule beats m1/m2 on eval; validation leads of +16..+188 vanished (winner's curse).
- Step 3: RL ties the best rule in 7 cells and is 235 behind at 0.75 / lambda .1. It started at m1 and stayed there (unlike m1 on <= 1.8% of community-days), so it plays m1 where m2 is best.
- Start check (RL - m2): start m2 +9 / +39 / +9 (stays at m2); start neutral -78 / -274 / -364 (rough shape, with holes). The RL ends near its start; no start beats the best rule.
- Policy map: the follow rate barely changes the RL's decision.
- Story so far: pure Nash keeps trust but never asks for sacrifice; rotation asks but spends Followers; the case-count rule asks only where cases are. RL within the same information finds nothing better.

## Candidate next steps (prepared, not yet proposed to Wayne)
- Realistic surveillance: counts that arrive a few days late or miss cases. The case-count rule assumes exact same-day counts; an RL reading the follow rate may matter more there.
- Robustness: per-Follower bonus at the end (Wayne's suggestion), eps grid.

## Open items
- Report 10 still has the stale heading "Code changes this round (uncommitted)".
- The Round 9 kappa = 2 exploration (+40 [27, 54] at 0.75) has never been shown to Wayne.
- Unknown whether the GitHub repo is public; if it is, STATE.md and DECISIONS.md are visible to Wayne.
