# STATE — current round (overwrite; keep it short)

Last updated: 2026-12-08 · **ROUND 13 CLOSED. The Round 13 email was sent by Le Minh on 2026-12-08. Waiting for the
professor's reply. Nothing is running.** The full run-by-run history of Rounds 12-13 (forks, gates, batches,
corrections) moved to [archive/state-through-round13-2026-12-08.md](archive/state-through-round13-2026-12-08.md).

Read at the start of every session (CLAUDE.md). Durable choices: [DECISIONS.md](DECISIONS.md) (Round 13 lines are under
"Round 13 setup"). Code layout and pitfalls: [CODE_MAP.md](CODE_MAP.md). How we work: [claude-research.md](claude-research.md).
Emails: the Google Doc log (CLAUDE.md).

## Next session starts here
1. **Ask Le Minh whether the professor has replied.** If yes: read the reply from the Google Doc log (CLAUDE.md
   procedure), give the three-part answer, write the request + plan below, stop for approval.
2. **What the professor has seen.** The sent Round 13 email is NOT yet in the Google Doc log (its last entry is his
   Round 13 request). Ask Le Minh to paste the sent text there. Until then, the closest copy is
   [emails/round13-draft.md](emails/round13-draft.md): Le Minh's draft as pasted before the last review, plus that
   review (unknown which fixes went in) and the Sheet slips the professor received.
3. **Open work on our side (no new data needed).** Ask before each:
   - **Commit.** Last commit `2010043` ("report 12", 2026-12-05). All of Round 13 is uncommitted: code (ring and
     uniform generators, `--network` options, `reinforcement_learning/e3_wait.py`, the PPO network option), data
     folders, Report 13, the synthesis, figures reorganized into `figures/roundNN/` (with `figures/sub_fig/` deleted),
     this cleanup. Le Minh decides when and how.
   - **Report 13 is not final.** Missing: "Main results" (placeholder comment under the requests), a "Limits" section
     (list in `reports/round13-synthesis.md`, "Report 13 outline", item 7), and the row in `reports/README.md`. A
     proposed step 2 tidy-up (one "what replicates" table, clearer section names) was offered, not answered.
   - **Sheet slips** in the Sheet the professor has (list in `emails/round13-draft.md`): lambda 0.025 shown as "25",
     one wrong value (386 for +368), the Step 4 tab missing the three-network table. Editing it changes a document the
     professor already has: ask Le Minh.
   - **Idle sessions** of Round 13 (archive only on Le Minh's yes): see "Sessions" below.

## The professor's Round 13 request and what we answered
His Round 12 reading: "a big step forward"; PPO's discovery of E3 is "the RL result the paper needs". Requests:
1. **Learner check** (group reward, entropy bonus, start at E1; leaves E1 -> objective, stays -> exploration).
   **Answer: objective.** With bonus 0.003, the group reward keeps pre-emption in 1 of 16 runs, the own reward in 7 of
   16; every pick is below E1 by 226-359 and plays about like m1. Why (Round 12 check without learning): one
   community's pre-emption is worth 4-9 per run to itself (signal/noise 0.016-0.035) and 83-91% goes to the other 7;
   with the group reward, the others' random actions blur each community's credit (our reading, not measured).
   Report 13 step 1; data `reinforcement_learning/data/rl_community/ppo_r13_step1/`.
2. **E3 on a second network** ("matters most"). Two 10 x 20 networks, same mean degree: ring (70% of outside links to
   the 2 neighbors) and uniform (control: every pair linked equally).
   **Answer: E3 does not replicate.** Interval above 0 in 1 of 8 cells at 0.75 v_dom on each (fixed test needed 5;
   8x25 had 7). By the control's fixed reading the cause is the number / size of communities, not locality. Still
   true on all three: the case-count rule (best m - pure Nash +644 to +2647, every interval above 0). Pre-emption (E1
   at 0.5 v_dom, true counts) pays on 8x25 and uniform (4 of 4 cells), not on the ring (1 of 4): locality shrinks it.
   PPO on the ring plays about like m1 and shows no new rule, so the RL claim narrows: PPO's candidate rule held on its
   own network only. Report 13 step 2; data `rl_community/ring10/`, `uniform10/`, `ppo_ring10/`.
3. **Discovery figure.** `figures/round13/fig_discovery.png`: (a) PPO map, setting II, 0.75 v_dom, lambda 0.1, with
   the E3 line O >= 1 + 0.5 N; (b) E3 - best earlier rule, 16 cells, 8x25 only (Le Minh: no 10x20 panels). Report 13
   step 3; caption in `figures/round13/README.md`.
4. **Why E3 waits.** One community with 1-2 cases rotates or waits on one day, all else equal (paired runs). On 8x25
   with true counts it saves 0.4-0.6 infected person-days over 14 days at low N, about 0 at high N, because about half
   its members already stay home (pure Nash reacts to the network-wide infected share). With detected counts: same
   direction, not significant. On the ring a high-N rotation still saves about 0.4 (waiting gives up protection); on
   the uniform network at 8x25's N it saves about 0 (does not explain E3's fail there). Report 13 step 4; data
   `rl_community/e3_why_v2/` (8x25), `rl_community/e3_why_net/` (10x20).

**The story in one line** (`reports/round13-synthesis.md`): recommending rotation by a community's own case count
sustains compliance on every network we tried; neighbor information helps only on some networks (pre-emption needs
well-mixed outside links, the raised bar needed the original network); RL found that network's refinement but
nothing general.

## Things the next round should know
- **Comparator trap (fixed in Report 13).** "PPO beats the best rule" on the ring was counted against the best rule
  WITH E3; Round 12's 3 of 8 on 8x25 was WITHOUT E3. Like for like: without E3 8x25 3 / ring 2, with E3 0 / 0.
  `ppo_ring10/main_session_comparators.py`; DECISIONS "Step 2f comparator CORRECTION". The email avoided the count.
- **Validation picks are noisy with 20 worlds.** On the ring the E3 pick beat m by +167 to +668 on validation and
  -254 to +347 on eval; gains under about 200 cannot be pinned down by a pick.
- **Not yet explained** (likely questions; each has a cheap check):
  - Q5 which network feature E3 needs (size 20 vs 25, number 10 vs 8, links per pair 4.4 vs 7.1): a fourth network,
    e.g. 8 x 20 or 10 x 25 uniform, one night of runs.
  - Q6 why locality removes pre-emption: step 4's toggle at O = 0 by N tercile, ring vs uniform.
  - Q3 why step 4's mechanism shows only with true counts (setting II's "high N" is low in true terms).
  - Why E3 fails on the uniform network (step 4 does not explain it).
  - Credit assignment under the group reward: measurable by re-running the deviation check with the others
    sampling (about 30 min); a difference reward was not run.
  - In the middle N tercile on 8x25 an extra rotation raises the others' infections (3 of 4 cells).
  - PPO was not run on the uniform network.

## Where things are
| What | Where |
|---|---|
| Report 13 (draft, steps 1-4 written) | `reports/report13-learner-check-new-networks-and-why-e3-waits.md` |
| Round 13 synthesis (story, findings F1-F5, questions, decisions D-a..D-f, outline) | `reports/round13-synthesis.md` |
| Email draft + review + Sheet slips | `emails/round13-draft.md` |
| Report 13 Sheet (sent) | ID `1q1xZtPGmilPaIDDNeFyWE8sxbseTjiWHQv_A0nZSin8`, tabs Step 1 / Step 2 / Step 4 |
| Report 12 Sheet | ID `1iuewysBGcmzz6FHRcu5N9Bz95TsUKYczxCdz8t5tK5g` |
| Figures and captions | `figures/round13/README.md`; rules in `figures/README.md` |
| Re-checks with separate code (one per batch; output `.txt` next to each) | `verify_main_session.py` in `rl_community/` folders `ppo_r13_step1`, `ring10`, `uniform10`, `ppo_ring10`, `e3_why_v2`, `e3_why_net` |
| Each batch's run log, gates and fixed reading | `NOTES.md` in each data folder; DECISIONS "Round 13 setup" |

## Model and networks now in the code
- Unchanged model: 120 days, beta 0.04, gamma 0.2, L_day 10, c 0.05, eps 0.01, v = 0.5 / 0.75 v_dom, lambda in
  {0, 0.025, 0.05, 0.1}; settings I (true counts) and II (half detected, 2 days late); validation 20 worlds x 25 runs,
  eval 20 worlds x 50 runs, world bootstrap.
- Networks (`--network`): `default` = 8 x 25 (7.1 edges per community pair); `ring10` = 10 x 20, decay 0.3 per ring
  step; `uniform10` = 10 x 20, decay 1.0 (4.4 per pair). World i of every network shares seeds and initial cases.
- Rules: m (O >= m), E1 (O >= m or N >= n*, n* grid per network), E2 (trend), E3 (O >= m + c N, 15 rules).
- Budgets seen: rules batch per network about 7-7.5 h at -P 11; PPO, 16 cells, about 7.5 h at -P 11; step 4 toggle
  about 25 min per network at -P 4.

## Sessions of Round 13 (idle; read with `tools/session_digest.py "<title>" --answers 1500`)
- `12/06`: main session (ea22478e): plan, re-checks, synthesis, Report 13, email review, this cleanup.
- `Step 1: add entropy for PPO` (cd0d63d4), `Step 2: test E3 on another net.` (4f149636), `Step 3 + Step 4`
  (506e0780, also ran D-b), `explore 1` (686364df, uniform network and the PPO-on-ring readings).

## Carried over from earlier rounds
- Candidate next steps never proposed: a cap on rotating communities per day; a per-Follower bonus at the end; an
  eps grid.
- Report 10 still has the stale heading "Code changes this round (uncommitted)".
- The Round 9 kappa = 2 exploration (+40 [27, 54] at 0.75) was never shown to the professor.
- Unknown whether the GitHub repo is public; if so, STATE.md and DECISIONS.md are visible (`.gitignore` no longer
  lists them; that change is uncommitted).
