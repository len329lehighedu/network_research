# Step 4, standard method (Round 13, 2026-12-07)

DECISIONS 'Step 4 STANDARD METHOD' (fixed before the run). This folder REPLACES the step 4 numbers of
`../e3_why/` (whose sampling selected on the base run's future, `../e3_why_mech/NOTES.md` CORRECTION).

## Question
The professor's request 4: "show how much one rotation lowers the community's later infections at low and at
high neighbor pressure" (why E3 waits).

## Design
- Target: over every (run, day d, community k) whose planner signal shows O = 1 or 2 on days 0..106 of the base E3
  run, the effect of k rotating on day d vs waiting (E3 everywhere else and afterwards), rotate - wait, same seed.
  Each such day counts once: the average over the states E3 actually meets.
- Past-only sampling: per run a uniform matrix u (120 x 8) from `SeedSequence(seed).spawn(14)[13]`, drawn before
  the run is read; (d, k) is drawn iff it is a candidate and u[d, k] < 0.08. Whether (d, k) is drawn depends on
  morning d only (check B2; step 4's sampler fails the same check in 21 of 22 trials). No weights needed.
- 4 cells (0.75 v_dom x settings I, II x lambda 0.1, 0), each cell's E3 validation pick, validation worlds 0-19 x 25
  runs. N terciles from this folder's states before any forced run (`e3_wait.cut_points`).
- Primary: k's infected person-days saved on mornings d+1..d+14, low - high N, world-paired 95% CI above 0 ->
  'the benefit falls with N'. Beside it: E3's wait share, the exact day-d saving, k's contacts and Followers lost,
  the others' 14-day saving, the 14-day group payoff; secondary: k's saving and the group payoff to day 120.

## Code and gates
- `e3_why_v2.py` (written by Claude; imports Le Minh's `e3_wait.play`, `arm_outcomes`, `intervene`, `cut_points`).
- `checks` (2026-12-07 12:50, all PASS): B1 hand example; B2 past-only (step 4's sampler changed its past draws
  in 21 of 22 cut days, the new one in none); B3 rate 0.0809 vs 0.08 +- 0.0028; H1 day_hazard by hand
  (0.0784 / 0.04 / 0); H2 day_hazard = mean of 3,000 sis_step draws (k 0.1184 vs 0.1243 +- 0.0062).
- In every job: base runs = Round 12's saved E3 rows; each forced run changes only (d, k) up to day d and leaves
  mornings 0..d equal; the first state of each effects job = `intervene`'s row; effects states = states file.
- Smoke (3 runs, world 3, setting I lambda 0.1): 60 states of 833 candidates; effects 10.4 s (0.16 s per forced run).

## Run
- Launched 2026-12-07 12:53 at -P 4 under one caffeinate:
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_v2/run_chain_e3_why_v2.sh 4 >> .../e3_why_v2/log_e3_why_v2.txt 2>&1 &`
- Watcher: `sh tools/watch_batch.sh run_chain_e3_why_v2.sh e3_why_v2.py .../log_e3_why_v2.txt 300 3`
  (a first watcher on `e3_why_v2/jobs.txt` exited 2 at once: the jobs file is xargs' stdin, not on any command line).
- Readings: `readings_v2.py` -> `readings_e3_why_v2.txt`.

## Result
Step 4 STANDARD METHOD RESULT (`rl_community/e3_why_v2/readings_e3_why_v2.txt`; batch 12:53-13:19, 80 + 80 files, every gate PASS, hashes unchanged). Primary (k's 14-day saving, low - high N, world-paired): holds in 2 of 4 cells, both with true counts: setting I lambda 0.1 +0.37 [+0.14, +0.61], lambda 0 +0.67 [+0.30, +1.06]; not with detected counts: setting II lambda 0.1 +0.18 [-0.05, +0.42], lambda 0 +0.15 [-0.11, +0.42]. Setting I: low N +0.43 / +0.62 -> high N +0.06 / -0.05 (about 0); setting II: low +0.50 / +0.47 -> high +0.32 / +0.32 (still above 0). Exact day-d saving falls with N in 4/4 (low - high CI above 0: +0.085, +0.074, +0.043, +0.033). Contacts lost by k in 14 days, setting I: low 22 / 17 -> high 7 / 7, so at high N the 'wait' arm already keeps k's members home and the rotation adds little. Day 120 (secondary): all 4 CIs cover 0. Agrees in direction with step 4's IPW reanalysis (+0.59, +0.62, +0.47, +0.27); this run replaces the step 4 numbers. · Read by Claude; Le Minh to judge.
