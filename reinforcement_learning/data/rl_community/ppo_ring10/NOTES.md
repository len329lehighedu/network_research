# Round 13, step 2f: the Round 12 D9 PPO on the 10 x 20 ring

Folder of the step 2 fork ('Step 2: test E3 on another net.'). Why: E3 failed on the ring by the fixed reading
(DECISIONS 'Step 2e RESULT'), which triggered D13-5; Le Minh chose to train PPO there ('Train PPO trên ring').
Setup and reading: DECISIONS 'Step 2f PPO on the ring' (fixed before the batch; Le Minh 'ok ngưỡng').

## Code
- Repo changes (2026-12-07): `community_rl.community_rewards(n_communities=None)` reads K from the ids (Le Minh's
  blank, line 225: `int(communities.max()) + 1`); `community_ppo --network` (`network_tag` adds `_ring10` before the
  `_p050_lag2` suffix; train / evaluate build the network's worlds; npz key `network`; off the default, val / eval rows
  get a `network` column; evaluate refuses runs trained on another network; an E1 start is refused off 8 x 25).
- Gates (scratch `gate2f/` of the step 2 fork, 18/18 PASS on the repo after Le Minh's fill, same on a filled scratch
  copy before): 8 x 25 reproduces the saved Round 12 D9 curve rows 0-2 (settings I and II, every column) and the
  saved eval rows of runs 0-1 (40 rows x 31 columns, same pick seed2 sampled); on the ring a fixed m1 network
  (2 inputs, greedy) = the ring rule_cases_m1 eval rows, 40/40 runs, settings I and II; ring smoke names, npz / val /
  eval network = ring10, 10 communities; guards; community rewards add up to the group payoff (1e-14), and on 8 x 25
  equal the old fixed-8 formula.
- `frozen/`: copies of the 12 repo modules community_ppo imports (13 files; sis_experiment twice, as in ring10/);
  PYTHONPATH = frozen/ ONLY; import check ALL FROZEN. SHA-256 in `frozen_sha256.txt`. The shared modules
  (network_communities, rl_recommender, run_community_rules, case_signal) have the same hashes as `ring10/frozen/`, so the
  PPO eval runs pair seed for seed with the ring rule files.

## Batch
- Learner: Round 12 D9 unchanged (setting C: hidden 32, neutral start, entropy 0, lam_GAE 0.8, lr 3e-3, batch 60 x 333,
  `--signal`, VALUE_SCALE 100), tag ent0b60sig -> ent0b60sig_ring10[_p050_lag2].
- `jobs_train.txt` (64): settings II then I, 0.75 v_dom cells first, seeds 0-3. `jobs_eval.txt` (16).
- Chain `run_chain_ppo_ring10.sh [P]` (default 11): train xargs, then evaluate xargs, under the caller's ONE caffeinate;
  refuses to start if any npz or eval file is already here. Dry run (python -> echo): 64 train + 16 evaluate command
  lines with the Round 12 flags; guards tested (npz / eval file -> exit 1; P 0 -> exit 2).
- Smoke timing (2026-12-07 12:18, 11 ring train jobs at once, 3 updates of batch 60): 16 s per update; validation
  scoring 0.3 s per run. So one job = 333 x 16 s + 1000 validation runs x 0.3 s = about 94 min at -P 11; 64 jobs = 6
  waves = about 9.4 h, plus about 10-15 min of evaluates: about 9.5-10 h in all.
- Launch (Le Minh, from the repo root):
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/ppo_ring10/run_chain_ppo_ring10.sh 11 > reinforcement_learning/data/rl_community/ppo_ring10/log_r13_ppo_ring10.txt 2>&1 &`
  Watcher (agent, background): `sh tools/watch_batch.sh ppo_ring10/run_chain_ppo_ring10.sh ppo_ring10/frozen/reinforcement_learning/community_ppo.py reinforcement_learning/data/rl_community/ppo_ring10/log_r13_ppo_ring10.txt`
- On the end: the log must end with "chain end ...: 64 npz, 16 eval files" and hold no Traceback; then
  `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_ring10/ppo_ring10_readings.py > reinforcement_learning/data/rl_community/ppo_ring10/readings_ppo_ring10.txt`

## Readings script
- `ppo_ring10_readings.py` (written 2026-12-07 before the batch). Gate in the script: 64 npz, 16 eval files, each 20 x 50
  runs, network ring10, the setting's detection, (world, run) keys = the rule files'.
- Gate of the pure parts (scratch `gate_ppo_ring_readings.py`, step 2 fork) on the SAVED Round 12 data: `d3_rows` with
  the D8 rules gives Round 12's PPO - best rule for all 13 cells quoted in DECISIONS 'Step 3 night RESULT' and match
  3/8 (I), 6/8 (II); PPO - m1 at 0.75 in setting II = readings_check_ii.txt; `map_shape` gives 2/32 (I) and 23/32 (II)
  threshold-rises networks and 0/64 rotating at O = 0 for N 0-3. ALL PASS.
- Amendment (DECISIONS 'Step 2f reading amendment', 2026-12-07, before any data): 'beats' = PPO - best rule CI above
  0 AND PPO - m1 mean above 0, so a PPO that only equals m1 cannot 'beat' a validation pick (E3 in setting II) that
  falls below m1 on eval; the strict count (PPO - m1 CI above 0 too) is printed for information only. Re-gate on
  Round 12 (13 checks, ALL PASS): amended beats at 0.75 = setting II lambda 0.025 / 0.05 / 0.1 (3), strict 0.
- Dry run before the batch: stops at the gate (0 npz, 0 eval files), as it should.

## Status
- READY, NOT LAUNCHED (Le Minh launches tonight, 2026-12-07, and tells the agent to arm the watcher).
- LAUNCHED 2026-12-07 15:21 by Le Minh at -P 11 (chain pid 55807 under caffeinate 55824); 11 train jobs at update 0
  by 15:23. Watcher armed by the explore 1 session. The uniform10 control batch (`../uniform10/`) waits for this
  chain's 'chain end' line, so expect it to start right after. Expected end about 01:00 on 2026-12-08.
- DONE 2026-12-07 22:51 (7.5 h): log ends 'chain end 2026-12-07 22:51: 64 npz, 16 eval files (expect 64 + 16)', no
  Traceback or Error line (checked by the explore 1 session). The uniform10 chain started at 22:51.

## Result (2026-12-08; DECISIONS 'Step 2f RESULT')
Readings `readings_ppo_ring10.txt` (run by the explore 1 session at Le Minh's question; gates pass).
- At 0.75 PPO beats the ring best rule in 0 of 8 cells (beats = CI above 0 and PPO - m1 mean above 0), so the fixed
  reading gives NOTHING BEYOND THE SIMPLE RULES ON THE RING. Strict count 0/8.
- Match (CI upper end >= 0): 6/8 in setting I and 7/8 in setting II (Round 12 on 8 x 25: 3/8, 6/8).
- PPO - m1 at 0.75 (lambda 0 / .025 / .05 / .1): setting I +92 / -61 / +51 / -66, setting II -52 / -49 / -90 / -29.
  Every CI covers 0, so PPO plays about like m1.
- At 0.50 PPO is below E1 in 3 cells and below m1 in 3 setting II cells: no pre-emption, as on 8 x 25.
- Map: the threshold rises with N in 0/32 networks in setting I and 10/32 in setting II (Round 12: 2/32, 23/32). No
  network rotates at O = 0.
- Separate check: the eval means in the chain log minus the ring m1 run means (`ring10/diagnostics_ring10.txt`, D3)
  match PPO - m1 within 1 in all 16 cells.

## CORRECTION 2026-12-08 (main session; DECISIONS 'Step 2f comparator CORRECTION')
- The 0 of 8 above is against the ring best rule WITH E3 (the fixed reading). Round 12's 3 of 8 on 8 x 25 was
  against the best rule WITHOUT E3, so the two counts are not comparable.
- `main_session_comparators.py` -> `main_session_comparators.txt` (saved data only): without E3 the ring gives 2 of 8
  (setting I lambda 0 and 0.05, where validation picked m2; PPO - m1 there +92 / +51, CIs cover 0); with E3, 8 x 25
  gives 0 of 8 (from Report 12 3c / 3e). The fixed reading stays 0 of 8.
