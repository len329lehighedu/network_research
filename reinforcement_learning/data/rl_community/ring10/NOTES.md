# Round 13, step 2: E3 on a second network (10 x 20 ring)

Folder of the step 2 fork ('Step 2: test E3 on another net.'). Decisions: DECISIONS.md 'Round 13 setup' D13-3, D13-4,
D13-5, 'D13-3 decay fixed', 'D13-4 ring n_star grid', 'Step 2e reading'.

## Network
`network_sis/network_communities.py`: `make_ring_community_network` (10 communities x 20 people on a ring; inside
p = 6/19; between communities d ring steps apart p(d) = p1 * 0.3^(d-1), p1 = 0.0352, mean between degree 2) and
`build_community_world(seq, network="ring10")` (same 9 streams in the same roles as 8 x 25). Checks (scratch, step 2
fork): check_ring_2a.py ALL PASS, check_ring_2b.py 36 PASS (8 x 25 worlds = git HEAD code).

## Step 2d: E1 n_star grid on the ring (2026-12-06 18:0x)
`PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e1_neighbor_quantiles.py --network ring10 --setting I`
(and `--setting II`), run in parallel, 53-54 s each; log `log_r13_e1_neighbor_ring10.txt`; data
`e1_neighbor_signal_ring10_set{I,II}.npz` (own, neighbor: 320 runs x 120 days x 10 communities).
Gate (`--network default`, scratch outputs): the D8 grid 1.44 / 2.20 / 2.64 / 3.48 (I) and 0.80 / 1.28 / 1.56 / 2.20 (II)
on 307,200 community-days. Ring result: I 0.80 / 1.85 / 2.65 / 4.30 (81% case-free), II 0.50 / 1.20 / 1.70 / 2.80 (86%);
every value is a data value (a multiple of 1/20). Typed into `rl_recommender.RULE_E1_NEIGHBOR_BY_NETWORK['ring10']`.

## Step 2e: the rule batch
- Code: `frozen/` = copies of every repo module the runner imports (11 files, found by import + sys.modules), PYTHONPATH =
  `frozen/` ONLY; import check ALL FROZEN. Copies byte-identical to the working tree of 2026-12-06 ~18:05 (HEAD 2010043 +
  uncommitted Round 13 edits to network_communities.py, rl_recommender.py, run_community_rules.py). SHA-256 in
  `frozen_sha256.txt`. Why frozen: other Round 13 forks may edit shared modules while this runs.
- Checks on that code: gate_2c (20 PASS: the runner reproduces saved 8 x 25 rows, every column, for the step 2, signal I,
  signal II and E3 II files, and the e3_diag setting I rows; ring files, pairing, guards); case_signal.py 28 PASS.
- Jobs: `jobs_validation.txt` (640), `jobs_eval.txt` (640): 8 cells (v 0.0475 / 0.07125 x lambda 0 / 0.025 / 0.05 / 0.1,
  epsilon 0.01) x 20 worlds x settings I, II x {--signal-rules, --e3-rules}, all with --network ring10.
- Smoke at -P 4 (scratch, --runs 6): signal jobs about 6 s per run, E3 jobs about 3.8 s per run -> validation about
  5.4 h, eval about 10.9 h at -P 4 (about 16 h in all).
- Chain: `run_chain_ring10.sh now|after [P]` (now: validation at once, wait for step 1's "chain end", then eval; after:
  wait first; P = parallel jobs, default 4, 1-14). It waits on any `ppo_r13_step1/log_r13_step1_p*.txt` (step 1 runs
  `run_chain_p11.sh`, log `_p11`; the killed -P 4 start's `log_r13_step1.txt` has no "chain end"). Launch from the repo root:
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/ring10/run_chain_ring10.sh <mode> [P] > reinforcement_learning/data/rl_community/ring10/log_r13_ring10.txt 2>&1 &`
  Watcher: `sh tools/watch_batch.sh run_chain_ring10.sh ring10/frozen/reinforcement_learning/run_community_rules.py reinforcement_learning/data/rl_community/ring10/log_r13_ring10.txt`
- Output: `community_rules_ring10_{validation,eval}_v..._lam..._eps010_wNN_d120{_signal,_p050_lag2_signal,_e3,_p050_lag2_e3}.csv`
  (column network = ring10).
- Status: DONE. Chain end 2026-12-07 11:37: 640 validation, 640 eval files, 1280 job lines, no Traceback; watcher exit 0 at 11:39.
  Validation 03:53-06:26 (2.5 h), eval 06:26-11:37 (5.2 h) at -P 11. History: LAUNCHED by Le Minh 2026-12-07 00:15 (mode `after`, -P 11; pids sh 23383, caffeinate 23414), WAITING for
  step 1's chain end. Log `log_r13_ring10.txt`. Watcher armed 00:18 (background task of the step 2 fork session,
  every 600 s; exit 0 = chain gone, 1 = stall, 2 = not running); keep-awake requested from the app (session_idle).
  On the end: the log must end with "chain end ...: 640 validation, 640 eval files" and hold no Traceback.
- Choice (2026-12-07 00:1x): mode `after`, -P 11 (above the -P 4 night cap, OK'd by Le
  Minh; step 1 runs at -P 11 until about 03:55, so the two never overlap). Le Minh launches, then tells the agent, who arms
  the watcher. Expected: start about 03:55; about 65 CPU-hours x 1.2 (slow-down at -P 11, Round 12: 70 vs 58 min per job)
  / 11 = about 7 h (validation about 2.4 h, eval about 4.8 h), so chain end about 11:00 on 2026-12-07.
- Chain test (2026-12-07 00:12, scratch copy with scratch paths, sleep 2 instead of 60, 4 + 2 E3 jobs with --runs 1):
  bad P ('abc', 0, 15, -2) and bad mode -> exit 2; empty P -> default 4; with mode `after 11` it kept waiting while only
  `log_r13_step1.txt` held "chain end", released within seconds of a "chain end" in `log_r13_step1_p11.txt`, ran
  `xargs -P 11`, then validation -> eval, and printed "chain end ...: 4 validation, 2 eval files".

## Step 2e readings
- Script `ring10_readings.py` (written 2026-12-07 during the eval batch, before any eval reading; reading = DECISIONS
  'Step 2e reading' + 'Step 2e threshold confirmed'). Gate in the script: G1 20 worlds x 25 / 50 runs per rule and
  network = ring10; G2 never / m1 / m2 of _e3 = _signal rows (36,000 per setting); G3 rule_never = random_ne
  (12,000 per setting); it reads nothing unless all pass.
- Gate of the reading itself (scratch `gate_ring_readings.py`, step 2 fork): `read_setting` / `counts` /
  `replication` on the SAVED 8 x 25 Round 12 data give the saved e3_diag tables cell for cell (old best, E3 pick,
  new best, new - old, E3 - m1, E3 - old: 0 of 16 rows differ), counts 3/1/4 (I) and 4/3/1 (II), replication
  'holds' 7 above / 0 below; threshold edges on fake cells 6/6. ALL PASS.
- Dry run 2026-12-07 09:58 on the partial data (validation 640/640, eval 363/640): G2 0 of 18,450 / 12,000 pairing
  rows differ, G3 0 of 12,000 / 12,000; gate stopped as it should (eval cells incomplete).
- Validation done 06:26 (03:53 -> 06:26 = 2.5 h at -P 11, estimate 2.4 h). Eval: all 320 signal jobs done by 09:58,
  E3 jobs running; expected end about 11:30.
- On the chain end: `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ring10/ring10_readings.py > reinforcement_learning/data/rl_community/ring10/readings_ring10.txt`
- RESULT 2026-12-07 (`readings_ring10.txt`): gate G1 8/8, G2 0 of 36,000, G3 0 of 12,000 per setting. E3 pick - old best
  CI above / covering / below 0: I 1/5/2, II 0/7/1 (8 x 25: 3/1/4, 4/3/1). 0.75 v_dom: above 0 in 1 of 8, below 0 in
  none -> E3 FAILS on the ring (fixed reading). DECISIONS 'Step 2e RESULT'.
- Diagnostics (after the reading, not part of it): `ring10_diagnostics.py` -> `diagnostics_ring10.txt` (identical to the
  scratch runs ring_diag.py / ring_diag2.py). Validation -> eval drop of E3 - m1 is family-wide (worlds, not the pick);
  setting II: no E3 rule beats m1 on eval at 0.75 even chosen on eval; m1 rotates less and earns more on the ring at the
  same epidemic size under never.

