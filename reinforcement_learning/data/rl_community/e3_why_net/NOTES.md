# Q2 / D-b: step 4's toggle on the 10x20 networks (Round 13, 2026-12-08)

DECISIONS 'Q2 / D-b' (fixed before the run). Le Minh approved the direction 2026-12-08 ('oke theo như đề xuất ở main
chat, chúng ta hãy thử với direction này'); D-b of `reports/round13-synthesis.md`.

## Question
Why does waiting stop paying on 10x20? E3 beats the best earlier rule on 8x25 but not on ring10 (step 2e) or
uniform10 (explore 1). On 8x25 with true counts a rotation at high N saves about 0 infections in the community over
14 days (`../e3_why_v2/`). If on 10x20 it still saves infections at high N, waiting there gives up real protection.

## Design
- 'Step 4 STANDARD METHOD' unchanged (`../e3_why_v2/e3_why_v2.py`: sampling, effect_row, day_hazard used as is):
  toggle at O = 1-2 days drawn by u < 0.08 (past-only), rotate - wait, E3 everywhere else and afterwards.
- Networks ring10 and uniform10 (10 x 20), 0.75 v_dom, settings I, II x lambda 0.1, 0, validation worlds 0-19 x 25 runs.
- Base = each network's own E3 validation pick (check K1 recomputes it from the saved rows):
  ring10 I (0.5, 1.50) / (0.5, 1.25), II (0.5, 1.00) / (0.5, 1.00); uniform10 I (0.5, 1.25) / (1, 1.25),
  II (0.5, 0.75) / (0.5, 0.50) (lambda 0.1 / 0).
- N terciles per network and cell from its own states (`ring10/n_cut_points.csv`, `uniform10/n_cut_points.csv`),
  written before any forced run.
- Readings: R1 low - high of k's 14-day saving; R2 (the Q2 reading) k's 14-day saving at high N, CI above 0 ->
  'at high N a rotation still protects k'. Secondary: matched N (N above 8x25's high cut point), 10x20 - 8x25
  paired by world.

## Code and gates
- `e3_why_net.py` (Claude): run_job with a network option; outputs in `ring10/`, `uniform10/`.
- `checks` 2026-12-08, all PASS: K1 picks = validation picks recomputed from the saved rows (3 networks x 4 cells);
  K2 network 8x25 reproduces e3_why_v2's states and effects rows (49 rows, every column); K3 10x20 worlds (10
  communities of 20, symmetric 0/1 adjacency) and drawn states valid; K4 day_hazard = mean of 3,000 sis_step draws on
  a ring10 morning (k 0.9425 vs 0.9310 +- 0.0168); K5 forcing E3's own action on 10x20 reproduces the base run.
- Every job: base runs = the network's saved E3 rows; forced runs change only (d, k) up to day d; first row = intervene.
- Readings gate: `readings_net.py` with every network pointed at `../e3_why_v2/` reproduces readings_e3_why_v2.txt
  (R1, R2 equal; 10x20 - 8x25 differences 0).
- Smoke (3 runs, world 3, setting I lambda 0.1): states 0.5 s, effects 9.7 s on both networks (0.17 s per forced run).

## Run
- Launched 2026-12-08 10:07 at -P 4 under one caffeinate:
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why_net/run_chain_e3_why_net.sh 4 >> .../e3_why_net/log_e3_why_net.txt 2>&1 &`
- Watcher: `sh tools/watch_batch.sh run_chain_e3_why_net.sh e3_why_net.py .../log_e3_why_net.txt 300 3`.
- Readings: `readings_net.py` -> `readings_e3_why_net.txt`.

## Result
Q2 / D-b RESULT (`rl_community/e3_why_net/readings_e3_why_net.txt`; batch 2026-12-08 10:07-10:58, 160 + 160 files, every gate PASS, hashes unchanged). R2 (k's 14-day saving at HIGH N), setting I lambda 0.1 / 0: 8x25 +0.06 [-0.09, +0.19] / -0.05 [-0.27, +0.16]; ring10 +0.39 [+0.20, +0.59] / +0.37 [+0.16, +0.56] (2 of 2 -> on the ring waiting gives up real protection); uniform10 +0.09 [-0.07, +0.26] / +0.31 [+0.11, +0.52] (1 of 2, partial). Setting II: above 0 on every network (8x25 too), so it does not separate them. Matched N (N above 8x25's high cut point), setting I: ring10 +0.36 / +0.38 (above 0), uniform10 +0.02 / +0.13 (cover 0), so uniform10 at 8x25's N behaves like 8x25 and the high-N benefit does not explain its fail. Ring10 - 8x25 at high N (paired by world): k saving +0.33 [+0.15, +0.52] / +0.42 [+0.11, +0.75], exact day-d saving +0.041 / +0.050 (3-4x), contacts cut +7 / +8. R1 (low - high): 8x25 2/4, ring10 1/4, uniform10 2/4 (setting I only). Post-hoc diagnostic (`diag_wait_arm.py` -> `diag_wait_arm.txt`, not part of the fixed reading): at high-N states where E3 waits, k's attendance on day d in the wait arm is 0.54-0.56 on 8x25, 0.55-0.57 on uniform10, 0.70-0.74 on ring10; network-wide infected share 0.045-0.046 vs 0.039-0.041 on the ring. Reading: on the ring high N means a local outbreak while the rest of the network is quieter, so k's members still go out when k waits and a rotation removes real contacts and infections. · Read by Claude; Le Minh to judge.
