# Round 13, explore 1: the control network uniform10 (why does E3 fail on the ring?)

Session 'explore 1' (started by the main session 2026-12-07; Le Minh approved the control run: 'đồng ý chạy mạng
đối chứng xem nguyên nhân E3 yếu ở mạng vòng'). Decisions: DECISIONS.md 'Explore 1 control network', 'Explore 1
n_star grid', 'Explore 1 reading' (all 2026-12-07, before any uniform10 payoff was read).

## Why this network
The ring (`ring10`) differs from the 8 x 25 default in two ways at once: (a) 10 communities of 20 instead of 8 of 25,
(b) local outside links (decay 0.3: the two ring neighbors carry about 70% of a community's outside links) instead of
links to every community. `uniform10` keeps (a) and removes (b): the ring generator with decay 1.0, so every pair of
communities gets the same outside-link probability.

| network | communities | inside p | outside p per pair of people | edges per community pair |
|---|---|---|---|---|
| 8 x 25 (`default`) | 8 x 25 | 0.25 | 2/175 | 7.1 (all pairs) |
| ring (`ring10`) | 10 x 20 | 6/19 | 0.0352 x 0.3^(d-1) | 14.1 / 4.2 / 1.3 / 0.38 / 0.11 at ring distance 1-5 |
| control (`uniform10`) | 10 x 20 | 6/19 | 1/90 | 4.4 (all pairs) |

Every person has about 6 inside and 2 outside contacts on all three. Same draw order as the ring: a uniform10 world and
the ring10 world of the same seed share the initial infected, the three splits, the run streams and EVERY inside edge;
only the outside edges (and the matched controls) differ.

## Code (2026-12-07, plumbing, no core blank)
- `network_sis/network_communities.py`: `UNIFORM_DECAY = 1.0`, `make_uniform_community_network(seed)` (=
  `make_ring_community_network(seed, decay=1.0)`), `NETWORKS['uniform10']`.
- `reinforcement_learning/rl_recommender.py`: `RULE_NETWORK_COMMUNITIES['uniform10'] = 10`,
  `RULE_E1_NEIGHBOR_BY_NETWORK['uniform10']` (the n_star grid below); docstring of `compare_world_once`.
- `reinforcement_learning/run_community_rules.py`: docstrings and `--network` help only (choices come from NETWORKS).
- Only lines were added (diff against `ring10/frozen/`: no old code line changed).

## Gates (2026-12-07, ALL PASS; scripts and outputs in `gates/`)
- `gate_u10_worlds.py` (4 s): 8 x 25 and ring10 worlds built by the edited module = the `ring10/frozen/` module on all
  40 worlds (20 validation + 20 eval: graph, community ids, initial, splits, matched controls, run sequence).
  uniform10: probabilities 6/19 and 1/90 at all 5 ring distances (exactly equal); 200 graphs: 60.04 inside edges per
  community (hand 60), 200.6 outside edges (hand 200), 4.40 / 4.54 / 4.47 / 4.42 / 4.44 per pair at ring distance
  1-5 (hand 4.44), 45 pair means chi2 51.5 on 45 df (equal probabilities); inside edges = the ring's for 40 seeds,
  outside edges nested as the probabilities say; uniform10 world = ring10 world except outside edges / controls.
- `gate_u10_rows.sh` + `gate_u10_rows_check.py` (35 s, -P 4): the edited runner reproduces saved rows, every column,
  runs 0-1: 8 x 25 step 2 rules (Round 11 file; the Round 12 detection columns are at their defaults), signal I,
  signal II, E3 II eval, e3_diag E3 I eval; ring10 signal I validation, signal II eval, E3 I eval, E3 II validation.
  uniform10: file names `community_rules_uniform10_...`, column network = uniform10, rule_always rotates 10
  communities, 18 rule rows per E3 run, never = random_ne, never / m1 / m2 equal across the plain and E3 files,
  setting II m1 differs from setting I m1, rows differ from the ring rows of the same seed; E1 refused before the
  grid existed; a uniform10 world under the 8 x 25 label refused.
- `case_signal.py` 28 PASS on the edited code.

## n_star pre-pass (2026-12-07 13:46, 53-54 s per setting, run in parallel)
`PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e1_neighbor_quantiles.py --network uniform10 --setting I`
(and `--setting II`); log `log_r13_e1_neighbor_uniform10.txt`; data `e1_neighbor_signal_uniform10_set{I,II}.npz`.
Result: setting I 1.10 / 1.75 / 2.15 / 2.85 (81% case-free), setting II 0.60 / 1.00 / 1.20 / 1.70 (87%); data values
(multiples of 1/20), recomputed from the npz by separate code. N = 0 on 41% / 42% of case-free community-days (8 x 25
40% / 38%, ring 48% / 50%): N is spread like on 8 x 25, as designed. Typed into
`RULE_E1_NEIGHBOR_BY_NETWORK['uniform10']` (checked equal to the saved grid).

## The batch
- Code: `frozen/` = byte copies of the 11 repo modules the runner imports (same layout as `ring10/frozen/`), PYTHONPATH
  = `frozen/` ONLY; import check ALL FROZEN. SHA-256 in `frozen_sha256.txt`: case_signal, game modules and
  sis_experiment equal `ring10/frozen/`; network_communities, rl_recommender, run_community_rules differ only by the
  added uniform10 lines. Git HEAD 2010043 + uncommitted Round 13 edits. The frozen runner gives the same rows as the
  gated repo runner (23 rows x 32 columns, 0 differ).
- Jobs: `jobs_validation.txt` (640), `jobs_eval.txt` (640) = the ring10 jobs with `--network uniform10` (8 cells: v
  0.0475 / 0.07125 x lambda 0 / 0.025 / 0.05 / 0.1, epsilon 0.01; 20 worlds; settings I, II; --signal-rules and
  --e3-rules). Output `community_rules_uniform10_{validation,eval}_v..._lam..._eps010_wNN_d120{_signal,_p050_lag2_signal,_e3,_p050_lag2_e3}.csv`.
- Time: same jobs and per-run cost as the ring (smoke: signal 6 s per run, E3 4 s per run), ring batch 2.5 h + 5.2 h
  at -P 11, so about 7.7 h at -P 11.
- Chain: `run_chain_uniform10.sh now|after [P]`. `after` waits for "chain end" in `ppo_ring10/log_r13_ppo_ring10.txt`
  (step 2f), then validation, then eval; `now` runs at once and refuses while a community_ppo job runs. Tested on a
  scratch copy (sleep 2, 4 + 2 jobs with --runs 1): bad mode / P -> exit 2; `now` with a community_ppo process -> exit 1,
  no file; `after` kept waiting while the fake 2f log had no "chain end" (also after a "train done" line), released
  within seconds of the "chain end" line, ran validation then eval and printed "chain end ...: 4 validation, 2 eval".
- Launch (Le Minh, from the repo root, AFTER launching the step 2f chain with its own log):
  `nohup caffeinate -i sh reinforcement_learning/data/rl_community/uniform10/run_chain_uniform10.sh after 11 > reinforcement_learning/data/rl_community/uniform10/log_r13_uniform10.txt 2>&1 &`
  Watcher (agent, background): `sh tools/watch_batch.sh run_chain_uniform10.sh uniform10/frozen/reinforcement_learning/run_community_rules.py reinforcement_learning/data/rl_community/uniform10/log_r13_uniform10.txt`
- On the end: the log must end with "chain end ...: 640 validation, 640 eval files" and hold no Traceback; then the
  readings below.

## Readings (scripts written and gated 2026-12-07 during the 2f run; details `gates/gate_readings_out.txt`)
- `uniform10_readings.py`: the MAIN reading = `ring10/ring10_readings.py` with `--network` (default uniform10).
  Gate: `--network ring10` prints `ring10/readings_ring10.txt` byte for byte; the uniform10 text (ring counts, fixed
  interpretation line) checked on relabelled ring data against a hand-derived expected output; verdict thresholds
  checked on hand-made CIs.
- `three_networks.py`: the three-network table (8 x 25 / ring / uniform10) with the secondary readings S1 and S2,
  epidemic size under never, the m rule's gain over Nash, old-best families and E3 picks. S1 and S2 are the
  main-session scripts (`ring10/main_session_what_n_adds.py`, `ring10/main_session_e3_vs_m1_behaviour.py`) with
  uniform10 appended last; E3 picks made on validation. Every run re-checks the 8 x 25 and ring rows against the
  saved outputs and DECISIONS (`--gate` = without uniform10: ALL PASS). Full run on relabelled ring data: uniform10
  column = ring column, as it must.
- After the batch, from the repo root:
  `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/uniform10_readings.py > reinforcement_learning/data/rl_community/uniform10/readings_uniform10.txt`
  `PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/three_networks.py > reinforcement_learning/data/rl_community/uniform10/three_networks.txt`

## Status
- READY 2026-12-07 ~14:00, NOT LAUNCHED (Le Minh launches tonight right after the step 2f chain).
- LAUNCHED 2026-12-07 15:22 by Le Minh, mode `after`, -P 11 (chain pid 56540 under caffeinate 56560), one minute
  after the 2f chain (15:21); the log shows 'waiting for the step 2f chain end'. Expected run about 01:00 -> 09:00 on
  2026-12-08. Watcher armed (agent, background).
- DONE 2026-12-08 06:17: released by 2f's chain end at 22:51, validation then eval at -P 11 (7.4 h); log ends 'chain end
  2026-12-08 06:17: 640 validation, 640 eval files (expect 640 + 640)', no Traceback.

## Result (2026-12-08; DECISIONS 'Explore 1 RESULT')
Outputs: `readings_uniform10.txt` (main reading), `three_networks.txt` (three-network table, S1, S2, N; gates ALL PASS),
`diagnostics_uniform10.txt` (`uniform10_diagnostics.py`, after the reading, NOT part of it; its 40 ring rows = the
saved `ring10/diagnostics_ring10.txt`). Gates G1-G3 pass in both settings.

| quantity | 8 x 25 | ring | uniform10 |
|---|---|---|---|
| E3 pick - old best at 0.75, CI above / covering / below 0 (8 cells) | 7 / 1 / 0 | 1 / 7 / 0 | 1 / 6 / 1 |
| MAIN verdict | HOLDS | FAILS | FAILS |
| S1: best E1 - best m at 0.50, setting I, CI above 0 (of 4) | 4 | 1 | 4 |
| S2: E3 pick has fewer infected person-days than m1 at 0.75 (of 8) | 8 | 3 | 6 |
| infected person-days under never (0.75, lambda 0) | 615 | 602 | 601 |

- MAIN: E3 FAILS on uniform10. At 0.75 the means are -394 / +186 / +71 / +263 in setting I and -24 / -4 / +3 / +151 in
  setting II (lambda 0 / .025 / .05 / .1). The fixed interpretation is that the number / size of communities caused
  the ring fail, and locality is not needed.
- S1: like 8 x 25. E1 pre-empts at 0.50 even more than on 8 x 25 (+347 to +540 over the best m, 4 of 4), so the
  ring's loss of pre-emption comes from locality.
- S2: 6 of 8 by the threshold, so the dividend counts as present. But in setting II E3 is about m1 (infected
  person-days within 3, rotating share 0.14-0.21 -> 0.12-0.16, c = 0.5 picks). In setting I the E3 pick has 12-16
  fewer infected person-days than m1 in 3 cells (8 x 25: 25-37).
- Diagnostics:
  - Setting I sits between 8 x 25 and the ring. The E3 family is about m1 on eval at 0.75. The eval-best E3 rule is
    above the old best in 4 of 4 cells (an oracle, not a valid pick). The one 'below' cell is a validation pick
    (e3_m1_c1.25) that drops from +227 on validation to -394 on eval.
  - Setting II is like the ring: no E3 rule beats m1 on eval at 0.75 (0/15 in each cell).
