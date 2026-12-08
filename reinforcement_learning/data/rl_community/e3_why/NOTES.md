# Step 4 (Round 13): why E3 waits

DECISIONS: D13-7, 'D13-7 made concrete' and 'Step 4 batch details' (all fixed before the run). Code: `reinforcement_learning/e3_wait.py`.

## Question

E3 rotates a community when O >= m + c·N, so the bar rises with neighbor cases N. Is one rotation day worth less when N is high? At a sampled (day d, community k) with planner signal O = 1 or 2, a second run of the same seed forces k's day-d decision to the action E3 does not take. Effect = (run where k rotates on day d) - (run where it does not), for:
- k's infected person-days, 14 days and to day 120;
- the other communities' infected person-days;
- the group payoff;
- k's Followers at d+14;
- k's contacts on days d..d+13.

Reading (fixed): 'the benefit falls with N' iff k's infected person-days saved to day 120 in the low-N tercile minus the high-N tercile has a world-paired 95% CI above 0.

## Batch

- 4 cells: 0.75 v_dom × settings I and II × λ 0.1 and 0, each with the cell's E3 validation pick:
  - I: (0.5, 1.25) / (0.5, 0.75);
  - II: (1, 0.5) / (0.5, 0.75).
- Validation worlds 0-19 × 25 runs.
- 80 jobs in `jobs.txt`, chain `run_chain_e3_why.sh` (states → cuts → effects under one caffeinate). Launch command in the script header.
- Outputs:
  - `states_<cell>_wWW.csv`: sampled states, base group payoff and rotating share;
  - `n_cut_points.csv`: N terciles per cell;
  - `effects_<cell>_wWW.csv`: base_* and effect_* columns per state;
  - `hashes_at_launch.txt`;
  - `log_e3_why.txt`.

## Gates before the launch (2026-12-07, about 11:30)

- Repo checks `e3_wait.py toggle sampling outcomes`: C1-C3, S1-S4, O1-O3 PASS.
- P1 `e3_wait.py picks`: the CELLS picks are each cell's best of the 15 E3 rules on the saved validation rows (500 runs per rule): PASS.
- Smoke (scratch, beside the ring batch at -P 11):
  - a states job per cell (world 0, 25 runs): gate PASS in all 4 cells, about 6.5 s per job, 177-199 states per world;
  - one effects job (II, λ 0.1, world 0): 54 s; its states equal the states file row for row;
  - states for all 80 jobs with 1 run each (run 0's base run = its saved row in all 80) and `cuts` on them: 144-160 states per cell, terciles of 44-55 states; a second `cuts` refuses to overwrite.
- Estimate: about 2 min (states) + 18 min (effects) at -P 4.

## Runs

- 2026-12-07 11:25 first launch, `after 4`: the wait matched 'waiting for the step 1 chain end' in the ring log (a plain `grep 'chain end'`), so states began at once beside the ring batch. Stopped by Claude at 11:26. The 8 finished states files (setting I, λ 0.1, worlds 0-7, gate PASS) are kept; they are deterministic and the jobs skip them. The wait now greps `^chain end`.
- 2026-12-07 11:26 relaunch: `nohup caffeinate -i sh reinforcement_learning/data/rl_community/e3_why/run_chain_e3_why.sh after 4 >> reinforcement_learning/data/rl_community/e3_why/log_e3_why.txt 2>&1 &` (git 2010043 with uncommitted changes; module hashes in `hashes_at_launch.txt`, checked at the chain end).
  - Waited for the ring batch (its chain end 11:38).
  - states 11:38-11:40 (80 files, every one of the 2000 base runs = its saved E3 row), cuts 11:40, effects 11:40-11:53 (80 files), 'hashes unchanged', chain end 11:53. No error.
  - Watcher (exit 0 at 11:56): `sh tools/watch_batch.sh run_chain_e3_why.sh e3_wait.py reinforcement_learning/data/rl_community/e3_why/log_e3_why.txt 300`.

## Readings

`e3_why_readings.py` (written 2026-12-07 before any effects file existed; saved data only):

```sh
PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why/e3_why_readings.py | tee reinforcement_learning/data/rl_community/e3_why/readings_e3_why.txt
```

- Data checks: 20 states + 20 effects files per cell; effects rows = states rows; one state per community per run; O in {1, 2}; day <= 106.
- The fixed reading per cell, then the other outcomes, O = 1 and O = 2 apart, and the 'E3 waits there' subset.
- Tested on two scratch worlds (II, λ 0.1, worlds 0-1): runs, checks PASS. Two-world intervals mean nothing.

## Result (read 2026-12-07 11:56; `readings_e3_why.txt`)

- Data checks PASS in all 4 cells:
  - 3586-3984 states per cell, all 500 runs have states;
  - the effects rows equal the states rows;
  - N terciles (`n_cut_points.csv`): I q1 1.24-1.28, q2 1.96-2.04; II q1 0.48-0.52, q2 1.00.
- Re-checked from the raw effects files with separate code: the fixed reading and the group effects match to the printed digits.
- **Fixed reading: 'the benefit falls with N' holds in 3 of 4 cells.** k's infected person-days saved to day 120, low N - high N, world-paired:
  - I λ 0.1: +1.49 [-0.95, +3.92], 12/20, not shown;
  - I λ 0: +8.79 [+6.04, +11.79], 19/20, holds;
  - II λ 0.1: +2.86 [+0.62, +5.23], 15/20, holds;
  - II λ 0: +6.24 [+3.91, +8.46], 18/20, holds.
- 14-day window, k saved, low → high N:
  - I λ 0.1: +0.57 → +0.01; I λ 0: +0.81 → -0.08; II λ 0.1: +0.63 → +0.07; II λ 0: +0.45 → -0.22.
  - Low - high CI above 0 in all 4 cells.
  - At high N one rotation day saves nothing in the next 14 days.
- Group payoff per rotation day (rotate - wait), low → high N:
  - I λ 0.1: +28 → -153; I λ 0: +55 → -507; II λ 0.1: -32 → -74; II λ 0: +110 → -251.
  - High-N CI below 0 in 3 of 4 cells (II λ 0.1 covers 0).
- At high N a rotation RAISES later infections:
  - k to day 120: -1.3 / -6.2 / -2.5 / -3.3, CI below 0 in 3 of 4 cells;
  - the others: -7.9 / -28.0 / -3.4 / -13.5, CI below 0 in 3 of 4 cells.
  - Mechanism not measured: Followers spent at d+14 are small at high N (+0.09 to +0.36 of 25 people).
- Where E3 waits (the D13-7 subset), one added rotation lowers the group payoff in every cell and N bin: -34 to -507, CI below 0 in 9 of 11 bins. II λ 0 has no low-N state where E3 waits.
- Costs: k loses 10-33 person-contacts and 0.1-0.5 Followers per rotation day.

## CORRECTION 2026-12-07 12:45: the Result above is biased; use the IPW numbers

The sampling (`sample_states`: uniform among a community's O = 1-2 days, future days included) selects on the base run's future. See `../e3_why_mech/NOTES.md`, 'Finding 1'.

Inverse-probability weights (the number of candidate days, `../e3_why_mech/candidates_*.csv`) remove the selection:
- The fixed reading holds in 1 of 4 cells (I λ 0: +3.9 [+1.0, +7.0]), not 3 of 4.
- The 14-day saving still falls with N in 3 of 4 cells.
- The 'harm at high N' (k, others, group payoff) is no longer detectable.

Numbers: `../e3_why_mech/readings_ipw.txt`. The unweighted readings are kept as they were read.
