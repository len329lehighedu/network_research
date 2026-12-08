# Lab notebook: step 3 night batch (Round 12, D9 learner, 2026-12-03/04)

The decision record is in DECISIONS.md ("D9", "Step 3 night RESULT", 2026-12-04). The checklist is in STATE.md, Group D.
This file holds the detail: what ran, the reading scripts, and where every number comes from.

## Run

- Launched by Le Minh at 22:18 on 2026-12-03, as the fork "step 3" queued it.
  - The command is in STATE: "NIGHT COMMAND".
  - 64 train jobs, then 16 evaluates, at -P 11.
  - Code: `community_ppo_frozen.py` in this folder, byte-identical to the repo file at launch (sha1 4b2de9f518).
  - Git HEAD `b33dc48`. The Round 12 code is uncommitted.
- Train ran 22:18-05:48, evaluate 05:48-07:27. 64 npz and 16 eval csv; no error in the log.
  - The repo modules it imports were not modified during the run. Latest mtimes: rl_recommender 12-03 19:56, community_ppo 12-03 20:15.
- Sleep incident. Train and evaluate each ran under its OWN caffeinate. The Mac idle-slept at 05:48:39, in the gap between them.
  - The evaluates then crawled in dark wakes until 07:23. The main session woke the Mac (`caffeinate -u -t 5`) and held it with `caffeinate -s -i -w <xargs pid>`.
  - Results are not affected: evaluation is deterministic per seed.
  - Since then, every chain runs under ONE caffeinate.

## Reading scripts (main session; run from the repo root with `PYTHONPATH=.:game:network_sis .venv/bin/python <script>`)

| script | output | what |
|---|---|---|
| `read_step3.py` | `readings_step3.txt` | pairing checks; (a) PPO - best rule per setting (D3); (b) setting I new PPO - step 1 C; (c) PPO II - PPO I; validation per seed; P(rotate) vs N at O = 0 / 1 |
| `check_ii.py` | `readings_check_ii.txt` | PPO - m1 and - m2 on eval; each seed's best validation score minus the best rule; count of networks whose threshold rises with N |
| `maps_ii.py` | `readings_maps.txt` | greedy maps of the chosen networks at (N, T) = (0,0), (1,0), (2,0), (0,+1), (0,-1) |
| `ppo_ii_thresholds.py` | `readings_n_caps.txt` | E3 design input (2026-12-04 evening): N_cap per own count O = 1-4 at follow 0.6 / 0.825, every network |

These scripts import the summarizer helpers (`summarize_community_rules.py`: load, pick_best, paired, paired_across) and the frozen copy here.

## Main results (numbers in DECISIONS "Step 3 night RESULT")

- D3: setting I 3/8, setting II 6/8.
- Setting I: PPO = m1. It loses to E1 by 326-361 at the four 0.50 cells and by 288 at 0.75 / lambda 0.1. None of the 64 networks rotates at O = 0 for N 0-3.
- Setting II: PPO beats the validation-picked rule at 0.75 / lambda 0.025, 0.05, 0.1. Against both m rules, only lambda 0.1 is clear.
  - 23/32 networks raise the own-case threshold with N.

## E3 design input (2026-12-04, 21:40, `readings_n_caps.txt`)

- N_cap(O) is the smallest attainable N (k/25) at which greedy play stops rotating, for O = 1-4, at follow 0.6 (and 0.825), T = 0.
- Setting II picks at follow 0.6:
  - 0.75 / lambda 0.1: 0.28 / 1.20 / 2.20 / 3.24
  - 0.75 / lambda 0.025: 0.52 / 1.44 / 2.44 / 3.48
  - 0.50 / lambda 0.025: 0.48 / 1.40 / 2.36 / 3.32
  - 0.50 / lambda 0.1: 0.44 / 1.24 / 2.00 / 2.80
- So roughly N_cap = (O - m) / c, with m about 0.5-0.7 and c about 1-1.3. In rule form: rotate iff O >= m + c * N.
  - Other seeds have slopes from about 0.25 to 1.3 per case.
  - Higher follow gives slightly lower caps.
- Setting I networks: mostly '>4' (no cap), consistent with 2/32 raising the threshold.
- This is not a decision. E3 (D10) waits for Le Minh.

## Visits replay for figure 4b (2026-12-05, 18:01-18:04, main session)

- Script `reinforcement_learning/community_ppo_visits.py` (new, sha1 4b74621bc2; imports the repo `community_ppo.py`
  sha1 5cde135a84 and `community_rl.py` sha1 c2e7103d25, both unchanged since the step 3 night).
- What it does: replays each cell's CHOSEN network (eval file's chosen_run / chosen_mode) on the 20 eval worlds x 50
  runs with evaluate's seeds and streams, and counts every community-day's (O, k) signal, N = k / 25.
- Check built in: every replayed run must reproduce the saved eval row's rotating_path, else it stops.
- 4 jobs at -P 4 under one caffeinate (job list in the main session's scratch; log `log_visits.txt` here):
  0.75 and 0.50 v_dom at lambda 0.1, settings I and II.
- Result: 4/4 files, each "1000 runs replayed = saved eval rows (rotating_path), 960000 community-days".
  Rotating share 0.3346 / 0.2700 (I 0.75 / 0.50), 0.1132 / 0.1113 (II 0.75 / 0.50). 161-174 s per job.
- Outputs (new names, nothing overwritten): `community_ppo_visits_<cell>_ent0b60sig[_p050_lag2]_d120.csv`.
- Used by `figures_code/fig_round12_policy_map.py` (log `figures/round12/fig_round12_policy_map_log.txt`), which checks
  again: total = runs x 120 x 8, rotating share = eval rows' mean, chosen run / mode = eval file.
- Readings from that log (share of eval community-days where the PPO's actual decision differs from the rule):
  - I 0.75 / 0.1 (seed 1, sampled): m1 4.15%, m2 14.60%, E1 pick 22.63%, E3 pick 20.30%. PPO I is close to m1.
  - II 0.75 / 0.1 (seed 2, sampled): m1 14.82%, m2 5.19%, E1 pick 7.05%, E3 pick 4.16%. PPO II is closest to E3.
  - I 0.50 / 0.1 (seed 1, greedy): m1 0.00% (PPO = m1 exactly), E1 pick 5.34%, E3 pick 8.22%.
  - II 0.50 / 0.1 (seed 1, greedy): m1 8.13%, E1 pick 11.56%, E3 pick 5.68%. PPO II raises the bar with N even
    where E1 (lowering it) is the better rule.
