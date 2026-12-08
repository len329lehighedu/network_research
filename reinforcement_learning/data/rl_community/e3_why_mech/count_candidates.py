"""Selection check for step 4 (2026-12-07): how many candidate days each (run, community) had in its base run.

sample_states draws ONE day uniformly among a community's days 0..106 whose planner signal shows O = 1 or 2.
That candidate set includes days AFTER the drawn day d, so the chance of drawing d (1 / number of
candidates) depends on the base run's FUTURE. Base-run futures with few other candidate days are
over-represented, and the effect rotate - wait compares the forced arm with that selected base arm.
Weighting each sampled state by its community's number of candidate days (inverse probability weighting)
gives every candidate day of every run weight 1 in expectation, which removes the selection.
This script replays the base runs (E3 everywhere, deterministic) and writes the counts; it also checks that
the sampled state of the step 4 files is a candidate of its run.

Run from the repository root (one job per cell x world, as the step 4 jobs):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_mech/count_candidates.py \
        --setting II --lam 0.1 --world 0
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from reinforcement_learning.e3_wait import CELLS, DAYS, OUT_DIR as STEP4_DIR, RUNS, V_STEP4, WINDOW, cell_name, play

OUT_DIR = Path("reinforcement_learning/data/rl_community/e3_why_mech")


def run_job(setting, lam, world, runs=RUNS, out_dir=OUT_DIR):
    from reinforcement_learning.run_community_rules import world_and_seeds

    cell = cell_name(setting, lam)
    path = Path(out_dir) / f"candidates_{cell}_w{world:02d}.csv"
    if path.exists():
        print(f"{path.name} exists; skipping.")
        return
    detect_prob, detect_delay, m, c = CELLS[(setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, runs)
    sampled = {(int(r["run"]), int(r["community"])): int(r["day"])
               for r in csv.DictReader(open(STEP4_DIR / f"states_{cell}_w{world:02d}.csv"))}
    rows = []
    for run, seed in enumerate(seeds):
        _, base = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay)
        own = np.array(base.own)
        candidate = (own == 1) | (own == 2)
        candidate[DAYS - WINDOW + 1:] = False
        for k in range(own.shape[1]):
            n = int(candidate[:, k].sum())
            if (run, k) in sampled and not candidate[sampled[(run, k)], k]:
                raise SystemExit(f"{path.name}: sampled day {sampled[(run, k)]} of run {run} community {k} "
                                 "is not a candidate")
            if ((run, k) in sampled) != (n > 0):
                raise SystemExit(f"{path.name}: run {run} community {k} has {n} candidates but sampled "
                                 f"{(run, k) in sampled}")
            # Also: candidate days AFTER the sampled day (the part of the count that is the future).
            later = int(candidate[sampled[(run, k)] + 1:, k].sum()) if (run, k) in sampled else 0
            rows.append(dict(world=world, run=run, community=k, n_candidates=n, n_later_candidates=later))
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"{path.name}: {runs} runs, sampled states are candidates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Candidate-day counts of the step 4 base runs.")
    parser.add_argument("--setting", choices=["I", "II"], required=True)
    parser.add_argument("--lam", type=float, choices=[0.0, 0.1], required=True)
    parser.add_argument("--world", type=int, choices=range(20), required=True)
    args = parser.parse_args()
    run_job(args.setting, args.lam, args.world)
