"""Round 11, step 4: how often the per-community RL meets each cell of its state table (for the policy map).

Figure (b) shows, for each cell (case bin x follow bin) of the trained table,
what the chosen RL does there. A cell the RL almost never meets can hold any
theta, because REINFORCE barely updates it, so the map also needs how often
each cell is visited. community_rl.py did not save that, so this script
replays the chosen policy on the eval runs and counts the visits.

The replay is exact: the same theta (the chosen run's .npz, named in the saved
eval file), the same eval seeds (run_community_rules.world_and_seeds), the
same streams (community_rl.community_policy_trajectory), greedy or sampled as
chosen. Every replayed run's group payoff and rotating share must equal its
saved eval row; the script stops at the first mismatch, so the counts belong
to exactly the runs behind the tables and figure (a).

Output: reinforcement_learning/data/rl_community/community_rl_visits_<cell>_d120.csv,
one row per table cell: case_bin, follow_bin, case_label, follow_label, theta,
greedy_rotate (theta > 0), visits (community-days in the cell), rotations
(community-days in the cell where the RL rotated). Existing files are never
overwritten.

Run from the repository root (about 3 minutes per cell on one core):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_rl_visits.py --v 0.0475 --intro-rate 0.05
Smoke test (first runs of each world only, written elsewhere):
    ... --runs 2 --output-dir <scratch folder>
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from reinforcement_learning.community_rl import (CASE_EDGES, DAYS, FOLLOW_EDGES, N_CASE_BINS, N_FOLLOW_BINS, OUT,
                                                 TabularRotationPolicy, cell_tag, community_policy_trajectory)
from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds

# Row and column names of the table, in bin order (see community_rl.py).
CASE_LABELS = ["0", "1", "2", "3", "4-5", "6+"]
FOLLOW_LABELS = ["<0.50", "0.50-0.55", "0.55-0.65", "0.65-0.75", "0.75-0.90", ">=0.90"]
assert CASE_EDGES == (1, 2, 3, 4, 6) and FOLLOW_EDGES == (0.5, 0.55, 0.65, 0.75, 0.9), "labels out of date"
N_COMMUNITIES = 8


def count_visits(v, intro_rate, flip_prob, out_dir=OUT, runs=None):
    """Replay the chosen RL on the eval runs; write the visits table of one cell."""
    tag = cell_tag(v, intro_rate, flip_prob)
    output = Path(out_dir) / f"community_rl_visits_{tag}_d{DAYS}.csv"
    if output.exists():
        print(f"{output} exists; skipping.")
        return
    # The saved eval rows are always read from the real data folder: they name
    # the chosen run and hold the payoffs the replay must reproduce.
    saved = {(int(r["world"]), int(r["run"])): r
             for r in csv.DictReader(open(OUT / f"community_rl_eval_{tag}_d{DAYS}.csv", encoding="utf-8"))}
    first = next(iter(saved.values()))
    chosen_run, mode = first["chosen_run"], first["chosen_mode"]
    theta = np.load(OUT / f"{chosen_run}.npz")["theta"]
    sample = mode == "sample"
    print(f"[visits {tag}] replaying {chosen_run} {mode} on the eval runs", flush=True)

    visits = np.zeros((N_CASE_BINS, N_FOLLOW_BINS), dtype=int)
    rotations = np.zeros((N_CASE_BINS, N_FOLLOW_BINS), dtype=int)
    start, n_runs = time.time(), 0
    for w in range(N_WORLDS):
        world, seeds = world_and_seeds("eval", w, runs)
        for run, seed in enumerate(seeds):
            # The same policy object evaluate() built for this run.
            policy = TabularRotationPolicy(theta, rng=np.random.default_rng([seed, 1]) if sample else None)
            _states, payoffs, _recs, _actions, _strategies = community_policy_trajectory(
                world, DAYS, seed, v, intro_rate, flip_prob, policy)
            case_bins, follow_bins = np.array(policy.case_bins), np.array(policy.follow_bins)
            decisions = np.array(policy.decisions)
            if case_bins.shape != (DAYS, N_COMMUNITIES):
                raise SystemExit(f"world {w}, run {run}: the policy was called {case_bins.shape[0]} times, "
                                 f"expected once per day ({DAYS})")
            # Exactness: this run must be the saved eval run, decision for decision.
            row = saved[(w, run)]
            payoff, share = float(np.asarray(payoffs).sum()), float(decisions.mean())
            if abs(payoff - float(row["group_payoff"])) > 1e-6 or abs(share - float(row["rotating_share"])) > 1e-12:
                raise SystemExit(f"world {w}, run {run}: replay gives payoff {payoff}, rotating share {share}; "
                                 f"saved {row['group_payoff']}, {row['rotating_share']}. Not the same run.")
            # One count per community-day, in the cell the community was in that morning.
            np.add.at(visits, (case_bins.ravel(), follow_bins.ravel()), 1)
            np.add.at(rotations, (case_bins.ravel(), follow_bins.ravel()), decisions.ravel().astype(int))
            n_runs += 1
        print(f"[visits {tag}] world {w + 1}/{N_WORLDS} done, {n_runs} runs, all equal to the saved rows, "
              f"{time.time() - start:.0f}s", flush=True)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_bin", "follow_bin", "case_label", "follow_label", "theta", "greedy_rotate",
                         "visits", "rotations", "runs", "chosen_run", "chosen_mode"])
        for i in range(N_CASE_BINS):
            for j in range(N_FOLLOW_BINS):
                writer.writerow([i, j, CASE_LABELS[i], FOLLOW_LABELS[j], repr(float(theta[i, j])),
                                 int(theta[i, j] > 0), visits[i, j], rotations[i, j], n_runs, chosen_run, mode])
    print(f"[visits {tag}] wrote {output}: {visits.sum()} community-days "
          f"({n_runs} runs x {DAYS} days x {N_COMMUNITIES} communities), rotating share {rotations.sum() / visits.sum():.4f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description="Visits of the chosen community RL to each state cell, on eval runs.")
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--intro-rate", type=float, required=True)
    parser.add_argument("--flip-prob", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--runs", type=int, default=None, help="smoke tests only: first runs of each eval world")
    args = parser.parse_args()
    if args.runs is not None and args.output_dir.resolve() == OUT.resolve():
        parser.error("--runs counts only part of the eval runs; use it only with another --output-dir")
    count_visits(args.v, args.intro_rate, args.flip_prob, args.output_dir, args.runs)


if __name__ == "__main__":
    main()
