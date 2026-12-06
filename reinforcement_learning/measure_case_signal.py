"""Round 12, step 2: what the planner's case signal shows, per community-day (D5-D8 inputs; Report 12 step 2).

Plays Round 11's m1 rule ("rotate a community while it has >= 1 case"; it ignores N and T) on the first 2
validation runs of the 20 training worlds, in each of the 8 cells and both settings, and records for every
community-day:
    O     the own-case signal the planner sees (true count at the start of the day in setting I; the
          2-day-delayed count of detected episodes in setting II, D7),
    N     neighbor pressure from the same signal (D5), T the 2-day trend of O (D6),
    TRUE  the true number infected that morning,
    FUT   the largest true count over the next 3 mornings (d+1..d+3), for the predictive checks.
m1 is used so the epidemic looks like the one the extended rules would act on; it draws no random numbers.

This is the measurement behind D8's n* grid (the 75/90/95/99th percentiles of N on case-free community-days)
and behind Report 12's step 2 table. It moves the scratch d8/measure_signal.py of 2026-12-02 into the repo
(the numbers in DECISIONS D7 / D8 came from that copy, before neighbor_cases rounded N to 9 decimals).

Output: reinforcement_learning/data/rl_community/signal_measure/signal_<cell>_<setting>.npz (skipped if it
exists), arrays O, N, T, TRUE, FUT of shape (runs, days, 8). Read by summarize_round12.py step2.
From the repository root (about 1 minute in all):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/measure_case_signal.py
"""
from pathlib import Path

import numpy as np

from reinforcement_learning.community_rl import DAYS, cell_tag, community_policy_trajectory
from reinforcement_learning.rl_recommender import CommunityRotationRule
from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds

OUT = Path("reinforcement_learning/data/rl_community/signal_measure")
SETTINGS = {"I": (1.0, 0), "II": (0.5, 2)}
CELLS = [(v, lam) for v in (0.0475, 0.07125) for lam in (0, 0.025, 0.05, 0.1)]
FLIP, RUNS_PER_WORLD, AHEAD = 0.01, 2, 3


class RecordingM1:
    """Rule m1 that also keeps the (O, N, T) it is shown. needs_signal makes the trajectory pass N and T."""

    needs_signal = True

    def __init__(self):
        self.rule, self.rows = CommunityRotationRule("min_cases", 1), []

    def __call__(self, day, counts, follow, neighbor=None, trend=None):
        self.rows.append((np.array(counts), np.array(neighbor), np.array(trend)))
        return self.rule(day, counts, follow)


def record(v, lam, setting):
    detect_prob, detect_delay = SETTINGS[setting]
    O, N, T, TRUE, FUT = [], [], [], [], []
    for w in range(N_WORLDS):
        world, seeds = world_and_seeds("validation", w, runs=RUNS_PER_WORLD)
        members = np.asarray(world[1])
        for seed in seeds:
            policy = RecordingM1()
            states = np.asarray(community_policy_trajectory(world, DAYS, seed, v, lam, FLIP, policy,
                                                            detect_prob, detect_delay)[0])
            # True infected per community on mornings 0..DAYS (states has one row per morning).
            true = np.array([np.bincount(members, weights=s, minlength=8) for s in states]).astype(int)
            o, n, t = (np.array([row[i] for row in policy.rows]) for i in range(3))
            fut = np.array([true[d + 1:min(d + 1 + AHEAD, DAYS + 1)].max(axis=0) for d in range(DAYS)])
            O.append(o), N.append(n), T.append(t), TRUE.append(true[:DAYS]), FUT.append(fut)
    return {k: np.array(x) for k, x in zip(("O", "N", "T", "TRUE", "FUT"), (O, N, T, TRUE, FUT))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for v, lam in CELLS:
        for setting in SETTINGS:
            path = OUT / f"signal_{cell_tag(v, lam, FLIP)}_{setting}.npz"
            if path.exists():
                print(f"{path} exists; skipping.")
                continue
            data = record(v, lam, setting)
            np.savez(path, **data)
            print(f"{path.name}: {data['O'].shape} community-days x 8, mean O {data['O'].mean():.3f}, "
                  f"mean true {data['TRUE'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
