"""Round 13, step 2d: the E1 n_star grid of a network (the D8 pre-pass, as a repo script).

D8 (Round 12) fixed E1's thresholds n_star from the neighbor signal alone,
before any E1 payoff was computed: n_star = the 75th / 90th / 95th / 99th
percentiles of N (neighbor cases) on CASE-FREE community-days (the planner
sees O = 0), with every community playing m1, on validation worlds 0-19 x the
first 2 validation runs x the 8 cells (v 0.50 / 0.75 v_dom x lambda 0 / 0.025 /
0.05 / 0.1, epsilon 0.01), measured per setting (I = true counts, II = detect
0.5, delay 2). A quantile has a stated meaning: n_star at p90 = "rotate
pre-emptively on the 10% of quiet days with the most infected outside
contacts".

On the ring, N is local (most outside links go to the two ring neighbors), so
its distribution differs from 8 x 25 and the grid must be measured again on the
ring's own validation worlds (D13-4). This script does exactly the Round 12
measurement for any network in network_communities.NETWORKS.

Gate: with --network default it must give the D8 grid typed in DECISIONS:
setting I 1.44 / 2.20 / 2.64 / 3.48, setting II 0.80 / 1.28 / 1.56 / 2.20
(307,200 community-days per setting = 8 cells x 20 worlds x 2 runs x 120 days
x 8 communities).

One job = one (network, setting). From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e1_neighbor_quantiles.py \
        --network ring10 --setting I
It saves the recorded (O, N) to rl_community/<network>/ (never overwrites) and
prints the grid; the grid is then typed by hand into
rl_recommender.RULE_E1_NEIGHBOR_BY_NETWORK with its DECISIONS line.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from network_communities import NETWORKS
from reinforcement_learning.community_rl import DAYS, community_policy_trajectory
from reinforcement_learning.rl_recommender import CommunityRotationRule
from reinforcement_learning.run_community_rules import N_WORLDS, OUT, world_and_seeds

# D8's measurement design (DECISIONS 2026-12-02 'D8 extended rules').
CELLS = [(v, lam) for v in (0.0475, 0.07125) for lam in (0.0, 0.025, 0.05, 0.1)]
FLIP_PROB = 0.01
RUNS_PER_WORLD = 2
PERCENTILES = (75, 90, 95, 99)
SETTINGS = {"I": (1.0, 0), "II": (0.5, 2)}


class RecordingM1:
    """Every community plays m1 (rotate iff own cases >= 1); the signal it is shown is recorded.

    needs_signal = True makes run_rl_trajectory pass neighbor=..., trend=...
    every morning. The decision is m1's alone (it ignores N and T), so the
    run is exactly the m1 row of the saved rule files; only the recording is
    new. Each call appends one row per community: own[d][c] = O_c, the
    planner's own-case count on day d (detected and lagged in setting II), and
    neighbor[d][c] = N_c on the same day.
    """

    needs_signal = True
    needs_exposure = False

    def __init__(self):
        self.rule = CommunityRotationRule("min_cases", 1)
        self.own, self.neighbor = [], []

    def __call__(self, day, community_counts, community_follow, neighbor=None, trend=None):
        self.own.append(np.array(community_counts, dtype=int))
        self.neighbor.append(np.array(neighbor, dtype=float))
        return self.rule(day, community_counts, community_follow)


def record_signal(network, detect_prob, detect_delay, worlds=range(N_WORLDS), runs=RUNS_PER_WORLD, cells=CELLS):
    """Play m1 on every (cell, world, run) and return own, neighbor: int / float arrays (runs_total, DAYS, n_communities).

    The runs are D8's: validation world w (SeedSequence([1010, w]), built on
    `network`) and its first `runs` validation seeds (SeedSequence([5050, w, j])),
    in the order cell (outer), world, run (inner).
    """
    own, neighbor = [], []
    for v, intro_rate in cells:
        for world in worlds:
            built, seeds = world_and_seeds("validation", world, runs, network=network)
            for seed in seeds:
                recorder = RecordingM1()
                community_policy_trajectory(built, DAYS, seed, v, intro_rate, FLIP_PROB, recorder,
                                            detect_prob, detect_delay)
                own.append(np.array(recorder.own))
                neighbor.append(np.array(recorder.neighbor))
    return np.array(own), np.array(neighbor)


def case_free_quantiles(own, neighbor, percentiles=PERCENTILES):
    """The D8 grid: percentiles of N over the community-days with O = 0, rounded to 2 decimals.

    own and neighbor have the same shape (any shape: runs x days x
    communities); entry by entry they are the same community on the same day,
    so one boolean mask selects the case-free community-days in both.
    Returns (grid, n_case_free): a tuple of floats (one per percentile, in the
    order given) and the number of case-free community-days used.
    """
    own = np.asarray(own)
    neighbor = np.asarray(neighbor)

    # Fill `...`: a boolean array, the same shape as own, True on the
    # community-days where the planner sees no own case (O = 0).
    case_free = own == 0

    # Fill `...`: the percentiles of N over the case-free community-days only:
    # pick those N values with the mask (the result is 1-D), then one call to
    # np.percentile with the list `percentiles` (numpy's default method, as D8).
    values = np.percentile(neighbor[case_free], percentiles)

    # D8 typed n_star with 2 decimals (N is a multiple of 1/25 on 8 x 25 and
    # of 1/20 on the ring, so a quantile that falls on a data value is exact).
    grid = tuple(float(x) for x in np.round(values, 2))
    return grid, int(case_free.sum())


def main():
    parser = argparse.ArgumentParser(description="The E1 n_star grid of a network (D8 pre-pass).")
    parser.add_argument("--network", choices=sorted(NETWORKS), required=True)
    parser.add_argument("--setting", choices=sorted(SETTINGS), required=True, help="I = true counts, II = p 0.5, delay 2")
    parser.add_argument("--out", type=Path, default=None,
                        help="npz path; default rl_community/<network>/e1_neighbor_signal_<network>_set<setting>.npz")
    args = parser.parse_args()
    detect_prob, detect_delay = SETTINGS[args.setting]
    out = args.out or OUT / args.network / f"e1_neighbor_signal_{args.network}_set{args.setting}.npz"
    if out.exists():
        print(f"{out} exists; skipping (saved data is never overwritten).")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    own, neighbor = record_signal(args.network, detect_prob, detect_delay)
    grid, n_case_free = case_free_quantiles(own, neighbor)
    np.savez_compressed(out, own=own, neighbor=neighbor, cells=np.array(CELLS), percentiles=np.array(PERCENTILES),
                        grid=np.array(grid), detect_prob=detect_prob, detect_delay=detect_delay)
    print(f"[{args.network} setting {args.setting}] {own.size} community-days ({own.shape[0]} runs x {own.shape[1]} days x "
          f"{own.shape[2]} communities), {n_case_free} case-free ({n_case_free / own.size:.2f}); "
          f"n_star p{'/'.join(map(str, PERCENTILES))} = {' / '.join(f'{x:.2f}' for x in grid)} | {out} "
          f"({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
