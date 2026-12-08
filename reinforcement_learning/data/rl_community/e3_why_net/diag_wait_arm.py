"""Q2 follow-up diagnostic (2026-12-08, after the Q2 reading; NOT part of the fixed reading): what does the WAIT arm
look like at the sampled states, on 8x25, ring10 and uniform10?

The Q2 result: with true counts a rotation at high N saves about 0 infections on 8x25 but about 0.4 person-days on
ring10, and the rotation still cuts about 15 of k's contacts there (8x25: about 7). Hypothesis: when k waits, its
members get the pure-Nash recommendation, which reacts to the NETWORK-WIDE prevalence. On 8x25 every community pair
is linked, so high N means the virus is everywhere and the pure Nash already keeps k's members home; on the ring
high N means an adjacent outbreak while the rest of the network can be quiet, so k's members still attend and a
rotation removes real contacts.

Measured on the base runs (no forced run), at every sampled state where E3 waits (the base run IS the wait arm), by
N tercile: k's attendance share on day d, the network-wide infected share that morning, k's true infected share,
and the infected share of the OTHER communities. Same states and N cut points as the Q2 readings.
World bootstrap (bootstrap_world_mean_ci) on per-world means.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/diag_wait_arm.py \
        | tee reinforcement_learning/data/rl_community/e3_why_net/diag_wait_arm.txt
"""

import csv
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci
from reinforcement_learning.e3_wait import V_STEP4, WORLDS, cell_name, play
from reinforcement_learning.run_community_rules import world_and_seeds

RL = Path("reinforcement_learning/data/rl_community")
_spec = importlib.util.spec_from_file_location("e3_why_net", RL / "e3_why_net" / "e3_why_net.py")
net = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(net)
FOLDERS = {"default": RL / "e3_why_v2", "ring10": RL / "e3_why_net" / "ring10",
           "uniform10": RL / "e3_why_net" / "uniform10"}
NAMES = {"default": "8x25", "ring10": "ring10", "uniform10": "uniform10"}
CELLS_HERE = (("I", 0.1), ("I", 0.0))
MEASURES = ("k attends on day d", "network infected", "k infected (true)", "others infected (true)")


def one_world(args):
    network, setting, lam, world = args
    folder, cell = FOLDERS[network], cell_name(setting, lam)
    cuts = {r["cell"]: r for r in csv.DictReader(open(folder / "n_cut_points.csv"))}[cell]
    q1, q2 = float(cuts["q1"]), float(cuts["q2"])
    states = [r for r in csv.DictReader(open(folder / f"states_{cell}_w{world:02d}.csv")) if r["e3_rotates"] == "0"]
    detect_prob, detect_delay = net.SIGNAL[setting]
    m, c = net.PICKS[(network, setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, 25, network=network)
    communities = np.asarray(world_data[1])
    out = {b: [] for b in range(3)}
    by_run = {}
    for r in states:
        by_run.setdefault(int(r["run"]), []).append(r)
    for run, rows in by_run.items():
        (infected, _payoffs, _recs, acts, _strategies), base = play(world_data, seeds[run], V_STEP4, lam, m, c,
                                                                     detect_prob, detect_delay)
        for r in rows:
            day, k, n = int(r["day"]), int(r["community"]), float(r["neighbor"])
            assert not base.decisions[day][k], "the base run must wait at a state with e3_rotates 0"
            members = communities == k
            attend = np.array([a == "A" for a in acts[day]])
            b = 0 if n <= q1 else (1 if n <= q2 else 2)
            out[b].append((attend[members].mean(), infected[day].mean(), infected[day][members].mean(),
                           infected[day][~members].mean()))
    return network, setting, lam, world, out


def main():
    jobs = [(network, s, lam, w) for network in FOLDERS for s, lam in CELLS_HERE for w in range(WORLDS)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one_world, jobs))
    for setting, lam in CELLS_HERE:
        print(f"\n=== setting {setting}, lambda {lam}: states where E3 waits (base run = wait arm), by N tercile; "
              "mean [95% world CI]")
        for network in FOLDERS:
            print(f"  -- {NAMES[network]}")
            for b, name in enumerate(("low N", "middle N", "high N")):
                per_world = [np.mean(o[b], axis=0) for n_, s, l, w, o in results
                             if n_ == network and s == setting and l == lam and o[b]]
                count = sum(len(o[b]) for n_, s, l, w, o in results if n_ == network and s == setting and l == lam)
                cis = [bootstrap_world_mean_ci([x[i] for x in per_world]) for i in range(len(MEASURES))]
                print(f"    {name:<9} ({count:>4} states, {len(per_world)} worlds): " + "; ".join(
                    f"{label} {mean:.3f} [{lo:.3f}, {hi:.3f}]" for label, (mean, (lo, hi)) in zip(MEASURES, cis)))


if __name__ == "__main__":
    main()
