"""Round 13 step 4 readings: why E3 waits (DECISIONS D13-7, 'D13-7 made concrete', 'Step 4 batch details').

Reads the states_*, effects_* and n_cut_points.csv files of run_chain_e3_why.sh; saved data only, no simulation.
Effects are (run where community k rotates on day d) - (run where it does not), so for infections a NEGATIVE
effect = infections saved by the rotation, for contacts negative = contacts lost, for Followers negative = spent.

Fixed reading (written before the run): 'the benefit falls with N' iff k's infected person-days SAVED to day 120
in the LOW-N tercile minus the HIGH-N tercile has a world-paired 95% CI above 0. Intervals: world bootstrap
(network_communities.bootstrap_world_mean_ci, 10,000 draws, seed 4040), states averaged within world first;
low - high is paired by world (paired_world_mean_ci). The other outcomes, O = 1 and O = 2 apart and the
'E3 waits there' subset are reported beside it.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why/e3_why_readings.py \
        | tee reinforcement_learning/data/rl_community/e3_why/readings_e3_why.txt
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.e3_wait import CELLS, DAYS, OUT_DIR, RUNS, WINDOW, WORLDS, cell_name

KEYS = ("world", "run", "day", "community", "own", "neighbor", "e3_rotates")
BINS = ("low N", "middle N", "high N")
# The outcomes shown, with the sign flipped where a 'saved' / 'lost' reading is easier: shown = sign * effect.
SHOWN = (("k_infected_14", -1, "k infected person-days saved, 14 days"),
         ("k_infected_end", -1, "k infected person-days saved, to day 120"),
         ("others_infected_14", -1, "others' infected person-days saved, 14 days"),
         ("others_infected_end", -1, "others' infected person-days saved, to day 120"),
         ("group_payoff_rest", 1, "group payoff gained (rotate - wait)"),
         ("k_contacts_14", -1, "k contacts lost, days d..d+13 (per person)"),
         ("k_followers_14", -1, "k Followers spent at d+14"))


def read_phase(folder, phase, cell, worlds):
    rows, files = [], []
    for world in range(worlds):
        path = folder / f"{phase}_{cell}_w{world:02d}.csv"
        if path.exists():
            files.append(path)
            rows += list(csv.DictReader(open(path)))
    return rows, files


def checks(folder, cell, states, effects, n_state_files, n_effect_files, worlds):
    """Data checks; returns a list of failure messages (empty = all pass)."""
    fails = []
    if n_state_files != worlds or n_effect_files != worlds:
        fails.append(f"{n_state_files} states / {n_effect_files} effects files, expected {worlds}")
    if [[r[k] for k in KEYS] for r in states] != [[r[k] for k in KEYS] for r in effects]:
        fails.append("effects rows do not match the states rows (world, run, day, community, O, N, E3)")
    per_run = {}
    for r in effects:
        per_run.setdefault((r["world"], r["run"]), []).append(int(r["community"]))
    if any(len(c) != len(set(c)) for c in per_run.values()):
        fails.append("a community has two states in one run")
    if any(r["own"] not in ("1", "2") or int(r["day"]) > DAYS - WINDOW for r in effects):
        fails.append("a state with O outside {1, 2} or a day after 106")
    if any(int(r["run"]) >= RUNS for r in effects):
        fails.append("a run index >= 25")
    return fails, len(per_run)


def world_means(rows, column, sign, worlds):
    """Dict world -> mean of sign * column over that world's rows (worlds with no row are left out)."""
    by_world = {}
    for r in rows:
        by_world.setdefault(int(r["world"]), []).append(sign * float(r[column]))
    return {w: float(np.mean(v)) for w, v in by_world.items()}


def fmt(mean, interval):
    return f"{mean:+8.2f} [{interval[0]:+8.2f}, {interval[1]:+8.2f}]"


def describe(rows, worlds, label):
    """One block: count, then each shown outcome's world-bootstrap mean and CI."""
    n_worlds = len({r["world"] for r in rows})
    mean_n = np.mean([float(r["neighbor"]) for r in rows]) if rows else float("nan")
    share_wait = np.mean([r["e3_rotates"] == "0" for r in rows]) if rows else float("nan")
    print(f"    {label}: {len(rows)} states in {n_worlds} worlds, mean N {mean_n:.2f}, E3 waits in {share_wait:.0%}")
    if n_worlds < 2:
        return
    for column, sign, text in SHOWN:
        means = world_means(rows, f"effect_{column}", sign, worlds)
        mean, interval = bootstrap_world_mean_ci([means[w] for w in sorted(means)])
        print(f"      {text:<48} {fmt(mean, interval)}")


def low_minus_high(rows, bins, column, sign):
    """World-paired low - high of sign * effect: (mean, CI, worlds where low > high, worlds used)."""
    low = world_means([r for r, b in zip(rows, bins) if b == 0], f"effect_{column}", sign, None)
    high = world_means([r for r, b in zip(rows, bins) if b == 2], f"effect_{column}", sign, None)
    common = sorted(set(low) & set(high))
    if len(common) < 2:
        return None
    a, b = np.array([low[w] for w in common]), np.array([high[w] for w in common])
    mean, interval = paired_world_mean_ci(a, b)
    return mean, interval, int((a > b).sum()), len(common)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=OUT_DIR)
    parser.add_argument("--worlds", type=int, default=WORLDS)
    parser.add_argument("--cells", nargs="*", default=None, help="cell names to read (default: all four)")
    args = parser.parse_args()
    folder = args.dir
    log = folder / "log_e3_why.txt"
    if log.exists():
        text = log.read_text()
        print(f"log: {'hashes unchanged' if 'hashes unchanged' in text else 'NO hashes-unchanged line'}; "
              f"{'chain end line present' if 'chain end' in text.split('relaunch below')[-1] else 'no chain end line'}")
    cuts = {r["cell"]: r for r in csv.DictReader(open(folder / "n_cut_points.csv"))}
    all_pass = True
    verdicts = []
    for setting, lam in CELLS:
        cell = cell_name(setting, lam)
        if args.cells and cell not in args.cells:
            continue
        detect_prob, detect_delay, m, c = CELLS[(setting, lam)]
        states, state_files = read_phase(folder, "states", cell, args.worlds)
        effects, effect_files = read_phase(folder, "effects", cell, args.worlds)
        fails, runs_with_states = checks(folder, cell, states, effects, len(state_files), len(effect_files),
                                         args.worlds)
        all_pass &= not fails
        q1, q2 = float(cuts[cell]["q1"]), float(cuts[cell]["q2"])
        n = np.array([float(r["neighbor"]) for r in effects])
        bins = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
        print(f"\n=== {cell}: setting {setting}, lambda {lam}, E3 pick (m {m:g}, c {c:g}): rotate iff O >= {m:g} + {c:g} N")
        print(f"  data: {len(effects)} states, {runs_with_states} runs with states; checks "
              + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
        print(f"  N terciles (fixed before the forced runs): q1 {q1:.3f}, q2 {q2:.3f}; "
              f"states low / middle / high {np.bincount(bins, minlength=3).tolist()}")
        print("  Effects of one rotation day (rotate - wait), world-bootstrap 95% CI:")
        for b, name in enumerate(BINS):
            describe([r for r, bb in zip(effects, bins) if bb == b], args.worlds, f"{name} (all states)")
        print("  FIXED READING: k infected person-days saved to day 120, low N - high N (world-paired):")
        result = low_minus_high(effects, bins, "k_infected_end", -1)
        if result is None:
            print("    not enough worlds with both bins")
            verdicts.append((cell, "n/a"))
        else:
            mean, interval, ahead, used = result
            holds = interval[0] > 0
            verdicts.append((cell, f"{fmt(mean, interval)}, low ahead in {ahead}/{used} worlds -> "
                                   + ("benefit FALLS with N" if holds else "not shown (CI not above 0)")))
            print(f"    {verdicts[-1][1]}")
        print("  Beside it (not the fixed reading), low N - high N, world-paired:")
        for column, sign, text in SHOWN:
            if column == "k_infected_end":
                continue
            result = low_minus_high(effects, bins, column, sign)
            if result is not None:
                print(f"      {text:<48} {fmt(*result[:2])}, low ahead {result[2]}/{result[3]}")
        for own in ("1", "2"):
            print(f"  O = {own} only:")
            for b, name in enumerate(BINS):
                describe([r for r, bb in zip(effects, bins) if bb == b and r["own"] == own], args.worlds, name)
            result = low_minus_high([r for r in effects if r["own"] == own],
                                    [bb for r, bb in zip(effects, bins) if r["own"] == own], "k_infected_end", -1)
            if result is not None:
                print(f"    k saved to day 120, low - high: {fmt(*result[:2])}, low ahead {result[2]}/{result[3]}")
        print("  Where E3 waits only (the D13-7 subset):")
        for b, name in enumerate(BINS):
            describe([r for r, bb in zip(effects, bins) if bb == b and r["e3_rotates"] == "0"], args.worlds, name)
    print("\n=== Summary")
    print(f"data checks: {'PASS' if all_pass else 'FAIL (see above)'}")
    for cell, verdict in verdicts:
        print(f"  {cell}: {verdict}")


if __name__ == "__main__":
    main()
