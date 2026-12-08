"""Readings of step 4's standard method (DECISIONS 'Step 4 STANDARD METHOD', fixed before the run).

One table per cell, rows = N terciles (cut points from this folder's n_cut_points.csv, fixed before any forced
run). Every effect is (k rotates on day d) - (k waits), shown with the sign that reads naturally:
'saved' > 0 = the rotation lowered infections, 'lost' > 0 = the rotation cost contacts / Followers,
'gained' > 0 = the rotation raised the group payoff. Intervals: world bootstrap (bootstrap_world_mean_ci,
10,000 draws, seed 4040) on per-world means (states averaged within world); low - high paired by world.
The drawn states are a past-only Bernoulli sample, so plain means estimate the mean over every candidate day.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_v2/readings_v2.py \
        | tee reinforcement_learning/data/rl_community/e3_why_v2/readings_e3_why_v2.txt
"""

import csv
import re
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.e3_wait import CELLS, WORLDS, cell_name

D = Path("reinforcement_learning/data/rl_community/e3_why_v2")
IPW = Path("reinforcement_learning/data/rl_community/e3_why_mech/readings_ipw.txt")
BINS = ("low N", "middle N", "high N")
PRIMARY = ("k infected person-days saved, 14 days (PRIMARY)", lambda r: -float(r["effect_k_infected_14"]), 2)
COLUMNS = (PRIMARY,
           ("  of it, day d new infections saved (exact)", lambda r: -float(r["effect_k_newinf_dayd"]), 3),
           ("others' infected person-days saved, 14 days", lambda r: -float(r["effect_others_infected_14"]), 2),
           ("k contacts lost, days d..d+13", lambda r: -float(r["effect_k_contacts_14"]), 1),
           ("k Followers lost by day d+14", lambda r: -float(r["effect_k_followers_14"]), 2),
           ("group payoff gained, days d..d+13", lambda r: float(r["effect_group_payoff_14"]), 1),
           ("secondary: k saved to day 120", lambda r: -float(r["effect_k_infected_end"]), 2),
           ("secondary: group payoff gained to day 120", lambda r: float(r["effect_group_payoff_rest"]), 1))


def world_means(rows, f):
    out = {}
    for r in rows:
        out.setdefault(int(r["world"]), []).append(f(r))
    return {w: float(np.mean(v)) for w, v in out.items()}


def ci(rows, f):
    means = world_means(rows, f)
    return bootstrap_world_mean_ci([means[w] for w in sorted(means)]) if len(means) > 1 else None


def paired(first, second, f):
    a, b = world_means(first, f), world_means(second, f)
    common = sorted(set(a) & set(b))
    return paired_world_mean_ci([a[w] for w in common], [b[w] for w in common]) if len(common) > 1 else None


def fmt(result, digits=2):
    if result is None:
        return "n/a"
    mean, (low, high) = result
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def old_ipw():
    """Step 4's IPW reanalysis: '14 days, low - high' per cell, from readings_ipw.txt (the check)."""
    out, cell = {}, None
    for line in IPW.read_text().splitlines():
        if line.startswith("=== v07125"):
            cell = line.split()[1].rstrip(":")
        match = re.match(r"\s+14 days, low - high:.*IPW (\S+ \[\S+ \S+\])", line)
        if match and cell:
            out[cell] = match.group(1)
    return out


def main():
    log = (D / "log_e3_why_v2.txt").read_text()
    print(f"log: {log.count('base = saved E3 rows PASS')} job lines with the base gate PASS "
          f"({log.count('first row = intervene PASS')} effects jobs with every forced-run gate PASS); "
          f"{'hashes unchanged' if 'hashes unchanged' in log else 'NO hashes-unchanged line'}; "
          f"{'FAIL lines present' if 'FAIL' in log else 'no FAIL line'}")
    cuts = {r["cell"]: r for r in csv.DictReader(open(D / "n_cut_points.csv"))}
    ipw = old_ipw()
    summary = []
    for setting, lam in CELLS:
        cell = cell_name(setting, lam)
        rows, states = [], []
        for world in range(WORLDS):
            rows += list(csv.DictReader(open(D / f"effects_{cell}_w{world:02d}.csv")))
            states += list(csv.DictReader(open(D / f"states_{cell}_w{world:02d}.csv")))
        same = ([(r["world"], r["run"], r["day"], r["community"]) for r in rows]
                == [(r["world"], r["run"], r["day"], r["community"]) for r in states])
        q1, q2 = float(cuts[cell]["q1"]), float(cuts[cell]["q2"])
        n = np.array([float(r["neighbor"]) for r in rows])
        bins = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
        m, c = CELLS[(setting, lam)][2:]
        print(f"\n=== {cell}: setting {setting}, lambda {lam}, E3 (m {m:g}, c {c:g}); {len(rows)} states "
              f"(effects = states file: {'yes' if same else 'NO'}); N cut points {q1:.2f} / {q2:.2f}")
        groups = [[r for r, b in zip(rows, bins) if b == i] for i in range(3)]
        for name, sub in zip(BINS, groups):
            print(f"  {name}: {len(sub)} states, {len({r['world'] for r in sub})} worlds, mean N "
                  f"{np.mean([float(r['neighbor']) for r in sub]):.2f}, O = 1 in "
                  f"{np.mean([r['own'] == '1' for r in sub]):.0%}, E3 waits in "
                  f"{np.mean([r['e3_rotates'] == '0' for r in sub]):.0%}")
            for label, f, digits in COLUMNS:
                print(f"    {label:<50} {fmt(ci(sub, f), digits)}")
        low, high = groups[0], groups[2]
        primary = paired(low, high, PRIMARY[1])
        verdict = "holds" if primary and primary[1][0] > 0 else "does not hold"
        print(f"  low - high, k saved 14 days (PRIMARY): {fmt(primary)} -> 'the benefit falls with N' {verdict}")
        print(f"  low - high, day d (exact):             {fmt(paired(low, high, COLUMNS[1][1]), 3)}")
        print(f"  low - high, k saved to day 120 (sec.): {fmt(paired(low, high, COLUMNS[6][1]))}")
        print(f"  check, step 4 IPW 14 days low - high:  {ipw.get(cell, 'n/a')}")
        summary.append((cell, verdict, primary, ci(high, PRIMARY[1]), ipw.get(cell, "n/a")))
    print("\n=== Summary (PRIMARY): low - high of k's 14-day saving; high-N saving; step 4 IPW check")
    for cell, verdict, primary, high, check in summary:
        print(f"  {cell}: low - high {fmt(primary)} ({verdict}); high N {fmt(high)}; step 4 IPW {check}")


if __name__ == "__main__":
    main()
