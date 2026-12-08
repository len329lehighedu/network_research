"""Readings of Q2 / D-b (DECISIONS 'Q2 / D-b', fixed before the run): step 4's toggle on 8x25, ring10 and uniform10.

8x25 = `../e3_why_v2/` (step 4's standard method); ring10, uniform10 = this folder. Every effect is (k rotates on
day d) - (k waits), signed so that 'saved' > 0 = the rotation lowered infections, 'lost' > 0 = it cost contacts,
'gained' > 0 = it raised the group payoff. Intervals: world bootstrap (bootstrap_world_mean_ci, 10,000 draws,
seed 4040) on per-world means; low - high paired by world; 10x20 - 8x25 paired by world (world i of every network
uses the same seed: same initial cases and run streams).
(R1) per network and cell: low - high N of k's 14-day saving, CI above 0 -> 'the benefit falls with N'.
(R2) per network and cell: k's 14-day saving in the HIGH-N tercile, CI above 0 -> 'at high N a rotation still
     protects k'. If R2 holds in setting I on a 10x20 network (on 8x25 it does not), waiting there gives up real
     protection.
Secondary: matched N (states with N above the 8x25 cell's high cut point), 10x20 - 8x25 at high N.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/readings_net.py \
        | tee reinforcement_learning/data/rl_community/e3_why_net/readings_e3_why_net.txt
"""

import csv
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.e3_wait import CELLS, WORLDS, cell_name

RL = Path("reinforcement_learning/data/rl_community")
FOLDERS = {"8x25": RL / "e3_why_v2", "ring10": RL / "e3_why_net" / "ring10", "uniform10": RL / "e3_why_net" / "uniform10"}
BINS = ("low N", "middle N", "high N")
K14 = lambda r: -float(r["effect_k_infected_14"])
COLUMNS = (("k infected person-days saved, 14 days", K14, 2),
           ("  day d new infections saved in k (exact)", lambda r: -float(r["effect_k_newinf_dayd"]), 3),
           ("others' infected person-days saved, 14 days", lambda r: -float(r["effect_others_infected_14"]), 2),
           ("k contacts lost, days d..d+13", lambda r: -float(r["effect_k_contacts_14"]), 1),
           ("k Followers lost by day d+14", lambda r: -float(r["effect_k_followers_14"]), 2),
           ("group payoff gained, days d..d+13", lambda r: float(r["effect_group_payoff_14"]), 1))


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
    return (paired_world_mean_ci([a[w] for w in common], [b[w] for w in common]), len(common)) \
        if len(common) > 1 else (None, len(common))


def fmt(result, digits=2):
    if result is None:
        return "n/a"
    mean, (low, high) = result
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def sign(result):
    if result is None:
        return "n/a"
    return "above 0" if result[1][0] > 0 else ("below 0" if result[1][1] < 0 else "covers 0")


def load(network, setting, lam):
    folder, cell = FOLDERS[network], cell_name(setting, lam)
    rows, states = [], []
    for world in range(WORLDS):
        rows += list(csv.DictReader(open(folder / f"effects_{cell}_w{world:02d}.csv")))
        states += list(csv.DictReader(open(folder / f"states_{cell}_w{world:02d}.csv")))
    same = [(r["world"], r["run"], r["day"], r["community"]) for r in rows] == \
           [(r["world"], r["run"], r["day"], r["community"]) for r in states]
    cuts = {r["cell"]: r for r in csv.DictReader(open(folder / "n_cut_points.csv"))}[cell]
    q1, q2 = float(cuts["q1"]), float(cuts["q2"])
    n = np.array([float(r["neighbor"]) for r in rows])
    bins = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
    return rows, [[r for r, b in zip(rows, bins) if b == i] for i in range(3)], (q1, q2), same


def main():
    log = (RL / "e3_why_net" / "log_e3_why_net.txt").read_text()
    print(f"log: {log.count('base = saved E3 rows PASS')} job lines with the base gate PASS (expect 320), "
          f"{log.count('first row = intervene PASS')} effects jobs with every forced-run gate PASS (expect 160); "
          f"{'hashes unchanged' if 'hashes unchanged' in log else 'NO hashes-unchanged line'}; "
          f"{'FAIL lines present' if 'FAIL' in log else 'no FAIL line'}")
    r1, r2, matched, diffs = [], [], [], []
    for setting, lam in CELLS:
        cell = cell_name(setting, lam)
        data = {net: load(net, setting, lam) for net in FOLDERS}
        q2_8x25 = data["8x25"][2][1]
        print(f"\n=== setting {setting}, lambda {lam} (0.75 v_dom)")
        for net, (rows, groups, (q1, q2), same) in data.items():
            m, c = rows[0]["m"], rows[0]["c"]
            print(f"  -- {net}: E3 pick (m {float(m):g}, c {float(c):g}); {len(rows)} states (effects = states file: "
                  f"{'yes' if same else 'NO'}); N cut points {q1:.2f} / {q2:.2f}")
            for name, sub in zip(BINS, groups):
                print(f"    {name}: {len(sub)} states, {len({r['world'] for r in sub})} worlds, mean N "
                      f"{np.mean([float(r['neighbor']) for r in sub]):.2f}, O = 1 in "
                      f"{np.mean([r['own'] == '1' for r in sub]):.0%}, E3 waits in "
                      f"{np.mean([r['e3_rotates'] == '0' for r in sub]):.0%}")
                for label, f, digits in COLUMNS:
                    print(f"      {label:<46} {fmt(ci(sub, f), digits)}")
            low_high, _ = paired(groups[0], groups[2], K14)
            high = ci(groups[2], K14)
            above = [r for r in rows if float(r["neighbor"]) > q2_8x25]
            match = ci(above, K14) if len({r["world"] for r in above}) > 1 else None
            print(f"    R1 low - high, k 14-day saving: {fmt(low_high)} ({sign(low_high)})")
            print(f"    R2 high N, k 14-day saving:     {fmt(high)} ({sign(high)})")
            print(f"    matched N (N > 8x25's {q2_8x25:.2f}): {len(above)} states, k 14-day saving {fmt(match)}")
            r1.append((net, setting, lam, low_high))
            r2.append((net, setting, lam, high))
            matched.append((net, setting, lam, len(above), match))
        for net in ("ring10", "uniform10"):
            for label, f, digits in COLUMNS[:4]:
                diff, worlds = paired(data[net][1][2], data["8x25"][1][2], f)
                diffs.append((net, setting, lam, label.strip(), diff, worlds, digits))
                print(f"    {net} - 8x25, high N, {label.strip():<44} {fmt(diff, digits)} ({worlds} worlds)")
    print("\n=== R1: low - high of k's 14-day saving ('the benefit falls with N' iff above 0)")
    for net in FOLDERS:
        line = ", ".join(f"{s} lam {lam:g} {fmt(x)} ({sign(x)})" for n, s, lam, x in r1 if n == net)
        print(f"  {net:<9} {line}")
    print("\n=== R2: k's 14-day saving at HIGH N ('a rotation at high N still protects k' iff above 0)")
    for net in FOLDERS:
        line = ", ".join(f"{s} lam {lam:g} {fmt(x)} ({sign(x)})" for n, s, lam, x in r2 if n == net)
        print(f"  {net:<9} {line}")
    print("\n=== Q2 interpretation (setting I cells, where 8x25's high-N saving covers 0)")
    for net in ("ring10", "uniform10"):
        holds = [sign(x) == "above 0" for n, s, lam, x in r2 if n == net and s == "I"]
        print(f"  {net}: R2 above 0 in {sum(holds)} of 2 setting I cells -> "
              + ("waiting gives up real protection here (explains E3's fail)" if all(holds) else
                 "partial: in one cell only" if any(holds) else
                 "the high-N benefit is about 0, as on 8x25: not the cause of E3's fail"))
    print("\n=== Matched N (states with N above the 8x25 cell's high cut point): k's 14-day saving")
    for net in FOLDERS:
        print(f"  {net:<9} " + ", ".join(f"{s} lam {lam:g}: {k} states {fmt(x)}" for n, s, lam, k, x in matched if n == net))


if __name__ == "__main__":
    main()
