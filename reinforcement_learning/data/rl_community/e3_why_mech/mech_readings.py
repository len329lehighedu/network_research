"""Readings of the step 4 mechanism diagnostic (DECISIONS 'Step 4 mechanism diagnostic', fixed before the run).

Every number is (arm where k rotates on day d) - (arm where it waits), shown with the sign flipped where a
'saved' reading is easier (infections saved > 0 = the rotation lowered infections). Designs:
  fb = E3 reacts after day d (step 4's design); fx = the base decisions are replayed (no rule reaction).
Intervals: world bootstrap (bootstrap_world_mean_ci, 10,000 draws, seed 4040), states averaged within world;
fb - fx is paired by world. N terciles: step 4's n_cut_points.csv (fixed before any forced run).

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_mech/mech_readings.py \
        | tee reinforcement_learning/data/rl_community/e3_why_mech/readings_mech.txt
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.e3_wait import CELLS, OUT_DIR as STEP4_DIR, WORLDS, cell_name

MECH_DIR = Path("reinforcement_learning/data/rl_community/e3_why_mech")
KEYS = ("world", "run", "day", "community", "own", "neighbor", "e3_rotates")
BINS = ("low N", "middle N", "high N")


def value(row, expression):
    """expression: a column name, or a sum 'a+b' of columns, optionally with a leading '-' (flip the sign)."""
    sign = -1.0 if expression.startswith("-") else 1.0
    return sign * sum(float(row[c]) for c in expression.lstrip("-").split("+"))


def by_world(rows, expression):
    out = {}
    for r in rows:
        x = value(r, expression)
        if not np.isnan(x):
            out.setdefault(int(r["world"]), []).append(x)
    return {w: float(np.mean(v)) for w, v in out.items()}


def ci(rows, expression):
    means = by_world(rows, expression)
    if len(means) < 2:
        return None
    return bootstrap_world_mean_ci([means[w] for w in sorted(means)])


def paired(rows, first, second):
    a, b = by_world(rows, first), by_world(rows, second)
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    return paired_world_mean_ci([a[w] for w in common], [b[w] for w in common])


def fmt(result, digits=2):
    if result is None:
        return "n/a"
    mean, (low, high) = result
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def later(design):
    """k + others' infected person-days saved on mornings d+15..120 (sign flipped: saved > 0)."""
    return "-" + "+".join(f"{design}_{w}" for w in ("k_inf_w2", "k_inf_w3", "o_inf_w2", "o_inf_w3"))


def block(rows):
    print(f"      states {len(rows)}, worlds {len({r['world'] for r in rows})}, mean N "
          f"{np.mean([float(r['neighbor']) for r in rows]):.2f}, E3 waits in "
          f"{np.mean([r['e3_rotates'] == '0' for r in rows]):.0%}, O = 1 in {np.mean([r['own'] == '1' for r in rows]):.0%}")
    print(f"      (a) day d, new infections saved (exact):  k {fmt(ci(rows, '-dayd_k_newinf'), 3)}   "
          f"others {fmt(ci(rows, '-dayd_o_newinf'), 3)}")
    for name, label in (("k_inf_w1", "k, days 1-14"), ("k_inf_w2+k_inf_w3", "k, days 15-end"),
                        ("o_inf_w1", "others, days 1-14"), ("o_inf_w2+o_inf_w3", "others, days 15-end")):
        print(f"      infections saved, {label:<20} fb {fmt(ci(rows, '-fb_' + name.replace('+', '+fb_')))}   "
              f"fx {fmt(ci(rows, '-fx_' + name.replace('+', '+fx_')))}")
    print(f"      (b) later infections saved, k + others (days 15-end): fb {fmt(ci(rows, later('fb')))}   "
          f"fx {fmt(ci(rows, later('fx')))}   fb - fx {fmt(paired(rows, later('fb'), later('fx')))}")
    print(f"      (c) Follower-days after d:   k fb {fmt(ci(rows, 'fb_k_fol_days'), 1)} fx {fmt(ci(rows, 'fx_k_fol_days'), 1)}"
          f"   others fb {fmt(ci(rows, 'fb_o_fol_days'), 1)} fx {fmt(ci(rows, 'fx_o_fol_days'), 1)}")
    print(f"          Followers at day 120:    k fb {fmt(ci(rows, 'fb_k_fol_end'))} fx {fmt(ci(rows, 'fx_k_fol_end'))}")
    print(f"          attendance after d:      k fb {fmt(ci(rows, 'fb_k_att_later'), 1)} fx {fmt(ci(rows, 'fx_k_att_later'), 1)}"
          f"   others fb {fmt(ci(rows, 'fb_o_att_later'), 1)} fx {fmt(ci(rows, 'fx_o_att_later'), 1)}")
    print(f"          later rotation days (fb): k {fmt(ci(rows, 'fb_k_rot_later'))}   others {fmt(ci(rows, 'fb_o_rot_later'))}")
    print(f"      group payoff gained: fb {fmt(ci(rows, 'fb_group'), 1)}   fx {fmt(ci(rows, 'fx_group'), 1)}")
    weeks = []
    for week in range(1, 9):
        expression = f"-fb_k_wk{week}+fb_o_wk{week}"
        fixed = f"-fx_k_wk{week}+fx_o_wk{week}"
        weeks.append(f"wk{week} {np.nanmean([value(r, expression) for r in rows]):+.2f}/"
                     f"{np.nanmean([value(r, fixed) for r in rows]):+.2f}")
    print("      weekly k + others infected person-days saved, fb/fx (state means, no CI): " + ", ".join(weeks))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=MECH_DIR)
    parser.add_argument("--worlds", type=int, default=WORLDS)
    parser.add_argument("--cells", nargs="*", default=None)
    args = parser.parse_args()
    log = args.dir / "log_mech.txt"
    if log.exists():
        text = log.read_text()
        print(f"log: {text.count('G3 (one change) PASS')} jobs with G1-G3 PASS; "
              f"{'hashes unchanged' if 'hashes unchanged' in text else 'NO hashes-unchanged line'}; "
              f"{'FAIL lines present' if 'FAIL' in text else 'no FAIL line'}")
    cuts = {r["cell"]: r for r in csv.DictReader(open(STEP4_DIR / "n_cut_points.csv"))}
    verdicts = []
    for setting, lam in CELLS:
        cell = cell_name(setting, lam)
        if args.cells and cell not in args.cells:
            continue
        rows, step4, files = [], [], 0
        for world in range(args.worlds):
            path = args.dir / f"mech_{cell}_w{world:02d}.csv"
            if path.exists():
                files += 1
                rows += list(csv.DictReader(open(path)))
                step4 += list(csv.DictReader(open(STEP4_DIR / f"effects_{cell}_w{world:02d}.csv")))
        same = [[r[k] for k in KEYS] for r in rows] == [[r[k] for k in KEYS] for r in step4]
        q1, q2 = float(cuts[cell]["q1"]), float(cuts[cell]["q2"])
        n = np.array([float(r["neighbor"]) for r in rows])
        bins = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
        m, c = CELLS[(setting, lam)][2:]
        print(f"\n=== {cell}: setting {setting}, lambda {lam}, E3 (m {m:g}, c {c:g}); {files} files, {len(rows)} states, "
              f"states = step 4 rows: {'yes' if same else 'NO'}")
        for b, name in enumerate(BINS):
            print(f"    {name}:")
            block([r for r, bb in zip(rows, bins) if bb == b])
        high = [r for r, bb in zip(rows, bins) if bb == 2]
        fx, diff = ci(high, later("fx")), paired(high, later("fb"), later("fx"))
        if fx is None or diff is None:
            verdicts.append((cell, "n/a"))
            continue
        fx_below, diff_below = fx[1][1] < 0, diff[1][1] < 0
        if fx_below:
            verdict = "the harm exists WITHOUT the rule (fx CI below 0)"
        elif diff_below:
            verdict = "the rule's later reaction explains the harm (fx not below 0, fb - fx below 0)"
        else:
            verdict = "neither (fx not below 0, fb - fx not below 0)"
        verdicts.append((cell, f"high N later saved: fb {fmt(ci(high, later('fb')))}, fx {fmt(fx)}, "
                               f"fb - fx {fmt(diff)} -> {verdict}"))
    print("\n=== Fixed reading at high N (R-b)")
    for cell, verdict in verdicts:
        print(f"  {cell}: {verdict}")


if __name__ == "__main__":
    main()
