"""Selection check of step 4 and the mechanism diagnostic: the same readings with and without inverse
probability weights (2026-12-07; see count_candidates.py for why).

A state of (run, community) was drawn with probability 1 / n_candidates, where n_candidates counts that
community's O = 1-2 days 0..106 in the BASE run, future days included. Weight w = n_candidates per state:
within a world the IPW mean is sum(w * effect) / sum(w), the mean over every candidate day of every run.
Intervals: world bootstrap (bootstrap_world_mean_ci, seed 4040) on the per-world means; low - high and
fb - fx paired by world. 'saved' = the sign-flipped effect (rotation lowered infections when > 0).

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_mech/ipw_readings.py \
        | tee reinforcement_learning/data/rl_community/e3_why_mech/readings_ipw.txt
"""

import csv
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.e3_wait import CELLS, OUT_DIR as STEP4_DIR, WORLDS, cell_name

MECH_DIR = Path("reinforcement_learning/data/rl_community/e3_why_mech")
BINS = ("low N", "middle N", "high N")
OUTCOMES = (("k saved, 14 days", lambda r: -float(r["effect_k_infected_14"])),
            ("k saved, to day 120", lambda r: -float(r["effect_k_infected_end"])),
            ("others saved, to day 120", lambda r: -float(r["effect_others_infected_end"])),
            ("group payoff gained", lambda r: float(r["effect_group_payoff_rest"])),
            ("day d new infections saved, k (exact)", lambda r: -float(r["dayd_k_newinf"])),
            ("later k+others saved, fb (days 15-end)",
             lambda r: -sum(float(r[f"fb_{c}"]) for c in ("k_inf_w2", "k_inf_w3", "o_inf_w2", "o_inf_w3"))),
            ("later k+others saved, fx (days 15-end)",
             lambda r: -sum(float(r[f"fx_{c}"]) for c in ("k_inf_w2", "k_inf_w3", "o_inf_w2", "o_inf_w3"))))


def world_means(rows, f, weighted):
    num, den = {}, {}
    for r in rows:
        w = float(r["n_candidates"]) if weighted else 1.0
        world = int(r["world"])
        num[world] = num.get(world, 0.0) + w * f(r)
        den[world] = den.get(world, 0.0) + w
    return {world: num[world] / den[world] for world in num}


def ci(rows, f, weighted):
    means = world_means(rows, f, weighted)
    return bootstrap_world_mean_ci([means[w] for w in sorted(means)]) if len(means) > 1 else None


def paired(first_rows, second_rows, f, weighted):
    a, b = world_means(first_rows, f, weighted), world_means(second_rows, f, weighted)
    common = sorted(set(a) & set(b))
    return paired_world_mean_ci([a[w] for w in common], [b[w] for w in common]) if len(common) > 1 else None


def fmt(result, digits=2):
    if result is None:
        return "n/a"
    mean, (low, high) = result
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def main():
    cuts = {r["cell"]: r for r in csv.DictReader(open(STEP4_DIR / "n_cut_points.csv"))}
    summary = []
    for setting, lam in CELLS:
        cell = cell_name(setting, lam)
        rows = []
        for world in range(WORLDS):
            effects = list(csv.DictReader(open(STEP4_DIR / f"effects_{cell}_w{world:02d}.csv")))
            mech = list(csv.DictReader(open(MECH_DIR / f"mech_{cell}_w{world:02d}.csv")))
            counts = {(r["run"], r["community"]): r for r in
                      csv.DictReader(open(MECH_DIR / f"candidates_{cell}_w{world:02d}.csv"))}
            if [(r["run"], r["community"], r["day"]) for r in effects] != [(r["run"], r["community"], r["day"])
                                                                           for r in mech]:
                raise SystemExit(f"{cell} world {world}: step 4 and mechanism rows differ")
            for e, mrow in zip(effects, mech):
                count = counts[(e["run"], e["community"])]
                rows.append({**e, **{k: v for k, v in mrow.items() if k not in e}, **count})
        q1, q2 = float(cuts[cell]["q1"]), float(cuts[cell]["q2"])
        n = np.array([float(r["neighbor"]) for r in rows])
        bins = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
        w = np.array([float(r["n_candidates"]) for r in rows])
        later = np.array([float(r["n_later_candidates"]) for r in rows])
        base_k_end = np.array([float(r["base_k_infected_end"]) for r in rows])
        print(f"\n=== {cell}: {len(rows)} states; candidate days per (run, community): median {np.median(w):.0f}, "
              f"IQR {np.percentile(w, 25):.0f}-{np.percentile(w, 75):.0f}")
        print(f"  selection signature: corr(base arm's k infected d+1..120, candidate days after d) = "
              f"{np.corrcoef(base_k_end, later)[0, 1]:+.2f}")
        for b, name in enumerate(BINS):
            sub = [r for r, bb in zip(rows, bins) if bb == b]
            print(f"  {name}: {len(sub)} states, E3 waits in {np.mean([r['e3_rotates'] == '0' for r in sub]):.0%}")
            for label, f in OUTCOMES:
                print(f"    {label:<42} unweighted {fmt(ci(sub, f, False))}   IPW {fmt(ci(sub, f, True))}")
        low = [r for r, bb in zip(rows, bins) if bb == 0]
        high = [r for r, bb in zip(rows, bins) if bb == 2]
        f_k_end = OUTCOMES[1][1]
        f_fb, f_fx = OUTCOMES[5][1], OUTCOMES[6][1]
        fixed_u, fixed_w = paired(low, high, f_k_end, False), paired(low, high, f_k_end, True)
        print(f"  FIXED READING (k saved to day 120, low - high): unweighted {fmt(fixed_u)}   IPW {fmt(fixed_w)}")
        print(f"  14 days, low - high:                            unweighted "
              f"{fmt(paired(low, high, OUTCOMES[0][1], False))}   IPW {fmt(paired(low, high, OUTCOMES[0][1], True))}")
        fb_minus_fx = (lambda r: f_fb(r) - f_fx(r))
        print(f"  high N, fb - fx (rule reaction):                unweighted {fmt(ci(high, fb_minus_fx, False))}   "
              f"IPW {fmt(ci(high, fb_minus_fx, True))}")
        summary.append((cell, fixed_u, fixed_w, ci(high, f_fb, True), ci(high, f_fx, True)))
    print("\n=== Summary: fixed reading, unweighted vs IPW; high-N later k+others saved with IPW (fb, fx)")
    for cell, u, wtd, fb, fx in summary:
        print(f"  {cell}: {fmt(u)} -> IPW {fmt(wtd)};  high N later saved IPW: fb {fmt(fb)}, fx {fmt(fx)}")


if __name__ == "__main__":
    main()
