"""Readings of D10-I (DECISIONS 2026-12-05 'D10-I'), fixed before the batch ran: E3 on SETTING I validation.

Per cell, on the 500 validation runs (20 training worlds x 25 runs):
  - G1 (full): never / m1 / m2 in the E3 files = the saved setting I `_signal` rows, run for run;
  - E3 pick, best D8 rule (setting I n* grid), E3 pick - best D8, - m1 (world-paired), rotating shares;
  - context: PPO I pick's validation score - best D8 (mean only, picked on the same runs);
  - leave-one-world-out E3 pick - D8 pick, and the plateau (E3 rules above the best D8 rule, of 15);
  - screen: E3 pick - best D8 > 0 in >= 2 of 0.75 / lambda 0.025, 0.05, 0.1 -> setting I eval needed (new decision);
    otherwise STOP (raising the bar does not pay with true counts).
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_readings_I.py
"""
import csv
import glob
import re
from collections import Counter
from pathlib import Path

import numpy as np

from network_communities import paired_world_mean_ci
from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules,
                                                              fmt, load, paired, pick_best, run_mean, world_means)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NIGHT = ROOT / "ppo_step3_sig"
E3_RULES = [f"rule_e3_m{m:g}_c{c:.2f}" for m in (0.5, 1, 1.5) for c in (0.5, 0.75, 1, 1.25, 1.5)]
SCREEN_CELLS = [(0.07125, 0.025, 0.01), (0.07125, 0.05, 0.01), (0.07125, 0.1, 0.01)]

suffix, key = SIGNAL_SETTINGS["I"]
d8 = ALL_RULES + e1_rules(key) + E2_RULES
data = load(ROOT, 120, suffix)["validation"]

name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_setI\.csv$")
g1_rows, g1_bad, files = 0, 0, Counter()
for path in sorted(glob.glob(str(HERE / "e3_validation_*_d120_setI.csv"))):
    m = name.search(path)
    cell = (int(m.group(1)) / 100_000, int(m.group(2)) / 1000, int(m.group(3)) / 1000)
    world = int(m.group(4))
    files[cell] += 1
    saved = {(r["run"], r["policy"]): r for p in ("rule_never", "rule_cases_m1", "rule_cases_m2") for r in data[cell][p][world]}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            data[cell][row["policy"]][world].append(row)
        else:
            old = saved[row["run"], row["policy"]]
            g1_rows += 1
            g1_bad += (float(old["group_payoff"]) != float(row["group_payoff"]) or old["rotating_path"] != row["rotating_path"])
print(f"G1 (full, setting I): {g1_bad} of {g1_rows} pairing rows differ from the saved setting I validation rows")
print("files per cell:", {f"{c[0] / V_DOM:.2f}/{c[1]:g}": n for c, n in sorted(files.items())})


def ppo_validation(cell):
    v, lam, eps = cell
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"
    scores = [float(r["val_payoff"]) for p in glob.glob(str(NIGHT / f"community_ppo_{tag}_ent0b60sig_lr*_val.csv"))
              for r in csv.DictReader(open(p))]
    return max(scores) if scores else float("nan")


def complete(cell):
    return all(len(data[cell][p]) == 20 and all(len(x) == 25 for x in data[cell][p].values()) for p in E3_RULES)


print("\n## Setting I: E3 pick vs best D8 rule, validation (500 runs, world-paired)\n")
print("| v/vdom | lam | best D8 | E3 pick | E3 - best D8 | E3 - m1 | rot E3 / m1 / best D8 | PPO I pick - best D8 (mean) "
      "| LOWO E3 - D8 | plateau (> best D8, of 15) |")
print("|---|---|---|---|---|---|---|---|---|---|")
screen = screened = 0
for cell in sorted(files):
    val = data[cell]
    if not complete(cell):
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | incomplete ({files[cell]} files) |")
        continue
    scores = {p: run_mean(val, p) for p in d8 + E3_RULES}
    best_d8, best_e3 = pick_best(scores, d8), pick_best(scores, E3_RULES)
    d = paired(val, best_e3, best_d8)
    if cell in SCREEN_CELLS:
        screen += d[0] > 0
        screened += 1
    wm = {p: world_means(val, p) for p in d8 + E3_RULES}
    diffs = []
    for w in range(20):
        rest = {p: np.delete(wm[p], w).mean() for p in wm}
        diffs.append(wm[pick_best(rest, E3_RULES)][w] - wm[pick_best(rest, d8)][w])
    lowo = paired_world_mean_ci(np.array(diffs), np.zeros(20))
    rot = [run_mean(val, p, "rotating_share") for p in (best_e3, "rule_cases_m1", best_d8)]
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {best_d8.removeprefix('rule_')} | {best_e3.removeprefix('rule_')} "
          f"| {fmt(*d)} | {fmt(*paired(val, best_e3, 'rule_cases_m1'))} | {rot[0]:.3f} / {rot[1]:.3f} / {rot[2]:.3f} "
          f"| {ppo_validation(cell) - scores[best_d8]:+.0f} | {fmt(*lowo, int((np.array(diffs) > 0).sum()))} "
          f"| {sum(scores[p] > scores[best_d8] for p in E3_RULES)}/15 |")
print(f"\nScreen (E3 pick - best D8 > 0 at 0.75 / lambda 0.025, 0.05, 0.1): {screen}/{screened} complete cells -> "
      + ("SETTING I EVAL NEEDED (new decision)" if screen >= 2 else
         "STOP (raising the bar does not pay with true counts)" if screened == 3 else "screen cells incomplete"))

print("\n## Every E3 rule minus m1 (setting I validation run means), rows m, columns c = 0.5 .. 1.5\n")
for cell in sorted(files):
    if not complete(cell):
        continue
    val = data[cell]
    m1 = run_mean(val, "rule_cases_m1")
    print(f"{cell[0] / V_DOM:.2f}/{cell[1]:g}")
    for m in (0.5, 1, 1.5):
        print(f"   m {m:<4g}" + "".join(f"{run_mean(val, f'rule_e3_m{m:g}_c{c:.2f}') - m1:+8.0f}" for c in (0.5, 0.75, 1, 1.25, 1.5)))
