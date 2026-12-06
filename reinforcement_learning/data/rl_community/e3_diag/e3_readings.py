"""Readings of D10 stage 1 (DECISIONS 2026-12-04 'D10'), fixed before the batch ran.

Per setting II cell, on the 500 validation runs (20 training worlds x 25 runs):
  - G1 (full): rule_never / rule_cases_m1 / rule_cases_m2 in the E3 files equal the
    saved _p050_lag2_signal rows, run for run (group_payoff, rotating_path);
  - the E3 pick (best run mean among the 15) and the best D8 rule (every family:
    always, never, first T, m, E1, E2), and E3 pick - best D8, E3 pick - m1 / m2,
    world-paired bootstrap;
  - rotating share of the E3 pick, m1, m2;
  - context only: the PPO II pick's validation score (night batch val files, the
    same 500 runs, picked on them) - best D8, mean only;
  - the screen: E3 pick - best D8 > 0 in >= 2 of the cells 0.75 v_dom / lambda
    0.025, 0.05, 0.1 -> stage 2 (repo rule + eval); otherwise stop.
Picking among 15 more rules biases the maximum upward, so this is a screen only.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_readings.py
"""
import csv
import glob
import re
from pathlib import Path

from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules,
                                                              fmt, load, paired, pick_best, run_mean)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NIGHT = ROOT / "ppo_step3_sig"
E3_M, E3_C = (0.5, 1, 1.5), (0.5, 0.75, 1, 1.25, 1.5)
E3_RULES = [f"rule_e3_m{m:g}_c{c:.2f}" for m in E3_M for c in E3_C]
SCREEN_CELLS = [(0.07125, 0.025, 0.01), (0.07125, 0.05, 0.01), (0.07125, 0.1, 0.01)]

suffix, key = SIGNAL_SETTINGS["II"]
d8 = ALL_RULES + e1_rules(key) + E2_RULES
data = load(ROOT, 120, suffix)["validation"]

# Add the E3 files' rows to the same cells, under their own names; G1 on the pairing rows.
name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_p050_lag2\.csv$")
g1_rows, g1_bad, e3_files = 0, 0, {}
for path in sorted(glob.glob(str(HERE / "e3_validation_*_d120_p050_lag2.csv"))):
    match = name.search(path)
    if match is None:
        continue
    cell = (int(match.group(1)) / 100_000, int(match.group(2)) / 1000, int(match.group(3)) / 1000)
    e3_files[cell] = e3_files.get(cell, 0) + 1
    world = int(match.group(4))
    saved = {(int(r["run"]), r["policy"]): r for r in data[cell]["rule_never"][world]
             + data[cell]["rule_cases_m1"][world] + data[cell]["rule_cases_m2"][world]}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            data[cell][row["policy"]][world].append(row)
        else:
            old = saved[int(row["run"]), row["policy"]]
            g1_rows += 1
            g1_bad += (float(old["group_payoff"]) != float(row["group_payoff"])
                       or old["rotating_path"] != row["rotating_path"])

print(f"G1 (full): {g1_bad} of {g1_rows} pairing rows differ from the saved setting II validation rows")
print("files per cell:", {f"{c[0] / V_DOM:.2f}/{c[1]:g}": n for c, n in sorted(e3_files.items())})


def ppo_validation(cell):
    """Best validation score over the 4 seeds x (greedy, sample) of the night batch: the PPO II pick's score."""
    v, lam, eps = cell
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"
    scores = [float(r["val_payoff"]) for p in glob.glob(str(NIGHT / f"community_ppo_{tag}_ent0b60sig_p050_lag2_lr*_val.csv"))
              for r in csv.DictReader(open(p))]
    return max(scores) if scores else float("nan")


print("\n## E3 pick vs best D8 rule, setting II validation (500 runs, world-paired)\n")
print("| v/vdom | lam | best D8 | E3 pick | E3 - best D8 | E3 - m1 | E3 - m2 | rot E3 / m1 / m2 | PPO pick - best D8 (mean) |")
print("|---|---|---|---|---|---|---|---|---|")
screen = screened = 0
for cell in sorted(e3_files):
    val = data[cell]
    if any(len(val[p]) != 20 for p in E3_RULES):
        print(f"- {cell}: incomplete ({min(len(val[p]) for p in E3_RULES)} worlds)")
        continue
    scores = {p: run_mean(val, p) for p in d8 + E3_RULES}
    best_d8, best_e3 = pick_best(scores, d8), pick_best(scores, E3_RULES)
    d = paired(val, best_e3, best_d8)
    if cell in SCREEN_CELLS:
        screen += d[0] > 0
        screened += 1
    rot = [run_mean(val, p, "rotating_share") for p in (best_e3, "rule_cases_m1", "rule_cases_m2")]
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {best_d8.removeprefix('rule_')} | {best_e3.removeprefix('rule_')} "
          f"| {fmt(*d)} | {fmt(*paired(val, best_e3, 'rule_cases_m1'))} | {fmt(*paired(val, best_e3, 'rule_cases_m2'))} "
          f"| {rot[0]:.3f} / {rot[1]:.3f} / {rot[2]:.3f} | {ppo_validation(cell) - scores[best_d8]:+.0f} |")
print(f"\nScreen (E3 pick - best D8 > 0 at 0.75 / lambda 0.025, 0.05, 0.1): {screen}/{screened} complete cells -> "
      + ("STAGE 2 (repo rule + eval)" if screen >= 2 else
         "STOP (not captured by a linear rule)" if screened == 3 else "screen cells incomplete"))

print("\n## Every E3 rule minus m1 (validation run means), rows m, columns c\n")
for cell in sorted(e3_files):
    val = data[cell]
    if any(len(val[p]) != 20 for p in E3_RULES):
        continue
    m1 = run_mean(val, "rule_cases_m1")
    print(f"{cell[0] / V_DOM:.2f}/{cell[1]:g}  (c = " + ", ".join(f"{c:g}" for c in E3_C) + ")")
    for m in E3_M:
        print(f"   m {m:<4g}" + "".join(f"{run_mean(val, f'rule_e3_m{m:g}_c{c:.2f}') - m1:+8.0f}" for c in E3_C))
