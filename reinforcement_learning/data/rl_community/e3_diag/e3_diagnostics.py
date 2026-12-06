"""D10 stage 1 follow-up diagnostics (2026-12-05, NOT fixed before the run; saved data only, no new simulation).

Why: the screen passed 3/3, but 2 of the 3 screen-cell picks sit on the c = 0.5 edge of the grid (S3 in NOTES.md),
and a pick among 15 rules is biased upward. Le Minh (2026-12-05 00:20) allowed simple diagnostics in S2-S4.
  A. Leave-one-world-out (LOWO): for each validation world w, pick the E3 rule and the D8 rule on the other 19 worlds,
     score E3 pick - D8 pick on w. 20 out-of-sample differences -> mean, world-bootstrap CI. Removes the selection
     bias of the screen (both families are picked, so both biases are removed). Also how stable the picks are.
  B. Plateau: how many of the 15 E3 rules beat the best D8 rule on the validation mean.
  C. Edge bracketing: c = 0 is known without running it (G2: E3 (m <= 1, 0) = m1, E3 (1.5, 0) = m2), so a pick at
     c = 0.5 has a measured neighbour on both sides. Pick - c0 neighbour and pick - c0.75 neighbour, world-paired.
  D. Decomposition of pick - m1 / m2 / best D8 (run means): group_payoff = 2 v active_edge_days
     - c (24000 - attendance_person_days) - L_day infected_person_days (identity checked on the rows, max error printed).
  E. Caps of the E3 pick, N_cap(O) = (O - m) / c (rotate iff N <= cap), next to the PPO II pick's greedy caps
     (ppo_step3_sig/readings_n_caps.txt, follow 0.6) at the 0.75 cells.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_diagnostics.py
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
E3_M, E3_C = (0.5, 1, 1.5), (0.5, 0.75, 1, 1.25, 1.5)
def e3(m, c): return f"rule_e3_m{m:g}_c{c:.2f}"
E3_RULES = [e3(m, c) for m in E3_M for c in E3_C]
POP, DAYS = 200, 120
# PPO II validation pick, greedy N_cap at O = 1/2/3/4, follow 0.6 (readings_n_caps.txt, '*' column).
PPO_CAPS = {0: "0.60/2.12/>4/>4", 0.025: "0.52/1.44/2.44/3.48", 0.05: "0.64/2.40/>4/>4", 0.1: "0.28/1.20/2.20/3.24"}

suffix, key = SIGNAL_SETTINGS["II"]
d8 = ALL_RULES + e1_rules(key) + E2_RULES
data = load(ROOT, 120, suffix)["validation"]
name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_p050_lag2\.csv$")
cells = set()
for path in sorted(glob.glob(str(HERE / "e3_validation_*_d120_p050_lag2.csv"))):
    match = name.search(path)
    cell = (int(match.group(1)) / 100_000, int(match.group(2)) / 1000, int(match.group(3)) / 1000)
    cells.add(cell)
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            data[cell][row["policy"]][int(match.group(4))].append(row)
cells = sorted(cells)
assert all(len(data[c][p]) == 20 and all(len(x) == 25 for x in data[c][p].values()) for c in cells for p in E3_RULES)

print("## A. Leave-one-world-out: E3 pick - D8 pick on the held-out world (no selection bias)\n")
print("| v/vdom | lam | LOWO E3 - D8 | screen (in-sample) E3 - D8 | E3 picks over 20 folds | D8 picks over 20 folds |")
print("|---|---|---|---|---|---|")
for cell in cells:
    val = data[cell]
    wm = {p: world_means(val, p) for p in d8 + E3_RULES}
    diffs, e3_picks, d8_picks = [], Counter(), Counter()
    for w in range(20):
        rest = {p: np.delete(wm[p], w).mean() for p in wm}
        pe, pd = pick_best(rest, E3_RULES), pick_best(rest, d8)
        diffs.append(wm[pe][w] - wm[pd][w])
        e3_picks[pe.removeprefix("rule_e3_")] += 1
        d8_picks[pd.removeprefix("rule_")] += 1
    mean, ci = paired_world_mean_ci(np.array(diffs), np.zeros(20))
    full = {p: wm[p].mean() for p in wm}
    insample = paired(val, pick_best(full, E3_RULES), pick_best(full, d8))
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {fmt(mean, ci, int((np.array(diffs) > 0).sum()))} | "
          f"{fmt(*insample)} | {dict(e3_picks.most_common())} | {dict(d8_picks.most_common())} |")

print("\n## B. Plateau: E3 rules above the best D8 rule / above m1 (validation means, of 15)\n")
for cell in cells:
    val = data[cell]
    s = {p: run_mean(val, p) for p in d8 + E3_RULES}
    best = pick_best(s, d8)
    print(f"- {cell[0] / V_DOM:.2f}/{cell[1]:g}: > best D8 ({best.removeprefix('rule_')}) "
          f"{sum(s[p] > s[best] for p in E3_RULES)}/15, > m1 {sum(s[p] > s['rule_cases_m1'] for p in E3_RULES)}/15; "
          f"by m row (> best D8): " + ", ".join(f"m{m:g} {sum(s[e3(m, c)] > s[best] for c in E3_C)}/5" for m in E3_M))

print("\n## C. Edge bracketing of picks at c = 0.5 (c0 neighbour = the m rule, by G2)\n")
for cell in cells:
    val = data[cell]
    s = {p: run_mean(val, p) for p in E3_RULES}
    pick = pick_best(s, E3_RULES)
    m, c = (float(x) for x in re.match(r"rule_e3_m([\d.]+)_c([\d.]+)", pick).groups())
    if c != 0.5:
        continue
    c0 = "rule_cases_m1" if m <= 1 else "rule_cases_m2"
    print(f"- {cell[0] / V_DOM:.2f}/{cell[1]:g} pick {pick.removeprefix('rule_')}: - c0 ({c0.removeprefix('rule_')}) "
          f"{fmt(*paired(val, pick, c0))} | - c0.75 {fmt(*paired(val, pick, e3(m, 0.75)))}"
          + "".join(f" | - m{mm:g} c0.5 {fmt(*paired(val, pick, e3(mm, 0.5)))}" for mm in E3_M if mm != m))

print("\n## D. Decomposition (run means, group units): d payoff = contact + home + infection\n")
print("| v/vdom | lam | vs | d payoff | contact 2v de | home c da | infection -L di | d infected p-days | d rotating share |")
print("|---|---|---|---|---|---|---|---|---|")
worst = 0.0
for cell in cells:
    val = data[cell]
    s = {p: run_mean(val, p) for p in d8 + E3_RULES}
    pick, best = pick_best(s, E3_RULES), pick_best(s, d8)
    row0 = next(iter(val[pick].values()))[0]
    v, c, L = float(row0["v"]), float(row0["c"]), float(row0["L_day"])
    for p in E3_RULES + d8:
        for rows in val[p].values():
            for r in rows:
                g = (2 * v * float(r["active_edge_days"]) - c * (POP * DAYS - float(r["attendance_person_days"]))
                     - L * float(r["infected_person_days"]))
                worst = max(worst, abs(g - float(r["group_payoff"])))
    mean = {col: {p: run_mean(val, p, col) for p in (pick, "rule_cases_m1", "rule_cases_m2", best)}
            for col in ("group_payoff", "active_edge_days", "attendance_person_days", "infected_person_days", "rotating_share")}
    for other in dict.fromkeys(("rule_cases_m1", "rule_cases_m2", best)):
        d = {col: mean[col][pick] - mean[col][other] for col in mean}
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {pick.removeprefix('rule_e3_')} - {other.removeprefix('rule_')} "
              f"| {d['group_payoff']:+.0f} | {2 * v * d['active_edge_days']:+.0f} | {c * d['attendance_person_days']:+.0f} "
              f"| {-L * d['infected_person_days']:+.0f} | {d['infected_person_days']:+.1f} | {d['rotating_share']:+.3f} |")
print(f"\nidentity check: max |formula - group_payoff| over every row = {worst:.2e}")

print("\n## E. Caps N_cap(O) = (O - m) / c of the E3 pick vs the PPO II pick's greedy caps (follow 0.6), 0.75 cells\n")
for cell in cells:
    if round(cell[0] / V_DOM, 2) != 0.75:
        continue
    s = {p: run_mean(data[cell], p) for p in E3_RULES}
    pick = pick_best(s, E3_RULES)
    m, c = (float(x) for x in re.match(r"rule_e3_m([\d.]+)_c([\d.]+)", pick).groups())
    print(f"- lam {cell[1]:g}: E3 pick {pick.removeprefix('rule_e3_')} caps "
          + "/".join(f"{(o - m) / c:.2f}" for o in (1, 2, 3, 4)) + f" | PPO II pick {PPO_CAPS[cell[1]]}")

print("\n## F. Compliance (run means): follow_rate, final_mean_willingness; pick vs m1 / m2 / never\n")
print("| v/vdom | lam | policy | rotating share | follow rate | final willingness | infected p-days |")
print("|---|---|---|---|---|---|---|")
for cell in cells:
    val = data[cell]
    s = {p: run_mean(val, p) for p in E3_RULES}
    pick = pick_best(s, E3_RULES)
    for p in (pick, "rule_cases_m1", "rule_cases_m2", "rule_never"):
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {p.removeprefix('rule_')} | {run_mean(val, p, 'rotating_share'):.3f} "
              f"| {run_mean(val, p, 'follow_rate'):.3f} | {run_mean(val, p, 'final_mean_willingness'):.3f} "
              f"| {run_mean(val, p, 'infected_person_days'):.1f} |")
