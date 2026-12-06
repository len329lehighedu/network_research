"""D10 stage 2 readings (fixed in DECISIONS 'D10' S1 plan and 'D10 stage 2 GO', 2026-12-05, before the eval batch).

Setting II, 8 cells. Picks on VALIDATION (20 training worlds x 25 runs): the D8 rows from the saved
_p050_lag2_signal files, the E3 rows from the stage 1 files in this folder (gate S2-3: repo rows = these rows).
  old best = best D8 rule; E3 pick = best of the 15 E3 rules; new best = best of D8 + E3.
Judged on EVAL (20 eval worlds x 50 runs), world-paired bootstrap:
  new best - old best; E3 pick - PPO II pick (ppo_step3_sig eval file); E3 pick - m1; E3 pick - old best;
  the share of PPO's edge over the old best that E3 recovers (means only);
  decomposition of E3 pick - m1 and - old best (contact 2v dE, home c dA, infection -L dI), rotating share, follow,
  final willingness.
G1 (eval): never / m1 / m2 in the _e3 eval files = the saved _signal eval rows, run for run; nothing is read before
it shows 0 differences and every cell has 20 worlds x 50 runs.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_eval_readings.py
"""
import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules,
                                                              fmt, load, paired, pick_best, run_mean)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NIGHT = ROOT / "ppo_step3_sig"
E3_RULES = [f"rule_e3_m{m:g}_c{c:.2f}" for m in (0.5, 1, 1.5) for c in (0.5, 0.75, 1, 1.25, 1.5)]
SCREEN = {(0.07125, 0.025, 0.01), (0.07125, 0.05, 0.01), (0.07125, 0.1, 0.01)}
POP, DAYS = 200, 120

suffix, key = SIGNAL_SETTINGS["II"]
d8 = ALL_RULES + e1_rules(key) + E2_RULES
saved = load(ROOT, 120, suffix)
val, ev = saved["validation"], saved["eval"]

# Validation: add the stage 1 E3 rows.
name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_p050_lag2\.csv$")
for path in sorted(glob.glob(str(HERE / "e3_validation_*_d120_p050_lag2.csv"))):
    m = name.search(path)
    cell = (int(m.group(1)) / 100_000, int(m.group(2)) / 1000, int(m.group(3)) / 1000)
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            val[cell][row["policy"]][int(m.group(4))].append(row)

# Eval: add the E3 rows of the _e3 files; G1 on the pairing rows.
e3_eval = load(ROOT, 120, "_p050_lag2_e3")["eval"]
g1_rows = g1_bad = 0
for cell, policies in e3_eval.items():
    for policy, worlds in policies.items():
        for world, rows in worlds.items():
            if policy in E3_RULES:
                ev[cell][policy][world].extend(rows)
            elif policy in ("rule_never", "rule_cases_m1", "rule_cases_m2"):
                old = {r["run"]: r for r in ev[cell][policy][world]}
                for r in rows:
                    g1_rows += 1
                    g1_bad += (float(old[r["run"]]["group_payoff"]) != float(r["group_payoff"])
                               or old[r["run"]]["rotating_path"] != r["rotating_path"])
print(f"G1 (eval): {g1_bad} of {g1_rows} pairing rows differ from the saved setting II eval rows")

# PPO II pick, eval rows.
for cell in ev:
    v, lam, eps = cell
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"
    path = NIGHT / f"community_ppo_eval_{tag}_ent0b60sig_p050_lag2_d120.csv"
    ev[cell]["ppo"] = defaultdict(list)
    for r in csv.DictReader(open(path)):
        ev[cell]["ppo"][int(r["world"])].append(r)


def complete(cell):
    return (all(len(val[cell][p]) == 20 and all(len(x) == 25 for x in val[cell][p].values()) for p in E3_RULES)
            and all(len(ev[cell][p]) == 20 and all(len(x) == 50 for x in ev[cell][p].values())
                    for p in E3_RULES + ["ppo"]))


cells = sorted(ev)
print("complete cells:", sum(complete(c) for c in cells), "of", len(cells))
print("\n## Picks on validation, judged on eval (world-paired; mean [95% CI], worlds ahead / 20)\n")
print("| v/vdom | lam | old best | E3 pick | new best | new - old | E3 - PPO II | E3 - m1 | E3 - old | share of PPO's edge |")
print("|---|---|---|---|---|---|---|---|---|---|")
picks = {}
for cell in cells:
    if not complete(cell):
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | incomplete |")
        continue
    s = {p: run_mean(val[cell], p) for p in d8 + E3_RULES}
    old, e3, new = pick_best(s, d8), pick_best(s, E3_RULES), pick_best(s, d8 + E3_RULES)
    picks[cell] = (old, e3, new)
    e = ev[cell]
    ppo_edge = run_mean(e, "ppo") - run_mean(e, old)
    share = (run_mean(e, e3) - run_mean(e, old)) / ppo_edge if ppo_edge > 0 else float("nan")
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {old.removeprefix('rule_')} | {e3.removeprefix('rule_')} "
          f"| {new.removeprefix('rule_')} | {fmt(*paired(e, new, old))} | {fmt(*paired(e, e3, 'ppo'))} "
          f"| {fmt(*paired(e, e3, 'rule_cases_m1'))} | {fmt(*paired(e, e3, old))} | {share:.2f} |")

print("\n## Decomposition on eval (run means, group units)\n")
print("| v/vdom | lam | vs | d payoff | contact 2v dE | home c dA | infection -L dI | d rotating share | follow E3 / other | willingness E3 / other |")
print("|---|---|---|---|---|---|---|---|---|---|")
for cell, (old, e3, new) in picks.items():
    e = ev[cell]
    row0 = next(iter(e[e3].values()))[0]
    v, c, L = float(row0["v"]), float(row0["c"]), float(row0["L_day"])
    for other in dict.fromkeys(("rule_cases_m1", old)):
        d = {col: run_mean(e, e3, col) - run_mean(e, other, col)
             for col in ("group_payoff", "active_edge_days", "attendance_person_days", "infected_person_days", "rotating_share")}
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {e3.removeprefix('rule_e3_')} - {other.removeprefix('rule_')} "
              f"| {d['group_payoff']:+.0f} | {2 * v * d['active_edge_days']:+.0f} | {c * d['attendance_person_days']:+.0f} "
              f"| {-L * d['infected_person_days']:+.0f} | {d['rotating_share']:+.3f} "
              f"| {run_mean(e, e3, 'follow_rate'):.3f} / {run_mean(e, other, 'follow_rate'):.3f} "
              f"| {run_mean(e, e3, 'final_mean_willingness'):.3f} / {run_mean(e, other, 'final_mean_willingness'):.3f} |")
