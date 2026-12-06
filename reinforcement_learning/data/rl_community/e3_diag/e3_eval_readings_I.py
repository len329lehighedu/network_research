"""D10-I eval readings (fixed in DECISIONS 2026-12-05 'D10-I eval', written before the eval batch finished).

Setting I (true counts), 8 cells. Picks on VALIDATION (20 training worlds x 25 runs): the D8 rows from the saved
_signal files (setting I n* grid), the E3 rows from the D10-I scratch files in this folder (gate GI-1: repo rows =
these rows). old best = best D8 rule; E3 pick = best of the 15 E3 rules; new best = best of D8 + E3.
Judged on EVAL (20 eval worlds x 50 runs), world-paired bootstrap:
  new best - old best; E3 pick - PPO I pick (ppo_step3_sig eval file); E3 pick - m1; E3 pick - old best;
  the share of PPO's edge over the old best that E3 recovers (means only; n/a where PPO is not above the old best);
  decomposition of E3 pick - m1 and - old best (contact 2v dE, home c dA, infection -L dI), rotating share, follow,
  final willingness.
Fixed reading over the 3 screen cells (0.75 / lambda 0.025, 0.05, 0.1), E3 pick - old best:
  > 0 with CI above 0 in >= 2 -> E3 is the best simple rule at 0.75 in BOTH settings, the setting I / II contrast
  is dropped; < 0 in >= 2 -> the validation pass was selection, E1 stays the setting I rule; otherwise E3 ties E1 in
  setting I, no contrast claimed.
G1 (eval): never / m1 / m2 and the case-blind rows of the setI eval files = the saved setting I _signal eval rows,
run for run; nothing is read before it shows 0 differences and every cell has 20 worlds x 50 runs.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_eval_readings_I.py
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
SCREEN = [(0.07125, 0.025, 0.01), (0.07125, 0.05, 0.01), (0.07125, 0.1, 0.01)]

suffix, key = SIGNAL_SETTINGS["I"]
d8 = ALL_RULES + e1_rules(key) + E2_RULES
saved = load(ROOT, 120, suffix)
val, ev = saved["validation"], saved["eval"]


def cell_of(match):
    return int(match.group(1)) / 100_000, int(match.group(2)) / 1000, int(match.group(3)) / 1000


# Validation: add the D10-I scratch E3 rows (their pairing rows were checked in e3_readings_I.py, G1 0/12,000).
name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_setI\.csv$")
for path in sorted(glob.glob(str(HERE / "e3_validation_*_d120_setI.csv"))):
    m = name.search(path)
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            val[cell_of(m)][row["policy"]][int(m.group(4))].append(row)

# Eval: add the E3 rows of the setI eval files; G1 on every other row.
name = re.compile(r"e3_eval_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_setI\.csv$")
g1_rows = g1_bad = 0
for path in sorted(glob.glob(str(HERE / "e3_eval_*_d120_setI.csv"))):
    m = name.search(path)
    cell, world = cell_of(m), int(m.group(4))
    old = {(r["run"], p): r for p in ev[cell] for r in ev[cell][p].get(world, [])}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["policy"] in E3_RULES:
            ev[cell][row["policy"]][world].append(row)
            continue
        g1_rows += 1
        ref = old.get((row["run"], row["policy"]))
        g1_bad += (ref is None or float(ref["group_payoff"]) != float(row["group_payoff"])
                   or ref.get("rotating_path", "") != row.get("rotating_path", ""))
print(f"G1 (eval, setting I): {g1_bad} of {g1_rows} pairing rows differ from the saved setting I eval rows")

# PPO I pick, eval rows.
for cell in ev:
    v, lam, eps = cell
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"
    ev[cell]["ppo"] = defaultdict(list)
    for r in csv.DictReader(open(NIGHT / f"community_ppo_eval_{tag}_ent0b60sig_d120.csv")):
        ev[cell]["ppo"][int(r["world"])].append(r)


def complete(cell):
    return (all(len(val[cell][p]) == 20 and all(len(x) == 25 for x in val[cell][p].values()) for p in E3_RULES)
            and all(len(ev[cell][p]) == 20 and all(len(x) == 50 for x in ev[cell][p].values())
                    for p in E3_RULES + ["ppo"]))


cells = sorted(ev)
print("complete cells:", sum(complete(c) for c in cells), "of", len(cells))
if g1_bad:
    raise SystemExit("G1 failed: nothing is read.")
print("\n## Setting I: picks on validation, judged on eval (world-paired; mean [95% CI], worlds ahead / 20)\n")
print("| v/vdom | lam | old best | E3 pick | new best | new - old | E3 - PPO I | E3 - m1 | E3 - old | share of PPO's edge |")
print("|---|---|---|---|---|---|---|---|---|---|")
picks, verdict = {}, {"above": 0, "below": 0, "read": 0}
for cell in cells:
    if not complete(cell):
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | incomplete |")
        continue
    s = {p: run_mean(val[cell], p) for p in d8 + E3_RULES}
    old, e3, new = pick_best(s, d8), pick_best(s, E3_RULES), pick_best(s, d8 + E3_RULES)
    picks[cell] = (old, e3, new)
    e = ev[cell]
    ppo_edge = run_mean(e, "ppo") - run_mean(e, old)
    share = f"{(run_mean(e, e3) - run_mean(e, old)) / ppo_edge:.2f}" if ppo_edge > 0 else f"n/a (PPO - old {ppo_edge:+.0f})"
    e3_old = paired(e, e3, old)
    if cell in SCREEN:
        verdict["read"] += 1
        verdict["above"] += e3_old[0] > 0 and e3_old[1][0] > 0
        verdict["below"] += e3_old[0] < 0
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {old.removeprefix('rule_')} | {e3.removeprefix('rule_')} "
          f"| {new.removeprefix('rule_')} | {fmt(*paired(e, new, old))} | {fmt(*paired(e, e3, 'ppo'))} "
          f"| {fmt(*paired(e, e3, 'rule_cases_m1'))} | {fmt(*e3_old)} | {share} |")
if verdict["read"] == 3:
    text = ("E3 is the best simple rule at 0.75 in BOTH settings; the setting I / II contrast is dropped"
            if verdict["above"] >= 2 else
            "the validation pass was selection; E1 stays the setting I rule" if verdict["below"] >= 2 else
            "E3 ties E1 in setting I; no setting I / II contrast is claimed")
    print(f"\nFixed reading (screen cells, E3 - old best): CI above 0 in {verdict['above']}/3, mean below 0 in "
          f"{verdict['below']}/3 -> {text}")
else:
    print(f"\nFixed reading: only {verdict['read']}/3 screen cells complete")

print("\n## Decomposition on eval (run means, group units)\n")
print("| v/vdom | lam | vs | d payoff | contact 2v dE | home c dA | infection -L dI | d rotating share | follow E3 / other | willingness E3 / other |")
print("|---|---|---|---|---|---|---|---|---|---|")
for cell, (old, e3, new) in picks.items():
    e = ev[cell]
    row0 = next(iter(e[e3].values()))[0]
    v, c, L = float(row0["v"]), float(row0["c"]), float(row0["L_day"])
    for other in dict.fromkeys(("rule_cases_m1", old, "ppo")):
        d = {col: run_mean(e, e3, col) - run_mean(e, other, col)
             for col in ("group_payoff", "active_edge_days", "attendance_person_days", "infected_person_days", "rotating_share")}
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {e3.removeprefix('rule_e3_')} - {other.removeprefix('rule_')} "
              f"| {d['group_payoff']:+.0f} | {2 * v * d['active_edge_days']:+.0f} | {c * d['attendance_person_days']:+.0f} "
              f"| {-L * d['infected_person_days']:+.0f} | {d['rotating_share']:+.3f} "
              f"| {run_mean(e, e3, 'follow_rate'):.3f} / {run_mean(e, other, 'follow_rate'):.3f} "
              f"| {run_mean(e, e3, 'final_mean_willingness'):.3f} / {run_mean(e, other, 'final_mean_willingness'):.3f} |")
