"""Round 13 step 2e diagnostics on the ring (run AFTER the fixed reading; NOT part of it, labelled as such).

D1/D2 per setting and cell, ring and 8 x 25 (same code): validation vs eval margins of the E3 pick over the old best
and over m1 (selection check); on eval, how many of the 15 E3 rules beat m1 / the old best (paired CI above 0, and
mean only), and the eval-best E3 rule minus the old best ("oracle": NOT a valid selection, only an upper bound).
D3 epidemic scale on eval: rule_never and m1 infected person-days, m1 payoff and rotating share, ring vs 8 x 25.
D4 at 0.75 v_dom: the E3 family average minus m1 (no selection) on validation and eval, the pick minus m1, the
world SD of pick - m1, eval worlds min / max, and rule_never infected person-days on validation / eval worlds.
8 x 25 data are loaded as in e3_diag/e3_eval_readings{,_I}.py (gate: ring10_readings.read_setting reproduces those
tables, scratch gate_ring_readings.py, ALL PASS).
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ring10/ring10_diagnostics.py \
        > reinforcement_learning/data/rl_community/ring10/diagnostics_ring10.txt
"""
import csv
import glob
import importlib.util
import re
from pathlib import Path

import numpy as np

from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, e1_rules, load,
                                                              paired, run_mean, world_means)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIAG = ROOT / "e3_diag"
spec = importlib.util.spec_from_file_location("ring10_readings", HERE / "ring10_readings.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)
E3 = rr.E3_RULES


def cell_of(m):
    return int(m.group(1)) / 100_000, int(m.group(2)) / 1000, int(m.group(3)) / 1000


def data_8x25_I():
    suffix, key = SIGNAL_SETTINGS["I"]
    saved = load(ROOT, 120, suffix)
    val, ev = saved["validation"], saved["eval"]
    for split, target in (("validation", val), ("eval", ev)):
        name = re.compile(rf"e3_{split}_v(\d{{5}})_lam(\d{{4}})_eps(\d{{3}})_w(\d{{2}})_d120_setI\.csv$")
        for path in sorted(glob.glob(str(DIAG / f"e3_{split}_*_d120_setI.csv"))):
            m = name.search(path)
            for row in csv.DictReader(open(path, encoding="utf-8")):
                if row["policy"] in E3:
                    target[cell_of(m)][row["policy"]][int(m.group(4))].append(row)
    return val, ev, ALL_RULES + e1_rules(key) + E2_RULES


def data_8x25_II():
    suffix, key = SIGNAL_SETTINGS["II"]
    saved = load(ROOT, 120, suffix)
    val, ev = saved["validation"], saved["eval"]
    name = re.compile(r"e3_validation_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120_p050_lag2\.csv$")
    for path in sorted(glob.glob(str(DIAG / "e3_validation_*_d120_p050_lag2.csv"))):
        m = name.search(path)
        for row in csv.DictReader(open(path, encoding="utf-8")):
            if row["policy"] in E3:
                val[cell_of(m)][row["policy"]][int(m.group(4))].append(row)
    for cell, policies in load(ROOT, 120, "_p050_lag2_e3")["eval"].items():
        for policy, worlds in policies.items():
            if policy in E3:
                for world, rows in worlds.items():
                    ev[cell][policy][world].extend(rows)
    return val, ev, ALL_RULES + e1_rules(key) + E2_RULES


# D1 / D2 / D3

ring, square = {}, {}
for label, (infix, key) in rr.SETTINGS.items():
    data = rr.load(rr.HERE, f"{infix}_signal")
    rr.merge_e3(data, rr.load(rr.HERE, f"{infix}_e3"))
    old_rules = rr.ALL_RULES + rr.e1_names("ring10", key) + rr.E2_RULES
    ring[label] = (data["validation"], data["eval"], old_rules)
    square[label] = (data_8x25_I if label == "I" else data_8x25_II)()

for label in ("I", "II"):
    for net, store in (("ring", ring), ("8x25", square)):
        val, ev, old_rules = store[label]
        res = rr.read_setting(val, ev, old_rules, E3)
        print(f"\n### Setting {label}, {net}")
        print("| v/vdom | lam | E3 pick | old best | val E3-old | eval E3-old | val E3-m1 | eval E3-m1 | E3 rules > m1 on eval (CI) | E3 rules > old (CI) | E3 rules mean > old | eval-best E3 - old (oracle) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in res:
            cell = r["cell"]
            v, e = val[cell], ev[cell]
            vm = {p: run_mean(v, p) for p in E3 + [r["old"], "rule_cases_m1"]}
            em = {p: run_mean(e, p) for p in E3 + [r["old"], "rule_cases_m1"]}
            above_m1 = sum(paired(e, p, "rule_cases_m1")[1][0] > 0 for p in E3)
            above_old = sum(paired(e, p, r["old"])[1][0] > 0 for p in E3)
            mean_old = sum(em[p] > em[r["old"]] for p in E3)
            best = max(E3, key=lambda p: em[p])
            print(f"| {cell[0] / rr.V_DOM:.2f} | {cell[1]:g} | {rr.short(r['e3'])} | {rr.short(r['old'])} "
                  f"| {vm[r['e3']] - vm[r['old']]:+.0f} | {r['e3_old'][0]:+.0f} | {vm[r['e3']] - vm['rule_cases_m1']:+.0f} "
                  f"| {r['e3_m1'][0]:+.0f} | {above_m1}/15 | {above_old}/15 | {mean_old}/15 "
                  f"| {rr.short(best)} {rr.fmt(*paired(e, best, r['old']))} |")

print("\n### D3 epidemic scale on eval (run means; group units)")
print("| setting | v/vdom | lam | net | never inf. person-days | m1 inf. person-days | m1 payoff | m1 rotating share | never payoff |")
print("|---|---|---|---|---|---|---|---|---|")
for label in ("I", "II"):
    for cell in sorted(ring[label][1]):
        for net, store in (("ring", ring), ("8x25", square)):
            e = store[label][1][cell]
            print(f"| {label} | {cell[0] / rr.V_DOM:.2f} | {cell[1]:g} | {net} | {run_mean(e, 'rule_never', 'infected_person_days'):.0f} "
                  f"| {run_mean(e, 'rule_cases_m1', 'infected_person_days'):.0f} | {run_mean(e, 'rule_cases_m1'):.0f} "
                  f"| {run_mean(e, 'rule_cases_m1', 'rotating_share'):.3f} | {run_mean(e, 'rule_never'):.0f} |")


# D4
print("\n### D4 family vs pick at 0.75 v_dom (E3 minus m1, run means)")
print("| setting | net | lam | family E3-m1 val | family E3-m1 eval | pick E3-m1 val | pick E3-m1 eval | world SD of pick-m1 val / eval | eval worlds min / max | never inf val / eval |")
print("|---|---|---|---|---|---|---|---|---|---|")
for label in ("I", "II"):
    for net, store in (("ring", ring), ("8x25", square)):
        val, ev, old_rules = store[label]
        res = {r["cell"]: r for r in rr.read_setting(val, ev, old_rules, E3)}
        for cell in sorted(ev):
            if cell[0] < 0.07:  # 0.75 v_dom cells only
                continue
            pick = res[cell]["e3"]
            fam = lambda d: np.mean([run_mean(d[cell], p) for p in E3]) - run_mean(d[cell], "rule_cases_m1")
            wv = world_means(val[cell], pick) - world_means(val[cell], "rule_cases_m1")
            we = world_means(ev[cell], pick) - world_means(ev[cell], "rule_cases_m1")
            print(f"| {label} | {net} | {cell[1]:g} | {fam(val):+.0f} | {fam(ev):+.0f} | {wv.mean():+.0f} | {we.mean():+.0f} "
                  f"| {wv.std(ddof=1):.0f} / {we.std(ddof=1):.0f} | {we.min():+.0f} / {we.max():+.0f} "
                  f"| {run_mean(val[cell], 'rule_never', 'infected_person_days'):.0f} / {run_mean(ev[cell], 'rule_never', 'infected_person_days'):.0f} |")
