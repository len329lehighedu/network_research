# Readings for the group-reward diagnostic (DECISIONS 2026-12-04 "Group-reward experiment", fixed before the runs).
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_group/group_readings.py
#   per run : does the update-333 greedy map rotate at O = 0 for some N <= 3.5 (keep / lose), any follow rate;
#             P(rotate | O 0, follow 0.7, T 0) over N; the same for the own-reward comparators (same cells, same seeds);
#   counts  : GE1 keeps >= 12/16 while own E1 start keeps <= 4/16 -> community credit causes the drift;
#             GE1 loses >= 12/16 -> it does not; else partial. GN: any run rotating at O = 0 (own neutral: 0/16);
#   eval    : world-paired bootstrap over the 20 eval worlds: GE1 pick - rule e1_m1_n2.20, GE1 pick - own E1-start pick,
#             GN pick - best rule (D3), GN pick - own neutral pick; also each pick - rule cases_m1.
import csv, glob, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import (load, run_mean, pick_best, paired, fmt, ALL_RULES,
                                                              E2_RULES, V_DOM, SIGNAL_SETTINGS, e1_rules)
from reinforcement_learning.community_ppo import load_networks, mlp_forward, sigmoid, signal_policy_inputs

out = Path("reinforcement_learning/data/rl_community")
DIRS = {"GE1": (out / "ppo_step3_group", "ent0b60sige1grp"), "GN": (out / "ppo_step3_group", "ent0b60siggrp"),
        "own E1": (out / "ppo_step3_e1", "ent0b60sige1"), "own N": (out / "ppo_step3_sig", "ent0b60sig")}
LAMS = (0.0, 0.025, 0.05, 0.1)
V = 0.0475
NS = (0.0, 1.0, 2.0, 2.5, 3.0, 3.5)


def tag(lam):
    return f"v{round(V * 1e5):05d}_lam{round(lam * 1000):04d}_eps010"


def p_rotate(params, o, follow=0.7, trend=0.0):
    x = signal_policy_inputs(np.full(len(NS), float(o)), np.full(len(NS), follow), np.array(NS), np.full(len(NS), trend))
    return sigmoid(mlp_forward(params, x)[0])


def read_eval(path):
    rows = defaultdict(list)
    for r in csv.DictReader(open(path)):
        rows[int(r["world"])].append(r)
    return rows


print("## Runs (update 333): keep = row O = 0 of the greedy map rotates somewhere (N grid x follow 0.45 ... 0.95, T 0)\n")
keeps = defaultdict(int)
for arm, (d, t) in DIRS.items():
    for lam in LAMS:
        for seed in range(4):
            path = d / f"community_ppo_{tag(lam)}_{t}_lr0.003_seed{seed}.npz"
            z = np.load(path)
            if arm.startswith("G"):
                assert str(z["reward"]) == "group", path
            row0 = z["greedy_map_by_neighbor"][:, 0, :]
            keep = bool(row0.any())
            keeps[arm] += keep
            where = sorted({float(z["map_neighbor"][i]) for i in np.nonzero(row0)[0]})
            row1_all = bool(z["greedy_map_by_neighbor"][:, 1, :].all())
            pol, _ = load_networks(str(path))
            cur = np.genfromtxt(str(path).replace(".npz", "_curve.csv"), delimiter=",", names=True)
            print(f"{arm:6s} lam{lam:<5g} seed{seed}: {'KEEP' if keep else 'LOSE'} at N {where if where else '-'} | "
                  f"O1 all {row1_all} | P(O0) N={NS}: {' '.join(f'{p:.2f}' for p in p_rotate(pol, 0))} | "
                  f"rot first20/last20 {cur['rotating_share'][:20].mean():.3f}/{cur['rotating_share'][-20:].mean():.3f}")
    print()

print("## Counts (16 runs per arm)\n")
for arm in DIRS:
    print(f"{arm}: keep {keeps[arm]}/16")
g, o = keeps["GE1"], keeps["own E1"]
verdict = ("community credit causes the drift" if g >= 12 and o <= 4 else
           "credit is not the main cause" if 16 - g >= 12 else "partial")
print(f"GE1 vs own E1 start: {g}/16 vs {o}/16 -> {verdict}")
print(f"GN: {'some run rotates at O = 0' if keeps['GN'] else 'no run rotates at O = 0'} ({keeps['GN']}/16; own neutral {keeps['own N']}/16)\n")

print("## Eval, world-paired (mean [95% CI], worlds ahead / 20); setting I, 0.50 v_dom\n")
print("| lam | GE1 used | GE1 - E1 rule | GE1 - own E1-start pick | GE1 - m1 | GN used | GN - best rule | GN - own neutral pick "
      "| GN - m1 | rot GE1 / GN / E1 / m1 |")
print("|---|---|---|---|---|---|---|---|---|---|")
suffix, key = SIGNAL_SETTINGS["I"]
data = load(out, 120, suffix)
for lam in LAMS:
    cell = (V, lam, 0.01)
    val, ev = data["validation"][cell], dict(data["eval"][cell])
    cands = ALL_RULES + e1_rules(key) + E2_RULES
    best = pick_best({p: run_mean(val, p) for p in cands}, cands)
    used = {}
    for arm, (d, t) in DIRS.items():
        ev[arm] = read_eval(d / f"community_ppo_eval_{tag(lam)}_{t}_d120.csv")
        assert sorted(ev[arm]) == sorted(ev["rule_never"]) and all(
            [r["run"] for r in ev[arm][w]] == [r["run"] for r in ev["rule_never"][w]] for w in ev[arm]), arm
        first = ev[arm][min(ev[arm])][0]
        used[arm] = first["chosen_run"].split("_lr0.003_")[1] + " " + first["chosen_mode"]
    print(f"| {lam:g} | {used['GE1']} | {fmt(*paired(ev, 'GE1', 'rule_e1_m1_n2.20'))} | {fmt(*paired(ev, 'GE1', 'own E1'))} | "
          f"{fmt(*paired(ev, 'GE1', 'rule_cases_m1'))} | {used['GN']} | {fmt(*paired(ev, 'GN', best))} ({best.removeprefix('rule_')}) | "
          f"{fmt(*paired(ev, 'GN', 'own N'))} | {fmt(*paired(ev, 'GN', 'rule_cases_m1'))} | "
          f"{run_mean(ev, 'GE1', 'rotating_share'):.3f} / {run_mean(ev, 'GN', 'rotating_share'):.3f} / "
          f"{run_mean(ev, 'rule_e1_m1_n2.20', 'rotating_share'):.3f} / {run_mean(ev, 'rule_cases_m1', 'rotating_share'):.3f} |")
