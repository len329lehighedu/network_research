# Scratch diagnostic: the readings fixed BEFORE the E1 start check batch (DECISIONS 2026-12-04, "E1 start check").
# Run from the repo root: PYTHONPATH=.:game:network_sis .venv/bin/python <this file>
#   per run : does the update-333 greedy map still rotate at O = 0 for some N <= 3.5 (keep / lose);
#             also the effective n* (lowest grid N where row O = 0 rotates at follow 0.7) and P(rotate) at O = 0
#             over N, next to the start network's P (direction of the drift);
#   per cell: >= 3/4 keep = "holds E1", >= 3/4 lose = "drifts back", else "mixed";
#   eval    : pick - start E1 rule, pick - best rule (D3), pick - neutral PPO pick (night batch ppo_step3_sig),
#             world-paired bootstrap over the 20 eval worlds. Cells without an eval file yet are skipped.
import csv, glob, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import (load, run_mean, pick_best, paired, fmt, ALL_RULES,
                                                              E2_RULES, V_DOM, SIGNAL_SETTINGS, e1_rules)
from reinforcement_learning.community_ppo import (HIDDEN, e1_start, init_mlp, load_networks, mlp_forward, sigmoid,
                                                  signal_policy_inputs)

out = Path("reinforcement_learning/data/rl_community")
e1_dir, neutral_dir = out / "ppo_step3_e1", out / "ppo_step3_sig"
NS = (0.0, 1.0, 2.0, 2.5, 3.0, 3.5)


def p_rotate(params, o, ns=NS, follow=0.7, trend=0.0):
    x = signal_policy_inputs(np.full(len(ns), float(o)), np.full(len(ns), follow), np.array(ns), np.full(len(ns), trend))
    return sigmoid(mlp_forward(params, x)[0])


def read_eval(path):
    rows = defaultdict(list)
    for r in csv.DictReader(open(path)):
        rows[int(r["world"])].append(r)
    return rows


print("## Runs (update 333): row O = 0 of the greedy map over N (follow 0.45 ... 0.95, T 0)\n")
cells = defaultdict(list)
for path in sorted(glob.glob(str(e1_dir / "community_ppo_*_ent0b60sige1*_seed?.npz"))):
    name = Path(path).stem
    z = np.load(path)
    rule, det = str(z["start_rule"]), (float(z["detect_prob"]), int(z["detect_delay"]))
    label = "I" if det == (1.0, 0) else "II"
    m = re.search(r"v(\d{5})_lam(\d{4})", name)
    cell = (label, int(m.group(1)) / 1e5, int(m.group(2)) / 1000, rule)
    n_star = float(rule.split("_n")[1])
    row0 = z["greedy_map_by_neighbor"][:, 0, :]                     # (N grid, follow grid) at O = 0
    keep = bool(row0.any())
    f07 = list(z["map_follow"]).index(0.7)
    eff = next((n for n, r in zip(z["map_neighbor"], row0[:, f07]) if r), None)
    row1_all = bool(z["greedy_map_by_neighbor"][:, 1, :].all())     # O = 1 still rotates everywhere (the m1 part)
    pol, _ = load_networks(path)
    start = e1_start(init_mlp(4, HIDDEN, np.random.default_rng(0)), int(rule[4]), n_star)
    cur = np.genfromtxt(path.replace(".npz", "_curve.csv"), delimiter=",", names=True)
    cells[cell].append(keep)
    print(f"{label} {cell[1] / V_DOM:.2f} lam{cell[2]:<5g} {rule} seed{name[-1]}: {'KEEP' if keep else 'LOSE'} | "
          f"O0 rotates at N (f 0.7) >= {eff if eff is not None else '-'} | O1 all {row1_all} | "
          f"P(O0) N={NS}: {' '.join(f'{p:.2f}' for p in p_rotate(pol, 0))} "
          f"(start {' '.join(f'{p:.2f}' for p in p_rotate(start, 0))}) | "
          f"rot first20/last20 {cur['rotating_share'][:20].mean():.3f}/{cur['rotating_share'][-20:].mean():.3f}")

print("\n## Cells (fixed reading: >= 3/4 keep = holds E1, >= 3/4 lose = drifts back, else mixed)\n")
for cell, keeps in sorted(cells.items()):
    k, n = sum(keeps), len(keeps)
    verdict = ("holds E1" if k >= 3 else "drifts back" if n - k >= 3 else "mixed") if n == 4 else f"partial ({n}/4 runs)"
    print(f"{cell[0]} {cell[1] / V_DOM:.2f} lam{cell[2]:g} {cell[3]}: keep {k}/{n} -> {verdict}")

print("\n## Eval, world-paired (mean [95% CI], worlds ahead / 20)\n")
print("| set | v/v_dom | lam | start rule | used | pick - start E1 | pick - best rule | pick - neutral PPO "
      "| rot pick / E1 / neutral |")
print("|---|---|---|---|---|---|---|---|---|")
data = {label: load(out, 120, suffix) for label, (suffix, key) in SIGNAL_SETTINGS.items()}
for (label, v, lam, rule), _ in sorted(cells.items()):
    key = SIGNAL_SETTINGS[label][1]
    det = "" if label == "I" else "_p050_lag2"
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps010"
    path = e1_dir / f"community_ppo_eval_{tag}_ent0b60sige1{det}_d120.csv"
    if not path.exists():
        print(f"| {label} | {v / V_DOM:.2f} | {lam:g} | {rule} | (no eval file yet) | | | | |")
        continue
    cell = (v, lam, 0.01)
    val, ev = data[label]["validation"][cell], dict(data[label]["eval"][cell])
    cands = ALL_RULES + e1_rules(key) + E2_RULES
    best = pick_best({p: run_mean(val, p) for p in cands}, cands)
    ev["e1ppo"] = read_eval(path)
    ev["neutral"] = read_eval(neutral_dir / f"community_ppo_eval_{tag}_ent0b60sig{det}_d120.csv")
    for k in ("e1ppo", "neutral"):
        assert sorted(ev[k]) == sorted(ev["rule_never"]) and all(
            [r["run"] for r in ev[k][w]] == [r["run"] for r in ev["rule_never"][w]] for w in ev[k]), k
    first = ev["e1ppo"][min(ev["e1ppo"])][0]
    used = first["chosen_run"].split("_lr0.003_")[1] + " " + first["chosen_mode"]
    print(f"| {label} | {v / V_DOM:.2f} | {lam:g} | {rule} | {used} | {fmt(*paired(ev, 'e1ppo', 'rule_' + rule))} | "
          f"{fmt(*paired(ev, 'e1ppo', best))} ({best.removeprefix('rule_')}) | {fmt(*paired(ev, 'e1ppo', 'neutral'))} | "
          f"{run_mean(ev, 'e1ppo', 'rotating_share'):.3f}/{run_mean(ev, 'rule_' + rule, 'rotating_share'):.3f}/"
          f"{run_mean(ev, 'neutral', 'rotating_share'):.3f} |")
