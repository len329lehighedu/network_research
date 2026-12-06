"""Cheap checks behind the setting II result: PPO II vs m1 and m2 on eval; every seed vs best rule on validation;
how many networks raise the own-case threshold with N (rotate at O=1 when N=0, not when N=1)."""
import csv, glob, importlib.util
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules, fmt,
                                                              load, paired, pick_best, run_mean)
ROOT = Path("reinforcement_learning/data/rl_community"); NIGHT = ROOT / "ppo_step3_sig"
spec = importlib.util.spec_from_file_location("f", NIGHT / "community_ppo_frozen.py"); f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
DET = {"I": "", "II": "_p050_lag2"}
def tag(c): return f"v{round(c[0]*1e5):05d}_lam{round(c[1]*1000):04d}_eps{round(c[2]*1000):03d}"
def P(params, o, fo, n):
    x = f.signal_policy_inputs(np.array([o]), np.array([fo]), np.array([n]), np.array([0.0]))
    return float(1 / (1 + np.exp(-f.mlp_forward(params, x)[0].ravel()[0])))
for label, (suffix, key) in SIGNAL_SETTINGS.items():
    data = load(ROOT, 120, suffix); cand = ALL_RULES + e1_rules(key) + E2_RULES
    raise_n = 0
    print(f"\n## setting {label}")
    for cell in sorted(data["eval"]):
        ev, val = data["eval"][cell], data["validation"][cell]
        for r in csv.DictReader(open(NIGHT / f"community_ppo_eval_{tag(cell)}_ent0b60sig{DET[label]}_d120.csv")):
            ev["ppo"][int(r["world"])].append(r)
        scores = {p: run_mean(val, p) for p in cand}; best = pick_best(scores, cand); never = scores["rule_never"]
        seeds = []
        for path in sorted(glob.glob(str(NIGHT / f"community_ppo_{tag(cell)}_ent0b60sig{DET[label]}_lr*_val.csv"))):
            rows = {r["mode"]: float(r["val_payoff"]) for r in csv.DictReader(open(path))}
            seeds.append(max(rows.values()) - scores[best])
        nets = sorted(glob.glob(str(NIGHT / f"community_ppo_{tag(cell)}_ent0b60sig{DET[label]}_lr*_seed*.npz")))
        k = sum(P(p, 1, 0.6, 0) > 0.5 and P(p, 1, 0.6, 1) < 0.5 for p in (f.load_networks(n)[0] for n in nets))
        raise_n += k
        print(f"{cell[0]/V_DOM:.2f}/{cell[1]:g}: eval PPO-m1 {fmt(*paired(ev, 'ppo', 'rule_cases_m1'))} | PPO-m2 {fmt(*paired(ev, 'ppo', 'rule_cases_m2'))} "
              f"| val best seed-mode minus best rule ({best.removeprefix('rule_')}, val gain {scores[best]-never:+.0f}): "
              + " ".join(f"{d:+.0f}" for d in seeds) + f" | threshold rises with N: {k}/4")
    print(f"networks with m1 at N=0 but not at N=1 (follow 0.6): {raise_n}/32")
