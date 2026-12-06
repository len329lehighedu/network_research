"""Independent re-check of the fork's three experiments (E1 start, deviation, group reward), from the raw files,
with the main session's own code (summarize_community_rules helpers, repo greedy_map), not the fork's scripts."""
import csv, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
import reinforcement_learning.community_ppo as cp
from network_communities import paired_world_mean_ci
from reinforcement_learning.summarize_community_rules import SIGNAL_SETTINGS, fmt, load, paired

R = Path("reinforcement_learning/data/rl_community")
def tag(v, lam): return f"v{round(v*1e5):05d}_lam{round(lam*1000):04d}_eps010"
def keep(params):   # greedy rotates at O = 0 for some saved N <= 3.5 (MAP_NEIGHBOR) at some follow (MAP_FOLLOW), T = 0
    return any(cp.greedy_map(params, neighbor=n)[0].any() for n in cp.MAP_NEIGHBOR)
def p(params, o, n, f=0.7):
    x = cp.signal_policy_inputs(np.array([o]), np.array([f]), np.array([n]), np.array([0.]))
    return float(1 / (1 + np.exp(-cp.mlp_forward(params, x)[0].ravel()[0])))

print("## keep counts (O = 0 rotation for some N <= 3.5) and P(O0, f .7, N 3.0/3.5)")
for folder, suffix, label in (("ppo_step3_e1", "ent0b60sige1", "E1 start own"), ("ppo_step3_group", "ent0b60sige1grp", "GE1"),
                              ("ppo_step3_group", "ent0b60siggrp", "GN"), ("ppo_step3_sig", "ent0b60sig", "own neutral")):
    k = n = 0; detail = []
    for lam in (0, 0.025, 0.05, 0.1):
        for f in sorted(glob.glob(str(R / folder / f"community_ppo_{tag(0.0475, lam)}_{suffix}_lr0.003_seed*.npz"))):
            prm = cp.load_networks(f)[0]; kk = keep(prm); k += kk; n += 1
            if kk: detail.append(f"lam{lam} s{f[-5]} {p(prm,0,3.0):.2f}/{p(prm,0,3.5):.2f}")
    print(f"- {label}, setting I 0.50 (4 cells): keep {k}/{n}; keeps: {detail}")
other = 0
for v, lam, det in ((0.07125, 0.1, ""), (0.0475, 0.025, "_p050_lag2"), (0.0475, 0.1, "_p050_lag2")):
    fs = sorted(glob.glob(str(R / "ppo_step3_e1" / f"community_ppo_{tag(v, lam)}_ent0b60sige1{det}_lr0.003_seed*.npz")))
    other += sum(keep(cp.load_networks(f)[0]) for f in fs)
print(f"- E1 start own, other 3 cells: keep {other}/12")

print("\n## eval: pick - E1 rule, pick - m1 (world-paired)")
data = {lab: load(R, 120, suf) for lab, (suf, _k) in SIGNAL_SETTINGS.items()}
for lab, v, lam, e1, det in (("I", 0.0475, 0, "rule_e1_m1_n2.20", ""), ("I", 0.0475, 0.025, "rule_e1_m1_n2.20", ""),
                             ("I", 0.0475, 0.05, "rule_e1_m1_n2.20", ""), ("I", 0.0475, 0.1, "rule_e1_m1_n2.20", ""),
                             ("I", 0.07125, 0.1, "rule_e1_m2_n2.64", ""), ("II", 0.0475, 0.025, "rule_e1_m1_n1.56", "_p050_lag2"),
                             ("II", 0.0475, 0.1, "rule_e1_m1_n1.56", "_p050_lag2")):
    ev = data[lab]["eval"][(v, lam, 0.01)]
    for name, path in (("e1start", R / "ppo_step3_e1" / f"community_ppo_eval_{tag(v, lam)}_ent0b60sige1{det}_d120.csv"),
                       ("GE1", R / "ppo_step3_group" / f"community_ppo_eval_{tag(v, lam)}_ent0b60sige1grp_d120.csv"),
                       ("GN", R / "ppo_step3_group" / f"community_ppo_eval_{tag(v, lam)}_ent0b60siggrp_d120.csv")):
        if not path.exists() or (name != "e1start" and lab != "I"): continue   # group runs exist for setting I only
        ev[name] = defaultdict(list)
        for r in csv.DictReader(open(path)): ev[name][int(r["world"])].append(r)
        print(f"- {lab} {v/0.095:.2f}/{lam:g} {name}: -E1 {fmt(*paired(ev, name, e1))} | -m1 {fmt(*paired(ev, name, 'rule_cases_m1'))}")

print("\n## deviation: one community skips pre-emption, others E1 (mean over 8 deviators; world CI)")
D = R / "ppo_step3_e1" / "diag_deviation"
for pat in ("v04750_lam0000_m1_n2.20_p100_lag0", "v04750_lam0025_m1_n2.20_p100_lag0", "v04750_lam0100_m1_n1.56_p050_lag2"):
    own_w, oth_w, grp_w = [], [], []
    for f in sorted(glob.glob(str(D / f"dev_{pat}_w*.csv"))):
        rows = list(csv.DictReader(open(f))); base = {r["run"]: r for r in rows if r["deviator"] == "-1"}
        own, oth, grp = [], [], []
        for r in rows:
            d = int(r["deviator"])
            if d < 0: continue
            b = base[r["run"]]
            dp = [float(r[f"pay_{c}"]) - float(b[f"pay_{c}"]) for c in range(8)]
            own.append(dp[d]); oth.append(sum(dp) - dp[d]); grp.append(float(r["group_payoff"]) - float(b["group_payoff"]))
            assert abs(sum(dp) - grp[-1]) < 1e-6
        own_w.append(np.mean(own)); oth_w.append(np.mean(oth)); grp_w.append(np.mean(grp))
    z = np.zeros(len(own_w))
    print(f"- {pat} ({len(own_w)} worlds): own {fmt(*paired_world_mean_ci(np.array(own_w), z))} | others {fmt(*paired_world_mean_ci(np.array(oth_w), z))} | group {fmt(*paired_world_mean_ci(np.array(grp_w), z))}")
