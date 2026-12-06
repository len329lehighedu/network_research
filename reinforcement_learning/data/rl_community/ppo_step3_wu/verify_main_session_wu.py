"""Independent re-check of the fork's warm-up train readings (readings_wu.txt), from the raw files, with the main
session's own code (repo community_ppo greedy_map, summarize_community_rules helpers), not wu_readings.py.
Same method as ../ppo_step3_gae/verify_main_session_gae.py. The warm-up curve has 383 rows: rows 0-49 are the
critic-only warm-up (policy lr 0), rows 50-382 the 333 policy updates used by the inertia guard.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_wu/verify_main_session_wu.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import reinforcement_learning.community_ppo as cp
from reinforcement_learning.summarize_community_rules import SIGNAL_SETTINGS, fmt, load, paired

R = Path("reinforcement_learning/data/rl_community")
LAMS = (0, 0.025, 0.05, 0.1)
ARMS = {"WU": ("ppo_step3_wu", "ent0b60sige1wu50"), "GAE.8": ("ppo_step3_e1", "ent0b60sige1"),
        "GAE1": ("ppo_step3_gae", "ent0b60sige1gae100")}
WARM = 50


def tag(v, lam):
    return f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps010"


def stem(arm, lam, seed):
    folder, suffix = ARMS[arm]
    return R / folder / f"community_ppo_{tag(0.0475, lam)}_{suffix}_lr0.003_seed{seed}"


def keep(params):   # greedy rotates at O = 0 for some saved N <= 3.5 (MAP_NEIGHBOR) at some follow (MAP_FOLLOW), T = 0
    return any(cp.greedy_map(params, neighbor=n)[0].any() for n in cp.MAP_NEIGHBOR)


def p(params, o, n, f=0.7):
    x = cp.signal_policy_inputs(np.array([o]), np.array([f]), np.array([n]), np.array([0.]))
    return float(1 / (1 + np.exp(-cp.mlp_forward(params, x)[0].ravel()[0])))


def policy_kl(arm, lam, seed):
    rows = list(csv.DictReader(open(f"{stem(arm, lam, seed)}_curve.csv")))
    if arm == "WU":
        assert len(rows) == 383, len(rows)
        assert max(abs(float(r["approx_kl"])) for r in rows[:WARM]) < 1e-12, "policy moved during the warm-up"
        rows = rows[WARM:]
    assert len(rows) == 333, len(rows)
    return np.mean([float(r["approx_kl"]) for r in rows])


print("MAP_NEIGHBOR", cp.MAP_NEIGHBOR, "MAP_FOLLOW", cp.MAP_FOLLOW)
print("## keep counts, P(O0, f .7, N 3.0/3.5), inertia guard (policy-update mean approx_kl / mean of the GAE.8 cell)")
counts = defaultdict(int)
for lam in LAMS:
    ref = np.mean([policy_kl("GAE.8", lam, s) for s in range(4)])
    for arm in ("WU", "GAE.8"):
        for s in range(4):
            prm = cp.load_networks(f"{stem(arm, lam, s)}.npz")[0]
            k = keep(prm)
            counts[arm] += k
            ratio = policy_kl(arm, lam, s) / ref
            counts[arm + " guard"] += k and ratio >= 0.5
            print(f"{arm:5s} lam{lam:<5g} s{s}: {'KEEP' if k else 'lose'} P {p(prm, 0, 3.0):.2f}/{p(prm, 0, 3.5):.2f} "
                  f"kl x{ratio:.2f}")
print({k: f"{v}/16" for k, v in counts.items()})

print("\n## eval: WU pick (re-derived from its val files) - E1 rule, - GAE.8 pick, - m1, - GAE1 pick (world-paired)")
ev_all = load(R, 120, SIGNAL_SETTINGS["I"][0])["eval"]
for lam in LAMS:
    vals = [(float(r["val_payoff"]), f"seed{s}", r["mode"]) for s in range(4)
            for r in csv.DictReader(open(f"{stem('WU', lam, s)}_val.csv"))]
    best = max(vals)
    ev = ev_all[(0.0475, lam, 0.01)]
    for arm, (folder, suffix) in ARMS.items():
        ev[arm] = defaultdict(list)
        rows = list(csv.DictReader(open(R / folder / f"community_ppo_eval_{tag(0.0475, lam)}_{suffix}_d120.csv")))
        for r in rows:
            ev[arm][int(r["world"])].append(r)
        if arm == "WU":
            chosen = {(r["chosen_run"].rsplit("_", 1)[1], r["chosen_mode"]) for r in rows}
            assert chosen == {(best[1], best[2])}, (chosen, best)
            pairs = {(r["world"], r["run"]) for r in rows}
            ref_pairs = {(r["world"], r["run"]) for w in ev["rule_never"] for r in ev["rule_never"][w]}
            assert pairs == ref_pairs and len(rows) == 1000, "eval rows do not pair with the rule rows"
    rot = [np.mean([float(r["rotating_share"]) for w in ev[q] for r in ev[q][w]])
           for q in ("WU", "rule_e1_m1_n2.20", "rule_cases_m1")]
    print(f"- lam {lam:g} pick {best[1]} {best[2]}: -E1 {fmt(*paired(ev, 'WU', 'rule_e1_m1_n2.20'))} | "
          f"-GAE.8 {fmt(*paired(ev, 'WU', 'GAE.8'))} | -m1 {fmt(*paired(ev, 'WU', 'rule_cases_m1'))} | "
          f"-GAE1 {fmt(*paired(ev, 'WU', 'GAE1'))} | rot {' / '.join(f'{x:.3f}' for x in rot)}")
