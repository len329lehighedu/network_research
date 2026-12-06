# Scratch: summary of e1_deviation.py runs (one community deviates from E1). Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python e1_deviation_summary.py DIR
# Reading fixed BEFORE the runs (STATE 2026-12-04):
#   own gain of the deviator (skip pre-emptive rotations) > 0 with the world CI above 0 -> the per-community reward
#     pushes the shared PPO policy away from E1 (credit assignment / externality explains the drift);
#   own gain < 0 with the CI below 0 -> pre-emption pays for the community itself: the reward split does NOT explain
#     the drift (look at noise, rare states, the critic);
#   CI covers 0 -> the own incentive is too small to see at this sample: a weak, noisy gradient.
import csv, glob, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from network_communities import bootstrap_world_mean_ci
from reinforcement_learning.summarize_community_rules import load, run_mean, V_DOM

K = 8
groups = defaultdict(list)
for path in sorted(glob.glob(str(Path(sys.argv[1]) / "dev_*_w??.csv"))):
    groups[re.sub(r"_w\d\d\.csv$", "", Path(path).name)].append(path)

rules = {"_p100_lag0": load(Path("reinforcement_learning/data/rl_community"), 120, "_signal"),
         "_p050_lag2": load(Path("reinforcement_learning/data/rl_community"), 120, "_p050_lag2_signal")}


def ci(values):
    mean, (lo, hi) = bootstrap_world_mean_ci(values)
    return f"{mean:+.1f} [{lo:+.1f}, {hi:+.1f}]"


print("Per deviating community, averaged over the 8 choices of deviator and all runs; CI = world bootstrap (20).\n")
print("| cell | worlds x runs | own gain | others' change | group change | runs own > 0 | pre-emptive rot. days "
      "/ community-run (E1) | own gain per pre-emptive day | run SD of own gain | E1 - m (all communities, val) / 8 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, paths in groups.items():
    m = re.match(r"dev_v(\d{5})_lam(\d{4})_m(\d)_n(\d\.\d\d)(_p\d{3}_lag\d)", name)
    v, lam, mm, n_star, det = int(m.group(1)) / 1e5, int(m.group(2)) / 1000, int(m.group(3)), m.group(4), m.group(5)
    own_w, oth_w, grp_w, pre_w, all_own, n_runs = [], [], [], [], [], 0
    for path in paths:
        rows = list(csv.DictReader(open(path)))
        base = {int(r["run"]): r for r in rows if r["deviator"] == "-1"}
        own, oth, grp, pre = [], [], [], []
        for r in rows:
            k = int(r["deviator"])
            if k < 0:
                continue
            b = base[int(r["run"])]
            d_own = float(r[f"pay_{k}"]) - float(b[f"pay_{k}"])
            d_grp = float(r["group_payoff"]) - float(b["group_payoff"])
            own.append(d_own); grp.append(d_grp); oth.append(d_grp - d_own)
            pre.append(int(b[f"pre_rot_{k}"]))
        own_w.append(np.mean(own)); oth_w.append(np.mean(oth)); grp_w.append(np.mean(grp)); pre_w.append(np.mean(pre))
        all_own += own
        n_runs = len(base)
    val = rules[det]["validation"][(v, lam, 0.01)]
    scale = (run_mean(val, f"rule_e1_m{mm}_n{n_star}") - run_mean(val, f"rule_cases_m{mm}")) / K
    all_own = np.array(all_own)
    print(f"| {'II' if det == '_p050_lag2' else 'I'} {v / V_DOM:.2f}/{lam:g} e1_m{mm}_n{n_star} | {len(paths)} x {n_runs} | "
          f"{ci(own_w)} | {ci(oth_w)} | {ci(grp_w)} | {(all_own > 0).mean():.2f} | {np.mean(pre_w):.1f} | "
          f"{np.mean(own_w) / np.mean(pre_w):+.2f} | {all_own.std():.0f} | {scale:+.1f} |")
