# Critic explained variance (mean of the last 50 updates of the training curve, mean of 4 seeds) for the group-reward
# arms vs the own-reward comparators, setting I, 0.50 v_dom. Added after the run, to read whether a poor critic fit
# explains the group-reward result. Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_group/group_ev.py
from pathlib import Path
import numpy as np

out = Path("reinforcement_learning/data/rl_community")
DIRS = {"GE1": (out / "ppo_step3_group", "ent0b60sige1grp"), "GN": (out / "ppo_step3_group", "ent0b60siggrp"),
        "own E1": (out / "ppo_step3_e1", "ent0b60sige1"), "own N": (out / "ppo_step3_sig", "ent0b60sig")}
for arm, (d, t) in DIRS.items():
    row = []
    for lam in (0.0, 0.025, 0.05, 0.1):
        ev = [np.genfromtxt(d / f"community_ppo_v04750_lam{round(lam * 1000):04d}_eps010_{t}_lr0.003_seed{s}_curve.csv",
                            delimiter=",", names=True)["explained_variance"][-50:].mean() for s in range(4)]
        row.append(f"lam{lam:g} {np.mean(ev):.2f}")
    print(f"{arm:7s} EV, last 50 updates, mean of 4 seeds: " + " | ".join(row))
