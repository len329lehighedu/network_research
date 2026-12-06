"""E3 design input: the neighbor 'cap' the night-batch PPO learned. For own count O (1..4), follow f, T = 0:
N_cap = the smallest attainable N (k/25) at which greedy play stops rotating (P < 0.5), given it rotates at N = 0.
'-' = never rotates at that O even at N = 0; '>4' = rotates for every N up to 4."""
import csv, glob
from pathlib import Path
import numpy as np
import reinforcement_learning.community_ppo as cp
R = Path("reinforcement_learning/data/rl_community/ppo_step3_sig")
NS = np.arange(0, 101) / 25
def caps(params, o, f):
    x = cp.signal_policy_inputs(np.full(NS.size, o), np.full(NS.size, f), NS, np.zeros(NS.size))
    rot = cp.mlp_forward(params, x)[0].ravel() > 0
    if not rot[0]: return "-"
    stop = np.flatnonzero(~rot)
    return ">4" if stop.size == 0 else f"{NS[stop[0]]:.2f}"
for det, lab in (("_p050_lag2", "II"), ("", "I")):
    print(f"\n## setting {lab}: N_cap at O = 1 / 2 / 3 / 4 (follow 0.6 | 0.825); * = validation pick")
    for v in ("04750", "07125"):
        for lam in ("0000", "0025", "0050", "0100"):
            chosen = next(csv.DictReader(open(R / f"community_ppo_eval_v{v}_lam{lam}_eps010_ent0b60sig{det}_d120.csv")))["chosen_run"]
            line = []
            for f in sorted(glob.glob(str(R / f"community_ppo_v{v}_lam{lam}_eps010_ent0b60sig{det}_lr0.003_seed*.npz"))):
                prm = cp.load_networks(f)[0]
                mark = "*" if Path(f).stem == chosen else " "
                line.append(mark + "/".join(caps(prm, o, 0.6) for o in (1, 2, 3, 4)) + " | " + "/".join(caps(prm, o, 0.825) for o in (1, 2, 3, 4)))
            print(f"{int(v)/9500:.2f} lam{int(lam)/1000:<5g} " + "   ".join(line))
