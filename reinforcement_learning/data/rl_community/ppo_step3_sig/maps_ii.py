import csv, importlib.util
from pathlib import Path
import numpy as np
NIGHT = Path("reinforcement_learning/data/rl_community/ppo_step3_sig")
spec = importlib.util.spec_from_file_location("f", NIGHT / "community_ppo_frozen.py"); f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
print("rows O =", f.MAP_CASES, "cols follow =", f.MAP_FOLLOW)
for v in ("07125", "04750"):
    for lam in ("0000", "0025", "0050", "0100"):
        for det in ("", "_p050_lag2"):
            r = next(csv.DictReader(open(NIGHT / f"community_ppo_eval_v{v}_lam{lam}_eps010_ent0b60sig{det}_d120.csv")))
            params, _ = f.load_networks(NIGHT / f"{r['chosen_run']}.npz")
            maps = [f.format_map(f.greedy_map(params, neighbor=n, trend=t)) for n, t in ((0, 0), (1, 0), (2, 0), (0, 1), (0, -1))]
            print(f"{'II' if det else 'I '} v{v} lam{lam} {r['chosen_run'][-5:]} {r['chosen_mode']:6s} N0: {maps[0]} | N1: {maps[1]} | N2: {maps[2]} | T+1: {maps[3]} | T-1: {maps[4]}")
