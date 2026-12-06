# Signal-to-noise of one community skipping its pre-emptive rotations (e1_deviation.py runs), pooled over worlds,
# runs and the 8 deviators: the deviator's own change vs the group change, each as mean / run SD of the paired
# difference. "Others' share" = 1 - own / group, the part of the group's change that falls on the 7 other
# communities. Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_e1/diag_deviation/e1_deviation_snr.py DIR
import csv, glob, re, sys
from collections import defaultdict
import numpy as np

groups = defaultdict(list)
for path in sorted(glob.glob(sys.argv[1] + "/dev_*_w??.csv")):
    groups[re.sub(r"_w\d\d\.csv$", "", path.split("/")[-1])].append(path)
print("| cell | own: mean / run SD (t per run) | group: mean / run SD (t per run) | others' share of group change "
      "| t group / t own |")
print("|---|---|---|---|---|")
for name, paths in groups.items():
    own, grp = [], []
    for path in paths:
        rows = list(csv.DictReader(open(path)))
        base = {r["run"]: r for r in rows if r["deviator"] == "-1"}
        for r in rows:
            k = int(r["deviator"])
            if k < 0:
                continue
            b = base[r["run"]]
            own.append(float(r[f"pay_{k}"]) - float(b[f"pay_{k}"]))
            grp.append(float(r["group_payoff"]) - float(b["group_payoff"]))
    own, grp = np.array(own), np.array(grp)
    t_own, t_grp = own.mean() / own.std(), grp.mean() / grp.std()
    print(f"| {name.removeprefix('dev_')} | {own.mean():+.1f} / {own.std():.0f} ({t_own:+.3f}) | "
          f"{grp.mean():+.1f} / {grp.std():.0f} ({t_grp:+.3f}) | {1 - own.mean() / grp.mean():.2f} | {t_grp / t_own:.1f} |")
