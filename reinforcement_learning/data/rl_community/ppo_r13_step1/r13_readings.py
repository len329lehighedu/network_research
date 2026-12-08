# Readings for Round 13 step 1 (DECISIONS 2026-12-06 "Step 1 reading", fixed before the batch).
# Adapted from ../ppo_step3_group/group_readings.py; same keep definition, same eval comparisons.
# Run from the repo root, on the frozen modules:
#   PYTHONPATH=reinforcement_learning/data/rl_community/ppo_r13_step1/frozen .venv/bin/python \
#       reinforcement_learning/data/rl_community/ppo_r13_step1/r13_readings.py [--dry]
#   --dry points the two new arms at their Round 12 entropy-0 twins, so the output must equal readings_group.txt
#   (GE1 rows) and the own E1-start rows: the check that this script reads the files the same way.
#   per run : keep = the update-333 greedy map rotates at O = 0 for some N <= 3.5 at some follow rate (T 0);
#             P(rotate | O 0, follow 0.7, T 0) over N; policy entropy and rotating share, first / last 20 updates;
#   counts  : per arm, keep >= 12/16 -> exploration was the problem; keep <= 4/16 -> PPO leaves E1 -> the objective
#             (signal-to-noise), not exploration; 5-11 -> partial. Neutral-start arms run only if an arm keeps >= 8/16;
#   eval    : world-paired bootstrap over the 20 eval worlds: pick - rule e1_m1_n2.20, pick - its entropy-0 twin,
#             pick - rule cases_m1; rotating shares.
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import load, run_mean, paired, fmt, SIGNAL_SETTINGS
from reinforcement_learning.community_ppo import load_networks, mlp_forward, sigmoid, signal_policy_inputs

out = Path("reinforcement_learning/data/rl_community")
here = out / "ppo_r13_step1"
DRY = "--dry" in sys.argv
TWIN = {"OE3": "own E1 ent0", "GE3": "GE1 ent0"}
DIRS = {"OE3": (here, "ent003b60sige1"), "GE3": (here, "ent003b60sige1grp"),
        "own E1 ent0": (out / "ppo_step3_e1", "ent0b60sige1"), "GE1 ent0": (out / "ppo_step3_group", "ent0b60sige1grp")}
if DRY:
    DIRS["OE3"], DIRS["GE3"] = DIRS["own E1 ent0"], DIRS["GE1 ent0"]
GROUP = {"GE3", "GE1 ent0"}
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


def verdict(k):
    return ("exploration was the problem" if k >= 12 else
            "PPO leaves E1: the objective (signal-to-noise), not exploration" if k <= 4 else "partial")


print(f"# Round 13 step 1 readings{' (DRY: new arms = their entropy-0 twins)' if DRY else ''}\n")
print("## Runs (update 333): keep = row O = 0 of the greedy map rotates somewhere (N grid x follow 0.45 ... 0.95, T 0)\n")
keeps = defaultdict(int)
for arm, (d, t) in DIRS.items():
    for lam in LAMS:
        for seed in range(4):
            path = d / f"community_ppo_{tag(lam)}_{t}_lr0.003_seed{seed}.npz"
            z = np.load(path)
            assert (str(z["reward"]) == "group") == (arm in GROUP) if "reward" in z.files else arm not in GROUP, path
            row0 = z["greedy_map_by_neighbor"][:, 0, :]
            keep = bool(row0.any())
            keeps[arm] += keep
            where = sorted({float(z["map_neighbor"][i]) for i in np.nonzero(row0)[0]})
            pol, _ = load_networks(str(path))
            cur = np.genfromtxt(str(path).replace(".npz", "_curve.csv"), delimiter=",", names=True)
            print(f"{arm:12s} lam{lam:<5g} seed{seed}: {'KEEP' if keep else 'LOSE'} at N {where if where else '-'} | "
                  f"P(O0) N={NS}: {' '.join(f'{p:.2f}' for p in p_rotate(pol, 0))} | "
                  f"entropy coef {cur['entropy_coef_used'][-1]:g}, entropy first20/last20 "
                  f"{cur['entropy'][:20].mean():.3f}/{cur['entropy'][-20:].mean():.3f} | "
                  f"rot first20/last20 {cur['rotating_share'][:20].mean():.3f}/{cur['rotating_share'][-20:].mean():.3f}")
    print()

print("## Counts (16 runs per arm)\n")
for arm in DIRS:
    print(f"{arm}: keep {keeps[arm]}/16")
for arm in ("OE3", "GE3"):
    print(f"{arm} (entropy 0.003) {keeps[arm]}/16 vs {TWIN[arm]} {keeps[TWIN[arm]]}/16 -> {verdict(keeps[arm])}")
run_neutral = max(keeps["OE3"], keeps["GE3"]) >= 8
print(f"Neutral-start arms (D13-2: only if an arm keeps >= 8/16): {'RUN' if run_neutral else 'NOT RUN'}\n")

print("## Eval, world-paired (mean [95% CI], worlds ahead / 20); setting I, 0.50 v_dom\n")
print("| lam | arm | pick | pick - E1 rule (m1, n* 2.20) | pick - entropy-0 twin | pick - m1 | rot pick / twin / E1 / m1 |")
print("|---|---|---|---|---|---|---|")
suffix, key = SIGNAL_SETTINGS["I"]
data = load(out, 120, suffix)
for lam in LAMS:
    cell = (V, lam, 0.01)
    ev = dict(data["eval"][cell])
    used = {}
    for arm, (d, t) in DIRS.items():
        ev[arm] = read_eval(d / f"community_ppo_eval_{tag(lam)}_{t}_d120.csv")
        assert sorted(ev[arm]) == sorted(ev["rule_never"]) and all(
            [r["run"] for r in ev[arm][w]] == [r["run"] for r in ev["rule_never"][w]] for w in ev[arm]), arm
        first = ev[arm][min(ev[arm])][0]
        used[arm] = first["chosen_run"].split("_lr0.003_")[1] + " " + first["chosen_mode"]
    for arm in ("OE3", "GE3"):
        print(f"| {lam:g} | {arm} | {used[arm]} | {fmt(*paired(ev, arm, 'rule_e1_m1_n2.20'))} | "
              f"{fmt(*paired(ev, arm, TWIN[arm]))} | {fmt(*paired(ev, arm, 'rule_cases_m1'))} | "
              f"{run_mean(ev, arm, 'rotating_share'):.3f} / {run_mean(ev, TWIN[arm], 'rotating_share'):.3f} / "
              f"{run_mean(ev, 'rule_e1_m1_n2.20', 'rotating_share'):.3f} / {run_mean(ev, 'rule_cases_m1', 'rotating_share'):.3f} |")
