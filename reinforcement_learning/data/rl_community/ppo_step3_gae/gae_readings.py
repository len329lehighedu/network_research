# Readings for the GAE-horizon test (DECISIONS 2026-12-04 "GAE-horizon test", fixed before the run).
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_gae/gae_readings.py
#   per run : keep / lose = does the update-333 greedy map rotate at O = 0 for some N <= 3.5 (any follow rate, T 0);
#             P(rotate | O 0, follow 0.7, T 0) over N (start .85 / .88 at N 3.0 / 3.5); the same for the lam_GAE 0.8
#             E1-start comparator (same cells, same seeds);
#   counts  : >= 12/16 keep -> the short GAE horizon causes the drift; >= 12/16 lose -> it is not the main cause;
#             else partial (lam_GAE 0.8 E1 start: 4/16 keep);
#   inertia : a keep counts only if the run's mean approx_kl over the 333 updates is >= half the mean of the
#             lam_GAE 0.8 runs of the same cell; otherwise it reads as "too noisy to move";
#   eval    : world-paired bootstrap over the 20 eval worlds: pick - rule e1_m1_n2.20, pick - lam_GAE 0.8 E1-start
#             pick, pick - rule cases_m1.
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import load, run_mean, paired, fmt, SIGNAL_SETTINGS
from reinforcement_learning.community_ppo import load_networks, mlp_forward, sigmoid, signal_policy_inputs

out = Path("reinforcement_learning/data/rl_community")
DIRS = {"GAE1": (out / "ppo_step3_gae", "ent0b60sige1gae100"), "GAE.8": (out / "ppo_step3_e1", "ent0b60sige1")}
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


def curve(path):
    return np.genfromtxt(str(path).replace(".npz", "_curve.csv"), delimiter=",", names=True)


# Mean approx_kl of the lam_GAE 0.8 runs, per cell, for the inertia guard.
kl_ref = {lam: np.mean([curve(DIRS["GAE.8"][0] / f"community_ppo_{tag(lam)}_{DIRS['GAE.8'][1]}_lr0.003_seed{s}.npz")
                        ["approx_kl"].mean() for s in range(4)]) for lam in LAMS}

print("## Runs (update 333): keep = row O = 0 of the greedy map rotates somewhere (N grid x follow 0.45 ... 0.95, T 0)\n")
keeps, guarded = defaultdict(int), 0
for arm, (d, t) in DIRS.items():
    for lam in LAMS:
        for seed in range(4):
            path = d / f"community_ppo_{tag(lam)}_{t}_lr0.003_seed{seed}.npz"
            z = np.load(path)
            assert str(z["start_rule"]) == "e1_m1_n2.20", path
            assert float(z["gae_lambda"]) == (1.0 if arm == "GAE1" else 0.8), (path, float(z["gae_lambda"]))
            row0 = z["greedy_map_by_neighbor"][:, 0, :]
            keep = bool(row0.any())
            keeps[arm] += keep
            where = sorted({float(z["map_neighbor"][i]) for i in np.nonzero(row0)[0]})
            row1_all = bool(z["greedy_map_by_neighbor"][:, 1, :].all())
            pol, _ = load_networks(str(path))
            cur = curve(path)
            kl = cur["approx_kl"].mean()
            moves = kl >= 0.5 * kl_ref[lam]
            if arm == "GAE1" and keep and moves:
                guarded += 1
            print(f"{arm:5s} lam{lam:<5g} seed{seed}: {'KEEP' if keep else 'LOSE'} at N {where if where else '-'} | "
                  f"O1 all {row1_all} | P(O0) N={NS}: {' '.join(f'{p:.2f}' for p in p_rotate(pol, 0))} | "
                  f"rot first20/last20 {cur['rotating_share'][:20].mean():.3f}/{cur['rotating_share'][-20:].mean():.3f} | "
                  f"kl {kl:.4f} ({kl / kl_ref[lam]:.2f}x lam0.8 cell mean) | EV last50 {cur['explained_variance'][-50:].mean():.2f}")
    print()

print("## Counts (16 runs per arm)\n")
for arm in DIRS:
    print(f"{arm}: keep {keeps[arm]}/16")
g = keeps["GAE1"]
verdict = ("the short GAE horizon causes the drift" if guarded >= 12 else
           "the horizon is not the main cause" if 16 - g >= 12 else "partial")
print(f"GAE1 keeps that pass the inertia guard: {guarded}/{g}")
print(f"GAE1 vs lam_GAE 0.8 E1 start: {g}/16 vs {keeps['GAE.8']}/16 -> {verdict}\n")

print("## Eval, world-paired (mean [95% CI], worlds ahead / 20); setting I, 0.50 v_dom\n")
print("| lam | pick used | pick - E1 rule | pick - lam_GAE 0.8 E1-start pick | pick - m1 | rot pick / GAE.8 pick / E1 / m1 |")
print("|---|---|---|---|---|---|")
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
    print(f"| {lam:g} | {used['GAE1']} | {fmt(*paired(ev, 'GAE1', 'rule_e1_m1_n2.20'))} | {fmt(*paired(ev, 'GAE1', 'GAE.8'))} | "
          f"{fmt(*paired(ev, 'GAE1', 'rule_cases_m1'))} | {run_mean(ev, 'GAE1', 'rotating_share'):.3f} / "
          f"{run_mean(ev, 'GAE.8', 'rotating_share'):.3f} / {run_mean(ev, 'rule_e1_m1_n2.20', 'rotating_share'):.3f} / "
          f"{run_mean(ev, 'rule_cases_m1', 'rotating_share'):.3f} |")
