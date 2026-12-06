# Readings for the critic warm-up TRAIN (step 2; DECISIONS 2026-12-05 "Critic warm-up train", fixed before the run).
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_wu/wu_readings.py
#   gates   : every run has critic_warmup 50, gae_lambda 0.8, start e1_m1_n2.20, 383 updates, and approx_kl ~ 0 over
#             the 50 warm-up rows (the policy did not move); row 0 equals the saved lambda_GAE 0.8 update 0.
#   per run : keep / lose = does the final greedy map rotate at O = 0 for some N <= 3.5 (any follow rate, T 0);
#             P(rotate | O 0, follow 0.7, T 0) over N (start .85 / .88 at N 3.0 / 3.5);
#   counts  : >= 12/16 keep (guarded) -> the start-up artifact (critic = 0 early) causes the drift;
#             >= 12/16 lose -> it is not the main cause; else partial (lambda_GAE 0.8 E1 start: 4/16 keep);
#   inertia : a keep counts only if the run's mean approx_kl over its 333 POLICY updates (rows 50-382) is >= half
#             the mean of the lambda_GAE 0.8 runs of the same cell (their 333 updates);
#   eval    : world-paired bootstrap over the 20 eval worlds: pick - rule e1_m1_n2.20, pick - lambda_GAE 0.8
#             E1-start pick, pick - rule cases_m1; also pick - lambda_GAE 1.0 E1-start pick (GAE test).
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from reinforcement_learning.summarize_community_rules import load, run_mean, paired, fmt, SIGNAL_SETTINGS
from reinforcement_learning.community_ppo import load_networks, mlp_forward, sigmoid, signal_policy_inputs

out = Path("reinforcement_learning/data/rl_community")
DIRS = {"WU": (out / "ppo_step3_wu", "ent0b60sige1wu50"), "GAE.8": (out / "ppo_step3_e1", "ent0b60sige1"),
        "GAE1": (out / "ppo_step3_gae", "ent0b60sige1gae100")}
LAMS = (0.0, 0.025, 0.05, 0.1)
V = 0.0475
NS = (0.0, 1.0, 2.0, 2.5, 3.0, 3.5)
WARM = 50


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


def npz(arm, lam, seed):
    d, t = DIRS[arm]
    return d / f"community_ppo_{tag(lam)}_{t}_lr0.003_seed{seed}.npz"


kl_ref = {lam: np.mean([curve(npz("GAE.8", lam, s))["approx_kl"].mean() for s in range(4)]) for lam in LAMS}

print("## Runs (final update): keep = row O = 0 of the greedy map rotates somewhere (N grid x follow 0.45 ... 0.95, T 0)\n")
keeps, guarded, gate_ok = defaultdict(int), 0, True
for arm in ("WU", "GAE.8"):
    for lam in LAMS:
        for seed in range(4):
            path = npz(arm, lam, seed)
            z = np.load(path)
            cur = curve(path)
            assert str(z["start_rule"]) == "e1_m1_n2.20" and float(z["gae_lambda"]) == 0.8, path
            if arm == "WU":
                ok = (int(z["critic_warmup"]) == WARM and int(z["n_updates"]) == WARM + 333 and len(cur) == WARM + 333
                      and np.abs(cur["approx_kl"][:WARM]).max() < 1e-10
                      and cur["mean_payoff"][0] == curve(npz("GAE.8", lam, seed))["mean_payoff"][0])
                gate_ok &= bool(ok)
                kl = cur["approx_kl"][WARM:].mean()
                ev_warm = cur["explained_variance"][WARM - 10:WARM].mean()
            else:
                kl, ev_warm = cur["approx_kl"].mean(), np.nan
            row0 = z["greedy_map_by_neighbor"][:, 0, :]
            keep = bool(row0.any())
            keeps[arm] += keep
            moves = kl >= 0.5 * kl_ref[lam]
            if arm == "WU" and keep and moves:
                guarded += 1
            where = sorted({float(z["map_neighbor"][i]) for i in np.nonzero(row0)[0]})
            pol, _ = load_networks(str(path))
            rot = cur["rotating_share"][WARM:] if arm == "WU" else cur["rotating_share"]
            print(f"{arm:5s} lam{lam:<5g} seed{seed}: {'KEEP' if keep else 'LOSE'} at N {where if where else '-'} | "
                  f"O1 all {bool(z['greedy_map_by_neighbor'][:, 1, :].all())} | P(O0) N={NS}: "
                  f"{' '.join(f'{p:.2f}' for p in p_rotate(pol, 0))} | rot first20/last20 of policy updates "
                  f"{rot[:20].mean():.3f}/{rot[-20:].mean():.3f} | kl {kl:.5f} ({kl / kl_ref[lam]:.2f}x lam0.8 cell mean) | "
                  f"EV end of warm-up {ev_warm:.2f} | EV last50 {cur['explained_variance'][-50:].mean():.2f}")
    print()

print(f"## Gates: {'PASS' if gate_ok else 'FAIL'} (warm-up 50, 383 updates, policy still during warm-up, row 0 = saved update 0)\n")
print("## Counts (16 runs per arm)\n")
for arm in ("WU", "GAE.8"):
    print(f"{arm}: keep {keeps[arm]}/16")
g = keeps["WU"]
verdict = ("the start-up artifact (critic = 0 early) causes the drift" if guarded >= 12 else
           "the start-up artifact is not the main cause" if 16 - g >= 12 else "partial")
print(f"WU keeps that pass the inertia guard: {guarded}/{g}")
print(f"WU vs lam_GAE 0.8 E1 start: {g}/16 vs {keeps['GAE.8']}/16 -> {verdict}\n")

print("## Eval, world-paired (mean [95% CI], worlds ahead / 20); setting I, 0.50 v_dom\n")
print("| lam | pick used | pick - E1 rule | pick - lam_GAE 0.8 E1-start pick | pick - m1 | pick - lam_GAE 1.0 pick | "
      "rot pick / E1 / m1 |")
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
    print(f"| {lam:g} | {used['WU']} | {fmt(*paired(ev, 'WU', 'rule_e1_m1_n2.20'))} | {fmt(*paired(ev, 'WU', 'GAE.8'))} | "
          f"{fmt(*paired(ev, 'WU', 'rule_cases_m1'))} | {fmt(*paired(ev, 'WU', 'GAE1'))} | "
          f"{run_mean(ev, 'WU', 'rotating_share'):.3f} / {run_mean(ev, 'rule_e1_m1_n2.20', 'rotating_share'):.3f} / "
          f"{run_mean(ev, 'rule_cases_m1', 'rotating_share'):.3f} |")
