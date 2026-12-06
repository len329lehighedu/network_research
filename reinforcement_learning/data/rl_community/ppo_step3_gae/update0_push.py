# Update-0 push of the E1 start under lam_GAE 0.8 vs 1.0 (analysis after the GAE-horizon test; no model is saved).
# Added 2026-12-05 because the training curves show the lam_GAE 0.8 drift happens in the first ~10 updates, while the
# critic is still near 0 (EV 0 at update 0, it starts at output 0), and those updates are the largest (approx_kl).
# With V = 0, the lam_GAE 0.8 advantage is a 5-day reward window, so the update-0 batch is where a short horizon
# should bite hardest.
#
# What it does, for each cell (setting I, 0.50 v_dom, intro 0 / 0.025 / 0.05 / 0.1) and seed 0-3:
#   1. Rebuilds update 0 of train() exactly: the same master / net streams, init_mlp for both nets, e1_start
#      e1_m1_n2.20, the same 60 sampled runs. Check: batch payoff and rotating share equal row 0 of the saved curves
#      (both arms share update 0), and the critic outputs 0 everywhere.
#   2. For lam_GAE 0.8 and 1.0: the batch-normalized advantages and, per decision, the score-function push on the logit
#      A * (a - p) (the first-step policy gradient, where the PPO ratio is 1). Mean push per state class:
#      E1-N = O 0 and N >= 2.20 (E1 rotates because of N), O0-low = O 0 and N < 2.20, O>=1 (E1 rotates because of O).
#      Positive = toward rotating.
#   3. One real ppo_update from copies of the start nets and of the net stream for each lam_GAE: its approx_kl must
#      equal row 0 of that arm's curve (check); then P(rotate | O 0, follow 0.7, T 0) at N 2.2 / 3.0 / 3.5 and
#      P(rotate | O 1, follow 0.7, N 0) before and after.
# Run from the repo root (about 3-5 min):
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_gae/update0_push.py
import copy
from pathlib import Path
import numpy as np
from reinforcement_learning.community_ppo import (HIDDEN, Adam, NeuralRotationPolicy, e1_start, episode_record,
                                                  gae_advantages, init_mlp, mlp_forward, parse_start_rule,
                                                  ppo_update, sigmoid, signal_policy_inputs)
from reinforcement_learning.community_rl import DAYS, TRAIN_ROOT, community_policy_trajectory, community_rewards
from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds
from reinforcement_learning.community_ppo import NET_ROOT

out = Path("reinforcement_learning/data/rl_community")
ARMS = {0.8: (out / "ppo_step3_e1", "ent0b60sige1"), 1.0: (out / "ppo_step3_gae", "ent0b60sige1gae100")}
V, FLIP, LR, BATCH, N_STAR = 0.0475, 0.01, 0.003, 60, 2.20
training = [world_and_seeds("validation", i, 0)[0] for i in range(N_WORLDS)]


def p_at(params, o, n, follow=0.7):
    x = signal_policy_inputs(np.array([float(o)]), np.array([follow]), np.array([float(n)]), np.array([0.0]))
    return float(sigmoid(mlp_forward(params, x)[0])[0])


def probes(params):
    return [p_at(params, 0, 2.2), p_at(params, 0, 3.0), p_at(params, 0, 3.5), p_at(params, 1, 0.0)]


rows = []
for lam in (0.0, 0.025, 0.05, 0.1):
    for seed_id in range(4):
        cell_key = [round(V * 100_000), round(lam * 1000), round(FLIP * 1000)]
        master = np.random.default_rng([TRAIN_ROOT, seed_id, *cell_key])
        net_rng = np.random.default_rng([NET_ROOT, seed_id, *cell_key])
        policy = init_mlp(4, HIDDEN, net_rng)
        critic = init_mlp(6, HIDDEN, net_rng)
        kind, m, n_star = parse_start_rule("e1_m1_n2.20", True, 1.0, 0)
        e1_start(policy, m, n_star)
        episodes, totals = [], []
        for _ in range(BATCH):
            world = training[int(master.integers(N_WORLDS))]
            seed = int(master.integers(2 ** 63))
            player = NeuralRotationPolicy(policy, rng=np.random.default_rng([seed, 1]), signal=True)
            _s, payoffs, _r, _a, _w = community_policy_trajectory(world, DAYS, seed, V, lam, FLIP, player, 1.0, 0)
            episodes.append(episode_record(player, community_rewards(payoffs, world[1])))
            totals.append(float(np.sum(payoffs)))
        share = float(np.mean([e["actions"].mean() for e in episodes]))
        # Check 1: update 0 as saved (both arms play the same update-0 batch).
        for gl, (d, t) in ARMS.items():
            c = np.genfromtxt(d / f"community_ppo_v04750_lam{round(lam * 1000):04d}_eps010_{t}_lr0.003_seed{seed_id}_curve.csv",
                              delimiter=",", names=True)
            assert abs(c["mean_payoff"][0] - np.mean(totals)) < 1e-6 and abs(c["rotating_share"][0] - share) < 1e-12, \
                (lam, seed_id, gl, c["mean_payoff"][0], np.mean(totals), c["rotating_share"][0], share)
        x = np.concatenate([e["policy_x"].reshape(-1, 4) for e in episodes])
        a = np.concatenate([e["actions"].ravel() for e in episodes])
        lp = np.concatenate([e["old_log_probs"].ravel() for e in episodes])
        p = np.where(a == 1, np.exp(lp), 1 - np.exp(lp))
        o, n = np.rint(np.expm1(x[:, 0])), np.expm1(x[:, 2])
        cls = {"E1-N": (o == 0) & (n >= N_STAR - 1e-9), "O0-low": (o == 0) & (n < N_STAR - 1e-9), "O>=1": o >= 1}
        before = probes(policy)
        for gl, (d, t) in ARMS.items():
            values = [mlp_forward(critic, e["critic_x"].reshape(-1, 6))[0].reshape(e["critic_x"].shape[:2]) * 100.0
                      for e in episodes]
            assert all(np.all(vv == 0) for vv in values)                         # critic starts at output 0
            adv = np.concatenate([gae_advantages(e["rewards"], vv, gl)[0].ravel() for e, vv in zip(episodes, values)])
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            push = adv * (a - p)
            pol, cri, rng = copy.deepcopy(policy), copy.deepcopy(critic), copy.deepcopy(net_rng)
            stats = ppo_update(pol, cri, Adam(pol, LR), Adam(cri, LR), episodes, rng, lam=gl, entropy_coef=0.0)
            c = np.genfromtxt(d / f"community_ppo_v04750_lam{round(lam * 1000):04d}_eps010_{t}_lr0.003_seed{seed_id}_curve.csv",
                              delimiter=",", names=True)
            kl_ok = abs(stats["approx_kl"] - c["approx_kl"][0]) < 1e-9
            row = {"lam": lam, "seed": seed_id, "gae": gl, "kl": stats["approx_kl"], "kl_ok": kl_ok,
                   "before": before, "after": probes(pol)}
            for k, mask in cls.items():
                row[k] = (push[mask].mean(), mask.mean(), adv[mask & (a == 1)].mean() if (mask & (a == 1)).any() else np.nan,
                          adv[mask & (a == 0)].mean() if (mask & (a == 0)).any() else np.nan)
            rows.append(row)
            print(f"lam{lam:<5g} seed{seed_id} gae{gl:g}: kl {stats['approx_kl']:.5f} (curve row 0 match {kl_ok}) | " +
                  " | ".join(f"{k} push {row[k][0]:+.3f} (share {row[k][1]:.3f}; A rot {row[k][2]:+.2f} / stay {row[k][3]:+.2f})"
                             for k in cls) +
                  " | P O0 N2.2/3.0/3.5, O1 N0: " + " ".join(f"{b:.2f}->{q:.2f}" for b, q in zip(before, row["after"])), flush=True)

print("\n## Means over the 16 runs (4 cells x 4 seeds)\n")
for gl in ARMS:
    rs = [r for r in rows if r["gae"] == gl]
    print(f"lam_GAE {gl:g}: kl {np.mean([r['kl'] for r in rs]):.5f}; all kl rows match curves: {all(r['kl_ok'] for r in rs)}")
    for k in ("E1-N", "O0-low", "O>=1"):
        pushes = [r[k][0] for r in rs]
        print(f"   {k:6s} mean push {np.mean(pushes):+.3f}, negative in {sum(x < 0 for x in pushes)}/16 runs; "
              f"mean A of rotate {np.nanmean([r[k][2] for r in rs]):+.2f}, of stay {np.nanmean([r[k][3] for r in rs]):+.2f}")
    d = np.array([np.array(r["after"]) - np.array(r["before"]) for r in rs])
    print(f"   one-update change in P (O0 N2.2 / N3.0 / N3.5 / O1 N0): " + " ".join(f"{x:+.3f}" for x in d.mean(0)) +
          f"; N3.0 drop in {int((d[:, 1] < 0).sum())}/16 runs")
