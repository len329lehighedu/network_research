# Variant of update0_push.py (2026-12-05, after the GAE-horizon test): the same update-0 replay, but from a SHARPER
# E1 start, e1_start(..., logit=START_LOGIT_ARG) instead of the default logit 2 (P(rotate) in safe states ~0.12 at
# logit 2, ~0.018 at logit 4). Question: does the lambda_GAE 0.8 update-0 push that spills onto the E1-N rows go away
# when the start has almost no random safe-state rotations? The batch is no longer the saved runs' update-0 batch
# (the policy plays differently), so the curve-row checks are dropped; everything else is unchanged.
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_gae/update0_push_sharp.py 4
import copy
import sys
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
        e1_start(policy, m, n_star, logit=float(sys.argv[1]))
        episodes, totals = [], []
        for _ in range(BATCH):
            world = training[int(master.integers(N_WORLDS))]
            seed = int(master.integers(2 ** 63))
            player = NeuralRotationPolicy(policy, rng=np.random.default_rng([seed, 1]), signal=True)
            _s, payoffs, _r, _a, _w = community_policy_trajectory(world, DAYS, seed, V, lam, FLIP, player, 1.0, 0)
            episodes.append(episode_record(player, community_rewards(payoffs, world[1])))
            totals.append(float(np.sum(payoffs)))
        share = float(np.mean([e["actions"].mean() for e in episodes]))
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
            kl_ok = None                                                          # no saved run to match
            row = {"lam": lam, "seed": seed_id, "gae": gl, "kl": stats["approx_kl"], "kl_ok": kl_ok,
                   "before": before, "after": probes(pol)}
            for k, mask in cls.items():
                row[k] = (push[mask].mean(), mask.mean(), adv[mask & (a == 1)].mean() if (mask & (a == 1)).any() else np.nan,
                          adv[mask & (a == 0)].mean() if (mask & (a == 0)).any() else np.nan)
            rows.append(row)
            print(f"lam{lam:<5g} seed{seed_id} gae{gl:g}: kl {stats['approx_kl']:.5f} (start logit {sys.argv[1]}, rot share {share:.3f}) | " +
                  " | ".join(f"{k} push {row[k][0]:+.3f} (share {row[k][1]:.3f}; A rot {row[k][2]:+.2f} / stay {row[k][3]:+.2f})"
                             for k in cls) +
                  " | P O0 N2.2/3.0/3.5, O1 N0: " + " ".join(f"{b:.2f}->{q:.2f}" for b, q in zip(before, row["after"])), flush=True)

print("\n## Means over the 16 runs (4 cells x 4 seeds)\n")
for gl in ARMS:
    rs = [r for r in rows if r["gae"] == gl]
    print(f"lam_GAE {gl:g}: kl {np.mean([r['kl'] for r in rs]):.5f}; start logit {sys.argv[1]}")
    for k in ("E1-N", "O0-low", "O>=1"):
        pushes = [r[k][0] for r in rs]
        print(f"   {k:6s} mean push {np.mean(pushes):+.3f}, negative in {sum(x < 0 for x in pushes)}/16 runs; "
              f"mean A of rotate {np.nanmean([r[k][2] for r in rs]):+.2f}, of stay {np.nanmean([r[k][3] for r in rs]):+.2f}")
    d = np.array([np.array(r["after"]) - np.array(r["before"]) for r in rs])
    print(f"   one-update change in P (O0 N2.2 / N3.0 / N3.5 / O1 N0): " + " ".join(f"{x:+.3f}" for x in d.mean(0)) +
          f"; N3.0 drop in {int((d[:, 1] < 0).sum())}/16 runs")
