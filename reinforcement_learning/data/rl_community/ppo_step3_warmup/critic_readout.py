# Critic warm-up READOUT (Round 12, 2026-12-05; DECISIONS "Critic warm-up readout", fixed before the run).
# A diagnostic of the E1 start check, not the reported learner. No policy is trained.
#
# Question: once the critic is calibrated, does setting C's credit (lambda_GAE 0.8) see the pre-emptive rotation of
# E1 (O = 0, N >= n*) as worth more than staying? If yes, PPO has a force that pulls back toward E1 and the drift seen
# in ppo_step3_e1/ is a start-up artifact (critic = 0 in the first updates, ppo_step3_gae/NOTES.md); if not, even a
# calibrated learner has nothing that holds E1 (weak private incentive, as in the deviation diagnostic).
#
# One job = one cell (setting I, 0.50 v_dom, intro rate) x one seed:
#   1. Builds update 0 of train() exactly (frozen copy of community_ppo.py, sha1 5cde135a84): the same master / net
#      streams, init_mlp for both nets, e1_start e1_m1_n2.20 (logit 2), 60 sampled runs per batch.
#      Gate: the first batch's payoff and rotating share equal row 0 of the saved lambda_GAE 0.8 E1-start curve.
#   2. Warm-up: WARMUP updates of ppo_update with lambda_GAE 0.8, entropy 0, critic lr 3e-3 and policy lr 0, so the
#      critic learns the value of the E1 start while the policy stays exactly at E1 (gate: weights unchanged).
#   3. Measurement: MEASURE fresh batches of the same stream, both nets frozen. For each decision, the advantage
#      under the warmed critic with lambda_GAE 0.8 (raw payoff units and batch-normalized, as PPO uses it) and 1.0
#      (return-to-go - V). Per run and per state class (E1-N: O 0, N >= 2.20; O0-low: O 0, N < 2.20; O>=1) it keeps
#      the sum and count of A for rotate and for stay decisions, so the readings can bootstrap over worlds.
#   4. On the first measurement batch: one real ppo_update (lambda_GAE 0.8, policy lr 3e-3, fresh Adam) from copies,
#      and P(rotate) at O 0 / follow 0.7 / T 0 with N 2.2, 3.0, 3.5 and at O 1, N 0, before and after; compare with
#      the cold-critic replay (ppo_step3_gae/readings_update0_push.txt).
# Output: readout_v04750_lam<LLLL>_eps010_seed<s>.npz in --out-dir (an existing file is never overwritten).
# Run from the repo root (one job):
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_warmup/critic_readout.py \
#       --intro-rate 0 --seed-id 0 --out-dir reinforcement_learning/data/rl_community/ppo_step3_warmup
import argparse
import copy
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import community_ppo_frozen as cp                                     # noqa: E402  (frozen copy, sha1 5cde135a84)
from reinforcement_learning.community_rl import (DAYS, TRAIN_ROOT, community_policy_trajectory,  # noqa: E402
                                                 community_rewards)
from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds  # noqa: E402

V, FLIP, LR, N_STAR, START = 0.0475, 0.01, 0.003, 2.20, "e1_m1_n2.20"
GAE_C = 0.8                                     # setting C's lambda_GAE
CLASSES = ("E1-N", "O0-low", "O>=1")
VARIANTS = ("g08raw", "g08norm", "g10raw")      # advantage variants kept per run and class
REF = Path("reinforcement_learning/data/rl_community/ppo_step3_e1")  # lambda_GAE 0.8 E1-start runs (gate)


def class_masks(policy_x):
    """Boolean masks (rows, ) of the three state classes from policy inputs [log1p O, follow, log1p N, slog T]."""
    o = np.rint(np.expm1(policy_x[..., 0]))
    n = np.expm1(policy_x[..., 2])
    # N is a multiple of 1/25 and can equal n*; expm1(log1p(N)) can land a hair below it, hence the 1e-9.
    e1n = (o == 0) & (n >= N_STAR - 1e-9)
    return {"E1-N": e1n, "O0-low": (o == 0) & ~e1n, "O>=1": o >= 1}


def class_stats(adv, actions, masks):
    """(3, 4) array: per class [sum A over rotate decisions, number of rotate, sum A over stay, number of stay]."""
    out = np.zeros((len(CLASSES), 4))
    for i, name in enumerate(CLASSES):
        rot, stay = masks[name] & (actions == 1), masks[name] & (actions == 0)
        out[i] = adv[rot].sum(), rot.sum(), adv[stay].sum(), stay.sum()
    return out


def p_at(params, o, n, follow=0.7):
    x = cp.signal_policy_inputs(np.array([float(o)]), np.array([follow]), np.array([float(n)]), np.array([0.0]))
    return float(cp.sigmoid(cp.mlp_forward(params, x)[0])[0])


def probes(params):
    return np.array([p_at(params, 0, 2.2), p_at(params, 0, 3.0), p_at(params, 0, 3.5), p_at(params, 1, 0.0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intro-rate", type=float, required=True)
    ap.add_argument("--seed-id", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--measure", type=int, default=10)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    lam, seed_id = a.intro_rate, a.seed_id
    name = f"readout_v04750_lam{round(lam * 1000):04d}_eps010_seed{seed_id}"
    path = Path(a.out_dir) / f"{name}.npz"
    if path.exists():
        print(f"{name} exists; skipping.")
        return
    started = time.time()
    # 1. The train() setup, line for line (community_ppo.train, signal=True, start_rule e1_m1_n2.20).
    cell_key = [round(V * 100_000), round(lam * 1000), round(FLIP * 1000)]
    training = [world_and_seeds("validation", i, 0)[0] for i in range(N_WORLDS)]
    master = np.random.default_rng([TRAIN_ROOT, seed_id, *cell_key])
    net_rng = np.random.default_rng([cp.NET_ROOT, seed_id, *cell_key])
    policy = cp.init_mlp(4, cp.HIDDEN, net_rng)
    critic = cp.init_mlp(6, cp.HIDDEN, net_rng)
    _kind, m, n_star = cp.parse_start_rule(START, True, 1.0, 0)
    cp.e1_start(policy, m, n_star)
    policy0 = copy.deepcopy(policy)

    def play():
        episodes, totals, worlds = [], [], []
        for _ in range(a.batch):
            w = int(master.integers(N_WORLDS))
            seed = int(master.integers(2 ** 63))
            player = cp.NeuralRotationPolicy(policy, rng=np.random.default_rng([seed, 1]), signal=True)
            _s, payoffs, _r, _a, _w = community_policy_trajectory(training[w], DAYS, seed, V, lam, FLIP, player, 1.0, 0)
            episodes.append(cp.episode_record(player, community_rewards(payoffs, training[w][1])))
            totals.append(float(np.sum(payoffs)))
            worlds.append(w)
        return episodes, totals, worlds

    # 2. Warm-up: policy lr 0 (Adam then moves nothing: params -= 0 * step), critic lr 3e-3, lambda_GAE 0.8.
    popt, copt = cp.Adam(policy, 0.0), cp.Adam(critic, LR)
    ev = []
    for k in range(a.warmup):
        episodes, totals, _w = play()
        if k == 0:
            share = float(np.mean([e["actions"].mean() for e in episodes]))
            ref = REF / f"community_ppo_v04750_lam{round(lam * 1000):04d}_eps010_ent0b60sige1_lr0.003_seed{seed_id}_curve.csv"
            row0 = np.genfromtxt(ref, delimiter=",", names=True)[0]
            gate_first = bool(a.batch == 60 and abs(row0["mean_payoff"] - np.mean(totals)) < 1e-6
                              and abs(row0["rotating_share"] - share) < 1e-12)
            if a.batch == 60 and not gate_first:
                raise SystemExit(f"{name}: first batch differs from the saved update 0 "
                                 f"({np.mean(totals)} vs {row0['mean_payoff']}, {share} vs {row0['rotating_share']})")
        stats = cp.ppo_update(policy, critic, popt, copt, episodes, net_rng, lam=GAE_C, entropy_coef=0.0)
        ev.append(stats["explained_variance"])
    gate_frozen = all(np.array_equal(policy[k], policy0[k]) for k in policy)
    if not gate_frozen:
        raise SystemExit(f"{name}: policy weights moved during the warm-up")
    print(f"[{name}] warm-up done: EV first / last 10 updates {np.mean(ev[:10]):.3f} / {np.mean(ev[-10:]):.3f}", flush=True)

    # 3. Measurement with both nets frozen.
    stats_out = {v: [] for v in VARIANTS}
    run_world, probe_before, probe_after, push, one_kl = [], probes(policy), None, None, None
    for mi in range(a.measure):
        episodes, _totals, worlds = play()
        run_world += worlds
        values = [cp.mlp_forward(critic, e["critic_x"].reshape(-1, 6))[0].reshape(e["critic_x"].shape[:2])
                  * cp.VALUE_SCALE for e in episodes]
        adv08 = [cp.gae_advantages(e["rewards"], v, GAE_C)[0] for e, v in zip(episodes, values)]
        adv10 = [cp.gae_advantages(e["rewards"], v, 1.0)[0] for e, v in zip(episodes, values)]
        pooled = np.concatenate([x.ravel() for x in adv08])
        mu, sd = pooled.mean(), pooled.std() + 1e-8                 # ppo_update's batch normalization
        for e, a08, a10 in zip(episodes, adv08, adv10):
            masks = {k: v.ravel() for k, v in class_masks(e["policy_x"]).items()}
            act = e["actions"].ravel()
            stats_out["g08raw"].append(class_stats(a08.ravel(), act, masks))
            stats_out["g08norm"].append(class_stats((a08.ravel() - mu) / sd, act, masks))
            stats_out["g10raw"].append(class_stats(a10.ravel(), act, masks))
        if mi == 0:
            # 4. One real PPO step from copies, with the warmed critic (fresh policy Adam, as at update 0).
            x = np.concatenate([e["policy_x"].reshape(-1, 4) for e in episodes])
            act = np.concatenate([e["actions"].ravel() for e in episodes])
            lp = np.concatenate([e["old_log_probs"].ravel() for e in episodes])
            p = np.where(act == 1, np.exp(lp), 1 - np.exp(lp))
            masks = class_masks(x)
            g = (pooled - mu) / sd * (act - p)
            push = np.array([g[masks[c]].mean() for c in CLASSES])
            pol, cri, rng = copy.deepcopy(policy), copy.deepcopy(critic), copy.deepcopy(net_rng)
            s1 = cp.ppo_update(pol, cri, cp.Adam(pol, LR), cp.Adam(cri, LR), episodes, rng, lam=GAE_C, entropy_coef=0.0)
            probe_after, one_kl = probes(pol), s1["approx_kl"]
    np.savez(path, warmup_ev=np.array(ev), gate_first=gate_first, gate_frozen=gate_frozen,
             run_world=np.array(run_world), classes=np.array(CLASSES),
             **{f"stats_{v}": np.array(stats_out[v]) for v in VARIANTS},
             probe_before=probe_before, probe_after=probe_after, push=push, one_update_kl=one_kl,
             **{f"critic_{k}": val for k, val in critic.items()},
             intro_rate=lam, seed_id=seed_id, warmup=a.warmup, measure=a.measure, batch=a.batch, gae_c=GAE_C,
             start_rule=START, frozen_sha1="5cde135a84")
    s = np.array(stats_out["g08raw"]).sum(0)[0]
    print(f"[{name}] done in {time.time() - started:.0f}s | E1-N decisions rotate {int(s[1])} / stay {int(s[3])} | "
          f"lambda_GAE 0.8 gap A(rot) - A(stay) {s[0] / max(s[1], 1) - s[2] / max(s[3], 1):+.2f} | "
          f"one update dP(O0 N3.0) {probe_after[1] - probe_before[1]:+.4f}", flush=True)


if __name__ == "__main__":
    main()
