"""Round 10, step 3b: learn how many equilibrium attenders to send home each day (V3, 42 days).

Wayne's step 3: an RL recommender that sees the day, the number infected and the
recent follow rate, and chooses how many attenders to switch to staying home,
trained on the 42-day payoff under V3. It must beat the best FIXED rule of the
same kind, otherwise a grid search would be enough.

What the policy controls. Each day the recommender draws the random pure Nash
profile (as the random_ne row) and sends each person told A home with
probability q (switch_attenders_home, or the contact-targeted variant). The
policy picks q in {0, 0.1, ..., 1} from
    features = (1, day / days, k / 10, follow rate yesterday),
with a softmax over the 11 levels and one weight vector per level (11 x 4
weights). A constant q is the fixed p-rule of step 2, so the policy class
contains every fixed p (the comparison Wayne asked for), and the first-T-days
rules of step 3a are close to it (the day feature can switch q off late).
"How many" is the expected count (a Bernoulli share), as agreed with Le Minh.

Training (REINFORCE with a per-day baseline). Episodes are 42-day runs on 20
TRAINING worlds (SeedSequence([1010, i]), disjoint from the 20 evaluation
worlds of SeedSequence(2026)), with fresh seeds. Reward = group payoff of the
day, objective = undiscounted 42-day sum. The baseline is a running mean of
the return-to-go of each day; advantages are divided by their batch standard
deviation so one learning rate works for both v.

Selection without touching the evaluation worlds. After training, every policy
(greedy and sampled) and every fixed rule (q in Q_LEVELS, first T days for T in
FIXED_T) is scored on the same 500 VALIDATION runs (the 20 training worlds x
25 seeds of SeedSequence([5050, i, j])), with common random numbers. The
evaluate mode picks the best RL run and the best fixed p and (p, T) from these
scores, and only then plays them on the 20 evaluation worlds x 50 runs.

Pairing with the saved rows. switch_rule_trajectory uses exactly the streams of
the p-rule rows of compare_world_once (spawn(10): SIS stream 0, imitation 2,
willingness 5, pure Nash draws 8, switch uniforms 10), so a fixed q here
reproduces the saved switch_p / sched rows run for run.

Modes (run from the repository root with PYTHONPATH=.:game:network_sis):
  train            --v --target --seed-id --lr [--updates --batch]
  validate-fixed   --v --target
  evaluate         --v --target
Outputs go to reinforcement_learning/data/rl_community/ with prefix switch_rl_;
existing files are never overwritten.
"""

import argparse
import csv
import glob
import time
from pathlib import Path

import numpy as np

from network_communities import build_community_world
from reinforcement_learning.bandit_toy import softmax_policy
from reinforcement_learning.rl_recommender import run_rl_trajectory

Q_LEVELS = tuple(round(0.1 * i, 1) for i in range(11))
N_FEATURES = 4
DAYS = 42
BETA, GAMMA, L_DAY, C = 0.04, 0.2, 10.0, 0.05
INITIAL_INFECTED = 10
# run_rl_trajectory looks up a table cell every day even when the mechanism
# ignores it ("switched_repaired" never reads it), so a one-cell dummy is enough.
DUMMY_TABLE = {0: (np.array([1.0]), [[np.array([1.0])]])}

EVAL_WORLD_ROOT, N_EVAL_WORLDS, N_EVAL_RUNS = 2026, 20, 50
TRAIN_WORLD_ROOT, N_TRAIN_WORLDS = 1010, 20
TRAIN_SEED_ROOT = 3030
VAL_ROOT, N_VAL_RUNS = 5050, 25
FIXED_T = (3, 7, 10, 14, None)          # the step 3a grid; None = all days

OUT = Path("reinforcement_learning/data/rl_community")


def features(day, k, follow, days=DAYS):
    """What the policy sees: (1, day / days, k / initial infected, yesterday's follow rate)."""
    return np.array([1.0, day / days, k / INITIAL_INFECTED, follow])


class SoftmaxSwitchPolicy:
    """Callable for run_rl_trajectory(switch_policy=...): today's share q from the features.

    rng=None plays the greedy level (most probable); otherwise the level is
    sampled from the softmax. Every call is recorded (features and level
    index), one call per day, for the REINFORCE update and the q path.
    """

    def __init__(self, weights, days=DAYS, rng=None):
        self.weights = np.asarray(weights, dtype=float)
        self.days = days
        self.rng = rng
        self.phis, self.actions = [], []

    def __call__(self, day, k, follow):
        phi = features(day, k, follow, self.days)
        probs = softmax_policy(self.weights @ phi)
        if self.rng is None:
            action = int(np.argmax(probs))
        else:
            action = int(self.rng.choice(len(Q_LEVELS), p=probs))
        self.phis.append(phi)
        self.actions.append(action)
        return Q_LEVELS[action]


def switch_rule_trajectory(graph, communities, initial, days, seed, v, *, switch_prob=0.0, switch_days=None,
                           switch_target="random", switch_policy=None):
    """One V3 run of the p-rule family on one seed, with the streams of compare_world_once's switch rows.

    Returns run_rl_trajectory's V3 outputs (states, payoffs, recommendations,
    actions, strategy_history).
    """
    from multiday_game import initial_willingness

    rng = np.random.default_rng
    (sis_seed, _decision, imitation_seed, _recommendation, _revision, willingness_seed, _shuffle,
     random_ne_seed, _follower, switch_seed) = np.random.SeedSequence(seed).spawn(10)
    n_people = graph.number_of_nodes()
    willingness = initial_willingness(n_people, "v3", rng(willingness_seed))
    draws = rng(sis_seed)
    shared = dict(infection_draws_by_day=draws.random((days, n_people)),
                  recovery_draws_by_day=draws.random((days, n_people)))
    return run_rl_trajectory(graph, communities, initial, DUMMY_TABLE, days, BETA, GAMMA, L_DAY, C, v,
                             rng(random_ne_seed), rng(sis_seed), **shared, belief="b1",
                             mechanism="switched_repaired", strategies=willingness, imitation_rng=rng(imitation_seed),
                             switch_prob=switch_prob, switch_rng=rng(switch_seed), switch_days=switch_days,
                             switch_target=switch_target, switch_policy=switch_policy)


def reinforce_update(weights, episodes, baseline, lr, normalize=True):
    """One REINFORCE step on a batch of episodes; returns (new weights, batch mean return-to-go per day).

    episodes: list of (phis (days, N_FEATURES), actions (days,), rewards (days,)).
    baseline: array (days,) (or a scalar), subtracted from each day's
    return-to-go: it does not change the expected gradient (E[grad log pi] = 0)
    but removes most of its variance, since 42-day returns differ a lot by world.
    normalize=True divides the advantages by their batch standard deviation.
    The gradient of log pi(a | phi) for a softmax with logits W @ phi is
    (onehot(a) - pi) outer phi: the logit of the chosen level goes up by
    (1 - pi_a) phi, every other level's goes down by pi_j phi.
    """
    returns, advantages = [], []
    for phis, actions, rewards in episodes:
        rewards = np.asarray(rewards, dtype=float)
        # Fill `...`: the undiscounted return-to-go, an array (days,) with
        # returns_to_go[t] = rewards[t] + rewards[t + 1] + ... + rewards[-1]
        # (reverse, cumulative sum, reverse back).
        returns_to_go = np.cumsum(rewards[::-1])[::-1]
        returns.append(returns_to_go)
        advantages.append(returns_to_go - baseline)
    if normalize:
        scale = np.std(np.concatenate(advantages)) + 1e-8
        advantages = [a / scale for a in advantages]

    gradient = np.zeros_like(weights)
    for (phis, actions, _rewards), advantage in zip(episodes, advantages):
        for t, action in enumerate(actions):
            probs = softmax_policy(weights @ phis[t])
            one_hot = np.zeros(len(probs))
            one_hot[action] = 1.0
            # Fill `...`: grad of log pi(action | phis[t]) with respect to the
            # weights, an array (levels, features): the outer product of
            # (one_hot - probs) with phis[t].
            grad_log_pi = np.outer(one_hot - probs, phis[t])
            gradient += advantage[t] * grad_log_pi
    return weights + lr * gradient / len(episodes), np.mean(returns, axis=0)


def training_worlds():
    return [build_community_world(np.random.SeedSequence([TRAIN_WORLD_ROOT, i])) for i in range(N_TRAIN_WORLDS)]


def validation_scores(worlds, v, target, *, weights=None, sample=False, switch_prob=0.0, switch_days=None):
    """Mean over the 500 validation runs of (group payoff, Followers on the last day, mean q)."""
    payoffs, followers, mean_q = [], [], []
    for i, (graph, comm, initial, _groups, _controls, _sim) in enumerate(worlds):
        for j in range(N_VAL_RUNS):
            seed = int(np.random.SeedSequence([VAL_ROOT, i, j]).generate_state(1, dtype=np.uint64)[0])
            policy = None
            if weights is not None:
                policy = SoftmaxSwitchPolicy(weights, rng=np.random.default_rng([seed, 1]) if sample else None)
            _s, pay, _r, _a, strategies = switch_rule_trajectory(
                graph, comm, initial, DAYS, seed, v, switch_prob=switch_prob, switch_days=switch_days,
                switch_target=target, switch_policy=policy)
            payoffs.append(float(np.asarray(pay).sum()))
            followers.append(float(np.asarray(strategies)[-1].mean()))
            mean_q.append(np.mean([Q_LEVELS[a] for a in policy.actions]) if policy else switch_prob)
    return float(np.mean(payoffs)), float(np.mean(followers)), float(np.mean(mean_q))


def tag(v, target):
    return f"{target}_v{round(v * 100_000):05d}"


def train(v, target, seed_id, lr, n_updates, batch):
    name = f"switch_rl_{tag(v, target)}_lr{lr:g}_seed{seed_id}"
    if (OUT / f"{name}.npz").exists():
        print(f"{name} exists; skipping.")
        return
    worlds = training_worlds()
    master = np.random.default_rng([TRAIN_SEED_ROOT, seed_id, round(v * 100_000), 0 if target == "random" else 1])
    weights = np.zeros((len(Q_LEVELS), N_FEATURES))
    baseline = None
    curve = []
    started = time.time()
    for update in range(n_updates + 1):
        episodes = []
        for _ in range(batch):
            graph, comm, initial, _g, _c, _s = worlds[int(master.integers(N_TRAIN_WORLDS))]
            seed = int(master.integers(2 ** 63))
            policy = SoftmaxSwitchPolicy(weights, rng=np.random.default_rng([seed, 1]))
            _states, payoffs, _r, _a, _w = switch_rule_trajectory(graph, comm, initial, DAYS, seed, v,
                                                                 switch_target=target, switch_policy=policy)
            episodes.append((np.array(policy.phis), np.array(policy.actions), np.asarray(payoffs).sum(axis=1)))
        new_weights, batch_returns = reinforce_update(weights, episodes, 0.0 if baseline is None else baseline, lr)
        if baseline is None:
            baseline = batch_returns            # the first batch only sets the baseline
        else:
            weights = new_weights
            baseline = 0.9 * baseline + 0.1 * batch_returns
        q = np.array([[Q_LEVELS[a] for a in acts] for _p, acts, _r in episodes])
        curve.append({"update": update, "mean_return": float(batch_returns[0]), "q_days_0_6": float(q[:, :7].mean()),
                      "q_days_7_13": float(q[:, 7:14].mean()), "q_days_14_41": float(q[:, 14:].mean())})
        if update % 25 == 0:
            print(f"[{name}] update {update}/{n_updates} | batch 42-day return {batch_returns[0]:.1f} | mean q "
                  f"days 0-6 {curve[-1]['q_days_0_6']:.2f}, 7-13 {curve[-1]['q_days_7_13']:.2f}, "
                  f"14-41 {curve[-1]['q_days_14_41']:.2f} | {time.time() - started:.0f}s", flush=True)
    np.savez(OUT / f"{name}.npz", weights=weights, baseline=baseline)
    with open(OUT / f"{name}_curve.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    rows = []
    for mode, sample in (("greedy", False), ("sample", True)):
        payoff, follow, mean_q = validation_scores(worlds, v, target, weights=weights, sample=sample)
        rows.append({"policy": f"{name}_{mode}", "v": v, "target": target, "lr": lr, "seed_id": seed_id,
                     "mode": mode, "val_payoff": payoff, "val_followers_end": follow, "val_mean_q": mean_q})
        print(f"[{name}] validation {mode}: payoff {payoff:.1f}, Followers at the end {follow:.2f}, mean q {mean_q:.2f}")
    with open(OUT / f"{name}_val.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{name}] done in {time.time() - started:.0f}s", flush=True)


def validate_fixed(v, target):
    path = OUT / f"switch_rl_fixed_{tag(v, target)}_val.csv"
    if path.exists():
        print(f"{path} exists; skipping.")
        return
    worlds = training_worlds()
    rows = []
    started = time.time()
    for p in Q_LEVELS:
        for T in ((None,) if p == 0 else FIXED_T):
            payoff, follow, _ = validation_scores(worlds, v, target, switch_prob=p, switch_days=T)
            rows.append({"policy": f"fixed_p{p:.1f}_T{'all' if T is None else T}", "v": v, "target": target,
                         "switch_prob": p, "switch_days": DAYS if T is None else T,
                         "val_payoff": payoff, "val_followers_end": follow})
            print(f"[fixed {tag(v, target)}] p {p:.1f} T {T}: {payoff:.1f} ({time.time() - started:.0f}s)", flush=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(v, target):
    """Pick the best RL run and the best fixed rules on validation, then play them on the evaluation worlds."""
    from multiday_game import summarize_trajectory

    path = OUT / f"switch_rl_eval_{tag(v, target)}.csv"
    if path.exists():
        print(f"{path} exists; skipping.")
        return
    rl_rows = [row for f in sorted(glob.glob(str(OUT / f"switch_rl_{tag(v, target)}_lr*_seed*_val.csv")))
               for row in csv.DictReader(open(f))]
    fixed = list(csv.DictReader(open(OUT / f"switch_rl_fixed_{tag(v, target)}_val.csv")))
    best_rl = max(rl_rows, key=lambda r: float(r["val_payoff"]))
    best_p = max((r for r in fixed if int(r["switch_days"]) == DAYS), key=lambda r: float(r["val_payoff"]))
    best_pT = max(fixed, key=lambda r: float(r["val_payoff"]))
    print(f"[eval {tag(v, target)}] chosen on validation: RL {best_rl['policy']} ({float(best_rl['val_payoff']):.1f}), "
          f"fixed p {best_p['policy']} ({float(best_p['val_payoff']):.1f}), (p, T) {best_pT['policy']} "
          f"({float(best_pT['val_payoff']):.1f})", flush=True)
    weights = np.load(OUT / f"{best_rl['policy'].rsplit('_', 1)[0]}.npz")["weights"]
    sample = best_rl["mode"] == "sample"
    rules = {"rl": None, "best_p": best_p, "best_pT": best_pT}
    rows = []
    for w, world_sequence in enumerate(np.random.SeedSequence(EVAL_WORLD_ROOT).spawn(N_EVAL_WORLDS)):
        graph, comm, initial, _groups, _controls, simulation = build_community_world(world_sequence)
        for run, child in enumerate(simulation.spawn(N_EVAL_RUNS)):
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            for label, rule in rules.items():
                if rule is None:
                    policy = SoftmaxSwitchPolicy(weights, rng=np.random.default_rng([seed, 1]) if sample else None)
                    out = switch_rule_trajectory(graph, comm, initial, DAYS, seed, v, switch_target=target,
                                                 switch_policy=policy)
                    name, q_path = best_rl["policy"], ";".join(f"{Q_LEVELS[a]:.1f}" for a in policy.actions)
                else:
                    T = int(rule["switch_days"])
                    out = switch_rule_trajectory(graph, comm, initial, DAYS, seed, v, switch_target=target,
                                                 switch_prob=float(rule["switch_prob"]),
                                                 switch_days=None if T == DAYS else T)
                    name, q_path = rule["policy"], ""
                states, payoffs, recommendations, actions, strategies = out
                summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategies)
                rows.append({"world": w, "run": run, "v": v, "target": target, "role": label, "policy": name,
                             **summary, "q_path": q_path})
        print(f"[eval {tag(v, target)}] world {w} done", flush=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("train", "validate-fixed", "evaluate"))
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--target", choices=("random", "contacts"), default="random")
    parser.add_argument("--seed-id", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=50)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        train(args.v, args.target, args.seed_id, args.lr, args.updates, args.batch)
    elif args.mode == "validate-fixed":
        validate_fixed(args.v, args.target)
    else:
        evaluate(args.v, args.target)


if __name__ == "__main__":
    main()
