"""Round 11, step 3: a per-community RL that chooses rotation or pure Nash each day (V3, 120 days).

Wayne: "Let RL choose rotation or pure Nash for each community each day, using
that community's infected count and recent follow rate. It should be compared
with tuned simple rules ... RL then needs to beat the best of these on held
out runs." Step 2 found that "rotate a community while it has >= m cases"
(m = 1 or 2) beats every other simple rule by far; step 2b measures how much a
richer rule family adds on top. This script trains the RL and plays it on the
same runs as the rules.

What the policy sees and does. Every morning, for each community j: its
infected count at the start of the day and its follow rate yesterday (share
of its members whose action equaled their signal; 1.0 on day 0). Nothing
else: not the day, not other communities, not who is infected. It returns
"rotate" or "pure Nash" for every community, through mechanism
"community_rotation" of run_rl_trajectory, exactly as the rules do.

Policy class. One table theta (CASE_BINS x FOLLOW_BINS) shared by the 8
communities; P(rotate | state) = sigmoid(theta[case bin, follow bin]).
    case bins:   0, 1, 2, 3, 4-5, 6+ cases
    follow bins: < 0.5, 0.5-0.55, 0.55-0.65, 0.65-0.75, 0.75-0.9, >= 0.9
The follow edges are the step 2b thresholds f* plus 0.9, which separates the
day after a pure Nash day (follow ~ 1.0) from the day after a rotation day
(10th-90th percentile 0.48-0.76). The table nests min_cases m1 and m2 and
follow_cases (as deterministic limits), and, through the >= 0.9 bin, close to
the hysteresis rules. Greedy play rotates when theta > 0 (P > 1/2); sampled
play draws from P with its own generator default_rng([seed, 1]), which never
touches the simulator's streams.

Training: REINFORCE with a baseline, as in Round 10, with two changes against
the noise that sank the Round 10 RL (sd of one episode ~ 1,100):
  1. Local credit. The decision for community j on day t is credited with the
     return-to-go of community j's own members only. Communities are almost
     separate (about 2 of a person's 8 contacts are outside the community), so
     this removes most of the noise from the other 7 communities, at the cost
     of ignoring the small spillover through cross edges.
  2. Start at m1. theta = +2 where the community has >= 1 case and -2 at 0
     cases (P = 0.88 / 0.12), so greedy play starts exactly at rule_cases_m1
     and sampling explores around it.
The step averages the advantage-weighted score over the visits of each cell
(a per-cell step size), so the cell visited most (0 cases, after a pure Nash
day, ~ 70% of decisions) does not random-walk on noise while rare cells barely
move. Advantages are divided by their batch standard deviation. The baseline
is a running mean of the community return-to-go of each day.

Runs. Episodes are 120-day runs on the 20 TRAINING worlds (SeedSequence([1010,
i])) with fresh seeds from SeedSequence([TRAIN_ROOT, seed_id, v, lambda, eps]).
After training, greedy and sampled play are scored on the 500 VALIDATION runs
of run_community_rules.py (same worlds and seeds, so the scores compare with the
saved validation rows of the rules). The evaluate mode picks the best (lr,
seed, mode) of a cell on validation and only then plays it on the 20 eval
worlds x 50 runs, seed for seed with the saved eval rows of the rules.

Modes (repository root, PYTHONPATH=.:game:network_sis):
  train     --v --intro-rate --flip-prob --lr --seed-id [--updates --batch --init]
  evaluate  --v --intro-rate --flip-prob [--init]
--init (start check, after step 3): m1 is step 3; m2 and neutral retrain the
same grid from another starting table (see initial_theta), to test whether
the RL only stays where it starts.
Outputs in reinforcement_learning/data/rl_community/, prefix community_rl_;
existing files are never overwritten.
"""

import argparse
import csv
import glob
import time
from pathlib import Path

import numpy as np

from reinforcement_learning.case_signal import CaseSignal, community_link_matrix
from reinforcement_learning.rl_recommender import NO_TABLE, run_rl_trajectory
from reinforcement_learning.run_community_rules import BETA, C, GAMMA, L_DAY, N_WORLDS, world_and_seeds

DAYS = 120
CASE_EDGES = (1, 2, 3, 4, 6)                       # bins 0 | 1 | 2 | 3 | 4-5 | 6+
FOLLOW_EDGES = (0.5, 0.55, 0.65, 0.75, 0.9)        # bins <0.5 | ... | >=0.9
N_CASE_BINS, N_FOLLOW_BINS = len(CASE_EDGES) + 1, len(FOLLOW_EDGES) + 1
INIT_LOGIT = 2.0
# Starting tables (see initial_theta). m1 is step 3; m2 and neutral are the start check.
INITS = ("m1", "m2", "neutral")
TRAIN_ROOT = 6060
OUT = Path("reinforcement_learning/data/rl_community")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def state_bins(counts, follow):
    """(case bins, follow bins): two int arrays (n_communities,), the table cell of each community today."""
    return (np.digitize(np.asarray(counts), CASE_EDGES),
            np.digitize(np.asarray(follow, dtype=float), FOLLOW_EDGES))


def initial_theta(init="m1"):
    """The starting table of a training run.

    m1       (step 3) greedy play is rule_cases_m1: +2 where cases >= 1
             (bins 1..5), -2 at 0 cases.
    m2       (start check) greedy play is rule_cases_m2: +2 where cases >= 2
             (bins 2..5), -2 at 0 and 1 case.
    neutral  (start check) 0 everywhere: P(rotate) = 1/2 in every cell, so
             sampled play tosses a fair coin and no rule is built in. Greedy
             play of this start never rotates (P > 1/2 is False), but only the
             trained table is ever played greedily.
    Why the start check: started at m1, the step 3 RL stayed close to m1 and
    did not find m2 at 0.75 v_dom, where m2 is the best rule. Started at m2,
    an RL that only stays where it starts will stay at m2; started at neutral,
    the table shows where the gradient leads with no rule built in.
    """
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}, got {init!r}")
    theta = np.full((N_CASE_BINS, N_FOLLOW_BINS), INIT_LOGIT)
    if init == "m1":
        theta[0, :] = -INIT_LOGIT
    elif init == "m2":
        # Fill `...`: how many case bins, counted from the top of the table
        # (bin 0 = 0 cases, bin 1 = 1 case, ...), m2 does NOT rotate in.
        # m2 rotates a community only when it has at least 2 cases.
        n_no_rotation_bins = 2
        theta[:n_no_rotation_bins, :] = -INIT_LOGIT
    else:
        # Fill `...`: the neutral table, the same shape as theta with every
        # entry 0, so that sigmoid gives P = 1/2 in every cell.
        theta = np.zeros_like(theta)
    return theta


def run_prefix(v, intro_rate, flip_prob, init="m1"):
    """File-name prefix of a cell's training runs.

    m1 keeps the step 3 names, so the saved runs are found as before. Other
    starts put _init<name> right after the cell tag. The step 3 readers glob
    "<tag>_lr*", so they never pick up a start-check run by mistake.
    """
    tag = f"community_rl_{cell_tag(v, intro_rate, flip_prob)}"
    return tag if init == "m1" else f"{tag}_init{init}"


class TabularRotationPolicy:
    """Callable for run_rl_trajectory(community_rule=...): which communities rotate today.

    rng=None plays greedily (rotate where P > 1/2); otherwise each community's
    choice is drawn from P with rng (one uniform per community every day).
    Records, per day: the case and follow bins, the choices (`decisions`, as
    CommunityRotationRule does) and P, for the REINFORCE update and the plots.
    """

    def __init__(self, theta, rng=None):
        self.theta = np.array(theta, dtype=float)
        self.rng = rng
        self.case_bins, self.follow_bins, self.decisions, self.probs = [], [], [], []

    def __call__(self, day, community_counts, community_follow):
        case_bin, follow_bin = state_bins(community_counts, community_follow)
        p = sigmoid(self.theta[case_bin, follow_bin])
        if self.rng is None:
            rotate = p > 0.5
        else:
            rotate = self.rng.random(len(p)) < p
        self.case_bins.append(case_bin)
        self.follow_bins.append(follow_bin)
        self.decisions.append(rotate.copy())
        self.probs.append(p)
        return rotate


def community_policy_trajectory(world, days, seed, v, intro_rate, flip_prob, policy, detect_prob=1.0, detect_delay=0):
    """One V3 run of a community rule or policy, with the streams of compare_world_once's rule rows.

    world: the tuple of build_community_world. compare_world_once gives every
    rule row: the SIS draws of stream 1, the willingness draw of stream 6, the
    imitation stream 3, a FRESH generator from stream 8 for the pure Nash coins
    and repair order, the outside events of streams 11 and 12, and (Round 12)
    the detection coins of stream 13 through a fresh CaseSignal (spawn(13)).
    This function does the same, so a rule played here equals its saved row
    for the same seed (checked in the sanity check). Returns run_rl_trajectory's
    V3 outputs (states, payoffs, recommendations, actions, strategy_history).
    detect_prob / detect_delay: the planner's case signal (D7); the defaults
    (1, 0) are the true counts of Round 11 and step 1.
    """
    from multiday_game import daily_event_mask, initial_willingness

    graph, communities, initial, groups, _controls, _sim = world
    rng = np.random.default_rng
    (sis_seed, _decision, imitation_seed, _recommendation, _revision, willingness_seed, _shuffle,
     random_ne_seed, _follower, _switch, intro_seed, flip_seed, detect_seed) = np.random.SeedSequence(seed).spawn(13)
    n_people = graph.number_of_nodes()
    sis_draw_rng = rng(sis_seed)
    draws = dict(infection_draws_by_day=sis_draw_rng.random((days, n_people)),
                 recovery_draws_by_day=sis_draw_rng.random((days, n_people)),
                 introductions_by_day=daily_event_mask(n_people, days, intro_rate / n_people, rng(intro_seed)),
                 type_flips_by_day=daily_event_mask(n_people, days, flip_prob, rng(flip_seed)))
    willingness = initial_willingness(n_people, "v3", rng(willingness_seed))
    signal = CaseSignal(communities, community_link_matrix(graph, communities),
                        rng(detect_seed).random((days + 1, n_people)), detect_prob, detect_delay)
    return run_rl_trajectory(graph, communities, initial, NO_TABLE, days, BETA, GAMMA, L_DAY, C, v,
                             rng(random_ne_seed), rng(sis_seed), **draws, belief="b1",
                             mechanism="community_rotation", strategies=willingness,
                             imitation_rng=rng(imitation_seed), cohort_groups=groups["even"],
                             community_rule=policy, case_signal=signal)


def community_rewards(payoffs, communities, n_communities=None):
    """Array (days, n_communities): each community's members' total payoff on each day.

    n_communities=None (Round 13, step 2f) reads the count from the ids, so the
    same call serves any network: build_community_world numbers the communities
    0, 1, ..., K - 1 (K = 8 on 8 x 25, 10 on the ring), every one of them has
    members, and the one-hot below needs exactly K columns. Rounds 11-12 used a
    fixed 8, which is what the ids give on 8 x 25, so their rewards are
    unchanged (gate G1 of step 2f).
    """
    communities = np.asarray(communities, dtype=int)                        # (N,) community id of each person
    if n_communities is None:
        # Fill `...`: K, the number of communities, from the ids alone (one
        # line, an int). The ids run 0 .. K - 1 with no gap. Hand values:
        #   ids [0, 0, 1, 2, 2]      -> 3
        #   8 x 25 (ids 0-7, 25 each) -> 8
        #   ring (ids 0-9, 20 each)   -> 10
        # Traps: the largest id is K - 1, not K; len(communities) is the
        # number of PEOPLE (200), not of communities.
        n_communities = int(communities.max())+1
    one_hot = np.eye(n_communities)[communities]                            # (N, n_communities)
    return np.asarray(payoffs) @ one_hot


def returns_to_go_by_community(rewards):
    """Undiscounted return-to-go of every community: out[t, j] = rewards[t, j] + ... + rewards[-1, j]."""
    rewards = np.asarray(rewards, dtype=float)
    # rewards has shape (days, n_communities): one column per community.
    # Fill `...`: the same reverse / cumulative sum / reverse as Round 10's
    # returns_to_go, but along the DAY axis only (axis=0), so each column is
    # summed on its own. Shape stays (days, n_communities).
    return np.cumsum(rewards[::-1], axis=0)[::-1]


def reinforce_update(theta, episodes, baseline, lr):
    """One REINFORCE step on a batch; returns (new theta, mean return-to-go per day, visits per cell).

    episodes: list of (case_bins, follow_bins, actions, rewards), each (days,
    n_communities); actions are the 0/1 choices (1 = rotate) actually played.
    baseline: array (days,) (or 0.0), the running mean of the community
    return-to-go of each day, subtracted from every community's return-to-go.
    The score of a Bernoulli choice with P = sigmoid(logit) is
        d log P(a) / d logit = a - P,
    and only the logit of the visited cell moves, so each decision adds
    advantage * (a - P) to its own cell. The step is the mean of these over the
    cell's visits in the batch (see the module docstring), times lr.
    """
    returns = [returns_to_go_by_community(rewards) for *_bins, rewards in episodes]
    mean_return = np.mean([r.mean(axis=1) for r in returns], axis=0)            # (days,)
    advantages = [r - np.reshape(baseline, (-1, 1)) for r in returns]           # (days, n_communities)
    scale = np.std(np.concatenate([a.ravel() for a in advantages])) + 1e-8

    total = np.zeros_like(theta)
    visits = np.zeros_like(theta)
    for (case_bins, follow_bins, actions, _rewards), advantage in zip(episodes, advantages):
        p = sigmoid(theta[case_bins, follow_bins])                              # (days, n_communities)
        # Fill `...`: the score d log P(a) / d logit of every decision, an
        # array (days, n_communities): the action played (as a float, 1.0 =
        # rotate) minus P.
        score = actions - p
        # Add advantage * score into each decision's cell; np.add.at sums
        # repeated cells correctly (plain fancy-index += would keep only one).
        np.add.at(total, (case_bins, follow_bins), advantage / scale * score)
        np.add.at(visits, (case_bins, follow_bins), 1.0)
    return theta + lr * total / np.maximum(visits, 1.0), mean_return, visits


def cell_tag(v, intro_rate, flip_prob):
    return f"v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}_eps{round(flip_prob * 1000):03d}"


def validation_scores(worlds_and_seeds, v, intro_rate, flip_prob, theta, sample):
    """Mean over the 500 validation runs of (group payoff, Followers on the last day, rotating share)."""
    payoffs, followers, rotating = [], [], []
    for world, seeds in worlds_and_seeds:
        for seed in seeds:
            policy = TabularRotationPolicy(theta, rng=np.random.default_rng([seed, 1]) if sample else None)
            _s, pay, _r, _a, strategies = community_policy_trajectory(world, DAYS, seed, v, intro_rate, flip_prob, policy)
            payoffs.append(float(np.asarray(pay).sum()))
            followers.append(float(np.asarray(strategies)[-1].mean()))
            rotating.append(float(np.mean(policy.decisions)))
    return float(np.mean(payoffs)), float(np.mean(followers)), float(np.mean(rotating))


def train(v, intro_rate, flip_prob, lr, seed_id, n_updates, batch, out_dir=OUT, val_runs=None, init="m1"):
    name = f"{run_prefix(v, intro_rate, flip_prob, init)}_lr{lr:g}_seed{seed_id}"
    if (out_dir / f"{name}.npz").exists():
        print(f"{name} exists; skipping.")
        return
    training = [world_and_seeds("validation", i, 0)[0] for i in range(N_WORLDS)]      # worlds only
    # The master stream does not depend on init: every start draws the same
    # sequence of training worlds and seeds for the same (seed_id, cell), so
    # the starts are compared on the same training episodes.
    master = np.random.default_rng([TRAIN_ROOT, seed_id, round(v * 100_000), round(intro_rate * 1000),
                                    round(flip_prob * 1000)])
    start = initial_theta(init)
    theta = start.copy()
    baseline, curve, started = None, [], time.time()
    for update in range(n_updates + 1):
        episodes = []
        for _ in range(batch):
            world = training[int(master.integers(N_WORLDS))]
            seed = int(master.integers(2 ** 63))
            policy = TabularRotationPolicy(theta, rng=np.random.default_rng([seed, 1]))
            _states, payoffs, _r, _a, _w = community_policy_trajectory(world, DAYS, seed, v, intro_rate, flip_prob, policy)
            episodes.append((np.array(policy.case_bins), np.array(policy.follow_bins),
                             np.array(policy.decisions, dtype=float), community_rewards(payoffs, world[1])))
        new_theta, batch_returns, visits = reinforce_update(theta, episodes, 0.0 if baseline is None else baseline, lr)
        if baseline is None:
            baseline = batch_returns            # the first batch only sets the baseline
        else:
            theta = new_theta
            baseline = 0.9 * baseline + 0.1 * batch_returns
        rotating = float(np.mean([e[2].mean() for e in episodes]))
        curve.append({"update": update, "mean_return": float(batch_returns[0]) * 8, "rotating_share": rotating,
                      "theta_max_change": float(np.abs(theta - start).max())})
        if update % 50 == 0:
            print(f"[{name}] update {update}/{n_updates} | batch 120-day return {curve[-1]['mean_return']:.0f} | "
                  f"rotating {rotating:.3f} | max |theta - start| {curve[-1]['theta_max_change']:.2f} | "
                  f"{time.time() - started:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", theta=theta, baseline=baseline, case_edges=CASE_EDGES, follow_edges=FOLLOW_EDGES)
    with open(out_dir / f"{name}_curve.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    validation = [world_and_seeds("validation", i, val_runs) for i in range(N_WORLDS)]
    rows = []
    for mode, sample in (("greedy", False), ("sample", True)):
        payoff, follow, rotating = validation_scores(validation, v, intro_rate, flip_prob, theta, sample)
        rows.append({"run_name": name, "v": v, "intro_rate": intro_rate, "flip_prob": flip_prob, "lr": lr,
                     "seed_id": seed_id, "init": init, "mode": mode, "val_payoff": payoff, "val_followers_end": follow,
                     "val_rotating_share": rotating})
        print(f"[{name}] validation {mode}: payoff {payoff:.1f}, Followers at the end {follow:.2f}, "
              f"rotating share {rotating:.3f}", flush=True)
    with open(out_dir / f"{name}_val.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{name}] done in {time.time() - started:.0f}s", flush=True)


def evaluate(v, intro_rate, flip_prob, out_dir=OUT, eval_runs=None, init="m1"):
    """Pick the best trained run of the cell and start on VALIDATION, then play it on the eval runs.

    Each start is picked among its own 4 runs (lr x seed) and written to its
    own file: community_rl_eval_<tag>_d120.csv for m1 (step 3), and
    community_rl_eval_<tag>_init<name>_d120.csv for the start check, whose
    rows are called community_rl_init<name>. The step 3 summarizer's file
    pattern does not match the start-check files.
    """
    from multiday_game import summarize_trajectory

    tag = cell_tag(v, intro_rate, flip_prob)
    suffix = "" if init == "m1" else f"_init{init}"
    output = out_dir / f"community_rl_eval_{tag}{suffix}_d{DAYS}.csv"
    if output.exists():
        print(f"{output} exists; skipping.")
        return
    prefix = run_prefix(v, intro_rate, flip_prob, init)
    candidates = [row for path in sorted(glob.glob(str(out_dir / f"{prefix}_lr*_seed*_val.csv")))
                  for row in csv.DictReader(open(path))]
    if not candidates:
        raise SystemExit(f"No trained runs for {tag}.")
    best = max(candidates, key=lambda row: float(row["val_payoff"]))
    theta = np.load(out_dir / f"{best['run_name']}.npz")["theta"]
    sample = best["mode"] == "sample"
    print(f"[eval {tag}] chosen on validation: {best['run_name']} {best['mode']} "
          f"(val payoff {float(best['val_payoff']):.1f} among {len(candidates)})", flush=True)
    rows = []
    for w in range(N_WORLDS):
        world, seeds = world_and_seeds("eval", w, eval_runs)
        for run, seed in enumerate(seeds):
            policy = TabularRotationPolicy(theta, rng=np.random.default_rng([seed, 1]) if sample else None)
            states, payoffs, recs, actions, strategies = community_policy_trajectory(world, DAYS, seed, v, intro_rate,
                                                                                     flip_prob, policy)
            summary = summarize_trajectory(world[0], states, payoffs, actions, recs, strategies)
            decisions = np.array(policy.decisions)
            summary.update(rotating_share=float(decisions.mean()),
                           rotating_path=";".join(str(int(x)) for x in decisions.sum(axis=1)))
            rows.append({"split": "eval", "world": w, "run": run, "policy": f"community_rl{suffix}", "days": DAYS,
                         "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": v, "behavior": "v3",
                         "intro_rate": intro_rate, "flip_prob": flip_prob, "chosen_run": best["run_name"],
                         "chosen_mode": best["mode"], **summary})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[eval {tag}] mean payoff {np.mean([r['group_payoff'] for r in rows]):.1f} on {len(rows)} runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Round 11 step 3: per-community rotate-or-Nash RL.")
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--intro-rate", type=float, required=True)
    parser.add_argument("--flip-prob", type=float, required=True)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed-id", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--init", choices=INITS, default="m1",
                        help="starting table: m1 (step 3), m2 or neutral (start check)")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--runs", type=int, default=None,
                        help="smoke tests only: runs per world for validation (train) or eval (evaluate)")
    args = parser.parse_args()
    if args.runs is not None and args.output_dir.resolve() == OUT.resolve():
        parser.error("--runs changes the validation / eval runs; use it only with another --output-dir")
    if args.mode == "train":
        train(args.v, args.intro_rate, args.flip_prob, args.lr, args.seed_id, args.updates, args.batch,
              args.output_dir, args.runs, args.init)
    else:
        evaluate(args.v, args.intro_rate, args.flip_prob, args.output_dir, args.runs, args.init)


if __name__ == "__main__":
    main()
