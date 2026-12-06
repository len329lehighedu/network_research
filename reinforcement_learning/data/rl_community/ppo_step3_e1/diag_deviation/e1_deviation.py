# Scratch diagnostic for the E1 start check (2026-12-04): one community deviates from rule E1.
#
# Why: the community PPO credits each community's decision with that community's OWN payoff (community_rewards).
# With a shared network, the expected update then follows each community's own incentive given what the others
# do (a symmetric Nash direction), not the group's. If a community gains by skipping its pre-emptive rotations
# while the other seven keep playing E1, that update pushes the shared policy away from E1, even though E1 is
# better for the group. This script measures that incentive directly, with no learning:
#   baseline : all 8 communities play E1 (m, n*): rotate if O >= m or N >= n*;
#   deviate k: community k plays "own cases only" (rotate if O >= m, no pre-emptive rotation), the rest play E1.
# Same seed for every variant of a run (the trajectory function rebuilds every stream from the seed), so the
# differences are paired run by run. Validation worlds (used only for picking, never eval).
#
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python e1_deviation.py run --v 0.0475 --lam 0 --m 1 --n-star 2.20 \
#       --world 0 --out-dir DIR [--detect-prob 0.5 --detect-delay 2] [--runs 25]
#   PYTHONPATH=.:game:network_sis .venv/bin/python e1_deviation.py check     (gate: baseline = saved rule rows)
import argparse, csv, time
from pathlib import Path
import numpy as np
from reinforcement_learning.community_rl import community_policy_trajectory, community_rewards
from reinforcement_learning.community_ppo import DAYS
from reinforcement_learning.run_community_rules import world_and_seeds
from multiday_game import summarize_trajectory

N_COMMUNITIES = 8


class DeviateOne:
    """E1 (m, n*) for every community, except `deviator`, which rotates only on its own cases (O >= m).

    deviator None = plain E1. Mirrors CommunityRotationRule("own_or_neighbor"): it reads the planner's own count O
    (community_counts) and neighbor cases N (needs_signal = True makes run_rl_trajectory pass N and T).
    Records every day's decisions and the pre-emptive states (O < m and N >= n*) of every community.
    """
    needs_signal, needs_exposure = True, False

    def __init__(self, m, n_star, deviator=None):
        self.m, self.n_star, self.deviator = m, n_star, deviator
        self.decisions, self.preemptive = [], []

    def __call__(self, day, community_counts, community_follow, exposure=None, neighbor=None, trend=None):
        own = np.asarray(community_counts) >= self.m
        pre = ~own & (np.asarray(neighbor, dtype=float) >= self.n_star)
        rotate = own | pre
        if self.deviator is not None:
            rotate[self.deviator] = own[self.deviator]
        self.decisions.append(rotate.copy())
        self.preemptive.append(pre.copy())
        return rotate


def play(world, seed, v, lam, m, n_star, deviator, detect_prob, detect_delay):
    policy = DeviateOne(m, n_star, deviator)
    states, pays, recs, acts, strat = community_policy_trajectory(world, DAYS, seed, v, lam, 0.01, policy,
                                                                  detect_prob, detect_delay)
    s = summarize_trajectory(world[0], states, pays, acts, recs, strat)
    by_comm = community_rewards(pays, world[1], N_COMMUNITIES).sum(axis=0)        # (8,) each community's own total
    dec, pre = np.array(policy.decisions), np.array(policy.preemptive)
    return s["group_payoff"], by_comm, dec.mean(), (dec & pre).sum(axis=0), pre.sum(axis=0)


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = (f"dev_v{round(args.v * 1e5):05d}_lam{round(args.lam * 1000):04d}_m{args.m}_n{args.n_star:.2f}"
            f"_p{round(args.detect_prob * 100):03d}_lag{args.detect_delay}_w{args.world:02d}.csv")
    if (out / name).exists():
        print(f"{name} exists; skipping.")
        return
    world, seeds = world_and_seeds("validation", args.world, args.runs)
    rows, t0 = [], time.time()
    for run_id, seed in enumerate(seeds):
        for deviator in [None] + list(range(N_COMMUNITIES)):
            group, by_comm, share, pre_rot, pre_states = play(world, seed, args.v, args.lam, args.m, args.n_star,
                                                              deviator, args.detect_prob, args.detect_delay)
            rows.append({"world": args.world, "run": run_id, "deviator": -1 if deviator is None else deviator,
                         "group_payoff": group, "rotating_share": share,
                         **{f"pay_{c}": by_comm[c] for c in range(N_COMMUNITIES)},
                         **{f"pre_rot_{c}": int(pre_rot[c]) for c in range(N_COMMUNITIES)},
                         **{f"pre_states_{c}": int(pre_states[c]) for c in range(N_COMMUNITIES)}})
    tmp = out / (name + ".part")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.rename(out / name)                     # complete files only: a killed job leaves a .part, rerun skips nothing
    print(f"{name}: {len(rows)} trajectories in {time.time() - t0:.0f}s")


def check():
    """Gate. Expected values from saved data and identities, not from this script:
      C1 baseline (deviator None) on validation world 0, runs 0-2 = the saved rule E1 rows (group_payoff,
         rotating_share) of the rules batch, for the 3 E1 rules of the batch;
      C2 the 8 community totals sum to group_payoff (community_rewards splits the same payoffs);
      C3 the deviator never rotates pre-emptively (pre_rot of k = 0), the others still can.
    """
    cases = [(0.0475, 0.0, 1, 2.20, 1.0, 0, "_signal"), (0.0475, 0.025, 1, 1.56, 0.5, 2, "_p050_lag2_signal"),
             (0.07125, 0.1, 2, 2.64, 1.0, 0, "_signal")]
    ok1 = ok2 = ok3 = True
    for v, lam, m, n_star, p, lag, suffix in cases:
        world, seeds = world_and_seeds("validation", 0, 3)
        path = (f"reinforcement_learning/data/rl_community/community_rules_validation_v{round(v * 1e5):05d}"
                f"_lam{round(lam * 1000):04d}_eps010_w00_d120{suffix}.csv")
        saved = {int(r["run"]): r for r in csv.DictReader(open(path)) if r["policy"] == f"rule_e1_m{m}_n{n_star:.2f}"}
        for run_id, seed in enumerate(seeds):
            t0 = time.time()
            group, by_comm, share, pre_rot, _ = play(world, seed, v, lam, m, n_star, None, p, lag)
            dt = time.time() - t0
            same = (abs(group - float(saved[run_id]["group_payoff"])) < 1e-6
                    and abs(share - float(saved[run_id]["rotating_share"])) < 1e-9)
            ok1 &= same
            ok2 &= abs(by_comm.sum() - group) < 1e-6
            g3, _, _, pre_rot3, _ = play(world, seed, v, lam, m, n_star, 3, p, lag)
            ok3 &= pre_rot3[3] == 0
            print(f"   m{m} n*{n_star} p{p} run {run_id}: E1 {group:.4f} vs saved {float(saved[run_id]['group_payoff']):.4f}"
                  f", rot {share:.6f} vs {float(saved[run_id]['rotating_share']):.6f}; pre-emptive rotations by "
                  f"community {list(pre_rot)}; deviator 3 -> {list(pre_rot3)}, group {g3 - group:+.1f}; {dt:.2f}s/run")
    for label, ok in (("C1 baseline = saved E1 rule rows (3 rules x 3 runs)", ok1),
                      ("C2 community totals sum to group_payoff", ok2), ("C3 deviator never pre-empts", ok3)):
        print("PASS" if ok else "FAIL", label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--v", type=float, required=True)
    r.add_argument("--lam", type=float, required=True)
    r.add_argument("--m", type=int, required=True)
    r.add_argument("--n-star", type=float, required=True)
    r.add_argument("--detect-prob", type=float, default=1.0)
    r.add_argument("--detect-delay", type=int, default=0)
    r.add_argument("--world", type=int, required=True)
    r.add_argument("--runs", type=int, default=25)
    r.add_argument("--out-dir", required=True)
    sub.add_parser("check")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else check()
