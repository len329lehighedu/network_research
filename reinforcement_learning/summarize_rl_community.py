"""Step 3 (Round 7): summarize the RL vs rotation vs no-rec runs on the 200-person network.

Reads every finished job file rl_community_v1_v{vvv}_w{ww}.csv in --input-dir
(a job writes its CSV only when it is complete, so a half-finished overnight
run can be summarized safely). For each v it reports, per policy, the mean
group payoff, infected person-days and follow rate, and the paired difference
RL minus every other policy.

Uncertainty unit = world. Each world's 50 runs are first averaged into one
number per policy; the 95% interval then resamples whole worlds
(bootstrap_world_mean_ci / paired_world_mean_ci in network_sis/network_communities.py,
the same helpers and seed as the earlier community experiments). The runs of a
world share its graph and its trained RL table, so they are not independent
draws; resampling runs would make the intervals too narrow.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_rl_community.py \
        --input-dir reinforcement_learning/data/rl_community
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci

POLICIES = ("no_recommendation", "rotation_whole", "rotation_random", "rotation_even", "rl")
METRICS = ("group_payoff", "infected_person_days", "follow_rate")


def load_rows(input_dir):
    """All rows of all finished job CSVs, grouped by v. Numbers become floats ('' -> nan)."""
    rows_by_v = defaultdict(list)
    for path in sorted(input_dir.glob("rl_community_v1_v*_w*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                # no_recommendation has no follow rate (nothing to follow): keep it as nan.
                parsed = {key: row[key] for key in ("policy", "behavior", "rotation_belief")}
                for key in ("world", "run", "v", *METRICS):
                    parsed[key] = float(row[key]) if row[key] != "" else float("nan")
                rows_by_v[parsed["v"]].append(parsed)
    return rows_by_v


def world_means(rows, metric):
    """One number per (policy, world): the mean of `metric` over that world's runs.

    Returns (worlds, by_policy) where worlds is the sorted list of world indices
    and by_policy[policy] is an array aligned with worlds, so by_policy["rl"][i]
    and by_policy["rotation_whole"][i] belong to the same world i. That
    alignment is what makes the paired world bootstrap paired.
    """
    worlds = sorted({int(r["world"]) for r in rows})
    by_policy = {}
    for policy in POLICIES:
        # Fill `...`: for each world, average `metric` over the rows of this
        # policy in this world (all its runs). Hint: np.mean of a list
        # comprehension over rows, keeping r["policy"] == policy and r["world"] == world.
        by_policy[policy] = np.array([np.mean([r[metric] for r in rows if r["policy"] == policy and r["world"] == world]) for world in worlds])
    return worlds, by_policy


def format_ci(mean, interval):
    lower, upper = interval
    return f"{mean:.2f} [{lower:.2f}, {upper:.2f}]"


def main():
    parser = argparse.ArgumentParser(description="Summarize the community RL benchmark with world bootstrap CIs.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--per-world", action="store_true", help="Also print each world's mean payoff.")
    args = parser.parse_args()

    rows_by_v = load_rows(args.input_dir)
    for v in sorted(rows_by_v):
        rows = rows_by_v[v]
        means = {metric: world_means(rows, metric) for metric in METRICS}
        worlds = means["group_payoff"][0]
        print(f"\n## v = {v:g} ({len(worlds)} worlds, 95% CI by world)\n")

        print("| Policy | Group payoff | Infected person-days | Follow rate |")
        print("|---|---|---|---|")
        for policy in POLICIES:
            payoff = format_ci(*bootstrap_world_mean_ci(means["group_payoff"][1][policy]))
            infected = format_ci(*bootstrap_world_mean_ci(means["infected_person_days"][1][policy]))
            follow = means["follow_rate"][1][policy]
            follow_text = "-" if np.isnan(follow).all() else f"{np.mean(follow):.3f}"
            print(f"| {policy} | {payoff} | {infected} | {follow_text} |")

        print("\n| RL minus | Payoff difference | Infected person-days difference |")
        print("|---|---|---|")
        for other in POLICIES[:-1]:
            # Fill `...`: the paired world bootstrap of RL minus `other` on the
            # payoff. Hint: paired_world_mean_ci(first_by_world, second_by_world)
            # takes the two aligned arrays means["group_payoff"][1][...] and
            # returns (mean, (lower, upper)) of first minus second.
            payoff_difference = paired_world_mean_ci(means["group_payoff"][1]["rl"], means["group_payoff"][1][other])
            infected_difference = paired_world_mean_ci(means["infected_person_days"][1]["rl"],
                                                       means["infected_person_days"][1][other])
            print(f"| {other} | {format_ci(*payoff_difference)} | {format_ci(*infected_difference)} |")

        if args.per_world:
            print("\nPer-world mean payoff:")
            for i, world in enumerate(worlds):
                print(f"  w{world:02d} " + ", ".join(
                    f"{policy} {means['group_payoff'][1][policy][i]:.2f}" for policy in POLICIES))


if __name__ == "__main__":
    main()
