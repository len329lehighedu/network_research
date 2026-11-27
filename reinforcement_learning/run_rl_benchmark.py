"""Step 3 (Round 7): RL recommender vs daily CE on the 10-person network, 14 days, V1.

Same network, parameters, start cases, evaluation seed and paired bootstrap as
game/run_multiday_benchmark.py and reinforcement_learning/run_lookahead_benchmark.py.
Three recommenders, all seeing only (day, prevalence):
    daily_ce   the benchmark's daily CE lottery at every (t, k)
    rl_mu0     scenario lottery learned by train_scenarios_primal_dual, mu = 0
    rl_mu001   the same with the follow-rate tie-breaker mu = 0.01
Both RL tables optimize the daily CE's one-day objective, so they are the same
row on every day, like the daily CE. People respond with the V1 rule
(free to ignore), through the same simulator and the same streams as the
daily CE (compare_tables_replicates).

Round 8, --mechanism repaired: one RL table, rl_repaired, trained with
train_scenarios_repaired (draws repaired into pure Nash equilibria, no mu),
written as a profile lottery with repaired_profile_lottery, and scored next
to the daily CE by the same compare_tables_replicates call.

Run from the repository root:
    PYTHONPATH=.:game .venv/bin/python reinforcement_learning/run_rl_benchmark.py \
        --v 0.14 --runs 1000 --output reinforcement_learning/data/rl_scenarios_v1_v014_r1000.csv
Writes the CSV (one row per start case, replicate and policy) and an .npz with
the two learned tables next to it.
"""

import argparse
import csv
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

from multiday_game import make_two_community_graph, paired_payoff_difference_ci, summarize_policy_replicates
from reinforcement_learning.lookahead_ce import compare_tables_replicates, daily_ce_lottery_table
from reinforcement_learning.rl_recommender import (mixture_to_profile_lottery, repaired_profile_lottery,
                                                   train_scenarios_primal_dual, train_scenarios_repaired)


def train_scenario_row(graph, groups, beta, gamma, L_day, c, v, mu, n_steps, n_seeds, train_seed):
    """One learned lottery per infected count k = 0..N, as profile lotteries (a table row).

    Each k gets its own child seeds from train_seed, and several training
    seeds; the lottery kept is the one with the best training score (V1 value
    estimate minus mu * expected ignores). The evaluation root_seed 123 is
    never used for training.
    """
    n_people = graph.number_of_nodes()
    row = []
    for k, k_seed in enumerate(np.random.SeedSequence(train_seed).spawn(n_people + 1)):
        best = None
        for child in k_seed.spawn(n_seeds):
            # The trainer builds SeedSequence(seed), which needs an int: draw one
            # from the child, as compare_tables_replicates does.
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            result = train_scenarios_primal_dual(
                graph, groups, k / n_people, beta, L_day, gamma, c, v, n_steps, seed, mu=mu)
            # Fill `...`: keep `result` when nothing is kept yet or its score
            # (result[0]) beats the kept one's score (best[0]).
            if best is None or result[0] > best[0]:
                best = result
        _, weights, components = best
        lottery = mixture_to_profile_lottery(graph, groups, weights, components)
        row.append(lottery / lottery.sum())
        print(f"  mu={mu} k={k}: training score {best[0]:.4f}", flush=True)
    return row


def train_repaired_row(graph, groups, beta, gamma, L_day, c, v, n_steps, n_seeds, train_seed, n_orders):
    """As train_scenario_row, for the repaired mechanism: one profile lottery per k = 0..N.

    Each k trains train_scenarios_repaired on n_seeds child seeds of
    train_seed (best score kept), then writes the kept scenario lottery as the
    profile lottery it actually sends (repaired_profile_lottery at pi = k / N).
    The repair orders of that step come from their own seeds,
    SeedSequence([train_seed, 1]).spawn(N + 1), never the evaluation seed 123.
    """
    n_people = graph.number_of_nodes()
    convert_seeds = np.random.SeedSequence([train_seed, 1]).spawn(n_people + 1)
    row = []
    for k, k_seed in enumerate(np.random.SeedSequence(train_seed).spawn(n_people + 1)):
        best = None
        for child in k_seed.spawn(n_seeds):
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            result = train_scenarios_repaired(graph, groups, k / n_people, beta, L_day, gamma, c, v, n_steps, seed)
            if best is None or result[0] > best[0]:
                best = result
        _, weights, components = best
        lottery = repaired_profile_lottery(graph, groups, weights, components, k / n_people, beta, L_day, gamma,
                                           c, v, np.random.default_rng(convert_seeds[k]), n_orders=n_orders)
        row.append(lottery / lottery.sum())
        print(f"  repaired k={k}: training score {best[0]:.4f}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description="Compare daily CE with the scenario RL recommender.")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--v", type=float, default=0.14)
    parser.add_argument("--steps", type=int, default=20_000, help="Training steps per seed and k.")
    parser.add_argument("--seeds", type=int, default=3, help="Training seeds per k (best score kept).")
    parser.add_argument("--train-seed", type=int, default=2026)
    parser.add_argument("--mechanism", choices=("lottery", "repaired"), default="lottery")
    parser.add_argument("--n-orders", type=int, default=100,
                        help="Repair orders per drawn profile when writing the repaired lottery.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists; saved data is never overwritten, pick a new name.")
    warnings.simplefilter("ignore")   # 0/0 in Bayes weights of never-sent signals is handled

    graph, groups = make_two_community_graph()
    n_people = graph.number_of_nodes()
    beta, gamma, L_day, c, v = 0.04, 0.2, 10.0, 0.05, args.v
    root_seed = 123

    started = time.time()
    rows_by_mu = {}
    if args.mechanism == "repaired":
        print(f"Training rl_repaired (v={v:g})", flush=True)
        rows_by_mu["rl_repaired"] = train_repaired_row(graph, groups, beta, gamma, L_day, c, v,
                                                       args.steps, args.seeds, args.train_seed, args.n_orders)
    else:
        for name, mu in (("rl_mu0", 0.0), ("rl_mu001", 0.01)):
            print(f"Training {name} (v={v:g})", flush=True)
            rows_by_mu[name] = train_scenario_row(graph, groups, beta, gamma, L_day, c, v, mu,
                                                  args.steps, args.seeds, args.train_seed)
    print(f"Training done in {time.time() - started:.0f}s", flush=True)

    tables = {"daily_ce": daily_ce_lottery_table(graph, args.days, beta, L_day, gamma, c, v)}
    tables.update({name: [row] * args.days for name, row in rows_by_mu.items()})
    policies = tuple(tables)

    all_rows = []
    for initial_case in (4, 0):
        infected = np.zeros(n_people, dtype=bool)
        infected[initial_case] = True
        print(f"\nInitial infection: node {initial_case}, v={v:g}, behavior=v1", flush=True)
        rows = compare_tables_replicates(graph, infected, tables, args.runs, root_seed,
                                         beta, gamma, L_day, c, v, behavior="v1")
        for row in rows:
            all_rows.append({
                "initial_case": initial_case, "days": args.days, "root_seed": root_seed,
                "beta": beta, "gamma": gamma, "L_day": L_day, "c": c, "v": v, "behavior": "v1",
                "steps": args.steps, "seeds": args.seeds, "train_seed": args.train_seed,
                "mechanism": args.mechanism,
                **row,
            })

        for policy, summary in summarize_policy_replicates(rows).items():
            print(f"{policy}: infected person-days={summary['infected_person_days']:.2f}, "
                  f"group payoff={summary['group_payoff']:.2f}, follow rate={summary['follow_rate']:.3f}")

        # Same bootstrap seed and draws as the benchmark, per start case.
        bootstrap_rng = np.random.default_rng(456)
        for policy_a, policy_b in combinations(policies, 2):
            mean, lower, upper = paired_payoff_difference_ci(rows, policy_b, policy_a, bootstrap_rng, draws=2000)
            print(f"{policy_b} - {policy_a}: {mean:.2f} [{lower:.2f}, {upper:.2f}]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    np.savez(args.output.with_suffix(".npz"), **{name: np.array(row) for name, row in rows_by_mu.items()})
    print(f"\nSaved {len(all_rows)} rows to {args.output} and RL tables to {args.output.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
