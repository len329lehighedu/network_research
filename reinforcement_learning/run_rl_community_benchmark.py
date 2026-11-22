"""Step 3 (Round 7): RL vs rotation vs no recommendation on the 200-person community network.

One job = one (v, world) pair. The job builds world `--world` of the community
experiments (np.random.SeedSequence(2026).spawn(20), build_community_world in
network_sis/network_communities.py: 8 communities of 25, 10 people infected at
the start, the whole / random / even rotation splits), trains the RL table on
THAT world (train_rl_table, full budget, training seeds that are never the
evaluation seeds), and then plays every policy on --runs paired runs:
    no_recommendation, rotation_whole, rotation_random, rotation_even, rl
14 days, V1 (people free to ignore), rotation belief last same phase.
The daily CE cannot be solved at N = 200, so it is not in this comparison.

Each job writes its own CSV and .npz, and skips itself if its CSV exists, so
an overnight run that stops can simply be started again. Run from the
repository root (one job):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_rl_community_benchmark.py \
        --v 0.14 --world 0 --output-dir reinforcement_learning/data/rl_community
"""

import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np

from network_communities import build_community_world
from reinforcement_learning.rl_recommender import COMMUNITY_K_GRID, compare_world_once, train_rl_table

N_WORLDS = 20          # the community experiments' worlds
WORLD_ROOT = 2026      # np.random.SeedSequence(2026).spawn(N_WORLDS), as run_community_experiment
TRAIN_ROOT = 7070      # training seeds: SeedSequence([TRAIN_ROOT, world]), disjoint from every evaluation stream


def main():
    parser = argparse.ArgumentParser(description="RL vs rotation vs no-rec on one 200-person world.")
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--world", type=int, required=True, help=f"0..{N_WORLDS - 1}")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.world < N_WORLDS:
        parser.error(f"--world must be in 0..{N_WORLDS - 1}")
    warnings.simplefilter("ignore")   # 0/0 in Bayes weights of never-sent signals is handled

    tag = f"v{round(args.v * 100):03d}_w{args.world:02d}"
    output = args.output_dir / f"rl_community_v1_{tag}.csv"
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    beta, gamma, L_day, c, v = 0.04, 0.2, 10.0, 0.05, args.v
    world_sequence = np.random.SeedSequence(WORLD_ROOT).spawn(N_WORLDS)[args.world]
    graph, communities, initial, rotation_groups, _controls, simulation_sequence = build_community_world(world_sequence)

    started = time.time()
    train_seed = int(np.random.SeedSequence([TRAIN_ROOT, args.world]).generate_state(1, dtype=np.uint64)[0])
    table, scores = train_rl_table(graph, communities, COMMUNITY_K_GRID, beta, gamma, L_day, c, v,
                                   args.steps, args.seeds, train_seed)
    print(f"[{tag}] trained {len(table)} cells in {time.time() - started:.0f}s", flush=True)

    # Evaluation runs: the world's own simulation stream (stream 8 of build_community_world).
    rows = []
    for run, child in enumerate(simulation_sequence.spawn(args.runs)):
        seed = int(child.generate_state(1, dtype=np.uint64)[0])
        # Fill `...`: play every policy on this seed with compare_world_once
        # (graph, communities, initial, rotation_groups, table, days, seed, then
        # beta, gamma, L_day, c, v).
        results = compare_world_once(graph, communities, initial, rotation_groups, table, args.days, seed, beta, gamma, L_day, c, v)
        for policy, summary in results.items():
            rows.append({"world": args.world, "run": run, "policy": policy, "days": args.days,
                         "beta": beta, "gamma": gamma, "L_day": L_day, "c": c, "v": v, "behavior": "v1",
                         "rotation_belief": "last_same_phase", "steps": args.steps, "seeds": args.seeds,
                         "initial_infected": int(initial.sum()), **summary})

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(output.with_suffix(".npz"), grid=np.array(COMMUNITY_K_GRID),
             scores=np.array([scores[k] for k in COMMUNITY_K_GRID]),
             weights=np.array([table[k][0] for k in COMMUNITY_K_GRID]),
             components=np.array([np.array(table[k][1]) for k in COMMUNITY_K_GRID]))

    means = {policy: np.mean([r["group_payoff"] for r in rows if r["policy"] == policy]) for policy in results}
    follow = np.mean([r["follow_rate"] for r in rows if r["policy"] == "rl"])
    print(f"[{tag}] done in {time.time() - started:.0f}s | mean payoff "
          + ", ".join(f"{p} {m:.2f}" for p, m in means.items()) + f" | RL follow {follow:.3f}", flush=True)


if __name__ == "__main__":
    main()
