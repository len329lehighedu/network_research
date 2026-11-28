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

Round 8 options:
  --rl-belief b1   RL respondents forecast from what neighbors actually did
                   on their last day with the same signal (run_rl_trajectory).
                   The default, lottery, is the Report 7 belief.
  --mechanism repaired   train with train_scenarios_repaired and send
                   Nash-repaired profiles (run_rl_trajectory).
  --behavior v3    followers and self-deciders with imitation, for rotation
                   and RL (no recommendation is unchanged). The RL table is
                   trained as under V1; --table-from can reuse a V1 table.
  --table-from F   play the RL table saved in F (an .npz written by this
                   script) instead of training one; used to check how a
                   Report 7 table fares under the b1 belief. The .npz does
                   not store v, so --v must be the v the table was trained at.

Round 9 option:
  --random-ne      also play the pure Nash benchmark without learning (a
                   fair-coin profile repaired each day, row "random_ne"),
                   from an eighth random stream, so every other row equals
                   the run without the flag. The file name gets the suffix
                   _with_random_ne; use it with --table-from to replay the
                   saved repaired tables instead of retraining them.
  --follower-ne    (V3 only) also play the recommender that labels people
                   from past behavior, fixes likely self-deciders at their
                   predicted actions and repairs among the rest (row
                   "follower_ne", ninth stream), plus the same recommender
                   with S labels expiring after 1, 2 and 3 days (rows
                   "follower_ne_m1", "_m2", "_m3"). Extra columns
                   label_coverage, label_accuracy, fixed_share and
                   fixed_accuracy. Suffix _with_follower_ne.
  --social-ne      (V3 only; exploration, test of H2) also play the labeling
                   recommender that, after the equilibrium repair, keeps
                   switching movable people while that raises the group's
                   one-day payoff (rows "social_ne_m1" and
                   "social_ne_nolabels", ninth stream, same extra columns).
                   Suffix _with_social_ne. Every row is paired by seed, so a
                   run with only this flag can be joined on (world, run,
                   policy) with the _with_follower_ne files.
  --social-price   (V3 only; exploration, dynamic test) also play
                   social_ne_nolabels with the case price in its group
                   objective scaled by 1.25, 1.5 and 2 (rows "social_ne_k1.25",
                   "social_ne_k1.5", "social_ne_k2"; SOCIAL_CASE_PRICE_SCALES). Suffix
                   _with_social_price; join with the _with_social_ne files.
Report 7 runs (lottery belief, trained here, v in whole hundredths) keep
their names, e.g. rl_community_v1_v014_w00.csv. Any other run is named with v in units of 1e-5 and the belief, e.g.
rl_community_v1_b1_v02375_w00.csv, so 0.02375 and 0.0475 stay distinct and
no saved file is overwritten.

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
    parser.add_argument("--rl-belief", choices=("lottery", "b1"), default="lottery")
    parser.add_argument("--behavior", choices=("v1", "v3"), default="v1",
                        help="v3: followers and self-deciders with imitation (Round 8).")
    parser.add_argument("--mechanism", choices=("lottery", "repaired"), default="lottery",
                        help="repaired: train and send Nash-repaired profiles (Round 8).")
    parser.add_argument("--table-from", type=Path, default=None,
                        help="Saved .npz whose RL table is played instead of training one.")
    parser.add_argument("--random-ne", action="store_true",
                        help="Also play the pure Nash benchmark without learning (Round 9).")
    parser.add_argument("--follower-ne", action="store_true",
                        help="V3 only: also play the recommender that plans for self-deciders (Round 9).")
    parser.add_argument("--social-ne", action="store_true",
                        help="V3 only: also play the labeling recommender with a group-payoff repair (H2 test).")
    parser.add_argument("--social-price", action="store_true",
                        help="V3 only: the group-payoff repair with the case price scaled by 1.25, 1.5 and 2.")
    parser.add_argument("--switch-grid", action="store_true",
                        help="V3 only: also play the p-rule (pure Nash, each A sent home with prob p) "
                             "for p = 0, 0.1, ..., 1 (Round 10).")
    parser.add_argument("--switch-schedule", action="store_true",
                        help="V3 only: the p-rule on the first T days only, random or contact-targeted "
                             "(Round 10, step 3a).")
    parser.add_argument("--cohort", action="store_true",
                        help="V3 only: rules with rotation-even cohort structure on top of pure Nash "
                             "(Round 10 mechanism check).")
    parser.add_argument("--rotation-hybrid", action="store_true",
                        help="V3 only: rotation (even) for the first T days, then pure Nash (Round 10 mechanism check).")
    args = parser.parse_args()
    if args.rotation_hybrid and args.behavior != "v3":
        parser.error("--rotation-hybrid needs --behavior v3")
    if args.cohort and args.behavior != "v3":
        parser.error("--cohort needs --behavior v3")
    if args.switch_grid and args.behavior != "v3":
        parser.error("--switch-grid needs --behavior v3")
    if args.switch_schedule and args.behavior != "v3":
        parser.error("--switch-schedule needs --behavior v3")
    if args.follower_ne and args.behavior != "v3":
        parser.error("--follower-ne needs --behavior v3")
    if args.social_ne and args.behavior != "v3":
        parser.error("--social-ne needs --behavior v3")
    if args.social_price and args.behavior != "v3":
        parser.error("--social-price needs --behavior v3")
    if not 0 <= args.world < N_WORLDS:
        parser.error(f"--world must be in 0..{N_WORLDS - 1}")
    warnings.simplefilter("ignore")   # 0/0 in Bayes weights of never-sent signals is handled

    report7_naming = (args.rl_belief == "lottery" and args.table_from is None and args.mechanism == "lottery"
                      and args.behavior == "v1" and not args.random_ne and args.days == 14
                      and abs(args.v * 100 - round(args.v * 100)) < 1e-9)
    if report7_naming:
        tag = f"v{round(args.v * 100):03d}_w{args.world:02d}"   # Report 7 naming, v in hundredths
    else:
        source = "" if args.table_from is None else "_from_" + args.table_from.stem.replace("rl_community_", "")
        mech = "" if args.mechanism == "lottery" else f"{args.mechanism}_"
        tag = f"{mech}{args.rl_belief}_v{round(args.v * 100_000):05d}_w{args.world:02d}{source}"
        if args.random_ne:
            tag += "_with_random_ne"
        if args.follower_ne:
            tag += "_with_follower_ne"
        if args.social_ne:
            tag += "_with_social_ne"
        if args.social_price:
            tag += "_with_social_price"
        if args.switch_grid:
            tag += "_with_switch_grid"
        if args.switch_schedule:
            tag += "_with_switch_schedule"
        if args.cohort:
            tag += "_with_cohort"
        if args.rotation_hybrid:
            tag += "_with_rotation_hybrid"
        # Round 10: a horizon other than the 14 days of Rounds 7-9 gets its own
        # suffix, so a longer run neither collides with the saved 14-day file of
        # the same world and flags nor is skipped because that file exists.
        if args.days != 14:
            tag += f"_d{args.days}"
    output = args.output_dir / f"rl_community_{args.behavior}_{tag}.csv"
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    beta, gamma, L_day, c, v = 0.04, 0.2, 10.0, 0.05, args.v
    world_sequence = np.random.SeedSequence(WORLD_ROOT).spawn(N_WORLDS)[args.world]
    graph, communities, initial, rotation_groups, _controls, simulation_sequence = build_community_world(world_sequence)

    started = time.time()
    if args.table_from is None:
        train_seed = int(np.random.SeedSequence([TRAIN_ROOT, args.world]).generate_state(1, dtype=np.uint64)[0])
        table, scores = train_rl_table(graph, communities, COMMUNITY_K_GRID, beta, gamma, L_day, c, v,
                                       args.steps, args.seeds, train_seed, mechanism=args.mechanism)
        print(f"[{tag}] trained {len(table)} cells in {time.time() - started:.0f}s", flush=True)
    else:
        saved = np.load(args.table_from)
        if tuple(saved["grid"]) != tuple(COMMUNITY_K_GRID):
            parser.error(f"{args.table_from} was trained on another k grid.")
        # Rebuild {k: (weights, components)} exactly as train_rl_table returns it.
        # components[i] has shape (scenarios, communities, max size + 1); list() gives
        # the nested lists of per-community level vectors that run_rl_trajectory reads.
        table = {int(k): (saved["weights"][i], [list(comp) for comp in saved["components"][i]])
                 for i, k in enumerate(saved["grid"])}
        scores = {int(k): float(x) for k, x in zip(saved["grid"], saved["scores"])}
        print(f"[{tag}] loaded {len(table)} cells from {args.table_from}", flush=True)

    # Evaluation runs: the world's own simulation stream (stream 8 of build_community_world).
    rows = []
    for run, child in enumerate(simulation_sequence.spawn(args.runs)):
        seed = int(child.generate_state(1, dtype=np.uint64)[0])
        # Fill `...`: play every policy on this seed with compare_world_once
        # (graph, communities, initial, rotation_groups, table, days, seed, then
        # beta, gamma, L_day, c, v).
        results = compare_world_once(graph, communities, initial, rotation_groups, table, args.days, seed, beta, gamma, L_day, c, v,
                                     rl_belief=args.rl_belief, rl_mechanism=args.mechanism,
                                     behavior=args.behavior, include_random_ne=args.random_ne,
                                     include_follower_ne=args.follower_ne, include_social_ne=args.social_ne,
                                     include_social_price=args.social_price,
                                     include_switch_grid=args.switch_grid,
                                     include_switch_schedule=args.switch_schedule,
                                     include_cohort=args.cohort,
                                     include_rotation_hybrid=args.rotation_hybrid)
        for policy, summary in results.items():
            rows.append({"world": args.world, "run": run, "policy": policy, "days": args.days,
                         "beta": beta, "gamma": gamma, "L_day": L_day, "c": c, "v": v, "behavior": args.behavior,
                         "rotation_belief": "last_same_phase", "rl_belief": args.rl_belief, "rl_mechanism": args.mechanism,
                         "table_from": "" if args.table_from is None else args.table_from.name,
                         "steps": args.steps, "seeds": args.seeds,
                         "initial_infected": int(initial.sum()), **summary})

    with output.open("w", newline="", encoding="utf-8") as handle:
        # Columns in order of first appearance: the follower_ne row adds two
        # diagnostics, other rows leave them empty. Without --follower-ne this
        # is exactly list(rows[0]), so earlier files keep their layout.
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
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
