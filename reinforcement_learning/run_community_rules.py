"""Round 11, step 2: Wayne's simple rules on the 200-person network with outside introductions (V3).

Wayne: "Run the simple rules first. If no single rule is best across v and
introduction rates, RL likely has room to help." Each job plays, on one world
and one setting (v, lambda, epsilon), every rule of compare_world_once's
include_community_rules plus the usual comparisons:
    no_recommendation, rotation_whole / _random / _even, random_ne,
    rule_always, rule_never, rule_first_T{T}, rule_cases_m{m}
(rule_never == random_ne and rule_always == rotation_even run for run; they
are kept as pairing checks). V3, 120 days by default, no Round 9 RL row.

Two splits of runs, so T and m are chosen without touching the runs they are
judged on (no winner's curse):
  validation  the 20 TRAINING worlds of Round 10 (SeedSequence([1010, i])),
              25 runs each from SeedSequence([5050, i, j]): the same 500
              validation runs as switch_policy_rl.py. T and m are picked here.
  eval        the 20 evaluation worlds (SeedSequence(2026).spawn(20)), 50 runs
              each from the world's own simulation stream, as
              run_rl_community_benchmark.py. The picked rules are judged here.
Both splits play every rule, so the selection can be redone from the saved
files with any criterion, but it must be made on the validation files only.

Parameters: beta 0.04, gamma 0.2, L_day 10, c 0.05 (all rounds); v in units
of v_dom = 0.095 on this network; --intro-rate = lambda, the expected number
of people infected from outside per day over the whole network (each person
with probability lambda / 200 per day, whatever they do); --flip-prob =
epsilon, each person's daily chance of switching type (F <-> S).

--extra-rules (step 2b) plays, instead of the step 2 rules, the richer family
of CommunityRotationRule (follow-dependent m, hysteresis, exposure) plus
rule_never, rule_cases_m1 and rule_cases_m2; the file name gets _extra.

One job = one (split, v, lambda, epsilon, world). It writes one CSV to
reinforcement_learning/data/rl_community/ (prefix community_rules_) and skips
itself if the file exists, so a stopped batch can be started again. From the
repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py \
        --split validation --v 0.0475 --intro-rate 0.05 --flip-prob 0.01 --world 0
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from network_communities import build_community_world
from reinforcement_learning.rl_recommender import compare_world_once

BETA, GAMMA, L_DAY, C = 0.04, 0.2, 10.0, 0.05
N_WORLDS = 20
EVAL_WORLD_ROOT, EVAL_RUNS = 2026, 50          # run_rl_community_benchmark.py
TRAIN_WORLD_ROOT, VAL_ROOT, VAL_RUNS = 1010, 5050, 25   # switch_policy_rl.py
OUT = Path("reinforcement_learning/data/rl_community")


def world_and_seeds(split, world, runs=None):
    """The world tuple of build_community_world and the run seeds of one split."""
    if split == "eval":
        built = build_community_world(np.random.SeedSequence(EVAL_WORLD_ROOT).spawn(N_WORLDS)[world])
        simulation_sequence = built[5]
        seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
                 for child in simulation_sequence.spawn(EVAL_RUNS if runs is None else runs)]
    elif split == "validation":
        built = build_community_world(np.random.SeedSequence([TRAIN_WORLD_ROOT, world]))
        seeds = [int(np.random.SeedSequence([VAL_ROOT, world, j]).generate_state(1, dtype=np.uint64)[0])
                 for j in range(VAL_RUNS if runs is None else runs)]
    else:
        raise ValueError(f"split must be 'eval' or 'validation', got {split!r}")
    return built, seeds


def output_path(split, v, intro_rate, flip_prob, world, days, out_dir=OUT):
    """File name with every setting in it: v in 1e-5, lambda and epsilon in 1e-3."""
    return Path(out_dir) / (f"community_rules_{split}_v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}"
                            f"_eps{round(flip_prob * 1000):03d}_w{world:02d}_d{days}.csv")


def main():
    parser = argparse.ArgumentParser(description="Wayne's simple community rules, one world and setting.")
    parser.add_argument("--split", choices=("validation", "eval"), required=True)
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--intro-rate", type=float, required=True, help="lambda: outside cases per day, whole network")
    parser.add_argument("--flip-prob", type=float, required=True, help="epsilon: daily chance of switching type")
    parser.add_argument("--world", type=int, required=True, help=f"0..{N_WORLDS - 1}")
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--runs", type=int, default=None, help="default: 25 (validation) or 50 (eval)")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--extra-rules", action="store_true",
                        help="Step 2b: play the richer family (follow-dependent m, hysteresis, exposure) plus "
                             "rule_never / m1 / m2 instead of the step 2 rules; file suffix _extra.")
    args = parser.parse_args()
    if not 0 <= args.world < N_WORLDS:
        parser.error(f"--world must be in 0..{N_WORLDS - 1}")

    output = output_path(args.split, args.v, args.intro_rate, args.flip_prob, args.world, args.days, args.output_dir)
    if args.extra_rules:
        output = output.with_name(output.stem + "_extra.csv")
    if args.runs is not None:
        # A shorter or longer batch is a different data set: never mix it with the default.
        output = output.with_name(output.stem + f"_r{args.runs}.csv")
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    output.parent.mkdir(parents=True, exist_ok=True)

    (graph, communities, initial, groups, _controls, _sim), seeds = world_and_seeds(args.split, args.world, args.runs)
    started = time.time()
    rows = []
    for run, seed in enumerate(seeds):
        results = compare_world_once(graph, communities, initial, groups, None, args.days, seed,
                                     BETA, GAMMA, L_DAY, C, args.v, rl_belief="b1", behavior="v3",
                                     include_random_ne=True, include_community_rules=not args.extra_rules,
                                     include_extra_rules=args.extra_rules,
                                     intro_rate=args.intro_rate, flip_prob=args.flip_prob)
        for policy, summary in results.items():
            rows.append({"split": args.split, "world": args.world, "run": run, "policy": policy, "days": args.days,
                         "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": args.v, "behavior": "v3",
                         "intro_rate": args.intro_rate, "flip_prob": args.flip_prob,
                         "initial_infected": int(initial.sum()), **summary})

    with output.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    means = {p: np.mean([r["group_payoff"] for r in rows if r["policy"] == p]) for p in results}
    best = max((p for p in means if p.startswith("rule_")), key=means.get)
    print(f"[{output.stem}] {len(seeds)} runs in {time.time() - started:.0f}s | never {means['rule_never']:.1f}, "
          f"m1 {means['rule_cases_m1']:.1f}, best {best} {means[best]:.1f}", flush=True)


if __name__ == "__main__":
    main()
