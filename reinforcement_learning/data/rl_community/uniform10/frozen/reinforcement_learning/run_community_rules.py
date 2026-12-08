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

Round 12 (steps 2-3). --detect-prob p and --detect-delay k set the planner's
case signal (D7): every rule row sees detected cases (each infection episode
detected with probability p) k days late; rows that are not rules never read
cases. The defaults 1 and 0 are Round 11's true counts. A non-default signal
adds _p{100 p:03d}_lag{k} to the file name. --signal-rules plays the step 2
rules AND the extended rules of D8 (rule_e1_m{m}_n{n_star}: own cases >= m
or neighbor cases >= n_star; rule_e2_m{m}: threshold one lower while rising);
the file name gets _signal. With the defaults the step 2 rows of a _signal
file must equal the saved Round 11 rows (gate R1 over every world); in
setting II the case-blind rows must equal them too (gate R2).
--e3-rules (D10 stage 2; Round 13: settings I and II) plays rule_never,
rule_cases_m1, rule_cases_m2 and the E3 rows rule_e3_m{m:g}_c{c:.2f} (rotate
iff own cases >= m + c * neighbor cases), not the step 2 rules; the file name
gets _e3. Its never / m1 / m2 rows pair with the _signal file of the same seed.

Round 13, step 2. --network ring10 builds every world on the 10 x 20 ring
(network_communities.make_ring_community_network) instead of the 8 x 25
network, from the same world and run seeds. Its files get the tag _ring10
right after community_rules_ and go to rl_community/ring10/ by default, so no
8 x 25 summarizer can pick them up. E1 rows on the ring need the ring's own
n_star grid (rl_recommender.RULE_E1_NEIGHBOR_BY_NETWORK, step 2d).
Round 13, explore 1: --network uniform10 (the 10 x 20 control with even
outside links, network_communities.make_uniform_community_network) works the
same way: tag _uniform10, folder rl_community/uniform10/, its own n_star grid.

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

from network_communities import NETWORKS, build_community_world
from reinforcement_learning.rl_recommender import compare_world_once

BETA, GAMMA, L_DAY, C = 0.04, 0.2, 10.0, 0.05
N_WORLDS = 20
EVAL_WORLD_ROOT, EVAL_RUNS = 2026, 50          # run_rl_community_benchmark.py
TRAIN_WORLD_ROOT, VAL_ROOT, VAL_RUNS = 1010, 5050, 25   # switch_policy_rl.py
OUT = Path("reinforcement_learning/data/rl_community")


def world_and_seeds(split, world, runs=None, network="default"):
    """The world tuple of build_community_world and the run seeds of one split.

    network (Round 13): "default" (8 x 25), "ring10" or "uniform10". The
    world and run seeds do not depend on it: ring world i uses the same
    SeedSequence as 8 x 25 world i, so the networks share initial infected and
    run streams.
    """
    if split == "eval":
        built = build_community_world(np.random.SeedSequence(EVAL_WORLD_ROOT).spawn(N_WORLDS)[world], network=network)
        simulation_sequence = built[5]
        seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
                 for child in simulation_sequence.spawn(EVAL_RUNS if runs is None else runs)]
    elif split == "validation":
        built = build_community_world(np.random.SeedSequence([TRAIN_WORLD_ROOT, world]), network=network)
        seeds = [int(np.random.SeedSequence([VAL_ROOT, world, j]).generate_state(1, dtype=np.uint64)[0])
                 for j in range(VAL_RUNS if runs is None else runs)]
    else:
        raise ValueError(f"split must be 'eval' or 'validation', got {split!r}")
    return built, seeds


def output_path(split, v, intro_rate, flip_prob, world, days, out_dir=OUT, network="default"):
    """File name with every setting in it: v in 1e-5, lambda and epsilon in 1e-3.

    Round 13: a network other than the default adds its name right after
    community_rules_ (community_rules_ring10_validation_...); 8 x 25 names
    are unchanged, so every saved file keeps its name.
    """
    tag = "" if network == "default" else f"{network}_"
    return Path(out_dir) / (f"community_rules_{tag}{split}_v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}"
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
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"default: {OUT} (8 x 25) or {OUT}/<network> (Round 13 networks)")
    parser.add_argument("--network", choices=sorted(NETWORKS), default="default",
                        help="Round 13 step 2: default = 8 x 25; ring10 = 10 x 20 ring (file tag _ring10); "
                             "uniform10 = 10 x 20 control, even outside links (tag _uniform10)")
    parser.add_argument("--extra-rules", action="store_true",
                        help="Step 2b: play the richer family (follow-dependent m, hysteresis, exposure) plus "
                             "rule_never / m1 / m2 instead of the step 2 rules; file suffix _extra.")
    parser.add_argument("--signal-rules", action="store_true",
                        help="Round 12 step 3 (D8): play the step 2 rules plus the extended rules E1 / E2; "
                             "file suffix _signal.")
    parser.add_argument("--e3-rules", action="store_true",
                        help="Round 12 D10 stage 2: rule_never / m1 / m2 plus the E3 grid (own_raised); "
                             "Round 13: setting I or II; file suffix _e3.")
    parser.add_argument("--detect-prob", type=float, default=1.0,
                        help="Round 12 (D7): detection probability per infection episode (default 1 = true counts)")
    parser.add_argument("--detect-delay", type=int, default=0,
                        help="Round 12 (D7): days between a snapshot and the planner seeing it (default 0)")
    args = parser.parse_args()
    if not 0 <= args.world < N_WORLDS:
        parser.error(f"--world must be in 0..{N_WORLDS - 1}")
    detected = (args.detect_prob, args.detect_delay) != (1.0, 0)
    if args.extra_rules and (args.signal_rules or detected):
        parser.error("--extra-rules (step 2b) is not combined with --signal-rules or a detected signal.")
    if args.e3_rules and (args.extra_rules or args.signal_rules):
        parser.error("--e3-rules writes its own file; do not combine it with --extra-rules or --signal-rules.")
    if args.e3_rules and (args.detect_prob, args.detect_delay) not in ((1.0, 0), (0.5, 2)):
        parser.error("--e3-rules needs setting I (the defaults) or II (--detect-prob 0.5 --detect-delay 2).")
    if args.extra_rules and args.network != "default":
        parser.error("--extra-rules (Round 11 step 2b) is not part of the Round 13 grids (D13-4).")
    if args.output_dir is None:
        args.output_dir = OUT if args.network == "default" else OUT / args.network
    if not 0.0 <= args.detect_prob <= 1.0 or args.detect_delay < 0:
        parser.error("need 0 <= --detect-prob <= 1 and --detect-delay >= 0")

    output = output_path(args.split, args.v, args.intro_rate, args.flip_prob, args.world, args.days, args.output_dir,
                         args.network)
    if args.extra_rules:
        output = output.with_name(output.stem + "_extra.csv")
    if detected:
        output = output.with_name(output.stem + f"_p{round(args.detect_prob * 100):03d}_lag{args.detect_delay}.csv")
    if args.signal_rules:
        output = output.with_name(output.stem + "_signal.csv")
    if args.e3_rules:
        output = output.with_name(output.stem + "_e3.csv")
    if args.runs is not None:
        # A shorter or longer batch is a different data set: never mix it with the default.
        output = output.with_name(output.stem + f"_r{args.runs}.csv")
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    output.parent.mkdir(parents=True, exist_ok=True)

    (graph, communities, initial, groups, _controls, _sim), seeds = world_and_seeds(args.split, args.world, args.runs,
                                                                                    args.network)
    started = time.time()
    rows = []
    for run, seed in enumerate(seeds):
        results = compare_world_once(graph, communities, initial, groups, None, args.days, seed,
                                     BETA, GAMMA, L_DAY, C, args.v, rl_belief="b1", behavior="v3",
                                     include_random_ne=True,
                                     include_community_rules=not (args.extra_rules or args.e3_rules),
                                     include_extra_rules=args.extra_rules,
                                     intro_rate=args.intro_rate, flip_prob=args.flip_prob,
                                     detect_prob=args.detect_prob, detect_delay=args.detect_delay,
                                     include_signal_rules=args.signal_rules, include_e3_rules=args.e3_rules,
                                     network=args.network)
        for policy, summary in results.items():
            rows.append({"split": args.split, "world": args.world, "run": run, "policy": policy, "days": args.days,
                         "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": args.v, "behavior": "v3",
                         "intro_rate": args.intro_rate, "flip_prob": args.flip_prob,
                         "detect_prob": args.detect_prob, "detect_delay": args.detect_delay,
                         "initial_infected": int(initial.sum()),
                         # Round 13: ring rows say so; 8 x 25 rows keep the saved column set.
                         **({} if args.network == "default" else {"network": args.network}), **summary})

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
