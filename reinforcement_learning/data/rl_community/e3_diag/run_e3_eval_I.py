"""Round 12, D10-I eval (DECISIONS 2026-12-05 'D10-I eval'): the E3 grid on the SETTING I eval runs.

The repo E3 kind ('own_raised', D10 stage 2) and compare_world_once are used unchanged. compare_world_once only
accepts E3 rows in setting II (RULE_E3_SETTING = (0.5, 2)); inside THIS process only, that constant is set to
setting I (1.0, 0), so no repo file changes (the fork's code freeze holds). Each rule row draws from its own fresh
generator of the run's rule stream, so never / m1 / m2 and the case-blind rows pair run for run with the saved
setting I `_signal` eval rows, and the E3 rows pair with them too.

One job = one (v, lambda, eval world): 50 runs, one CSV `e3_eval_<cell>_w<ww>_d120_setI.csv` in this folder,
skipped if it exists. Gates (`--gate`, before the batch):
  GI-1 repo E3 rows in setting I = the D10-I scratch rows (e3_validation_..._w00_d120_setI.csv), validation
       world 0, runs 0-1, all 18 rule rows (group_payoff, rotating_path): the scratch exact test and the repo
       tolerance test agree, so the scratch setI validation files stand as E3's setting I validation;
  GI-2 never / m1 / m2 and the case-blind eval rows = the saved setting I `_signal` eval rows (world 0, runs 0-1).
The full G1 over every eval row is in e3_eval_readings_I.py. From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_eval_I.py --gate
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_eval_I.py \
        --v 0.07125 --intro-rate 0.1 --world 0
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import reinforcement_learning.rl_recommender as rr
from reinforcement_learning.run_community_rules import BETA, C, GAMMA, L_DAY, N_WORLDS, OUT, world_and_seeds

HERE = Path(__file__).resolve().parent
SETTING_I = (1.0, 0)                       # true counts, no delay
rr.RULE_E3_SETTING = SETTING_I             # this process only (see the docstring)
DAYS = 120


def play(split, v, intro_rate, flip_prob, world, runs=None):
    """compare_world_once with the E3 rows in setting I: [(run, {policy: summary})]."""
    (graph, communities, initial, groups, _controls, _sim), seeds = world_and_seeds(split, world, runs)
    out = []
    for run, seed in enumerate(seeds):
        out.append((run, rr.compare_world_once(graph, communities, initial, groups, None, DAYS, seed,
                                               BETA, GAMMA, L_DAY, C, v, rl_belief="b1", behavior="v3",
                                               include_random_ne=True, include_community_rules=False,
                                               intro_rate=intro_rate, flip_prob=flip_prob,
                                               detect_prob=SETTING_I[0], detect_delay=SETTING_I[1],
                                               include_e3_rules=True)))
    return out, int(initial.sum())


def cell_tag(v, intro_rate, flip_prob):
    return f"v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}_eps{round(flip_prob * 1000):03d}"


def same(saved_row, summary):
    # Case-blind rows have no rotating_path; the CSV writer leaves it "" (restval).
    return float(saved_row["group_payoff"]) == float(summary["group_payoff"]) \
        and saved_row.get("rotating_path", "") == summary.get("rotating_path", "")


def gate():
    v, lam, eps = 0.07125, 0.1, 0.01
    tag = cell_tag(v, lam, eps)
    played, _ = play("validation", v, lam, eps, 0, 2)
    scratch = {(int(r["run"]), r["policy"]): r for r in csv.DictReader(open(HERE / f"e3_validation_{tag}_w00_d120_setI.csv"))}
    checked = [(run, p) for run, res in played for p in res if p.startswith("rule_")]
    bad = [(run, p) for run, p in checked if not same(scratch[run, p], dict(played)[run][p])]
    print(f"GI-1 repo E3 rows (setting I) = D10-I scratch rows, validation w00 runs 0-1: {len(checked)} rule rows, "
          f"{len(bad)} differ ->", "PASS" if checked and len(checked) == 36 and not bad else f"FAIL {bad[:4]}")
    played, _ = play("eval", v, lam, eps, 0, 2)
    saved = {(int(r["run"]), r["policy"]): r
             for r in csv.DictReader(open(OUT / f"community_rules_eval_{tag}_w00_d120_signal.csv")) if int(r["run"]) < 2}
    checked = [(run, p) for run, res in played for p in res if not p.startswith("rule_e3_")]
    bad = [(run, p) for run, p in checked if (run, p) not in saved or not same(saved[run, p], dict(played)[run][p])]
    print(f"GI-2 never / m1 / m2 + case-blind eval rows = saved setting I _signal eval rows, w00 runs 0-1: "
          f"{len(checked)} rows ({sorted({p for _, p in checked})}), {len(bad)} differ ->",
          "PASS" if checked and not bad else f"FAIL {bad[:4]}")
    names = sorted({p for _, res in played for p in res if p.startswith("rule_e3_")})
    print(f"E3 names in the eval rows: {len(names)}", names[:2], "...")


def main():
    parser = argparse.ArgumentParser(description="E3 rules, setting I eval, one world and cell.")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--v", type=float)
    parser.add_argument("--intro-rate", type=float)
    parser.add_argument("--flip-prob", type=float, default=0.01)
    parser.add_argument("--world", type=int)
    args = parser.parse_args()
    if args.gate:
        gate()
        return
    if args.v is None or args.intro_rate is None or args.world is None or not 0 <= args.world < N_WORLDS:
        parser.error("need --v, --intro-rate and --world in 0..19 (or --gate)")
    output = HERE / f"e3_eval_{cell_tag(args.v, args.intro_rate, args.flip_prob)}_w{args.world:02d}_d{DAYS}_setI.csv"
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    started = time.time()
    played, initial = play("eval", args.v, args.intro_rate, args.flip_prob, args.world)
    rows = [{"split": "eval", "world": args.world, "run": run, "policy": policy, "days": DAYS,
             "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": args.v, "behavior": "v3",
             "intro_rate": args.intro_rate, "flip_prob": args.flip_prob,
             "detect_prob": SETTING_I[0], "detect_delay": SETTING_I[1], "initial_infected": initial, **summary}
            for run, results in played for policy, summary in results.items()]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    means = {p: np.mean([r["group_payoff"] for r in rows if r["policy"] == p]) for p in played[0][1]}
    best = max((p for p in means if p.startswith("rule_e3_")), key=means.get)
    print(f"[{output.stem}] {len(played)} runs in {time.time() - started:.0f}s | m1 {means['rule_cases_m1']:.1f}, "
          f"m2 {means['rule_cases_m2']:.1f}, best E3 {best} {means[best]:.1f}", flush=True)


if __name__ == "__main__":
    main()
