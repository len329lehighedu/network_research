"""Round 12, D10-I (a DIAGNOSTIC): the E3 grid on the SETTING I validation runs (true counts, detect 1.0 / delay 0).

Same rule, grid and method as D10 stage 1 (run_e3_validation.py in this folder, imported unchanged): inside this
process only, compare_world_once's E1 slot is pointed at the E3 grid, so the E3 rows keep the seeds of every saved
setting I rule row and pair run for run with them. The only change is SETTING = (1.0, 0) in that module (play and
install_e3 read it at call time). N under true counts is still a multiple of 1/25, so the exact test holds.

One job = one (v, lambda, world): 25 validation runs, one CSV `e3_validation_<cell>_w<ww>_d120_setI.csv` here,
skipped if it exists. Gates: `--gate` (G2 c = 0 = m1 / m2; G1 never / m1 / m2 = the saved setting I `_signal` rows,
world 0, runs 0-1). The full G1 is in e3_readings_I.py. From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_validation_I.py \
        --v 0.07125 --intro-rate 0.1 --world 0
"""
import argparse
import csv
import importlib.util
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_e3_validation", HERE / "run_e3_validation.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.SETTING = (1.0, 0)                     # setting I: true counts, no delay (the key of RULE_E1_NEIGHBOR)


def output_path(v, intro_rate, flip_prob, world):
    return HERE / (f"e3_validation_v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}"
                   f"_eps{round(flip_prob * 1000):03d}_w{world:02d}_d120_setI.csv")


def saved_rows(v, intro_rate, flip_prob, world):
    """The saved setting I validation rows (D8 batch, suffix _signal) of one world: {(run, policy): row}."""
    path = base.SAVED / (f"community_rules_validation_v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}"
                         f"_eps{round(flip_prob * 1000):03d}_w{world:02d}_d120_signal.csv")
    return {(int(r["run"]), r["policy"]): r for r in csv.DictReader(open(path))}


def gate():
    v, lam, eps = 0.07125, 0.1, 0.01
    base.install_e3((1, 1.5), (0,))
    rows = base.play(v, lam, eps, 0, 2)
    g2 = all(rows[r][base.e3_name(1, 0)][k] == rows[r]["rule_cases_m1"][k]
             and rows[r][base.e3_name(1.5, 0)][k] == rows[r]["rule_cases_m2"][k]
             for r in rows for k in ("group_payoff", "rotating_path"))
    print("G2 (setting I) E3 (1, 0) = m1 and (1.5, 0) = m2, run for run:", "PASS" if g2 else "FAIL")
    saved = saved_rows(v, lam, eps, 0)
    g1 = all(float(saved[r, p]["group_payoff"]) == rows[r][p]["group_payoff"]
             and saved[r, p]["rotating_path"] == rows[r][p]["rotating_path"]
             for r in rows for p in ("rule_never", "rule_cases_m1", "rule_cases_m2"))
    print("G1 (setting I) never / m1 / m2 = saved _signal validation rows (world 0, runs 0-1):", "PASS" if g1 else "FAIL")


def main():
    parser = argparse.ArgumentParser(description="E3 rules, setting I validation, one world and cell.")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--v", type=float)
    parser.add_argument("--intro-rate", type=float)
    parser.add_argument("--flip-prob", type=float, default=0.01)
    parser.add_argument("--world", type=int)
    args = parser.parse_args()
    if args.gate:
        gate()
        return
    if args.v is None or args.intro_rate is None or args.world is None or not 0 <= args.world < base.N_WORLDS:
        parser.error("need --v, --intro-rate and --world in 0..19 (or --gate)")
    output = output_path(args.v, args.intro_rate, args.flip_prob, args.world)
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    base.install_e3(base.E3_M, base.E3_C)
    started = time.time()
    played = base.play(args.v, args.intro_rate, args.flip_prob, args.world, 25)
    rows = [{"split": "validation", "world": args.world, "run": run, "policy": policy, "days": 120,
             "beta": base.BETA, "gamma": base.GAMMA, "L_day": base.L_DAY, "c": base.C, "v": args.v, "behavior": "v3",
             "intro_rate": args.intro_rate, "flip_prob": args.flip_prob,
             "detect_prob": base.SETTING[0], "detect_delay": base.SETTING[1], **summary}
            for run, results in played.items() for policy, summary in results.items()]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    means = {p: np.mean([r["group_payoff"] for r in rows if r["policy"] == p]) for p in played[0]}
    best = max((p for p in means if p.startswith("rule_e3_")), key=means.get)
    print(f"[{output.stem}] {len(played)} runs in {time.time() - started:.0f}s | m1 {means['rule_cases_m1']:.1f}, "
          f"m2 {means['rule_cases_m2']:.1f}, best E3 {best} {means[best]:.1f}", flush=True)


if __name__ == "__main__":
    main()
