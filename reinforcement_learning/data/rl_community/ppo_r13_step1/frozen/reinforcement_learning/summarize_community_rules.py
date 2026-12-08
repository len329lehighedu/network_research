"""Round 11, step 2: tune T and m on validation runs, judge the rules on eval runs, and ask
whether one rule is best everywhere.

Wayne: "Choose T and m on validation runs, as you did this time ... If no
single rule is best across v and introduction rates, RL likely has room to
help." Input: the CSVs of run_community_rules.py. One CELL = one setting
(v, lambda, epsilon). For each cell:

1. Selection, on the VALIDATION files only (20 training worlds x 25 runs):
     best T  = the rule_first_T{T} with the highest mean group payoff,
     best m  = the rule_cases_m{m} with the highest mean group payoff,
     best rule = the highest of every rule_* row (always, never, all T, all m).
   The eval files are never read for this, so the selected rules are judged
   on runs they were not chosen on (no winner's curse).
2. Judgement, on the EVAL files (20 evaluation worlds x 50 runs): each
   selected rule, always rotate and no recommendation minus pure Nash
   (rule_never), as a paired difference of world means with the world
   bootstrap of network_communities.paired_world_mean_ci, and k/20 = worlds
   where the rule is ahead. Followers on the last day and infected
   person-days are shown next to it.
3. One rule for all cells. The single rule is chosen on validation as the
   rule_* row with the highest AVERAGE gain over pure Nash across all cells
   (a gain, not a payoff, so cells with larger payoffs do not dominate). On
   eval, each cell's own best rule minus that single rule is the regret of
   using one rule everywhere. Regret near 0 in every cell means one simple
   rule is enough; a clear regret somewhere means the best rule depends on
   the setting, which is where an RL that reads the state can help.

Pairing checks printed per cell (must be exactly 0): rule_never - random_ne
and rule_always - rotation_even on eval.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_community_rules.py

Round 12, steps 2-3 (--signal): the rules with the planner's case signal, in
setting I (true counts, files _signal) and setting II (half of the infection
episodes detected, seen 2 days late, files _p050_lag2_signal). Same protocol:
pick on validation among every rule (always, never, first T, min cases m, and
D8's E1 own-or-neighbor and E2 trend rules), judge on eval. It also checks the
batch against Round 11 (gate R1: setting I reproduces every step 2 row; gate
R2: in setting II every row that does not read cases is unchanged) and
compares the two settings on the same runs (what imperfect surveillance costs).
"""

import argparse
import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from network_communities import paired_world_mean_ci
from reinforcement_learning.rl_recommender import (RULE_E1_MIN_CASES, RULE_E1_NEIGHBOR, RULE_E2_MIN_CASES,
                                                   RULE_EXPOSURE, RULE_FIRST_DAYS, RULE_FOLLOW_THRESHOLDS,
                                                   RULE_HYSTERESIS, RULE_MIN_CASES)

V_DOM = 0.095        # 200-person network, initial prevalence 0.05
T_RULES = [f"rule_first_T{T}" for T in RULE_FIRST_DAYS]
M_RULES = [f"rule_cases_m{m}" for m in RULE_MIN_CASES]
ALL_RULES = ["rule_always", "rule_never"] + T_RULES + M_RULES
# Step 2b families (files with the _extra suffix).
FOLLOW_RULES = [f"rule_follow_f{f:.2f}" for f in RULE_FOLLOW_THRESHOLDS]
HYST_RULES = [f"rule_hyst_on{a}_off{b}" for a, b in RULE_HYSTERESIS]
EXPO_RULES = [f"rule_expo_e{e}" for e in RULE_EXPOSURE]
BASE_RULES = ["rule_cases_m1", "rule_cases_m2"]
# Round 12 (D7, D8): file suffix and (detect_prob, detect_delay) of each setting.
SIGNAL_SETTINGS = {"I": ("_signal", (1.0, 0)), "II": ("_p050_lag2_signal", (0.5, 2))}
E2_RULES = [f"rule_e2_m{m}" for m in RULE_E2_MIN_CASES]
EXPECTED_WORLDS, EXPECTED_RUNS = 20, {"validation": 25, "eval": 50}


def e1_rules(setting_key):
    """E1 row names of one setting, in grid order (m outer, n_star inner), as compare_world_once names them."""
    return [f"rule_e1_m{m}_n{n:.2f}" for m in RULE_E1_MIN_CASES for n in RULE_E1_NEIGHBOR[setting_key]]


def load(input_dir, days, suffix=""):
    """{split: {cell: {policy: {world: [rows]}}}} from the default-size files (no _r suffix).

    suffix "" reads the step 2 files, "_extra" the step 2b files.
    """
    name = re.compile(r"community_rules_(validation|eval)_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d(\d+)"
                      + re.escape(suffix) + r"\.csv$")
    data = {"validation": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
            "eval": defaultdict(lambda: defaultdict(lambda: defaultdict(list)))}
    for path in sorted(glob.glob(str(Path(input_dir) / f"community_rules_*_d{days}{suffix}.csv"))):
        match = name.search(path)
        if match is None:
            continue
        split = match.group(1)
        cell = (int(match.group(2)) / 100_000, int(match.group(3)) / 1000, int(match.group(4)) / 1000)
        for row in csv.DictReader(open(path, encoding="utf-8")):
            data[split][cell][row["policy"]][int(row["world"])].append(row)
    return data


def world_means(cell_data, policy, column="group_payoff"):
    """Array (worlds,), one mean per world in world order, for the paired world bootstrap."""
    worlds = sorted(cell_data[policy])
    return np.array([np.mean([float(r[column]) for r in cell_data[policy][w]]) for w in worlds])


def run_mean(cell_data, policy, column="group_payoff"):
    """Mean over every run of the cell (worlds have equal run counts, so this is the mean of world means)."""
    return float(np.mean([float(r[column]) for rows in cell_data[policy].values() for r in rows]))


def pick_best(scores, candidates):
    """The candidate name with the highest score; scores maps every candidate to a number."""
    # Fill `...`: one line: the element of `candidates` whose scores[...] is
    # largest (Python's max with a key function). On a tie max keeps the first
    # candidate, i.e. the smaller T or m, because the lists are in grid order.
    return max(candidates, key=lambda p: scores[p])


def paired(cell_data, first, second):
    """(mean, (low, high), k): first minus second on eval, world bootstrap, k = worlds where first is ahead."""
    a, b = world_means(cell_data, first), world_means(cell_data, second)
    # Fill `...`: the paired world bootstrap of a minus b, one call to
    # paired_world_mean_ci (it subtracts within each world, then resamples
    # worlds); it returns (mean, (low, high)).
    mean, interval = paired_world_mean_ci(a,b)
    return mean, interval, int((a > b).sum())


def fmt(mean, interval, k=None, worlds=20):
    text = f"{mean:+.0f} [{interval[0]:+.0f}, {interval[1]:+.0f}]"
    return text if k is None else f"{text}, {k}/{worlds}"


def main():
    parser = argparse.ArgumentParser(description="Round 11 step 2 summary: tuned rules and one-rule regret.")
    parser.add_argument("--input-dir", type=Path, default=Path("reinforcement_learning/data/rl_community"))
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--extra", action="store_true", help="Summarize the step 2b files (_extra) instead.")
    parser.add_argument("--rl", action="store_true", help="Summarize the step 3 RL against the tuned rules.")
    parser.add_argument("--rl-init", action="store_true",
                        help="Summarize the step 3 start check (RL started at m1, m2 and neutral).")
    parser.add_argument("--signal", action="store_true",
                        help="Round 12 steps 2-3: rules with the case signal, settings I and II (_signal files).")
    parser.add_argument("--round11-dir", type=Path, default=Path("reinforcement_learning/data/rl_community"),
                        help="--signal: where the Round 11 step 2 files are (for gates R1 / R2)")
    args = parser.parse_args()
    if args.signal:
        return signal_main(args)
    if args.extra:
        return extra_main(args)
    if args.rl:
        return rl_main(args)
    if args.rl_init:
        return rl_init_main(args)
    data = load(args.input_dir, args.days)
    cells = sorted(set(data["validation"]) & set(data["eval"]))
    if not cells:
        raise SystemExit("No cell has both validation and eval files yet.")

    # 1. Selection on validation, cell by cell.
    chosen = {}
    for cell in cells:
        val = data["validation"][cell]
        scores = {p: run_mean(val, p) for p in ALL_RULES}
        chosen[cell] = dict(T=pick_best(scores, T_RULES), m=pick_best(scores, M_RULES),
                            best=pick_best(scores, ALL_RULES), scores=scores)

    # 3a. The single rule, also on validation: highest average gain over pure Nash.
    average_gain = {p: np.mean([chosen[c]["scores"][p] - chosen[c]["scores"]["rule_never"] for c in cells])
                    for p in ALL_RULES}
    single = pick_best(average_gain, ALL_RULES)

    print(f"# Round 11 step 2: {len(cells)} cells, {args.days} days, V3 "
          f"(selection on validation, judgement on eval)\n")
    print(f"Single rule for all cells (best average validation gain over pure Nash): {single}\n")
    print("| v/v_dom | lambda | eps | best T | best m | best rule | always - NE | best T - NE | best m - NE "
          "| best rule - single | no rec - NE | Followers end (NE / always / best) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    checks = []
    for cell in cells:
        v, lam, eps = cell
        ev = data["eval"][cell]
        pick = chosen[cell]
        worlds = len(ev["rule_never"])
        cols = [fmt(*paired(ev, p, "rule_never"), worlds=worlds)
                for p in ("rule_always", pick["T"], pick["m"])]
        regret = fmt(*paired(ev, pick["best"], single), worlds=worlds)
        no_rec = fmt(*paired(ev, "no_recommendation", "rule_never"), worlds=worlds)
        followers = " / ".join(f"{run_mean(ev, p, 'final_mean_willingness'):.2f}"
                               for p in ("rule_never", "rule_always", pick["best"]))
        print(f"| {v / V_DOM:.2f} | {lam:g} | {eps:g} | {pick['T'].removeprefix('rule_first_')} "
              f"| {pick['m'].removeprefix('rule_cases_')} | {pick['best'].removeprefix('rule_')} | "
              + " | ".join(cols) + f" | {regret} | {no_rec} | {followers} |")
        checks.append((cell, paired(ev, "rule_never", "random_ne")[0], paired(ev, "rule_always", "rotation_even")[0]))

    print("\nPairing checks on eval (must be 0): rule_never - random_ne, rule_always - rotation_even")
    for (v, lam, eps), first, second in checks:
        print(f"  v/v_dom {v / V_DOM:.2f}, lambda {lam:g}, eps {eps:g}: {first:+.6f}, {second:+.6f}")

    print("\nValidation mean payoff minus pure Nash, every rule (the numbers the selection used):")
    for cell in cells:
        scores = chosen[cell]["scores"]
        ranked = sorted(ALL_RULES, key=lambda p: -scores[p])
        print(f"  v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}: "
              + ", ".join(f"{p.removeprefix('rule_')} {scores[p] - scores['rule_never']:+.0f}" for p in ranked))



def extra_main(args):
    """Step 2b: how much room is left above the min_cases rule?

    Per cell, on VALIDATION: the base rule = m1 or m2, whichever is higher (the
    step 2 winner), and the best variant of each new family. On EVAL: each
    family's pick minus the base, paired over worlds. "Within the RL's
    information" = the best of follow_cases and hysteresis (both use only the
    community's own count and follow rate, plus memory for hysteresis);
    exposure uses cross-community information and is reported apart.
    Pairing check: the _extra files' m1 rows must equal the step 2 files' m1 rows.
    """
    data = load(args.input_dir, args.days, "_extra")
    cells = sorted(set(data["validation"]) & set(data["eval"]))
    if not cells:
        raise SystemExit("No cell has both validation and eval _extra files yet.")
    step2 = load(args.input_dir, args.days)
    families = {"follow": FOLLOW_RULES, "hyst": HYST_RULES, "expo": EXPO_RULES}

    print(f"# Round 11 step 2b: {len(cells)} cells, {args.days} days, V3 (selection on validation, judgement on eval)\n")
    print("| v/v_dom | lambda | base (val) | best follow | follow - base | best hyst | hyst - base "
          "| best within RL info - base | best expo | expo - base |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    checks = []
    for cell in cells:
        val, ev = data["validation"][cell], data["eval"][cell]
        scores = {p: run_mean(val, p) for p in BASE_RULES + FOLLOW_RULES + HYST_RULES + EXPO_RULES}
        base = pick_best(scores, BASE_RULES)
        picks = {name: pick_best(scores, rules) for name, rules in families.items()}
        within = pick_best(scores, FOLLOW_RULES + HYST_RULES)
        worlds = len(ev[base])
        cols = [picks["follow"].removeprefix("rule_follow_"), fmt(*paired(ev, picks["follow"], base), worlds=worlds),
                picks["hyst"].removeprefix("rule_hyst_"), fmt(*paired(ev, picks["hyst"], base), worlds=worlds),
                fmt(*paired(ev, within, base), worlds=worlds),
                picks["expo"].removeprefix("rule_expo_"), fmt(*paired(ev, picks["expo"], base), worlds=worlds)]
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {base.removeprefix('rule_cases_')} | " + " | ".join(cols) + " |")
        if cell in step2["eval"]:
            old = step2["eval"][cell]["rule_cases_m1"]
            diff = max(abs(float(a["group_payoff"]) - float(b["group_payoff"]))
                       for w in old for a, b in zip(old[w], ev["rule_cases_m1"][w]))
            checks.append((cell, diff))

    print("\nPairing check (must be 0): max |m1 payoff in _extra - m1 payoff in step 2|, eval")
    for (v, lam, eps), diff in checks:
        print(f"  v/v_dom {v / V_DOM:.2f}, lambda {lam:g}: {diff:.6f}")
    print("\nValidation mean payoff minus the base rule (the numbers the selection used):")
    for cell in cells:
        val = data["validation"][cell]
        scores = {p: run_mean(val, p) for p in BASE_RULES + FOLLOW_RULES + HYST_RULES + EXPO_RULES}
        base = pick_best(scores, BASE_RULES)
        ranked = sorted(scores, key=lambda p: -scores[p])
        print(f"  v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g} (base {base.removeprefix('rule_cases_')}): "
              + ", ".join(f"{p.removeprefix('rule_')} {scores[p] - scores[base]:+.0f}" for p in ranked))



def rl_main(args):
    """Step 3: the per-community RL (community_rl.py) against the tuned rules, on eval.

    Every comparator is chosen on VALIDATION (the RL too, by community_rl.py's
    evaluate mode), then judged on the eval runs, seed for seed:
      best Wayne rule  = the best of always / never / first T / min cases m
                         (step 2 files): the bar Wayne set for the RL;
      best within info = the best of m1 / m2 / follow_cases / hysteresis
                         (step 2b files): rules that use only what the RL sees
                         (plus memory for hysteresis);
      pure Nash and always rotate, for scale.
    Also printed: which trained run the RL used, its validation payoff next to
    the base rule's, and the training diagnostics from the curve files.
    """
    out = Path(args.input_dir)
    step2, extra = load(out, args.days), load(out, args.days, "_extra")
    rl_name = re.compile(r"community_rl_eval_v(\d{5})_lam(\d{4})_eps(\d{3})_d(\d+)\.csv$")
    rl_rows = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(str(out / f"community_rl_eval_*_d{args.days}.csv"))):
        match = rl_name.search(path)
        if match is None:
            continue
        cell = (int(match.group(1)) / 100_000, int(match.group(2)) / 1000, int(match.group(3)) / 1000)
        for row in csv.DictReader(open(path, encoding="utf-8")):
            rl_rows[cell][int(row["world"])].append(row)
    cells = sorted(c for c in rl_rows if c in step2["validation"] and c in step2["eval"]
                   and c in extra["validation"] and c in extra["eval"])
    if not cells:
        raise SystemExit("No cell has RL eval files together with the step 2 and step 2b files yet.")

    print(f"# Round 11 step 3: per-community RL, {len(cells)} cells, {args.days} days, V3 "
          f"(everything chosen on validation, judged on eval)\n")
    print("| v/v_dom | lambda | RL used | best Wayne rule | RL - best Wayne rule | best within info "
          "| RL - best within info | RL - pure Nash | RL - always | Followers end (RL / best rule) | rotating share (RL / best rule) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    details = []
    for cell in cells:
        val2, ev2 = step2["validation"][cell], step2["eval"][cell]
        valx, evx = extra["validation"][cell], extra["eval"][cell]
        scores2 = {p: run_mean(val2, p) for p in ALL_RULES}
        best_wayne = pick_best(scores2, ALL_RULES)
        scoresx = {p: run_mean(valx, p) for p in BASE_RULES + FOLLOW_RULES + HYST_RULES}
        best_info = pick_best(scoresx, BASE_RULES + FOLLOW_RULES + HYST_RULES)
        # One eval table per cell with the RL and every comparator, keyed by world.
        ev = dict(ev2)
        ev.update({p: evx[p] for p in FOLLOW_RULES + HYST_RULES})
        ev["community_rl"] = rl_rows[cell]
        worlds = len(ev["community_rl"])
        if sorted(ev["community_rl"]) != sorted(ev["rule_never"]) or any(
                len(ev["community_rl"][w]) != len(ev["rule_never"][w]) for w in ev["rule_never"]):
            raise SystemExit(f"RL eval file of {cell} does not cover the same worlds and runs as the rules.")
        first = rl_rows[cell][min(rl_rows[cell])][0]
        cols = [f"{first['chosen_run'].split('_lr')[1]} {first['chosen_mode']}".replace("_seed", " seed "),
                best_wayne.removeprefix("rule_"), fmt(*paired(ev, "community_rl", best_wayne), worlds=worlds),
                best_info.removeprefix("rule_"), fmt(*paired(ev, "community_rl", best_info), worlds=worlds),
                fmt(*paired(ev, "community_rl", "rule_never"), worlds=worlds),
                fmt(*paired(ev, "community_rl", "rule_always"), worlds=worlds),
                f"{run_mean(ev, 'community_rl', 'final_mean_willingness'):.2f} / "
                f"{run_mean(ev, best_wayne, 'final_mean_willingness'):.2f}",
                f"{run_mean(ev, 'community_rl', 'rotating_share'):.3f} / {run_mean(ev, best_wayne, 'rotating_share'):.3f}"]
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | lr" + " | ".join(cols) + " |")
        details.append((cell, scores2[best_wayne], first))

    print("\nTrained runs on validation (mean payoff over the 500 validation runs; the base rule for scale):")
    for cell, best_rule_val, first in details:
        tag = Path(first["chosen_run"]).name.split("_lr")[0]
        rows = [r for path in sorted(glob.glob(str(out / f"{tag}_lr*_seed*_val.csv"))) for r in csv.DictReader(open(path))]
        text = ", ".join(f"lr{r['lr']} s{r['seed_id']} {r['mode']} {float(r['val_payoff']):.0f}" for r in rows)
        print(f"  v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}: best Wayne rule {best_rule_val:.0f} | {text}")
        for path in sorted(glob.glob(str(out / f"{tag}_lr*_seed*_curve.csv"))):
            curve = list(csv.DictReader(open(path)))
            print(f"    {Path(path).stem.removeprefix(tag + '_')}: max |theta - start| at the end "
                  f"{float(curve[-1]['theta_max_change']):.2f}, rotating share first / last update "
                  f"{float(curve[0]['rotating_share']):.3f} / {float(curve[-1]['rotating_share']):.3f}")


def rl_init_main(args):
    """Step 3 start check: the same RL trained from three starting tables, on eval.

    Started at m1 (step 3), the RL stayed near m1 and missed m2 in the cells
    where m2 is the best rule. community_rl.py --init m2 / neutral retrained it
    in those cells from the m2 table and from theta = 0, with the same grid
    and training episodes. Each start picked its own run on validation
    (community_rl.py evaluate). Here every start is judged against the best
    Wayne rule, against the m1-start RL, and against pure Nash, seed for seed.
    The greedy map of each chosen table is printed (R = rotates), so one can
    see whether a start moved or stayed where it began. The last line picks
    the START on validation as well (highest validation payoff of the three
    chosen runs) and shows that pick on eval.
    """
    out = Path(args.input_dir)
    step2 = load(out, args.days)
    init_name = re.compile(r"community_rl_eval_v(\d{5})_lam(\d{4})_eps(\d{3})_init(\w+?)_d(\d+)\.csv$")
    starts = defaultdict(dict)       # cell -> {start: path}
    for path in sorted(glob.glob(str(out / f"community_rl_eval_*_init*_d{args.days}.csv"))):
        match = init_name.search(path)
        if match is None:
            continue
        cell = (int(match.group(1)) / 100_000, int(match.group(2)) / 1000, int(match.group(3)) / 1000)
        starts[cell][match.group(4)] = Path(path)
    cells = sorted(starts)
    if not cells:
        raise SystemExit("No start-check eval files (community_rl_eval_*_init*) yet.")

    def read_rows(path):
        rows = defaultdict(list)
        for row in csv.DictReader(open(path, encoding="utf-8")):
            rows[int(row["world"])].append(row)
        return rows

    def val_payoff(first):
        path = out / f"{first['chosen_run']}_val.csv"
        return next(float(r["val_payoff"]) for r in csv.DictReader(open(path)) if r["mode"] == first["chosen_mode"])

    print(f"# Round 11 step 3 start check: {len(cells)} cells, {args.days} days, V3 "
          f"(each start picks its run on validation; judged on eval)\n")
    print("| v/v_dom | lambda | start | RL used | val payoff (RL / best rule) | RL - best Wayne rule "
          "| RL - RL from m1 | RL - pure Nash | rotating share (RL / best rule) | Followers end (RL / best rule) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    maps, picks = [], []
    for cell in cells:
        val, ev = step2["validation"][cell], dict(step2["eval"][cell])
        scores = {p: run_mean(val, p) for p in ALL_RULES}
        best = pick_best(scores, ALL_RULES)
        m1_path = out / f"community_rl_eval_v{round(cell[0] * 100_000):05d}_lam{round(cell[1] * 1000):04d}" \
                        f"_eps{round(cell[2] * 1000):03d}_d{args.days}.csv"
        paths = {"m1": m1_path, **starts[cell]}
        for start, path in paths.items():
            ev[f"rl_{start}"] = read_rows(path)
            if sorted(ev[f"rl_{start}"]) != sorted(ev["rule_never"]) or any(
                    len(ev[f"rl_{start}"][w]) != len(ev["rule_never"][w]) for w in ev["rule_never"]):
                raise SystemExit(f"{path.name} does not cover the same worlds and runs as the rules.")
        val_by_start = {}
        for start in paths:
            policy = f"rl_{start}"
            first = ev[policy][min(ev[policy])][0]
            val_by_start[start] = val_payoff(first)
            used = first["chosen_run"].split("_lr")[1].replace("_seed", " seed ")
            versus_m1 = "-" if start == "m1" else fmt(*paired(ev, policy, "rl_m1"))
            print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {start} | lr{used} {first['chosen_mode']} "
                  f"| {val_by_start[start]:.0f} / {scores[best]:.0f} | {fmt(*paired(ev, policy, best))} | {versus_m1} "
                  f"| {fmt(*paired(ev, policy, 'rule_never'))} "
                  f"| {run_mean(ev, policy, 'rotating_share'):.3f} / {run_mean(ev, best, 'rotating_share'):.3f} "
                  f"| {run_mean(ev, policy, 'final_mean_willingness'):.2f} / "
                  f"{run_mean(ev, best, 'final_mean_willingness'):.2f} |")
            curve = list(csv.DictReader(open(out / f"{first['chosen_run']}_curve.csv")))
            theta = np.load(out / f"{first['chosen_run']}.npz")["theta"]
            maps.append((cell, start, float(curve[-1]["theta_max_change"]), theta))
        chosen = max(val_by_start, key=val_by_start.get)
        picks.append((cell, chosen, best, fmt(*paired(ev, f"rl_{chosen}", best))))

    print("\nGreedy maps of the chosen tables (rows = cases 0 | 1 | 2 | 3 | 4-5 | 6+, columns = follow "
          "<0.50 | 0.50-0.55 | 0.55-0.65 | 0.65-0.75 | 0.75-0.90 | >=0.90; R = rotates, . = pure Nash):")
    for cell, start, change, theta in maps:
        rows = " | ".join("".join("R" if x > 0 else "." for x in row) for row in theta)
        print(f"  v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}, start {start:7s}: {rows}  "
              f"(max |theta - start| {change:.2f})")
    print("\nStart also chosen on validation (highest validation payoff of the chosen runs), on eval:")
    for cell, chosen, best, text in picks:
        print(f"  v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}: start {chosen}, RL - {best.removeprefix('rule_')} {text}")



def match_round11(new_cell, old_cell, policies):
    """(mismatches, compared): rows of `policies` in a Round 12 cell that differ from the Round 11 step 2 rows.

    Rows are matched by (policy, world, run): the same seeds in both batches,
    so a row that does not read the case signal (or reads it at p 1 / delay 0)
    must come out identical, payoff to the last digit and rotation path
    character for character. Any mismatch means the batch did not play the
    runs Round 11 played (gates R1 / R2).
    """
    mismatches = compared = 0
    for policy in policies:
        for world, old_rows in old_cell[policy].items():
            new_by_run = {int(r["run"]): r for r in new_cell[policy][world]}
            for old in old_rows:
                new = new_by_run.get(int(old["run"]))
                compared += 1
                # Fill `...`: same, a bool: True when `new` exists (not None),
                # its group_payoff equals old's as floats, and its rotating_path
                # equals old's as strings (use .get("rotating_path", "") on both:
                # rows that are not rules have no path).
                same = (new is not None and float(new["group_payoff"]) == float(old["group_payoff"]) and new.get("rotating_path", "") == old.get("rotating_path", ""))
                mismatches += not same
    return mismatches, compared


def paired_across(first_cell, first, second_cell, second):
    """(mean, (low, high), k): `first` in one batch minus `second` in another, on eval, paired by world.

    Settings I and II play the same worlds with the same seeds (only the
    planner's view differs), so the world means of the two batches can be
    differenced world by world, exactly like two rows of one file.
    """
    if sorted(first_cell[first]) != sorted(second_cell[second]):
        raise ValueError("the two batches do not cover the same worlds")
    a, b = world_means(first_cell, first), world_means(second_cell, second)
    # Fill `...`: the paired world bootstrap of a minus b (the same one call
    # as in paired() above); it returns (mean, (low, high)).
    mean, interval = paired_world_mean_ci(a,b)
    return mean, interval, int((a > b).sum())


def signal_main(args):
    """Round 12, steps 2-3: tuned rules with the planner's case signal, settings I and II.

    1. Data checks: every cell has 20 worlds per split, 25 / 50 runs per world
       and every expected policy; gate R1 (setting I = Round 11, every row of
       the step 2 file) and gate R2 (setting II = Round 11 on every row that
       does not read cases: everything except rule_cases_*).
    2. Per setting and cell, on VALIDATION: best T, best m, best E1, best E2,
       best extended (E1 or E2) and best rule overall. On EVAL, paired over
       worlds: best m, best extended and best rule minus pure Nash
       (rule_never), and best extended minus best m: what neighbor cases and
       the trend add to a rule (Wayne's step 3 question for rules).
    3. Setting II minus setting I on eval, each setting with its own picks:
       best rule and best m (the cost of imperfect surveillance to the main
       result). Pure Nash is the same in both (gate R2), so these are also the
       differences of the gains over pure Nash.
    """
    step2 = load(args.round11_dir, args.days)
    data, picks = {}, {}
    print(f"# Round 12 steps 2-3: rules with the planner's case signal, {args.days} days, V3 "
          "(selection on validation, judgement on eval)\n")
    print("## Data checks\n")
    for label, (suffix, key) in SIGNAL_SETTINGS.items():
        data[label] = load(args.input_dir, args.days, suffix)
        e1 = e1_rules(key)
        expected = set(step2_policy_names(step2)) | set(e1) | set(E2_RULES)
        for split in ("validation", "eval"):
            cells = sorted(data[label][split])
            bad = []
            for cell in cells:
                cell_data = data[label][split][cell]
                worlds = sorted(cell_data["rule_never"])
                runs = {len(cell_data["rule_never"][w]) for w in worlds}
                if len(worlds) != EXPECTED_WORLDS or runs != {EXPECTED_RUNS[split]} or set(cell_data) != expected:
                    bad.append(f"{cell}: {len(worlds)} worlds, runs {sorted(runs)}, "
                               f"missing {sorted(expected - set(cell_data))[:3]}, extra {sorted(set(cell_data) - expected)[:3]}")
            print(f"- setting {label}, {split}: {len(cells)} cells" + (" OK" if not bad else " PROBLEMS: " + "; ".join(bad)))
        # Gates R1 / R2 against the Round 11 step 2 files of the same cells, both splits.
        mismatches = compared = 0
        for split in ("validation", "eval"):
            for cell in sorted(set(data[label][split]) & set(step2[split])):
                old_cell = step2[split][cell]
                policies = [p for p in old_cell if label == "I" or not p.startswith("rule_cases_")]
                miss, comp = match_round11(data[label][split][cell], old_cell, policies)
                mismatches, compared = mismatches + miss, compared + comp
        gate = "R1 (every step 2 row)" if label == "I" else "R2 (rows that do not read cases)"
        print(f"- setting {label}, gate {gate}: {mismatches} mismatches in {compared} rows "
              + ("PASS" if mismatches == 0 and compared > 0 else "FAIL"))
    print()

    for label, (suffix, key) in SIGNAL_SETTINGS.items():
        e1 = e1_rules(key)
        candidates = ALL_RULES + e1 + E2_RULES
        cells = sorted(set(data[label]["validation"]) & set(data[label]["eval"]))
        print(f"## Setting {label} ({'true counts' if label == 'I' else 'half of the episodes detected, 2-day delay'}), "
              f"{len(cells)} cells\n")
        print("| v/v_dom | lambda | best T | best m | best E1 | best E2 | best rule | best m - NE | best ext - NE "
              "| best rule - NE | best ext - best m | best rule - best m |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for cell in cells:
            val, ev = data[label]["validation"][cell], data[label]["eval"][cell]
            scores = {p: run_mean(val, p) for p in candidates}
            pick = dict(T=pick_best(scores, T_RULES), m=pick_best(scores, M_RULES), e1=pick_best(scores, e1),
                        e2=pick_best(scores, E2_RULES), ext=pick_best(scores, e1 + E2_RULES),
                        best=pick_best(scores, candidates), scores=scores)
            picks[label, cell] = pick
            worlds = len(ev["rule_never"])
            cols = [fmt(*paired(ev, pick[k], "rule_never"), worlds=worlds) for k in ("m", "ext", "best")]
            cols += [fmt(*paired(ev, pick[k], pick["m"]), worlds=worlds) for k in ("ext", "best")]
            names = [pick[k].removeprefix("rule_").removeprefix("first_").removeprefix("cases_")
                     for k in ("T", "m", "e1", "e2", "best")]
            print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | " + " | ".join(names) + " | " + " | ".join(cols) + " |")
        print()

    shared = sorted(set(cell for (label, cell) in picks if label == "I") & set(cell for (label, cell) in picks if label == "II"))
    print("## Setting II minus setting I on eval (same runs; each setting with its own validation picks)\n")
    print("| v/v_dom | lambda | best rule I / II | best rule: II - I | best m I / II | best m: II - I "
          "| gain over NE, best rule: I / II |")
    print("|---|---|---|---|---|---|---|")
    for cell in shared:
        one, two = picks["I", cell], picks["II", cell]
        ev1, ev2 = data["I"]["eval"][cell], data["II"]["eval"][cell]
        worlds = len(ev1["rule_never"])
        gains = [paired(ev, p["best"], "rule_never")[0] for ev, p in ((ev1, one), (ev2, two))]
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {one['best'].removeprefix('rule_')} / {two['best'].removeprefix('rule_')} "
              f"| {fmt(*paired_across(ev2, two['best'], ev1, one['best']), worlds=worlds)} "
              f"| {one['m'].removeprefix('rule_cases_')} / {two['m'].removeprefix('rule_cases_')} "
              f"| {fmt(*paired_across(ev2, two['m'], ev1, one['m']), worlds=worlds)} | {gains[0]:+.0f} / {gains[1]:+.0f} |")

    print("\nValidation mean payoff minus pure Nash, top 8 rules per cell (the numbers the selection used):")
    for (label, cell), pick in sorted(picks.items()):
        scores = pick["scores"]
        ranked = sorted(scores, key=lambda p: -scores[p])[:8]
        print(f"  setting {label}, v/v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}: "
              + ", ".join(f"{p.removeprefix('rule_')} {scores[p] - scores['rule_never']:+.0f}" for p in ranked))


def step2_policy_names(step2):
    """Every policy of the Round 11 step 2 files (any cell): the rows a _signal file must contain besides E1 / E2."""
    for split in step2.values():
        for cell_data in split.values():
            return list(cell_data)
    raise SystemExit("No Round 11 step 2 files found: they are needed for the checks.")


if __name__ == "__main__":
    main()
