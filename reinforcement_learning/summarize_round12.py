"""Report 12 tables, one subcommand per report section, read from saved files only (nothing is simulated).

step1  The professor's request 1: one PPO network shared by the 8 communities, trained from the NEUTRAL start
       (P(rotate) = 1/2 everywhere), against the best rule of each cell. The best rule is picked on validation
       among always, never, first T and min cases m (Round 11's step 2 files, the bar the professor set); PPO's
       run and play mode (greedy or sampled) are picked on validation by community_ppo.evaluate. Both are judged
       on the eval runs (20 worlds x 50 runs, the same seeds), as world-paired differences with the world
       bootstrap; k/20 = worlds where PPO is ahead.
       D3 (DECISIONS 2026-12-01): PPO "matches" the best rule in a cell when the CI of PPO - best rule contains 0
       or lies above it; also reported: the share of community-days on which PPO decides like the best rule,
       from the replay counts of community_ppo_visits.py --setting C (O >= m rotates, O < m does not).
       Printed for setting C (the reported learner, ppo_step1_b60) and, for the path, the first attempt with
       Round 11's budget (ppo_step1_u1000) and the start check from m2 (ppo_start_m2).

step2  Request 2: what N, T and detection show (measure_case_signal.py arrays), and what detection costs the m rule.
step3  Request 3: E1 / E2 vs the best m rule, the PPO with O, N, T vs the best D8 rule, E3, and the best rule of
       all families in both settings (rows loaded and checked by figures_code/fig_round12_summary.py).

From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/summarize_round12.py step1   (step2, step3)
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import reinforcement_learning.community_ppo as cp
from reinforcement_learning.summarize_community_rules import ALL_RULES, V_DOM, fmt, load, paired, pick_best, run_mean

DATA = Path("reinforcement_learning/data/rl_community")
CELLS = [(v, lam, 0.01) for v in (0.0475, 0.07125) for lam in (0, 0.025, 0.05, 0.1)]
# name: (folder, tag) of a step 1 PPO setting.
SETTING_C = ("ppo_step1_b60", "ent0b60")          # entropy 0, lam_GAE 0.8, lr 3e-3, 333 updates x 60 episodes
FIRST_TRY = ("ppo_step1_u1000", "ent0gae08")      # the same with Round 11's budget, 1,000 updates x 20 episodes
START_M2 = ("ppo_start_m2", "ent0b60m2")          # setting C started at m2 (0.75 v_dom, lambda 0 / 0.025 / 0.1)
SEEDS = range(4)


def cell_tag(cell):
    v, lam, eps = cell
    return f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"


def label(cell):
    return f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} |"


def add_ppo(ev, cell, name, folder, tag):
    """Put a PPO eval file into the cell's eval table as policy `name`; returns (chosen run, mode).

    Stops unless the file has exactly the rule rows' (world, run) pairs, so every difference is paired.
    """
    path = DATA / folder / f"community_ppo_eval_{cell_tag(cell)}_{tag}_d120.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    ev[name] = defaultdict(list)
    for r in rows:
        ev[name][int(r["world"])].append(r)
    pairs = {(int(r["world"]), int(r["run"])) for r in rows}
    ref = {(w, int(r["run"])) for w in ev["rule_never"] for r in ev["rule_never"][w]}
    if pairs != ref or len(rows) != len(ref):
        raise SystemExit(f"{path.name}: its rows do not pair with the rule rows")
    chosen = {(r["chosen_run"], r["chosen_mode"]) for r in rows}
    assert len(chosen) == 1, chosen
    return chosen.pop()


def network(folder, run):
    return cp.load_networks(DATA / folder / f"{run}.npz")[0]


def map_kind(params):
    """A step 1 network's greedy map on the saved grid (cases 0-6 x six follow rates), named like a rule."""
    g = cp.greedy_map(params)
    if g[0].any() or not g[2:].all():
        return "other " + cp.format_map(g)
    if g[1].all():
        return "m1"
    if not g[1].any():
        return "m2"
    return "m1 in part (1 case: " + "".join("R" if r else "." for r in g[1]) + ")"


def p_rotate(params, cases):
    """P(rotate) at `cases` own cases, at each of the map's six follow rates (low to high)."""
    follow = np.array(cp.MAP_FOLLOW)
    logits, _ = cp.mlp_forward(params, cp.policy_inputs(np.full(len(follow), cases), follow))
    return cp.sigmoid(np.asarray(logits).ravel())


def decided_like(cell, m, rotating_share):
    """Share of the replayed eval community-days on which PPO decided as 'rotate iff O >= m' would.

    Checks that the replay's rotating share equals the eval rows' (they are the same runs).
    """
    path = DATA / SETTING_C[0] / f"community_ppo_visits_{cell_tag(cell)}_{SETTING_C[1]}_d120.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    visits = sum(int(r["visits"]) for r in rows)
    rotations = sum(int(r["rotations"]) for r in rows)
    assert abs(rotations / visits - rotating_share) < 1e-9, (path.name, rotations / visits, rotating_share)
    same = sum(int(r["rotations"]) if int(r["own"]) >= m else int(r["visits"]) - int(r["rotations"]) for r in rows)
    return same / visits


def min_cases(rule):
    assert rule.startswith("rule_cases_m"), f"the best rule {rule} is not a case-count rule"
    return int(rule.removeprefix("rule_cases_m"))


def step1(_args):
    rules = load(DATA, 120)
    val, ev_all = rules["validation"], rules["eval"]
    best = {cell: pick_best({p: run_mean(val[cell], p) for p in ALL_RULES}, ALL_RULES) for cell in CELLS}

    print("# Report 12, step 1: PPO from the neutral start vs the best rule (eval, world-paired)\n")
    print("Setting C: entropy 0, lambda_GAE 0.8, lr 3e-3, 333 updates x 60 episodes, seeds 0-3; "
          "run and mode picked on validation.\n")
    print("| v/v_dom | lambda | best rule | PPO played | PPO - best rule | PPO - m1 | PPO - pure Nash "
          "| decided like the best rule | rotating share (PPO / best rule) | Followers on day 120 (PPO / best rule) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    matches, notes = 0, []
    for cell in CELLS:
        ev = ev_all[cell]
        run, mode = add_ppo(ev, cell, "ppo", *SETTING_C)
        params = network(SETTING_C[0], run)
        rule = best[cell]
        diff = paired(ev, "ppo", rule)
        matches += diff[1][1] >= 0
        share = run_mean(ev, "ppo", "rotating_share")
        like = decided_like(cell, min_cases(rule), share)
        played = f"seed {run[-1]} {mode}, map {map_kind(params)}"
        if mode == "sample":
            p = [p_rotate(params, o) for o in (0, 1, 2)]
            notes.append(f"{label(cell)} seed {run[-1]} sampled: P(rotate) over the six follow rates at 0 / 1 / 2 "
                         + " / ".join(f"{x.min():.2f}-{x.max():.2f}" for x in p) + " (follow low -> high at 1 case: "
                         + " ".join(f"{x:.2f}" for x in p[1]) + ")")
        print(f"{label(cell)} {rule.removeprefix('rule_')} | {played} | {fmt(*paired(ev, 'ppo', rule))} "
              f"| {fmt(*paired(ev, 'ppo', 'rule_cases_m1'))} | {fmt(*paired(ev, 'ppo', 'rule_never'))} "
              f"| {'n/a (run community_ppo_visits.py --setting C)' if like is None else f'{like:.1%}'} "
              f"| {share:.3f} / {run_mean(ev, rule, 'rotating_share'):.3f} "
              f"| {run_mean(ev, 'ppo', 'final_mean_willingness'):.2f} / {run_mean(ev, rule, 'final_mean_willingness'):.2f} |")
    print(f"\nD3: the CI of PPO - best rule contains 0 or lies above it in {matches}/{len(CELLS)} cells.")
    print("\nSampled picks (the chosen network's own probabilities):")
    print("\n".join(notes) if notes else "none")

    print("\n## Greedy maps of all trained networks (setting C, 4 seeds per cell)\n")
    kinds = Counter()
    for cell in CELLS:
        names = [map_kind(network(SETTING_C[0], f"community_ppo_{cell_tag(cell)}_{SETTING_C[1]}_lr0.003_seed{s}"))
                 for s in SEEDS]
        kinds.update(names)
        print(f"{label(cell)} " + " | ".join(f"s{s} {n}" for s, n in zip(SEEDS, names)) + " |")
    print(f"\nAll {sum(kinds.values())} networks: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))

    print("\n## The path: first attempt with Round 11's budget (1,000 updates x 20 episodes) vs setting C\n")
    print("| v/v_dom | lambda | best rule | first attempt: PPO - best rule | setting C: PPO - best rule "
          "| setting C - first attempt | runs where C = best rule (same payoff) |")
    print("|---|---|---|---|---|---|---|")
    first_matches = 0
    for cell in CELLS:
        ev = ev_all[cell]
        add_ppo(ev, cell, "first", *FIRST_TRY)
        first = paired(ev, "first", best[cell])
        first_matches += first[1][1] >= 0
        same = sum(float(a["group_payoff"]) == float(b["group_payoff"])
                   for w in ev["ppo"] for a, b in zip(sorted(ev["ppo"][w], key=lambda r: int(r["run"])),
                                                      sorted(ev[best[cell]][w], key=lambda r: int(r["run"]))))
        print(f"{label(cell)} {best[cell].removeprefix('rule_')} | {fmt(*first)} | {fmt(*paired(ev, 'ppo', best[cell]))} "
              f"| {fmt(*paired(ev, 'ppo', 'first'))} | {same} / {sum(len(x) for x in ev['ppo'].values())} |")
    print(f"\nFirst attempt: D3 holds in {first_matches}/{len(CELLS)} cells.")

    print("\n## Start check: setting C started AT m2 (0.75 v_dom, the cells where Round 11 ran its start check)\n")
    print("| v/v_dom | lambda | greedy maps at the end (seeds 0-3) | pick | start m2 - m2 | start m2 - neutral start |")
    print("|---|---|---|---|---|---|")
    for cell in [(0.07125, lam, 0.01) for lam in (0, 0.025, 0.1)]:
        ev = ev_all[cell]
        run, mode = add_ppo(ev, cell, "start_m2", *START_M2)
        names = [map_kind(network(START_M2[0], f"community_ppo_{cell_tag(cell)}_{START_M2[1]}_lr0.003_seed{s}"))
                 for s in SEEDS]
        print(f"{label(cell)} {'; '.join(names)} | seed {run[-1]} {mode} | {fmt(*paired(ev, 'start_m2', 'rule_cases_m2'))} "
              f"| {fmt(*paired(ev, 'start_m2', 'ppo'))} |")


SIGNAL_DIR = DATA / "signal_measure"
N_BINS = [(0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 4), (4, np.inf)]


def load_signal(setting):
    """The measure_case_signal.py arrays of one setting, pooled over the 8 cells, flattened to community-days."""
    parts = defaultdict(list)
    for cell in CELLS:
        data = np.load(SIGNAL_DIR / f"signal_{cell_tag(cell)}_{setting}.npz")
        for key in ("O", "N", "T", "TRUE", "FUT"):
            parts[key].append(data[key].ravel())
    return {key: np.concatenate(x) for key, x in parts.items()}


def step2(_args):
    """Request 2: what N, T and detection show (measure_case_signal.py), and what detection costs the m rule."""
    print("# Report 12, step 2: the planner's signal, settings I (true counts) and II (half detected, 2 days late)\n")
    print("Under m1, validation worlds 0-19 x 2 runs, 8 cells pooled (measure_case_signal.py).\n")
    print("| quantity | setting I | setting II |")
    print("|---|---|---|")
    sig = {s: load_signal(s) for s in ("I", "II")}
    rows = defaultdict(dict)
    for s, d in sig.items():
        O, N, T, TRUE, FUT = d["O"], d["N"], d["T"], d["TRUE"], d["FUT"]
        quiet = O == 0
        rows["community-days"][s] = f"{len(O)}"
        rows["mean true count / mean count seen"][s] = f"{TRUE.mean():.3f} / {O.mean():.3f}"
        rows["infected community-days that look empty (true >= 1, O = 0)"][s] = f"{((TRUE >= 1) & quiet).sum() / (TRUE >= 1).sum():.1%}"
        rows["community-days with O = 0"][s] = f"{quiet.mean():.1%}"
        rows["N on O = 0 days: 50/75/90/95/99th pct"][s] = " / ".join(f"{q:.2f}" for q in np.percentile(N[quiet], [50, 75, 90, 95, 99]))
        rows["O = 0: P(own case within 3 days), all"][s] = f"{(FUT[quiet] >= 1).mean():.2f}"
        for lo, hi in N_BINS:
            sel = quiet & (N >= lo) & (N < hi)
            rows[f"O = 0: P(own case within 3 days), N in [{lo:g}, {hi:g})"][s] = (
                f"{(FUT[sel] >= 1).mean():.2f} (share of O = 0 days {sel.sum() / quiet.sum():.1%})")
        for o in (1, 2):
            up, flat = (O == o) & (T > 0), (O == o) & (T <= 0)
            rows[f"O = {o}: P(true >= {o + 1} within 3 days), rising (T > 0) / not"][s] = (
                f"{(FUT[up] >= o + 1).mean():.2f} / {(FUT[flat] >= o + 1).mean():.2f}")
    for name, by in rows.items():
        print(f"| {name} | {by['I']} | {by['II']} |")

    from reinforcement_learning.summarize_community_rules import M_RULES, SIGNAL_SETTINGS, paired_across
    data = {s: load(DATA, 120, SIGNAL_SETTINGS[s][0]) for s in ("I", "II")}
    print("\n## What detection costs the case-count rule (eval; each setting picks its own m on validation)\n")
    print("| v/v_dom | lambda | m (I / II) | m - pure Nash, I | m - pure Nash, II | II - I | share of the gain lost "
          "| rotating share (I / II) | infected person-days (I / II) | Followers on day 120 (I / II) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cell in CELLS:
        pick, gain, ev = {}, {}, {}
        for s in ("I", "II"):
            val, ev[s] = data[s]["validation"][cell], data[s]["eval"][cell]
            pick[s] = pick_best({p: run_mean(val, p) for p in M_RULES}, M_RULES)
            gain[s] = paired(ev[s], pick[s], "rule_never")
        diff = paired_across(ev["II"], pick["II"], ev["I"], pick["I"])
        both = lambda col, f: " / ".join(f"{run_mean(ev[s], pick[s], col):{f}}" for s in ("I", "II"))
        print(f"{label(cell)} {pick['I'].removeprefix('rule_cases_')} / {pick['II'].removeprefix('rule_cases_')} "
              f"| {fmt(*gain['I'])} | {fmt(*gain['II'])} | {fmt(*diff)} | {1 - gain['II'][0] / gain['I'][0]:.0%} "
              f"| {both('rotating_share', '.3f')} | {both('infected_person_days', '.0f')} "
              f"| {both('final_mean_willingness', '.2f')} |")
    # Where the loss goes (added 2026-12-05, main-session review of Report 12): II - I of each setting's m pick,
    # run means, split as in the E3 readings: contacts 2v dE, home c dA, infections -L dI.
    print("\nII - I of the m pick, decomposed (eval run means): d payoff = contact 2v dE + home c dA + infection -L dI\n")
    print("| v/v_dom | lambda | d payoff | contact | home | infection | infection share of the loss |")
    print("|---|---|---|---|---|---|---|")
    for cell in CELLS:
        mean = {}
        for s in ("I", "II"):
            val, e = data[s]["validation"][cell], data[s]["eval"][cell]
            m = pick_best({p: run_mean(val, p) for p in M_RULES}, M_RULES)
            mean[s] = {col: run_mean(e, m, col) for col in ("group_payoff", "active_edge_days",
                                                              "attendance_person_days", "infected_person_days")}
            row0 = next(iter(e[m].values()))[0]
            v, c, L = float(row0["v"]), float(row0["c"]), float(row0["L_day"])
        d = {col: mean["II"][col] - mean["I"][col] for col in mean["I"]}
        infection = -L * d["infected_person_days"]
        print(f"{label(cell)} {d['group_payoff']:+.0f} | {2 * v * d['active_edge_days']:+.0f} "
              f"| {c * d['attendance_person_days']:+.0f} | {infection:+.0f} | {infection / d['group_payoff']:.0%} |")
    same = all(float(a["group_payoff"]) == float(b["group_payoff"])
               for cell in CELLS for p in ("rule_never", "rule_always")
               for w in data["I"]["eval"][cell][p]
               for a, b in zip(data["I"]["eval"][cell][p][w], data["II"]["eval"][cell][p][w]))
    print(f"\nPure Nash and always rotate (they do not read cases) are identical run for run in the two settings: {same}")


def step3(_args):
    """Request 3: extended rules (E1, E2; then E3) and the PPO with O, N, T, picked on validation, judged on eval.

    The rows (rules of both settings, E3 rows, PPO eval rows) are loaded and checked by the step 4 figure script's
    load_setting (figures_code/fig_round12_summary.py), so the report's tables and the figure read the same data.
    previous best = best D8 rule (always, never, first T, m, E1, E2); new best = previous best family + E3.
    """
    import sys
    sys.path.insert(0, "figures_code")
    from fig_round12_summary import E3_RULES, load_setting
    from reinforcement_learning.summarize_community_rules import (E2_RULES, M_RULES, SIGNAL_SETTINGS, e1_rules,
                                                                  paired_across)
    data, picks = {}, {}
    for s in ("I", "II"):
        val, ev = load_setting(s)
        data[s] = ev
        d8 = ALL_RULES + e1_rules(SIGNAL_SETTINGS[s][1]) + E2_RULES
        for cell in CELLS:
            score = {p: run_mean(val[cell], p) for p in d8 + E3_RULES}
            picks[s, cell] = {"m": pick_best(score, M_RULES),
                              "ext": pick_best(score, e1_rules(SIGNAL_SETTINGS[s][1]) + E2_RULES),
                              "d8": pick_best(score, d8), "e3": pick_best(score, E3_RULES),
                              "new": pick_best(score, d8 + E3_RULES)}
    name = lambda p: p.removeprefix("rule_").removeprefix("cases_")

    print("\n# Report 12, step 3\n\n## (a) Extended rules E1 / E2 against the best m rule (eval)\n")
    print("| setting | v/v_dom | lambda | best m | best E1/E2 | E1/E2 - best m | best rule (D8) |")
    print("|---|---|---|---|---|---|---|")
    for s in ("I", "II"):
        for cell in CELLS:
            pk = picks[s, cell]
            print(f"| {s} {label(cell)} {name(pk['m'])} | {name(pk['ext'])} | {fmt(*paired(data[s][cell], pk['ext'], pk['m']))} "
                  f"| {name(pk['d8'])} |")

    print("\n## (b) PPO with O, N, T against the best D8 rule (eval)\n")
    print("| setting | v/v_dom | lambda | best D8 rule | PPO - best D8 rule | PPO - best m | PPO - pure Nash "
          "| rotating share (PPO / best D8 rule) |")
    print("|---|---|---|---|---|---|---|---|")
    for s in ("I", "II"):
        n_match = 0
        for cell in CELLS:
            ev, pk = data[s][cell], picks[s, cell]
            d = paired(ev, "ppo", pk["d8"])
            n_match += d[1][1] >= 0
            print(f"| {s} {label(cell)} {name(pk['d8'])} | {fmt(*d)} | {fmt(*paired(ev, 'ppo', pk['m']))} "
                  f"| {fmt(*paired(ev, 'ppo', 'rule_never'))} | {run_mean(ev, 'ppo', 'rotating_share'):.3f} / "
                  f"{run_mean(ev, pk['d8'], 'rotating_share'):.3f} |")
        print(f"| {s} | | | CI upper >= 0 in {n_match}/8 | | | | |")

    print("\n## (c) E3: rotate iff O >= m + c N (eval; E3 pick on validation)\n")
    print("| setting | v/v_dom | lambda | E3 pick | previous best | E3 - previous best | E3 - PPO | E3 - m1 "
          "| new best | rotating share (E3 / previous best) | infected person-days (E3 / previous best) "
          "| Followers on day 120 (E3 / previous best) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in ("I", "II"):
        for cell in CELLS:
            ev, pk = data[s][cell], picks[s, cell]
            both = lambda col, f: f"{run_mean(ev, pk['e3'], col):{f}} / {run_mean(ev, pk['d8'], col):{f}}"
            print(f"| {s} {label(cell)} {name(pk['e3']).removeprefix('e3_')} | {name(pk['d8'])} "
                  f"| {fmt(*paired(ev, pk['e3'], pk['d8']))} | {fmt(*paired(ev, pk['e3'], 'ppo'))} "
                  f"| {fmt(*paired(ev, pk['e3'], 'rule_cases_m1'))} | {name(pk['new'])} "
                  f"| {both('rotating_share', '.3f')} | {both('infected_person_days', '.0f')} "
                  f"| {both('final_mean_willingness', '.2f')} |")

    print("\n## (d) Best rule of all families (incl. E3) on validation: gain over pure Nash, and setting II - I\n")
    print("| v/v_dom | lambda | best rule I / II | I - pure Nash | II - pure Nash | II - I | share of the gain lost |")
    print("|---|---|---|---|---|---|---|")
    for cell in CELLS:
        b = {s: picks[s, cell]["new"] for s in ("I", "II")}
        g = {s: paired(data[s][cell], b[s], "rule_never") for s in ("I", "II")}
        print(f"{label(cell)} {name(b['I'])} / {name(b['II'])} | {fmt(*g['I'])} | {fmt(*g['II'])} "
              f"| {fmt(*paired_across(data['II'][cell], b['II'], data['I'][cell], b['I']))} "
              f"| {1 - g['II'][0] / g['I'][0]:.0%} |")

    # (e) Added 2026-12-05 (main-session review): Report 11's exposure rule (step 2b: rotate at >= 1 case or >= e
    # contacts with infected people in other communities, e = 1, 2, 3; true counts, `_extra` files) never helped,
    # while E1 (also pre-emptive) wins at 0.5 v_dom. Same eval runs: the m1 rows of the two file sets must be equal.
    from reinforcement_learning.summarize_community_rules import EXPO_RULES
    extra = load(DATA, 120, "_extra")["eval"]
    print("\n## (e) Setting I: Report 11's exposure rule vs E1, each minus m1 (eval), and how often each rotates\n")
    print("| v/v_dom | lambda | m1 rotating share | " + " | ".join(name(p) for p in EXPO_RULES)
          + " | e1_m1_n2.20 | e1_m1_n3.48 |")
    print("|---|---|---|" + "---|" * (len(EXPO_RULES) + 2))
    for cell in CELLS:
        ev = data["I"][cell]
        same = all(float(a["group_payoff"]) == float(b["group_payoff"])
                   for w in ev["rule_cases_m1"] for a, b in zip(ev["rule_cases_m1"][w], extra[cell]["rule_cases_m1"][w]))
        if not same:
            raise SystemExit(f"{label(cell)} m1 rows of the _extra and _signal files differ")
        cols = [f"{fmt(*paired(extra[cell], p, 'rule_cases_m1'))}, rot {run_mean(extra[cell], p, 'rotating_share'):.3f}"
                for p in EXPO_RULES]
        cols += [f"{fmt(*paired(ev, p, 'rule_cases_m1'))}, rot {run_mean(ev, p, 'rotating_share'):.3f}"
                 for p in ("rule_e1_m1_n2.20", "rule_e1_m1_n3.48")]
        print(f"{label(cell)} {run_mean(ev, 'rule_cases_m1', 'rotating_share'):.3f} | " + " | ".join(cols) + " |")


def main():
    parser = argparse.ArgumentParser(description="Report 12 tables from the saved files.")
    sub = parser.add_subparsers(dest="section", required=True)
    sub.add_parser("step1", help="request 1: PPO from the neutral start vs the best rule (D3)")
    sub.add_parser("step2", help="request 2: the case signal (N, T, detection) and what detection costs the m rule")
    sub.add_parser("step3", help="request 3: extended rules, PPO with O, N, T, and E3, both settings")
    args = parser.parse_args()
    {"step1": step1, "step2": step2, "step3": step3}[args.section](args)


if __name__ == "__main__":
    main()
