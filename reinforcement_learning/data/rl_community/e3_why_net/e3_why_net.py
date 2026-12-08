"""Q2 / D-b (Round 13, 2026-12-08; DECISIONS 'Q2 / D-b', fixed before the run): step 4's toggle on the 10x20 networks.

Why. E3 (wait while neighbor cases N are high) beats the best earlier rule on 8x25 but not on the two 10x20
networks (ring10, step 2e; uniform10, explore 1). Step 4's standard method showed why waiting pays on 8x25: with
true counts a rotation at high N saves about 0 infections in the community over 14 days. If on 10x20 a rotation at
high N still saves infections, waiting there gives up real protection, and step 4 explains step 2.

Method = 'Step 4 STANDARD METHOD' unchanged (`../e3_why_v2/e3_why_v2.py`: past-only sampling u < 0.08 at O = 1-2
days, effect = rotate - wait at one (day, community), E3 everywhere else and afterwards, exact day-d saving). The
only change is the network: world_and_seeds(..., network=...), the saved rows the base runs are gated against, and
each network's own E3 validation pick. Outputs go to one folder per network, so e3_wait.cut_points works as is.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/e3_why_net.py checks
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/e3_why_net.py \
        states --network ring10 --setting II --lam 0.1 --world 0      (then: cuts --network ring10; then: effects ...)
"""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

from reinforcement_learning.e3_wait import (CELLS, DAYS, RUNS, V_STEP4, WINDOW, WORLDS, adjacency_matrix, cell_name,
                                            cut_points, e3_policy, intervene, play, saved_validation_path, write_rows)
from reinforcement_learning.run_community_rules import BETA, world_and_seeds

RL = Path("reinforcement_learning/data/rl_community")
OUT_ROOT = RL / "e3_why_net"
# e3_why_v2.py lives in a data folder (not a package): load it from its path; its functions are used unchanged.
_spec = importlib.util.spec_from_file_location("e3_why_v2", RL / "e3_why_v2" / "e3_why_v2.py")
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)

NETWORKS = ("default", "ring10", "uniform10")
SIGNAL = {"I": (1.0, 0), "II": (0.5, 2)}            # (detect_prob, detect_delay) of each setting
# Each network's E3 validation pick (m, c): the rule with the highest mean group payoff over the 15 E3 rules on the
# saved validation rows (20 worlds x 25 runs). 8x25 = e3_wait.CELLS; 10x20 computed 2026-12-08 (check K1 recomputes).
PICKS = {("default", s, lam): CELLS[(s, lam)][2:] for s, lam in CELLS}
PICKS.update({("ring10", "I", 0.1): (0.5, 1.50), ("ring10", "I", 0.0): (0.5, 1.25),
              ("ring10", "II", 0.1): (0.5, 1.00), ("ring10", "II", 0.0): (0.5, 1.00),
              ("uniform10", "I", 0.1): (0.5, 1.25), ("uniform10", "I", 0.0): (1.0, 1.25),
              ("uniform10", "II", 0.1): (0.5, 0.75), ("uniform10", "II", 0.0): (0.5, 0.50)})


def out_dir_of(network):
    return OUT_ROOT / network


def saved_path(network, setting, lam, world):
    """The saved E3 validation rows of one network, cell and world (8x25: Round 12's e3_diag files)."""
    if network == "default":
        return saved_validation_path(setting, lam, world)
    tail = "_e3" if setting == "I" else "_p050_lag2_e3"
    return RL / network / (f"community_rules_{network}_validation_v07125_lam{round(lam * 1000):04d}_eps010_"
                           f"w{world:02d}_d120{tail}.csv")


def validation_pick(network, setting, lam):
    """(m, c) of the E3 rule with the highest mean group payoff on the saved validation rows, and the run counts."""
    total, count = {}, {}
    for world in range(WORLDS):
        for r in csv.DictReader(open(saved_path(network, setting, lam, world))):
            if r["policy"].startswith("rule_e3_"):
                total[r["policy"]] = total.get(r["policy"], 0.0) + float(r["group_payoff"])
                count[r["policy"]] = count.get(r["policy"], 0) + 1
    best = max(total, key=lambda p: total[p] / count[p])
    m, c = best[len("rule_e3_m"):].split("_c")
    return (float(m), float(c)), len(total), set(count.values())


def run_job(phase, network, setting, lam, world, runs=RUNS, out_dir=None):
    """e3_why_v2.run_job with a network: states (base runs gated, drawn states) or effects (one forced run per state)."""
    out_dir = Path(out_dir) if out_dir else out_dir_of(network)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell = cell_name(setting, lam)
    path = out_dir / f"{phase}_{cell}_w{world:02d}.csv"
    if path.exists():
        print(f"{network}/{path.name} exists; skipping.")
        return
    detect_prob, detect_delay = SIGNAL[setting]
    m, c = PICKS[(network, setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, runs, network=network)
    adjacency = adjacency_matrix(world_data[0])
    saved = {int(r["run"]): r for r in csv.DictReader(open(saved_path(network, setting, lam, world)))
             if r["policy"] == e3_policy(m, c)}
    states_file = None
    if phase == "effects":
        states_file = [(int(r["run"]), int(r["day"]), int(r["community"]))
                       for r in csv.DictReader(open(out_dir / f"states_{cell}_w{world:02d}.csv"))]
    head = dict(network=network, setting=setting, intro_rate=lam, m=m, c=c, world=world)
    rows, n_candidates, intervene_checked = [], 0, False
    for run, seed in enumerate(seeds):
        base_trajectory, base = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay)
        own = np.array(base.own)
        base_decisions = np.array(base.decisions)
        group, share = float(base_trajectory[1].sum()), float(base_decisions.mean())
        if not (abs(group - float(saved[run]["group_payoff"])) < 1e-6
                and abs(share - float(saved[run]["rotating_share"])) < 1e-9):
            raise SystemExit(f"GATE FAIL {network}/{path.name} run {run}: base {group:.4f} / {share:.6f} vs saved "
                             f"{saved[run]['group_payoff']} / {saved[run]['rotating_share']}")
        candidate = (own == 1) | (own == 2)
        n_candidates += int(candidate[:DAYS - WINDOW + 1].sum())
        states = v2.select_states(own, base.neighbor, base.decisions, v2.selection_uniforms(seed, own.shape))
        if phase == "states":
            rows += [dict(head, run=run, day=d, community=k, own=o, neighbor=n, e3_rotates=int(r),
                          base_group_payoff=group, base_rotating_share=share) for d, k, o, n, r in states]
            continue
        for state in states:
            row = v2.effect_row(world_data, seed, lam, m, c, detect_prob, detect_delay, base_trajectory, base_decisions,
                                adjacency, state)
            if not intervene_checked:
                ref = intervene(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay, base_trajectory,
                                adjacency, state)
                if any(abs(row[key] - ref[key]) > 1e-9 for key in ref if key.startswith(("effect_", "base_"))):
                    raise SystemExit(f"GATE FAIL {network}/{path.name} run {run} state {state[:2]}: row != intervene")
                intervene_checked = True
            rows.append(dict(head, run=run, **row))
    if phase == "effects" and [(r["run"], r["day"], r["community"]) for r in rows] != states_file:
        raise SystemExit(f"GATE FAIL {network}/{path.name}: the drawn states differ from the states file")
    write_rows(path, rows)
    print(f"{network}/{path.name}: {runs} runs, {len(rows)} states of {n_candidates} candidate days "
          f"(rate {len(rows) / max(n_candidates, 1):.3f}); base = saved E3 rows PASS"
          + ("; forced runs change only (d, k), mornings 0..d equal; first row = intervene PASS"
             if phase == "effects" else ""))


def checks():
    """Sanity checks. Expected values come from saved files, from other code, or from identities:
      K1 PICKS = each network's E3 validation pick recomputed from the saved rows (15 E3 rules, 500 runs each);
         the 8x25 entries = e3_wait.CELLS.
      K2 regression: with network 8x25 this runner reproduces e3_why_v2's saved rows (setting II, lambda 0.1,
         world 0, runs 0-2): states and effects, every column, row for row (floats within 1e-9).
      K3 10x20 worlds: 10 communities of 20, symmetric 0/1 adjacency without self-loops, the signal has 10 columns,
         and every drawn state is an O = 1-2 day <= 106 whose u is below 0.08.
      K4 day_hazard on a ring10 morning = the mean new infections of 3,000 sis_step draws within 4 SE
         (the model's own transmission code, run here on the new graph).
      K5 toggle on 10x20 (both networks, setting I lambda 0.1, world 0, run 0, first drawn state): forcing E3's
         own action reproduces the base run exactly (decisions, states, payoffs); forcing the other action changes
         only (d, k) up to day d and no morning up to day d (effect_row's gate).
    """
    from network_sis.sis_experiment import sis_step
    import tempfile

    ok1 = True
    for network in NETWORKS:
        for setting, lam in CELLS:
            pick, n_rules, counts = validation_pick(network, setting, lam)
            same = pick == PICKS[(network, setting, lam)] and n_rules == 15 and counts == {WORLDS * RUNS}
            ok1 &= same
            print(f"K1 {network:<9} {setting:<2} lambda {lam}: pick m {pick[0]:g} c {pick[1]:.2f} ({n_rules} rules, "
                  f"runs {counts}) vs PICKS {PICKS[(network, setting, lam)]}: {'ok' if same else 'DIFFERS'}")
    ok1 &= all(PICKS[("default", s, lam)] == CELLS[(s, lam)][2:] for s, lam in CELLS)

    with tempfile.TemporaryDirectory() as tmp:
        for phase in ("states", "effects"):
            run_job(phase, "default", "II", 0.1, 0, runs=3, out_dir=tmp)
        ok2 = True
        for phase in ("states", "effects"):
            new = list(csv.DictReader(open(Path(tmp) / f"{phase}_v07125_lam0100_setII_w00.csv")))
            old = [r for r in csv.DictReader(open(RL / "e3_why_v2" / f"{phase}_v07125_lam0100_setII_w00.csv"))
                   if int(r["run"]) < 3]
            same = len(new) == len(old) and all(
                all(abs(float(a[key]) - float(b[key])) < 1e-9 if key not in ("setting",) else a[key] == b[key]
                    for key in b) for a, b in zip(new, old))
            ok2 &= same
            print(f"K2 8x25 {phase}: {len(new)} rows vs e3_why_v2 {len(old)} rows, every column equal: {same}")

    ok3 = ok4 = ok5 = True
    for network in ("ring10", "uniform10"):
        world, seeds = world_and_seeds("validation", 0, 1, network=network)
        communities = np.asarray(world[1])
        a = adjacency_matrix(world[0])
        shape_ok = (sorted(np.bincount(communities).tolist()) == [20] * 10 and np.array_equal(a, a.T)
                    and set(np.unique(a)) <= {0.0, 1.0} and np.trace(a) == 0)
        m, c = PICKS[(network, "I", 0.1)]
        trajectory, base = play(world, seeds[0], V_STEP4, 0.1, m, c, 1.0, 0)
        own = np.array(base.own)
        u = v2.selection_uniforms(seeds[0], own.shape)
        states = v2.select_states(own, base.neighbor, base.decisions, u)
        states_ok = own.shape == (DAYS, 10) and all(o in (1, 2) and d <= DAYS - WINDOW and u[d, k] < v2.P_SELECT
                                                    and own[d, k] == o for d, k, o, *_ in states)
        ok3 &= shape_ok and states_ok
        print(f"K3 {network}: community sizes {np.bincount(communities).tolist()}, adjacency symmetric 0/1: {shape_ok}; "
              f"signal {own.shape}, {len(states)} drawn states all valid: {states_ok}")

        day, k = states[0][0], states[0][1]
        e3_action = bool(np.array(base.decisions)[day, k])
        (s_same, p_same, *_), same_policy = play(world, seeds[0], V_STEP4, 0.1, m, c, 1.0, 0, force=(day, k, e3_action))
        five = (np.array_equal(s_same, trajectory[0]) and np.array_equal(p_same, trajectory[1])
                and np.array_equal(np.array(same_policy.decisions), np.array(base.decisions)))
        row = v2.effect_row(world, seeds[0], 0.1, m, c, 1.0, 0, trajectory, np.array(base.decisions), a, states[0])
        ok5 &= five
        print(f"K5 {network}: forcing E3's own action at (day {day}, community {k}) reproduces the base run: {five}; "
              f"other action: gates PASS, k 14-day effect {row['effect_k_infected_14']:+.0f}, "
              f"day-d effect {row['effect_k_newinf_dayd']:+.3f}")

        if network == "ring10":
            # The (day, community) with the largest expected new infections in k, so the test is not degenerate
            # (a morning with no exposed susceptible gives 0 = 0 and tests nothing).
            hazards = {(d, j): v2.day_hazard(a, trajectory[0][d], trajectory[3][d], communities == j)[0]
                       for d in range(DAYS) for j in range(10)}
            day, k = max(hazards, key=hazards.get)
            members = communities == k
            expect = v2.day_hazard(a, trajectory[0][day], trajectory[3][day], members)
            present = np.array([x == "A" for x in trajectory[3][day]])
            morning = trajectory[0][day].astype(bool)
            draws = np.array([[(nxt & ~morning)[members].sum(), (nxt & ~morning)[~members].sum()]
                              for nxt in (sis_step(world[0], morning, present, BETA, 0.1, np.random.default_rng(s))
                                          for s in range(3000))], dtype=float)
            mean, se = draws.mean(axis=0), draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
            ok4 = all(abs(mean[i] - expect[i]) < 4 * se[i] + 1e-12 for i in range(2))
            print(f"K4 ring10 day {day}, community {k}: sis_step mean k {mean[0]:.4f} +- {se[0]:.4f}, others "
                  f"{mean[1]:.4f} +- {se[1]:.4f}; day_hazard k {expect[0]:.4f}, others {expect[1]:.4f}")
    for label, ok in (("K1 PICKS = validation picks from the saved rows", ok1),
                      ("K2 8x25 reproduces e3_why_v2 (states and effects)", ok2),
                      ("K3 10x20 worlds and drawn states", ok3), ("K4 day_hazard = sis_step mean on ring10", ok4),
                      ("K5 toggle on 10x20: own action = base run; other action gated", ok5)):
        print("PASS" if ok else "FAIL", label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4's toggle on another network (DECISIONS 'Q2 / D-b').")
    parser.add_argument("phase", choices=["checks", "states", "cuts", "effects"])
    parser.add_argument("--network", choices=NETWORKS)
    parser.add_argument("--setting", choices=["I", "II"])
    parser.add_argument("--lam", type=float, choices=[0.0, 0.1])
    parser.add_argument("--world", type=int, choices=range(WORLDS))
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()
    if args.phase == "checks":
        checks()
    elif args.phase == "cuts":
        if args.network is None:
            parser.error("cuts needs --network")
        cut_points(out_dir_of(args.network))
    else:
        if None in (args.network, args.setting, args.lam, args.world):
            parser.error("states / effects need --network, --setting, --lam and --world")
        run_job(args.phase, args.network, args.setting, args.lam, args.world, args.runs)
