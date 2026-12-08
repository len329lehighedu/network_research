"""Step 4, standard method (Round 13, 2026-12-07; DECISIONS 'Step 4 STANDARD METHOD', fixed before the run).

Why a second batch. Step 4 (`rl_community/e3_why/`) drew one O = 1-2 day per (run, community) UNIFORMLY over
all of that community's O = 1-2 days, future days included. The chance of drawing day d, 1 / (number of such
days), depends on the base run's FUTURE, so the drawn states over-represent base futures with few later
outbreaks (e3_why_mech/NOTES.md, CORRECTION). Here every candidate (day, community) is kept with the SAME
probability p, decided by a uniform drawn before the run is read, so whether day d is drawn depends on morning
d's signal only. The mean over the drawn states then estimates the mean over every candidate day of every run
(the target of the IPW reanalysis of step 4) with no weights.

Effect at a state (d, k): (run where k rotates on day d) - (run where it waits), same seed, E3 everywhere else
and afterwards: step 4's toggle design with Le Minh's e3_wait.play and arm_outcomes. Columns: step 4's
outcomes (effect_<name>), plus the exact day-d saving (expected new infections on day d, sis_step's formula)
and the group payoff on days d..d+13.

Phases, as step 4: states (base runs; gate = Round 12's saved E3 rows; the drawn states) -> cuts (N terciles,
e3_wait.cut_points on this folder, written once) -> effects (one forced run per state; gates: only (d, k)
changes up to day d and mornings 0..d are equal; the first state of each job equals e3_wait.intervene's row;
the drawn states equal the states file row for row).

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_v2/e3_why_v2.py checks
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_v2/e3_why_v2.py \
        states --setting II --lam 0.1 --world 0          (then: cuts; then: effects --setting ... --world ...)
"""

import argparse
import csv
from pathlib import Path

import networkx as nx
import numpy as np

from reinforcement_learning.e3_wait import (CELLS, DAYS, N_STREAMS, RUNS, SAMPLE_STREAM, V_STEP4, WINDOW, WORLDS,
                                            adjacency_matrix, arm_outcomes, cell_name, cut_points, e3_policy,
                                            intervene, play, sample_states, saved_validation_path, write_rows)
from reinforcement_learning.run_community_rules import BETA

OUT_DIR = Path("reinforcement_learning/data/rl_community/e3_why_v2")
P_SELECT = 0.08          # chance that a candidate (day, community) is drawn; about 7,400 states per cell


def selection_uniforms(seed, shape):
    """The run's selection draws: one uniform per (day, community), from stream 13 of the run seed.

    Drawn whole, before the run is read, so u[d, k] cannot depend on anything that happens in the run.
    Streams 0-12 are the run's own (community_policy_trajectory); spawn(14)[:13] equals them (e3_wait S3).
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(N_STREAMS)[SAMPLE_STREAM])
    return rng.random(shape)


def select_states(own, neighbor, decisions, u, p=P_SELECT, last_day=DAYS - WINDOW):
    """[(day, k, O, N, E3 rotates)] for every candidate (day, k) with u[day, k] < p, in order of day, then k.

    Candidate: the planner's own count O is 1 or 2 on morning `day`, day <= last_day (a complete 14-day window).
    Whether (day, k) is drawn reads own[day, k] and u[day, k] only: no later day enters (check B2).
    """
    own = np.asarray(own)
    candidate = (own == 1) | (own == 2)
    candidate[last_day + 1:] = False
    chosen = candidate & (np.asarray(u)[:own.shape[0], :own.shape[1]] < p)
    return [(int(d), int(k), int(own[d, k]), float(neighbor[d][k]), bool(decisions[d][k]))
            for d, k in np.argwhere(chosen)]


def day_hazard(adjacency, infected, actions, members):
    """Expected new infections on one day among k's members and among the others (sis_step's formula).

    A susceptible person who attends is infected with probability 1 - (1 - beta)^(infected attending
    neighbors); people at home cannot be infected. Exact given the morning state and the day's actions,
    so the day-d saving carries no infection-draw noise. Outside introductions are ORed in at the end of the
    day and do not depend on actions (multiday_game.run_one_day), so they cancel between the arms.
    """
    infected = np.asarray(infected, dtype=bool)
    present = np.array([a == "A" for a in actions])
    pressure = adjacency @ (infected & present).astype(float)
    risk = np.where(present & ~infected, 1 - (1 - BETA) ** pressure, 0.0)
    return float(risk[members].sum()), float(risk[~members].sum())


def effect_row(world, seed, lam, m, c, detect_prob, detect_delay, base_trajectory, base_decisions, adjacency, state):
    """One state's row: step 4's effects (rotate - wait) plus the day-d and 14-day group columns; gates the forced run."""
    day, k, own, neighbor, e3_rotates = state
    forced_trajectory, forced = play(world, seed, V_STEP4, lam, m, c, detect_prob, detect_delay,
                                     force=(day, k, not e3_rotates))
    changed = np.argwhere(np.array(forced.decisions)[:day + 1] != base_decisions[:day + 1]).tolist()
    if changed != [[day, k]] or not np.array_equal(forced_trajectory[0][:day + 1], base_trajectory[0][:day + 1]):
        raise SystemExit(f"GATE FAIL forced run at {(day, k)}: decisions changed at {changed} up to day d, "
                         "or a morning up to day d differs")
    members = np.asarray(world[1]) == k
    rotate_arm, wait_arm = (base_trajectory, forced_trajectory) if e3_rotates else (forced_trajectory, base_trajectory)
    rotate, wait = (arm_outcomes(arm, members, adjacency, day) for arm in (rotate_arm, wait_arm))
    base = rotate if e3_rotates else wait
    row = dict(day=day, community=k, own=own, neighbor=neighbor, e3_rotates=int(e3_rotates))
    row.update({f"base_{name}": value for name, value in base.items()})
    row.update({f"effect_{name}": rotate[name] - wait[name] for name in rotate})
    hz_rotate = day_hazard(adjacency, rotate_arm[0][day], rotate_arm[3][day], members)
    hz_wait = day_hazard(adjacency, wait_arm[0][day], wait_arm[3][day], members)
    row["effect_k_newinf_dayd"] = hz_rotate[0] - hz_wait[0]
    row["effect_others_newinf_dayd"] = hz_rotate[1] - hz_wait[1]
    row["effect_group_payoff_14"] = float(rotate_arm[1][day:day + WINDOW].sum() - wait_arm[1][day:day + WINDOW].sum())
    return row


def run_job(phase, setting, lam, world, runs=RUNS, out_dir=OUT_DIR):
    from reinforcement_learning.run_community_rules import world_and_seeds

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell = cell_name(setting, lam)
    path = out_dir / f"{phase}_{cell}_w{world:02d}.csv"
    if path.exists():
        print(f"{path.name} exists; skipping.")
        return
    detect_prob, detect_delay, m, c = CELLS[(setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, runs)
    adjacency = adjacency_matrix(world_data[0])
    saved = {int(r["run"]): r for r in csv.DictReader(open(saved_validation_path(setting, lam, world)))
             if r["policy"] == e3_policy(m, c)}
    states_file = None
    if phase == "effects":
        states_file = [(int(r["run"]), int(r["day"]), int(r["community"]))
                       for r in csv.DictReader(open(out_dir / f"states_{cell}_w{world:02d}.csv"))]
    head = dict(setting=setting, intro_rate=lam, m=m, c=c, world=world)
    rows, n_candidates, intervene_checked = [], 0, False
    for run, seed in enumerate(seeds):
        base_trajectory, base = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay)
        own = np.array(base.own)
        base_decisions = np.array(base.decisions)
        group, share = float(base_trajectory[1].sum()), float(base_decisions.mean())
        if not (abs(group - float(saved[run]["group_payoff"])) < 1e-6
                and abs(share - float(saved[run]["rotating_share"])) < 1e-9):
            raise SystemExit(f"GATE FAIL {path.name} run {run}: base {group:.4f} / {share:.6f} vs saved "
                             f"{saved[run]['group_payoff']} / {saved[run]['rotating_share']}")
        candidate = (own == 1) | (own == 2)
        n_candidates += int(candidate[:DAYS - WINDOW + 1].sum())
        states = select_states(own, base.neighbor, base.decisions, selection_uniforms(seed, own.shape))
        if phase == "states":
            rows += [dict(head, run=run, day=d, community=k, own=o, neighbor=n, e3_rotates=int(r),
                          base_group_payoff=group, base_rotating_share=share) for d, k, o, n, r in states]
            continue
        for state in states:
            row = effect_row(world_data, seed, lam, m, c, detect_prob, detect_delay, base_trajectory, base_decisions,
                             adjacency, state)
            if not intervene_checked:
                # Gate: the effect columns are e3_wait.intervene's, Le Minh's function, on the first state of the job.
                ref = intervene(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay, base_trajectory,
                                adjacency, state)
                if any(abs(row[key] - ref[key]) > 1e-9 for key in ref if key.startswith(("effect_", "base_"))):
                    raise SystemExit(f"GATE FAIL {path.name} run {run} state {state[:2]}: row != intervene's row")
                intervene_checked = True
            rows.append(dict(head, run=run, **row))
    if phase == "effects" and [(r["run"], r["day"], r["community"]) for r in rows] != states_file:
        raise SystemExit(f"GATE FAIL {path.name}: the drawn states differ from the states file")
    write_rows(path, rows)
    print(f"{path.name}: {runs} runs, {len(rows)} states of {n_candidates} candidate days "
          f"(rate {len(rows) / max(n_candidates, 1):.3f}, p {P_SELECT}); base = saved E3 rows PASS"
          + ("; forced runs change only (d, k), mornings 0..d equal; first row = intervene PASS"
             if phase == "effects" else ""))


def checks():
    """Sanity checks. Expected values are worked out by hand, from identities, or from other code:
      B1 hand example (step 4's S1 matrix, 4 days x 5 communities, last_day 2, p 0.08) with u given:
           own = [[0, 1, 3, 2, 0],   u = [[0.50, 0.01, 0.01, 0.05, 0.00],   day 0
                  [2, 0, 1, 2, 0],        [0.07, 0.50, 0.09, 0.02, 0.00],   day 1
                  [1, 0, 0, 2, 4],        [0.01, 0.00, 0.00, 0.50, 0.00],   day 2
                  [1, 2, 0, 2, 0]]        [0.00, 0.00, 0.00, 0.00, 0.00]]   day 3 (after last_day)
         day 0: community 1 (O 1, u .01) and 3 (O 2, u .05) drawn; community 2 has u .01 but O 3: not a candidate;
         day 1: community 0 (O 2, u .07) and 3 (O 2, u .02) drawn; community 2 (O 1) has u .09 >= .08;
         day 2: community 0 (O 1, u .01) drawn; 3 has u .50; 1 (O 0) and 4 (O 4) are not candidates;
         day 3: nothing (after last_day).  -> [(0,1,1), (0,3,2), (1,0,2), (1,3,2), (2,0,1)] as (day, k, O).
      B2 past-only: on a real base run (setting II, lambda 0.1, world 0, run 0), for every day t, replacing the
         signal on days AFTER t by other values leaves the states drawn on days 0..t unchanged.
         Step 4's sampler (one uniform draw over all of a community's candidate days) fails the same test:
         changing the future changes its past draws (expected: in some of the trials).
      B3 rate: all-candidate signal (120 x 8, O = 1), seeds 0-99: share drawn = 0.08 +- 3 SD, SD =
         sqrt(0.08 x 0.92 / 85,600) = 0.00093 (107 days x 8 x 100); per community and per day half also near p.
      H1 day_hazard by hand: star 0-{1, 2}, person 0 susceptible and present, 1 and 2 infected: present both ->
         1 - 0.96^2 = 0.0784; person 2 at home -> 0.04; person 0 at home -> 0; members {0} -> k gets it all.
      H2 day_hazard against the model: at a real morning (II, lambda 0.1, world 0, run 0, a day with cases),
         the mean new infections over 3,000 sis_step draws (k and others) = day_hazard within 4 SE.
    """
    from network_sis.sis_experiment import sis_step
    from reinforcement_learning.run_community_rules import world_and_seeds

    own = np.array([[0, 1, 3, 2, 0], [2, 0, 1, 2, 0], [1, 0, 0, 2, 4], [1, 2, 0, 2, 0]])
    u = np.array([[0.50, 0.01, 0.01, 0.05, 0.0], [0.07, 0.50, 0.09, 0.02, 0.0], [0.01, 0.0, 0.0, 0.50, 0.0],
                  [0.0] * 5])
    got = [s[:3] for s in select_states(own, np.zeros(own.shape), np.zeros(own.shape, bool), u, 0.08, last_day=2)]
    ok1 = got == [(0, 1, 1), (0, 3, 2), (1, 0, 2), (1, 3, 2), (2, 0, 1)]
    print(f"B1 hand example: {got}")

    world, seeds = world_and_seeds("validation", 0, 1)
    m, c, p, lag = 1.0, 0.5, 0.5, 2
    trajectory, base = play(world, seeds[0], V_STEP4, 0.1, m, c, p, lag)
    own_real, neighbor_real, decisions_real = np.array(base.own), np.array(base.neighbor), np.array(base.decisions)
    u_real = selection_uniforms(seeds[0], own_real.shape)
    rng = np.random.default_rng(0)
    ok2, old_changed, trials = True, 0, 0
    for t in range(0, DAYS - WINDOW, 5):
        future = own_real.copy()
        future[t + 1:] = rng.integers(0, 4, size=future[t + 1:].shape)
        new_before = [s for s in select_states(own_real, neighbor_real, decisions_real, u_real) if s[0] <= t]
        new_after = [s for s in select_states(future, neighbor_real, decisions_real, u_real) if s[0] <= t]
        ok2 &= new_before == new_after
        old_before = [s for s in sample_states(own_real, neighbor_real, decisions_real, seeds[0]) if s[0] <= t]
        old_after = [s for s in sample_states(future, neighbor_real, decisions_real, seeds[0]) if s[0] <= t]
        old_changed += old_before != old_after
        trials += 1
    print(f"B2 past-only over {trials} cut days: new sampler unchanged in all: {ok2}; step 4's sampler changed its "
          f"past draws in {old_changed} of {trials} (it reads the future)")
    ok2 &= old_changed > 0

    full = np.ones((DAYS, 8), dtype=int)
    drawn = np.zeros((DAYS - WINDOW + 1, 8))
    for seed in range(100):
        for d, k, *_ in select_states(full, np.zeros(full.shape), np.zeros(full.shape, bool),
                                      selection_uniforms(seed, full.shape)):
            drawn[d, k] += 1
    share = drawn.sum() / (100 * drawn.size)
    first_half = drawn[:53].sum() / (100 * drawn[:53].size)
    ok3 = abs(share - 0.08) < 3 * 0.00093 and abs(first_half - 0.08) < 3 * np.sqrt(0.08 * 0.92 / (100 * 53 * 8))
    print(f"B3 rate {share:.4f} (expected 0.08 +- 0.0028), days 0-52 {first_half:.4f}")

    star = nx.star_graph(2)
    a = adjacency_matrix(star)
    sick = np.array([False, True, True])
    k0 = np.array([True, False, False])
    hz = [day_hazard(a, sick, acts, k0) for acts in ("AAA", "AAH", "HAA")]
    ok4 = (abs(hz[0][0] - 0.0784) < 1e-12 and abs(hz[1][0] - 0.04) < 1e-12 and hz[2] == (0.0, 0.0)
           and hz[0][1] == 0.0)
    print(f"H1 hand example: {hz} (expected k 0.0784, 0.04, 0; others 0)")

    states_real, acts_real = trajectory[0], trajectory[3]
    adjacency = adjacency_matrix(world[0])
    communities = np.asarray(world[1])
    day = next(d for d in range(DAYS) if states_real[d].sum() >= 8)
    k = int(np.bincount(communities[states_real[day].astype(bool)], minlength=8).argmax())
    members = communities == k
    expect = day_hazard(adjacency, states_real[day], acts_real[day], members)
    present = np.array([x == "A" for x in acts_real[day]])
    morning = states_real[day].astype(bool)
    draws = np.array([[(nxt & ~morning)[members].sum(), (nxt & ~morning)[~members].sum()]
                      for nxt in (sis_step(world[0], morning, present, BETA, 0.1, np.random.default_rng(s))
                                  for s in range(3000))], dtype=float)
    mean, se = draws.mean(axis=0), draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
    ok5 = all(abs(mean[i] - expect[i]) < 4 * se[i] + 1e-12 for i in range(2))
    print(f"H2 day {day}, community {k} ({int(morning.sum())} infected): sis_step mean k {mean[0]:.4f} +- {se[0]:.4f}, "
          f"others {mean[1]:.4f} +- {se[1]:.4f}; day_hazard k {expect[0]:.4f}, others {expect[1]:.4f}")
    for label, ok in (("B1 hand example", ok1), ("B2 past-only (and step 4's sampler is not)", ok2),
                      ("B3 rate = p", ok3), ("H1 day_hazard by hand", ok4), ("H2 day_hazard = sis_step mean", ok5)):
        print("PASS" if ok else "FAIL", label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4 standard method: past-only sampling (DECISIONS).")
    parser.add_argument("phase", choices=["checks", "states", "cuts", "effects"])
    parser.add_argument("--setting", choices=["I", "II"])
    parser.add_argument("--lam", type=float, choices=[0.0, 0.1])
    parser.add_argument("--world", type=int, choices=range(WORLDS))
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    if args.phase == "checks":
        checks()
    elif args.phase == "cuts":
        cut_points(Path(args.out_dir))
    else:
        if args.setting is None or args.lam is None or args.world is None:
            parser.error("states / effects need --setting, --lam and --world")
        run_job(args.phase, args.setting, args.lam, args.world, args.runs, args.out_dir)
