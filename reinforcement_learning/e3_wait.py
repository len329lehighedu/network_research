"""Round 13, step 4: why E3 waits - what one rotation day is worth at low and at high neighbor pressure.

The professor asked (Round 13, request 4) for a short figure or table that
explains why E3 waits, "for example, show how much one rotation lowers the
community's later infections at low and at high neighbor pressure".
E3 rotates a community when its own cases reach a bar that RISES with neighbor
cases, O >= m + c * N, so a community with 1-2 cases waits when the virus is
all around it. The hypothesis (Report 12, untested): a rotation stamps out a
LOCAL outbreak for good, but when neighbors are infected the community is
re-seeded soon, so the same cost (contacts lost, Followers' trust spent) buys
little.

Design (DECISIONS D13-7; details in STATE, step 4): paired runs with common
random numbers. A base run plays the cell's E3 pick in every community. At a
sampled (day d, community k) whose planner signal shows O = 1 or 2, a second
run of the SAME seed forces community k's decision on day d to the other
action; every other decision follows E3, so after day d the rule reacts to the
new path as it would. Effect = (run where k rotates on day d) - (run where it
does not), on k's later infections, the other communities' infections, the
group payoff, k's Followers and k's contacts, binned by N.

This file is built one function at a time (CLAUDE.md). Step 4a: ToggleOne, the
rule that plays E3 except at one forced (day, community), and play(), one run.
Step 4b: sample_states, the (day, community) states of one base run. Step 4c:
arm_outcomes, one run's outcomes around a state, and intervene, the effect
rotate minus not rotate at one state. Step 4d: the batch (plumbing, written by
Claude): run_job ('states' = base runs, sampled states, gate against the saved
E3 rows; 'effects' = one intervene row per sampled state), cut_points (the N
terciles, fixed from the states files before any effects job) and check_picks.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e3_wait.py [toggle sampling outcomes picks]
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e3_wait.py states --setting II --lam 0.1 --world 0
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e3_wait.py cuts
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/e3_wait.py effects --setting II --lam 0.1 --world 0
The batch is run_chain_e3_why.sh in OUT_DIR (states for every job, then cuts, then effects).
"""

import argparse
import csv
import os
from pathlib import Path

import networkx as nx
import numpy as np

from reinforcement_learning.community_rl import community_policy_trajectory
from reinforcement_learning.community_ppo import DAYS
from reinforcement_learning.rl_recommender import CommunityRotationRule

FLIP_PROB = 0.01


class ToggleOne:
    """E3 (rotate iff O >= m + c * N) in every community, except one forced (day, community) decision.

    force = None plays plain E3: the base run. force = (day, k, action), action
    True / False: on that day community k rotates iff action, whatever E3 says;
    every other (day, community) follows E3. Because the run is rebuilt from the
    same seed, the forced run and the base run share every random draw, so their
    difference is the effect of that one decision (and of E3's later reactions to it).

    Records every morning's planner signal (own O, neighbor N) and the decisions
    actually played, so the base run tells which (day, community) states can be
    sampled and the forced run shows that only the forced entry was overridden.
    The attributes tell run_rl_trajectory to pass N and T (needs_signal) and no
    exposure, as for CommunityRotationRule("own_raised").
    """
    needs_signal, needs_exposure = True, False

    def __init__(self, m, c, force=None):
        self.rule = CommunityRotationRule("own_raised", (m, c))
        self.force = force
        self.own, self.neighbor, self.decisions = [], [], []

    def __call__(self, day, community_counts, community_follow, exposure=None, neighbor=None, trend=None):
        # E3's own decision first (the rule class records it in self.rule.decisions);
        # copy it, so overriding one entry below cannot change what the rule recorded.
        rotate = self.rule(day, community_counts, community_follow, neighbor=neighbor, trend=trend).copy()
        if self.force is not None:
            force_day, k, action = self.force
            # Fill `...`: on the forced day ONLY, set community k's entry of
            # `rotate` to `action` (one if on the day, one assignment). Every
            # other day, and every other community on that day, keeps E3's decision.
            if day == force_day:
                rotate[k] = action 
        self.own.append(np.asarray(community_counts).copy())
        self.neighbor.append(np.asarray(neighbor, dtype=float).copy())
        self.decisions.append(rotate.copy())
        return rotate


def play(world, seed, v, intro_rate, m, c, detect_prob, detect_delay, force=None):
    """One 120-day V3 run of ToggleOne with the streams of the saved rule rows; returns (trajectory, policy).

    trajectory = (states, payoffs, recommendations, actions, strategies) of
    community_policy_trajectory: states[t] is the infected state at the START of
    day t (states[0] = the initial cases, so DAYS + 1 rows), payoffs[t] the
    payoffs earned on day t (DAYS rows), strategies[t] the types at the start of
    day t (1 = Follower). A decision on day d can first change states[d + 1].
    """
    policy = ToggleOne(m, c, force)
    trajectory = community_policy_trajectory(world, DAYS, seed, v, intro_rate, FLIP_PROB, policy,
                                             detect_prob, detect_delay)
    return trajectory, policy


# The window every outcome is read over: 14 days after the decision (D13-7).
WINDOW = 14
# The stream that picks the sampled states: child 13 of the run seed. The run
# itself spawns 13 children (0-12, community_policy_trajectory); spawn(14) on a
# FRESH SeedSequence returns those same 13 first, so adding child 13 leaves
# every stream of the run unchanged (CLAUDE.md: new streams go at the end).
SAMPLE_STREAM, N_STREAMS = 13, 14


def sample_states(own, neighbor, decisions, seed, last_day=DAYS - WINDOW):
    """[(day, k, O, N, E3 rotates)]: one sampled (day, community) per community whose planner signal shows O = 1 or 2.

    own, neighbor, decisions: arrays (days, n_communities) recorded by the base
    run's ToggleOne (the planner's O and N each morning, E3's decisions).
    seed: the run seed; the draw uses its own stream SeedSequence(seed).spawn(14)[13]
    (D13-7 made concrete, point 2), so the same run always samples the same states.
    last_day: the latest day that can be sampled, DAYS - 14 = 106, so the
    14-day window states[d + 1 .. d + 14] is complete for every sampled day.

    Per community: the candidate days are its days 0..last_day with O in {1, 2};
    one of them is drawn uniformly. A community with no candidate day gets no
    intervention in this run. Communities are visited in order 0, 1, ..., and the
    stream is used once per community WITH candidates, so the draw is reproducible.
    """
    own = np.asarray(own)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(N_STREAMS)[SAMPLE_STREAM])
    # Fill `...`: candidate, bool (days, n_communities): True where the planner's
    # own count O is 1 or 2 (two comparisons joined by |).
    candidate = (own == 1) | (own == 2)
    candidate[last_day + 1:] = False          # days after last_day have no complete 14-day window
    states = []
    for k in range(own.shape[1]):
        days = np.flatnonzero(candidate[:, k])
        if days.size == 0:
            continue
        # Fill `...`: one day drawn uniformly from `days` (one call to rng).
        day = rng.choice(days)
        states.append((int(day), k, int(own[day, k]), float(neighbor[day][k]), bool(decisions[day][k])))
    return states


# Step 4c. The outcomes of one intervention, each read as (run where k rotates on
# day d) - (run where it does not), the sign used for every effect column:
# infections < 0 = infections saved, contacts < 0 = contacts lost, Followers < 0 =
# Followers spent. D13-7 made concrete, point 5.
OUTCOMES = ("k_infected_14", "k_infected_end", "others_infected_14", "others_infected_end",
            "group_payoff_rest", "k_followers_14", "k_contacts_14")


def adjacency_matrix(graph):
    """Dense 0/1 adjacency (n, n) with rows in person order 0..n-1, the order of states and acts."""
    n = graph.number_of_nodes()
    assert set(graph.nodes) == set(range(n)), "people must be labelled 0..n-1"
    return nx.to_numpy_array(graph, nodelist=range(n))


def arm_outcomes(trajectory, members, adjacency, day):
    """One run's outcomes around an intervention on community k (bool mask `members`) on `day` d.

    trajectory: play()'s first output (states, payoffs, recs, acts, strategies):
      states (DAYS + 1, n): states[t] = infected at the START of day t, so a
        decision on day d first shows in states[d + 1];
      payoffs (DAYS, n): payoffs[t] = what each person earned on day t;
      acts: DAYS strings of 'A' (attend) / 'H' (home), one letter per person;
      strategies (DAYS + 1, n): strategies[t] = types at the start of day t, 1 = Follower.
    Returns a dict over OUTCOMES:
      k_infected_14 / others_infected_14: infected person-days of k's members /
        everyone else on mornings d+1 .. d+14 (the 14 days after the decision);
      k_infected_end / others_infected_end: the same on mornings d+1 .. DAYS (to day 120);
      group_payoff_rest: everyone's payoff on days d .. DAYS-1 (days before d are
        equal in both arms, so the difference is the whole-run difference);
      k_followers_14: k's Followers at the start of day d+14;
      k_contacts_14: k's members' active contacts summed over days d .. d+13, counted
        PER PERSON as in the payoff (v per person per contact): an edge inside k
        counts twice, an edge from k to another community once.
    """
    states, payoffs, _recs, acts, strategies = trajectory
    # Fill `...`: the slice of state rows d+1 .. d+14 (14 rows). A Python slice
    # slice(a, b) keeps rows a, a+1, ..., b-1 (the end is NOT included), so
    # slice(3, 5) keeps rows 3 and 4. Use `day` and WINDOW (= 14).
    window = slice(day+1, day + WINDOW + 1)
    rest = slice(day + 1, None)                     # mornings d+1 .. DAYS, to the end of the run
    contacts = 0.0
    for t in range(day, day + WINDOW):              # days d .. d+13
        attend = np.array([letter == "A" for letter in acts[t]], dtype=float)     # a_i(t), shape (n,)
        # Fill `...`: k's active contacts on day t,
        #     sum over i in k of  a_i(t) * sum_j A_ij a_j(t),
        # where A = adjacency (n, n) and a = attend: person i counts its attending
        # neighbors only if i attends. Restrict to k's members with `members`.
        contacts += (attend * (adjacency @ attend))[members].sum()
    return dict(k_infected_14=float(states[window][:, members].sum()),
                k_infected_end=float(states[rest][:, members].sum()),
                others_infected_14=float(states[window][:, ~members].sum()),
                others_infected_end=float(states[rest][:, ~members].sum()),
                group_payoff_rest=float(payoffs[day:].sum()),
                k_followers_14=float(strategies[day + WINDOW][members].sum()),
                k_contacts_14=float(contacts))


def intervene(world, seed, v, intro_rate, m, c, detect_prob, detect_delay, base_trajectory, adjacency, state):
    """One row: the effect of k rotating on day d vs not, at one sampled state of one run.

    base_trajectory: play()'s trajectory with force None (E3 everywhere), from the same seed.
    state: one tuple of sample_states, (day d, k, O, N, E3 rotates there).
    The other arm forces k's day-d decision to the action E3 does NOT take, so one
    arm rotates and one waits, whatever E3 does (toggle design, D13-7 made concrete,
    point 1). Returns the state, the base arm's outcomes (base_<name>) and the
    effects effect_<name> = rotate arm - wait arm.
    """
    day, k, own, neighbor, e3_rotates = state
    forced_trajectory, _ = play(world, seed, v, intro_rate, m, c, detect_prob, detect_delay,
                                force=(day, k, not e3_rotates))
    members = np.asarray(world[1]) == k
    base = arm_outcomes(base_trajectory, members, adjacency, day)
    forced = arm_outcomes(forced_trajectory, members, adjacency, day)
    # Where E3 rotates, the base run is the rotate arm; where it waits, the forced run is.
    rotate_arm, wait_arm = (base, forced) if e3_rotates else (forced, base)
    row = dict(day=day, community=k, own=own, neighbor=neighbor, e3_rotates=int(e3_rotates))
    row.update({f"base_{name}": base[name] for name in OUTCOMES})
    row.update({f"effect_{name}": rotate_arm[name] - wait_arm[name] for name in OUTCOMES})
    return row


# Step 4d. The batch: 4 cells x 20 validation worlds x 25 runs (D13-7 made concrete, point 3).
V_STEP4 = 0.07125                     # 0.75 v_dom
RUNS = 25
WORLDS = 20
# (setting, lambda) -> (detect_prob, detect_delay, m, c): the setting's case signal and the cell's E3 pick on
# validation (D13-7 made concrete, point 3; check_picks recomputes the picks from the saved rows).
CELLS = {("I", 0.1): (1.0, 0, 0.5, 1.25), ("I", 0.0): (1.0, 0, 0.5, 0.75),
         ("II", 0.1): (0.5, 2, 1.0, 0.5), ("II", 0.0): (0.5, 2, 0.5, 0.75)}
E3_DIAG = Path("reinforcement_learning/data/rl_community/e3_diag")
OUT_DIR = Path("reinforcement_learning/data/rl_community/e3_why")


def cell_name(setting, lam):
    return f"v07125_lam{round(lam * 1000):04d}_set{setting}"


def e3_policy(m, c):
    """The saved rows' name of E3 (m, c): rule_e3_m1_c0.50, rule_e3_m0.5_c1.25."""
    return f"rule_e3_m{m:g}_c{c:.2f}"


def saved_validation_path(setting, lam, world):
    """Round 12's E3 validation file of this cell and world (D10 stage 1 for setting II, D10-I for setting I)."""
    tail = "setI" if setting == "I" else "p050_lag2"
    return E3_DIAG / f"e3_validation_v07125_lam{round(lam * 1000):04d}_eps010_w{world:02d}_d120_{tail}.csv"


def write_rows(path, rows):
    """Write rows to a temporary file, then rename: a stopped job leaves no half-written csv behind."""
    if not rows:
        raise SystemExit(f"{path.name}: no rows to write")
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def run_job(phase, setting, lam, world, runs=RUNS, out_dir=OUT_DIR):
    """One batch job: one cell, one validation world. Writes <phase>_<cell>_w<world>.csv; skips it if it exists.

    phase 'states': the base run of each seed (E3 everywhere), the gate (its group payoff and rotating share
      must equal Round 12's saved E3 row of the same run, else the job stops), and one row per sampled state.
    phase 'effects': the same base runs and states, and one intervene row per state (about 9 runs per seed).
    The two phases draw the same states (same seeds, same stream 13); the readings check that row for row.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{phase}_{cell_name(setting, lam)}_w{world:02d}.csv"
    if path.exists():
        print(f"{path.name} exists; skipping.")
        return
    from reinforcement_learning.run_community_rules import world_and_seeds

    detect_prob, detect_delay, m, c = CELLS[(setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, runs)
    adjacency = adjacency_matrix(world_data[0])
    saved = {int(r["run"]): r for r in csv.DictReader(open(saved_validation_path(setting, lam, world)))
             if r["policy"] == e3_policy(m, c)}
    head = dict(setting=setting, intro_rate=lam, m=m, c=c, world=world)
    rows = []
    for run, seed in enumerate(seeds):
        base_trajectory, base = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay)
        states = sample_states(base.own, base.neighbor, base.decisions, seed)
        if phase == "states":
            group, share = float(base_trajectory[1].sum()), float(np.mean(base.decisions))
            if not (abs(group - float(saved[run]["group_payoff"])) < 1e-6
                    and abs(share - float(saved[run]["rotating_share"])) < 1e-9):
                raise SystemExit(f"GATE FAIL {path.name} run {run}: base {group:.4f} / {share:.6f} vs saved "
                                 f"{saved[run]['group_payoff']} / {saved[run]['rotating_share']}")
            rows += [dict(head, run=run, day=d, community=k, own=o, neighbor=n, e3_rotates=int(r),
                          base_group_payoff=group, base_rotating_share=share) for d, k, o, n, r in states]
        else:
            rows += [dict(head, run=run, **intervene(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay,
                                                     base_trajectory, adjacency, state)) for state in states]
    write_rows(path, rows)
    print(f"{path.name}: {runs} runs, {len(rows)} states" + (", gate PASS (base = saved E3 rows)"
                                                             if phase == "states" else ""))


def cut_points(out_dir=OUT_DIR):
    """N terciles per cell from the 'states' files, written ONCE to n_cut_points.csv before any effects job.

    D13-7 made concrete, point 4: terciles of N over the sampled states of each cell (O = 1 and 2 pooled),
    from the base runs only. Bins: low N <= q1 < middle N <= q2 < high. N takes few values (detected
    neighbor cases are discrete), so ties at a cut point go to the LOWER bin and the bins need not be equal;
    the file records each bin's count. Refuses to overwrite: the cut points are fixed once.
    """
    out_dir = Path(out_dir)
    path = out_dir / "n_cut_points.csv"
    if path.exists():
        raise SystemExit(f"{path} exists: the cut points are fixed; not recomputed.")
    rows = []
    for setting, lam in CELLS:
        files = sorted(out_dir.glob(f"states_{cell_name(setting, lam)}_w*.csv"))
        states = [r for f in files for r in csv.DictReader(open(f))]
        # A file exists only once its job finished (write_rows renames at the end); a run can have no state
        # (no community shows O = 1-2 by day 106), so the runs with states are only counted.
        if len(files) != WORLDS:
            raise SystemExit(f"{cell_name(setting, lam)}: {len(files)} states files, expected {WORLDS}")
        runs = {(r["world"], r["run"]) for r in states}
        n = np.array([float(r["neighbor"]) for r in states])
        q1, q2 = np.quantile(n, [1 / 3, 2 / 3])
        rows.append(dict(cell=cell_name(setting, lam), setting=setting, intro_rate=lam, runs_with_states=len(runs),
                         n_states=n.size,
                         q1=q1, q2=q2, low=int((n <= q1).sum()), middle=int(((n > q1) & (n <= q2)).sum()),
                         high=int((n > q2).sum()), share_o1=float(np.mean([r["own"] == "1" for r in states])),
                         share_e3_waits=float(np.mean([r["e3_rotates"] == "0" for r in states]))))
        print(", ".join(f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}"
                        for key, value in rows[-1].items()))
    write_rows(path, rows)


def check_picks():
    """Gate P1: CELLS holds each cell's E3 validation pick: the rule with the highest mean group payoff over the
    15 E3 rules on Round 12's saved validation rows (20 worlds x 25 runs), recomputed here from the files."""
    ok = True
    for (setting, lam), (_p, _lag, m, c) in CELLS.items():
        total, count = {}, {}
        for world in range(WORLDS):
            for r in csv.DictReader(open(saved_validation_path(setting, lam, world))):
                if r["policy"].startswith("rule_e3_"):
                    total[r["policy"]] = total.get(r["policy"], 0.0) + float(r["group_payoff"])
                    count[r["policy"]] = count.get(r["policy"], 0) + 1
        means = {policy: total[policy] / count[policy] for policy in total}
        best = max(means, key=means.get)
        same = best == e3_policy(m, c) and len(means) == 15 and set(count.values()) == {WORLDS * RUNS}
        ok &= same
        print(f"{cell_name(setting, lam)}: pick {best} ({means[best]:.1f}; runs per rule {set(count.values())}), "
              f"CELLS {e3_policy(m, c)}")
    print("PASS" if ok else "FAIL", "P1 CELLS = the validation E3 picks")


def check_toggle():
    # Sanity check of ToggleOne. Expected values come from saved data or from
    # identities, never from running ToggleOne:
    #   C1 the base run (force None) equals the SAVED rule row of the same E3
    #      rule, run for run (group payoff, rotating share): e3_diag validation
    #      files, world 0, runs 0-2, setting II, 0.75 v_dom, lambda 0.1, E3 pick (1, 0.5);
    #   C2 forcing the action E3 takes anyway changes nothing: same decisions,
    #      so every array of the run is identical to the base run;
    #   C3 forcing the OTHER action: decisions equal the base run's except the
    #      forced entry; the infected states are identical up to and including
    #      day d (states[0..d]) - a decision on day d cannot reach earlier mornings.
    from reinforcement_learning.run_community_rules import world_and_seeds

    v, lam, m, c, p, lag = 0.07125, 0.1, 1.0, 0.5, 0.5, 2
    path = ("reinforcement_learning/data/rl_community/e3_diag/"
            "e3_validation_v07125_lam0100_eps010_w00_d120_p050_lag2.csv")
    saved = {int(r["run"]): r for r in csv.DictReader(open(path)) if r["policy"] == "rule_e3_m1_c0.50"}
    world, seeds = world_and_seeds("validation", 0, 3)
    ok1 = ok2 = ok3 = True
    for run, seed in enumerate(seeds):
        (states, payoffs, *_), base = play(world, seed, v, lam, m, c, p, lag)
        decisions = np.array(base.decisions)
        group, share = float(payoffs.sum()), float(decisions.mean())
        same1 = (abs(group - float(saved[run]["group_payoff"])) < 1e-6
                 and abs(share - float(saved[run]["rotating_share"])) < 1e-9)
        ok1 &= same1
        # A (day, community) where the signal shows O = 1 or 2, the states step 4 samples from.
        own = np.array(base.own)
        day, k = map(int, np.argwhere((own == 1) | (own == 2))[0])
        e3_action = bool(decisions[day, k])
        (states2, payoffs2, *_), same_force = play(world, seed, v, lam, m, c, p, lag, force=(day, k, e3_action))
        ok2 &= np.array_equal(states2, states) and np.array_equal(payoffs2, payoffs)
        (states3, payoffs3, *_), other = play(world, seed, v, lam, m, c, p, lag, force=(day, k, not e3_action))
        decisions3 = np.array(other.decisions)
        changed = np.argwhere(decisions3[:day + 1] != decisions[:day + 1]).tolist()
        ok3 &= changed == [[day, k]] and np.array_equal(states3[:day + 1], states[:day + 1])
        print(f"run {run}: base {group:.4f} vs saved {float(saved[run]['group_payoff']):.4f}, rotating share "
              f"{share:.6f} vs {float(saved[run]['rotating_share']):.6f}; forced (day {day}, community {k}, "
              f"O {own[day, k]}, N {base.neighbor[day][k]:.2f}): E3 says {'rotate' if e3_action else 'wait'}; "
              f"other action -> decisions differ up to day {day} at {changed}, group payoff "
              f"{payoffs3.sum() - group:+.1f}")
    for label, ok in (("C1 base run = saved E3 rule rows (3 runs)", ok1),
                      ("C2 forcing E3's own action changes nothing", ok2),
                      ("C3 the other action changes only that entry, and no morning up to day d", ok3)):
        print("PASS" if ok else "FAIL", label)


def check_sampling():
    """Sanity check of sample_states. Expected values are worked out by hand or follow from identities:
      S1 hand example (4 days, 5 communities, last_day 2):
           own = [[0, 1, 3, 2, 0],     day 0
                  [2, 0, 1, 2, 0],     day 1
                  [1, 0, 0, 2, 4],     day 2
                  [1, 2, 0, 2, 0]]     day 3 (after last_day: never sampled)
         community 0: candidates days 1, 2 -> the draw is one of them;
         community 1: day 0 only (its O 2 on day 3 is too late) -> day 0, O 1;
         community 2: day 1 only (O 3 on day 0 is not a candidate) -> day 1, O 1;
         community 3: days 0, 1, 2 -> one of them;
         community 4: only O 0 or 4 -> no candidate, skipped, so 4 states in all;
      S2 the same seed gives the same states; community 0's two candidates are each drawn about half the
         time over 4000 seeds (binomial: 0.5 +- 3 SD = +- 0.024);
      S3 streams 0-12 unchanged: spawn(14)[:13] of a fresh SeedSequence = spawn(13), child by child;
      S4 a real base run (setting II, 0.75 v_dom, lambda 0.1, E3 (1, 0.5), validation world 0, run 0):
         every sampled state has O in {1, 2}, day <= 106, at most one state per community, and its 'E3
         rotates' equals O >= 1 + 0.5 N recomputed here by hand.
    """
    from reinforcement_learning.run_community_rules import world_and_seeds

    own = np.array([[0, 1, 3, 2, 0], [2, 0, 1, 2, 0], [1, 0, 0, 2, 4], [1, 2, 0, 2, 0]])
    neighbor = np.zeros(own.shape)
    decisions = np.zeros(own.shape, dtype=bool)
    got = sample_states(own, neighbor, decisions, seed=7, last_day=2)
    by_k = {k: (day, o) for day, k, o, *_ in got}
    ok1 = (sorted(by_k) == [0, 1, 2, 3] and by_k[0][0] in (1, 2) and by_k[1] == (0, 1) and by_k[2] == (1, 1)
           and by_k[3][0] in (0, 1, 2))
    print(f"S1 hand example: {got}")
    ok2 = got == sample_states(own, neighbor, decisions, seed=7, last_day=2)
    share = np.mean([sample_states(own, neighbor, decisions, seed=s, last_day=2)[0][0] == 1 for s in range(4000)])
    ok2 &= abs(share - 0.5) < 0.024
    print(f"S2 community 0 draws day 1 in {share:.3f} of 4000 seeds (expected 0.5 +- 0.024)")
    old = np.random.SeedSequence(123).spawn(13)
    new = np.random.SeedSequence(123).spawn(N_STREAMS)[:13]
    ok3 = all(np.array_equal(a.generate_state(4), b.generate_state(4)) for a, b in zip(old, new))
    world, seeds = world_and_seeds("validation", 0, 1)
    m, c = 1.0, 0.5
    _, base = play(world, seeds[0], 0.07125, 0.1, m, c, 0.5, 2)
    states = sample_states(base.own, base.neighbor, base.decisions, seeds[0])
    ok4 = len({k for _, k, *_ in states}) == len(states) and all(
        o in (1, 2) and day <= DAYS - WINDOW and rotates == (o >= m + c * n - 1e-9)
        for day, k, o, n, rotates in states)
    print(f"S4 real base run: {len(states)} states: "
          + "; ".join(f"day {d} community {k} O {o} N {n:.2f} E3 {'rotates' if r else 'waits'}"
                      for d, k, o, n, r in states))
    for label, ok in (("S1 hand example", ok1), ("S2 reproducible and uniform", ok2),
                      ("S3 streams 0-12 unchanged", ok3), ("S4 real run: O 1-2, day <= 106, E3 recomputed", ok4)):
        print("PASS" if ok else "FAIL", label)


def check_outcomes():
    """Sanity check of arm_outcomes and intervene. Expected values worked out by hand or from other code:
      O1 hand example: 4 people on a path 0-1-2-3, community k = people 0 and 1, 18 days, d = 2.
         states[t, i] = t * (i + 1) (not 0/1, so every row gets a different weight); payoffs all 1;
         strategies all 1 except row 16 = d + 14, which is [1, 0, 1, 1]; acts 'AAAA' every day except
         day 2 = 'AHAA'.
         k_infected_14   = (1 + 2) * (3 + 4 + ... + 16) = 3 * 133 = 399   (rows 2..15 would give 357)
         k_infected_end  = 3 * (3 + ... + 18) = 3 * 168 = 504
         others          = (3 + 4) * 133 = 931 and 7 * 168 = 1176
         group_payoff_rest = 4 people * days 2..17 (16 days) = 64
         k_followers_14  = row 16 for people 0, 1 = 1 + 0 = 1
         k_contacts_14   = day 2: person 0 attends but 1 is home -> 0, person 1 home -> 0; days 3..15
                           (13 days): person 0 has 1 contact, person 1 has 2 (0 and 2) -> 3; total 39
                           (counting edges instead of person-contacts would give 2 * 13 = 26; days 3..16 = 42)
      O2 real runs, sign of the toggle: at two sampled states of validation world 0, run 0 (setting II,
         0.75 v_dom, lambda 0.1, E3 (1, 0.5)), one where E3 waits and one where it rotates, intervene's
         effects = arm_outcomes(forced to rotate) - arm_outcomes(forced to wait), both arms played here.
      O3 identities with other code on those states:
         effect k_infected_end + others_infected_end = the difference in summarize_trajectory's
           infected_person_days (rows before d + 1 are equal in both arms);
         effect group_payoff_rest = the difference in the group payoff over all 120 days;
         base k_contacts_14 summed over the 8 communities = 2 * the active edges of days d..d+13
           (network_game.active_contacts, which counts each edge once).
    """
    from multiday_game import summarize_trajectory
    from network_game import active_contacts
    from reinforcement_learning.run_community_rules import world_and_seeds

    days, d = 18, 2
    states = np.arange(days + 1)[:, None] * np.arange(1, 5)[None, :]
    payoffs = np.ones((days, 4))
    strategies = np.ones((days + 1, 4))
    strategies[d + WINDOW] = [1, 0, 1, 1]
    acts = ["AAAA"] * days
    acts[d] = "AHAA"
    toy = arm_outcomes((states, payoffs, None, acts, strategies), np.array([True, True, False, False]),
                       adjacency_matrix(nx.path_graph(4)), d)
    expected = dict(k_infected_14=399, k_infected_end=504, others_infected_14=931, others_infected_end=1176,
                    group_payoff_rest=64, k_followers_14=1, k_contacts_14=39)
    ok1 = toy == expected
    print(f"O1 hand example: {toy}")
    print(f"   expected:       {expected}")

    v, lam, m, c, p, lag = 0.07125, 0.1, 1.0, 0.5, 0.5, 2
    world, seeds = world_and_seeds("validation", 0, 1)
    graph, communities = world[0], np.asarray(world[1])
    adjacency = adjacency_matrix(graph)
    base_trajectory, base = play(world, seeds[0], v, lam, m, c, p, lag)
    states_list = sample_states(base.own, base.neighbor, base.decisions, seeds[0])
    picks = [next(s for s in states_list if not s[4]), next(s for s in states_list if s[4])]
    ok2 = ok3 = True
    for state in picks:
        day, k = state[0], state[1]
        row = intervene(world, seeds[0], v, lam, m, c, p, lag, base_trajectory, adjacency, state)
        members = communities == k
        arms = {action: play(world, seeds[0], v, lam, m, c, p, lag, force=(day, k, action))[0]
                for action in (True, False)}
        direct = {name: arm_outcomes(arms[True], members, adjacency, day)[name]
                  - arm_outcomes(arms[False], members, adjacency, day)[name] for name in OUTCOMES}
        ok2 &= all(abs(row[f"effect_{name}"] - direct[name]) < 1e-9 for name in OUTCOMES)
        summary = {action: summarize_trajectory(graph, arms[action][0], arms[action][1], arms[action][3])
                   for action in (True, False)}
        d_infected = summary[True]["infected_person_days"] - summary[False]["infected_person_days"]
        d_group = float(arms[True][1].sum() - arms[False][1].sum())
        all_contacts = sum(arm_outcomes(base_trajectory, communities == j, adjacency, day)["k_contacts_14"]
                           for j in range(8))
        edges = sum(active_contacts(graph, base_trajectory[3][t]) for t in range(day, day + WINDOW))
        ok3 &= (abs(row["effect_k_infected_end"] + row["effect_others_infected_end"] - d_infected) < 1e-9
                and abs(row["effect_group_payoff_rest"] - d_group) < 1e-6 and all_contacts == 2 * edges)
        print(f"O2/O3 day {day} community {k} O {state[2]} N {state[3]:.2f} E3 "
              f"{'rotates' if state[4] else 'waits'}: effects (rotate - wait) "
              + ", ".join(f"{name} {row[f'effect_{name}']:+.1f}" for name in OUTCOMES)
              + f"; infected person-days {d_infected:+d}, group {d_group:+.1f}, contacts {all_contacts:.0f} = 2 x {edges}")
    for label, ok in (("O1 hand example", ok1), ("O2 effect = rotate arm - wait arm, both E3 cases", ok2),
                      ("O3 identities with summarize_trajectory and active_contacts", ok3)):
        print("PASS" if ok else "FAIL", label)


if __name__ == "__main__":
    import sys
    checks = dict(toggle=check_toggle, sampling=check_sampling, outcomes=check_outcomes, picks=check_picks)
    if sys.argv[1:2] in (["states"], ["effects"], ["cuts"]):
        parser = argparse.ArgumentParser(description="Step 4 batch jobs (D13-7).")
        parser.add_argument("phase", choices=["states", "effects", "cuts"])
        parser.add_argument("--setting", choices=["I", "II"])
        parser.add_argument("--lam", type=float, choices=[0.0, 0.1])
        parser.add_argument("--world", type=int, choices=range(WORLDS))
        parser.add_argument("--runs", type=int, default=RUNS)
        parser.add_argument("--out-dir", default=str(OUT_DIR))
        args = parser.parse_args()
        if args.phase == "cuts":
            cut_points(args.out_dir)
        else:
            if args.setting is None or args.lam is None or args.world is None:
                parser.error("states / effects need --setting, --lam and --world")
            run_job(args.phase, args.setting, args.lam, args.world, args.runs, args.out_dir)
    else:
        # Pass check names to run only some of them, e.g. `e3_wait.py outcomes`; none = every check.
        for name in sys.argv[1:] or checks:
            checks[name]()
