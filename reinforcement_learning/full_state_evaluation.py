"""Exact value of a (day, prevalence) lottery table on the full infected-set state.

Wayne's question (reply to Report 6): lookahead CE optimizes over the same
obedient set as daily CE, so why are 3 of 4 simulated lookahead means below
daily CE? Lookahead is optimal only inside its belief model, where the state
is the COUNT k of infected people and each person is infected independently
with probability k / N. The simulator's state is WHO is infected: an infected
set S, one of 2^10 = 1024 sets on the 10-person network. Two sets with the same
count (e.g. {4} on the bridge and {0} inside a clique) spread differently.

Here we evaluate any lottery table table[t][k] (the recommender sees only the
day and the count, as in the benchmark) by backward induction on S itself,
with the simulator's own SIS rule (sis_step) and payoff rule
(realized_daily_payoffs). That gives the exact expected payoff of daily CE and
lookahead CE from a given start set, with no Monte Carlo noise, so the
simulated gaps can be split into "model mismatch" and "sampling noise".

Run from the repository root (game/ must be on the path for its imports):
    PYTHONPATH=.:game .venv/bin/python reinforcement_learning/full_state_evaluation.py
"""

import numpy as np

from multiday_game import make_two_community_graph
from network_game import active_contacts, all_action_profiles


def full_state_infection_probabilities(graph, infected, profile, beta, gamma):
    """Return each person's probability of being infected at the end of today.

    Unlike next_day_infection_probabilities in lookahead_ce.py, which assumes
    each person is infected with probability pi, here we know exactly who is
    infected now (`infected`, a bool array). Given that set and today's
    attendance `profile` (a string of A/H), people's end-of-day states are
    independent, because sis_step uses one independent draw per person and
    reads only start-of-day states. So the whole next-day distribution is
    described by one probability per person.
    """
    probabilities = np.zeros(graph.number_of_nodes())

    for person in graph.nodes:
        if infected[person]:
            # Infected now: sis_step lets them recover with probability gamma,
            # whether they attend or stay home. The chance they are STILL
            # infected at the end of the day is the complement.
            # Fill `...`: a number built from gamma only.
            probabilities[person] = float(1-gamma)
        elif profile[person] == "A":
            # Susceptible and attending: each attending infected neighbor
            # transmits independently with probability beta. Count those
            # neighbors first (both conditions must hold for a neighbor).
            infectious_neighbors = sum(
                infected[neighbor] and profile[neighbor] == "A"
                for neighbor in graph.neighbors(person)
            )
            # Infected unless EVERY one of those neighbors fails to transmit.
            # Each fails with probability 1 - beta; the same formula is in
            # sis_step (network_sis/sis_experiment.py).
            # Fill `...`: use beta and infectious_neighbors.
            probabilities[person] = 1 - (1-beta)**infectious_neighbors
        # Susceptible and at home: cannot be infected, so the entry stays 0.

    return probabilities


def infected_to_index(infected):
    """Encode an infected set as an integer: bit i is 1 when person i is infected."""
    return int(sum(1 << person for person, is_infected in enumerate(infected) if is_infected))


def index_to_infected(index, n_people):
    """Decode the integer from infected_to_index back into a bool array."""
    return np.array([(index >> person) & 1 == 1 for person in range(n_people)])


def next_state_distribution(probabilities):
    """Return P(S' = s) for all 2^N infected sets s, indexed as in infected_to_index.

    `probabilities` comes from full_state_infection_probabilities: person i is
    infected at the end of today with probability p_i, independently of the
    others. So P(S' = s) is a product over people of p_i (if i is in s) or
    1 - p_i (if not). This is the full-state analogue of
    next_count_distribution in lookahead_ce.py, which only tracks the count.

    Build it one person at a time, in order 0, 1, ..., N-1. Before adding
    person i, `distribution` has 2^i entries: the probabilities of every
    pattern of people 0..i-1. Person i is bit i, the highest bit so far, so
    the new array of length 2^(i+1) is
        first half  (bit i = 0): old patterns, person i NOT infected,
        second half (bit i = 1): old patterns, person i infected.
    """
    distribution = np.ones(1)  # with nobody added yet, the empty pattern is certain

    for p in probabilities:
        # Fill `...` (two terms inside the brackets): the first half weights the
        # old patterns by the chance person i escapes, the second half by the
        # chance person i is infected. Same weights as the two updates in
        # next_count_distribution, but here the halves are concatenated
        # instead of shifted.
        distribution = np.concatenate([(1-p) * distribution, p * distribution])

    return distribution


def evaluate_table_full_state(graph, table, beta, gamma, L_day, c, v):
    """Exact expected payoff and infected person-days of a lottery table, full-state model.

    table[t][k] is a probability vector over all_action_profiles(graph): the
    lottery the recommender uses on day t when k people are infected (it sees
    only the count, as in the benchmark). Everyone obeys: under V1 the
    benchmark runs of daily CE and lookahead CE both have follow rate 1.000,
    because their obedience constraints leave no profitable deviation.

    Returns (values, infected_days), each of shape (days + 1, 2^N):
        values[t, s]        expected group payoff from day t to the end, when
                            the infected set at the start of day t is s,
        infected_days[t, s] expected end-of-day infected person-days, counted
                            as summarize_trajectory does.
    Row `days` is 0: nothing happens after the last day.

    Bellman equation, with q = table[t][|s|] and P(s' | s, p) from
    next_state_distribution:
        V_t(s) = sum_p q_p [ today(s, p) + sum_s' P(s' | s, p) V_{t+1}(s') ]
        today(s, p) = -L_day * E[|S'|] + 2 v * active_edges(p) - c * #H(p)
    today matches realized_daily_payoffs: L_day for each person infected at
    the end of the day, v per attending neighbor for each attending person
    (so 2v per active edge), and c for each person at home.
    """
    n_people = graph.number_of_nodes()
    n_states = 2 ** n_people
    days = len(table)
    profiles = all_action_profiles(graph)
    # Contact benefit and home cost of each profile; they do not depend on s.
    contact_part = np.array([2 * v * active_contacts(graph, p) - c * p.count("H") for p in profiles])
    infected_sets = [index_to_infected(s, n_people) for s in range(n_states)]

    values = np.zeros((days + 1, n_states))
    infected_days = np.zeros((days + 1, n_states))

    # Go backward: day t needs day t + 1 to be finished first.
    for t in range(days - 1, -1, -1):
        for s, infected in enumerate(infected_sets):
            q = np.asarray(table[t][int(infected.sum())], dtype=float)
            # Only profiles the lottery can actually draw contribute.
            for index in np.flatnonzero(q):
                probabilities = full_state_infection_probabilities(graph, infected, profiles[index], beta, gamma)
                next_distribution = next_state_distribution(probabilities)
                # E[|S'|], the expected number infected at the end of today,
                # is the sum of the per-person probabilities.
                expected_infected = probabilities.sum()
                today = -L_day * expected_infected + contact_part[index]

                # Fill `...`: the expected value of tomorrow, i.e. the average
                # of row t + 1 over next_distribution (one dot product).
                values[t, s] += q[index] * (today + next_distribution @ values[t+1])
                # Fill `...`: today's expected infected people plus the
                # expected infected person-days from tomorrow on (same
                # pattern as the line above, with infected_days).
                infected_days[t, s] += q[index] * (expected_infected +  next_distribution @ infected_days[t+1])

    return values, infected_days


def evaluate_stationary_row_full_state(graph, row, days, beta, gamma, L_day, c, v):
    """Exact full-state value of a lottery row used on EVERY day (e.g. an RL table).

    Round 8, step 2 (Wayne): RL beats daily CE by 1.50 from node 4 at v = 0.14,
    more than the 0.20 lookahead gap. The RL lotteries put weight on all 1024
    profiles, so evaluate_table_full_state (a Python loop over profiles for
    each of the 1024 sets) would take hours. Two facts make it fast:
      - the RL row is the same every day (run_rl_benchmark uses [row] * days),
        so under the row the infected set is a Markov chain with ONE
        transition matrix T[s, s'] = sum_p q_p P(s' | s, p), q = row[|s|];
      - for one set s, the next-state distributions of all profiles can be
        built at once, as a (profiles, 2^N) array.
    Then the Bellman equation of evaluate_table_full_state becomes matrix
    algebra:
        V_t = r + T V_{t+1},   r[s] = sum_p q_p today(s, p),
    with today(s, p) = -L_day * E[|S'|] + 2 v * active_edges(p) - c * #H(p),
    exactly as in evaluate_table_full_state (and realized_daily_payoffs).

    row: list of N + 1 probability vectors over all_action_profiles(graph),
         row[k] is the lottery when k people are infected.
    Returns (values, infected_days), each (days + 1, 2^N), same meaning as
    evaluate_table_full_state.
    """
    import networkx as nx

    n_people = graph.number_of_nodes()
    n_states = 2 ** n_people
    profiles = all_action_profiles(graph)
    # attend[p, i] is True when person i attends in profile p.
    attend = np.array([[a == "A" for a in p] for p in profiles])
    adjacency = nx.to_numpy_array(graph, nodelist=range(n_people))
    contact_part = np.array([2 * v * active_contacts(graph, p) - c * p.count("H") for p in profiles])

    transition = np.zeros((n_states, n_states))
    reward = np.zeros(n_states)
    expected_infected = np.zeros(n_states)

    for s in range(n_states):
        infected = index_to_infected(s, n_people)
        q = np.asarray(row[int(infected.sum())], dtype=float)

        # Per-person end-of-day infection probabilities for every profile at
        # once; the same three cases as full_state_infection_probabilities.
        # counts[p, i] = number of infected AND attending neighbors of i.
        counts = (attend & infected) @ adjacency
        probabilities = np.where(infected, 1 - gamma,
                                 np.where(attend, 1 - (1 - beta) ** counts, 0.0))

        # Next-state distribution of every profile, built person by person as
        # in next_state_distribution, but with one row per profile.
        distribution = np.ones((len(profiles), 1))
        for person in range(n_people):
            p = probabilities[:, person:person + 1]
            distribution = np.concatenate([(1 - p) * distribution, p * distribution], axis=1)

        # Fill `...`: row s of T. The lottery draws profile p with probability
        # q[p], and given p tomorrow's set is distributed as distribution[p],
        # so T[s, :] is the q-weighted average of the rows (one product).
        transition[s] = q @ distribution
        # E[|S'|] under the lottery: average each profile's sum of
        # probabilities (E[|S'| given p]) with the weights q.
        expected_infected[s] = q @ probabilities.sum(axis=1)
        reward[s] = -L_day * expected_infected[s] + q @ contact_part

    values = np.zeros((days + 1, n_states))
    infected_days = np.zeros((days + 1, n_states))
    for t in range(days - 1, -1, -1):
        # Fill `...`: V_t = r + T V_{t+1} (the docstring's Bellman equation,
        # with row t + 1 of values as V_{t+1}).
        values[t] = reward + transition @ values[t+1]
        infected_days[t] = expected_infected + transition @ infected_days[t + 1]

    return values, infected_days


def full_state_policy_gap(graph, beta, gamma, L_day, c, v, start_sets):
    """Exact daily CE and lookahead CE values from each start set, and their gap.

    Both tables are the ones the Report 6 step 2 benchmark ran:
      - daily CE: the one-day CE at pi = k / N, the same table every day,
      - lookahead CE ("lookahead_exact"): backward induction on the
        exact-count belief, i.e. the state is the count k only.
    Each table is then evaluated twice:
      - in its own count model (evaluate_lottery_table from
        screen_lookahead_gap.py), where lookahead is optimal by construction,
        so the in-model gap is >= 0;
      - on the full infected-set state (evaluate_table_full_state), which is
        what the simulator actually runs.
    A negative full-state gap would mean lookahead's count model misleads it
    on this network; it is then a real effect, not sampling noise.

    start_sets: list of (name, bool array) pairs, e.g. [("4", ...), ("0", ...)].
    """
    from reinforcement_learning.lookahead_ce import (
        belief_backward_induction, daily_ce_lottery_table, exact_count_transition)
    from reinforcement_learning.screen_lookahead_gap import evaluate_lottery_table

    days = 14
    transition = exact_count_transition(graph, beta, gamma)
    daily = daily_ce_lottery_table(graph, days, beta, L_day, gamma, c, v)
    # Fill `...`: the lookahead table. belief_backward_induction returns
    # (values, lotteries); we need the second item, and it must use the
    # exact-count belief, so pass `transition=transition` (as screen_point
    # in screen_lookahead_gap.py does).
    _, lookahead = belief_backward_induction(graph, days, beta, L_day, gamma, c, v, transition=transition)

    # In-model values: state = count, start from k = 1 (one infected person).
    daily_model, _ = evaluate_lottery_table(graph, daily, transition, L_day, c, v)
    look_model, _ = evaluate_lottery_table(graph, lookahead, transition, L_day, c, v)
    in_model_gap = look_model[0, 1] - daily_model[0, 1]

    # Full-state values: state = who is infected.
    daily_full, daily_infected = evaluate_table_full_state(graph, daily, beta, gamma, L_day, c, v)
    look_full, look_infected = evaluate_table_full_state(graph, lookahead, beta, gamma, L_day, c, v)

    rows = []
    for name, start in start_sets:
        s = infected_to_index(start)
        rows.append({
            "start": name,
            "v": v,
            "in_model_gap": float(in_model_gap),
            "daily_payoff": float(daily_full[0, s]),
            "lookahead_payoff": float(look_full[0, s]),
            # Fill `...`: lookahead minus daily CE, from the start set s (same
            # sign convention as "lookahead_exact - daily_ce" in the logs).
            "full_state_gap": float(look_full[0,s] - daily_full[0,s]),
            "daily_infected_days": float(daily_infected[0, s]),
            "lookahead_infected_days": float(look_infected[0, s]),
        })
    return rows


def rl_exact_gap(graph, beta, gamma, L_day, c, v, rl_rows, start_sets, days=14):
    """Exact RL - daily CE gaps, in the count model and on the full state.

    Round 8, step 2 (Wayne): RL beat daily CE by 1.50 from node 4 at v = 0.14,
    above the 0.20 lookahead gap. Lookahead CE is optimal only inside the
    count model (state = k, start k = 1 for both start sets), so it bounds
    every recommender that is obedient under the count belief there, but NOT
    from one particular start set on the full state. This function puts the
    three numbers side by side, all exact (no Monte Carlo noise):
      - in_model_gap:            RL - daily CE in the count model,
      - lookahead_in_model_gap:  lookahead - daily CE in the count model
                                 (the bound: in_model_gap should be <= it),
      - full_state_gap:          RL - daily CE on the full state, per start.
    The lookahead's full-state gap is already saved in full_state_gap.csv
    (its table changes by day, so the stationary evaluator does not apply).

    rl_rows: dict name -> row (list of N + 1 lotteries), e.g. the saved
             rl_mu0 / rl_mu001 arrays from rl_scenarios_v1_v*_r1000.npz.
    start_sets: list of (name, bool array) pairs, as in full_state_policy_gap.
    """
    from reinforcement_learning.lookahead_ce import (
        belief_backward_induction, daily_ce_lottery_table, exact_count_transition)
    from reinforcement_learning.screen_lookahead_gap import evaluate_lottery_table

    transition = exact_count_transition(graph, beta, gamma)
    daily = daily_ce_lottery_table(graph, days, beta, L_day, gamma, c, v)
    _, lookahead = belief_backward_induction(graph, days, beta, L_day, gamma, c, v, transition=transition)

    # Count-model values, indexed [day, k]; both start sets are k = 1 here.
    daily_model, _ = evaluate_lottery_table(graph, daily, transition, L_day, c, v)
    look_model, _ = evaluate_lottery_table(graph, lookahead, transition, L_day, c, v)
    # Full-state values of daily CE, indexed [day, infected set]. Daily CE
    # uses the same row every day, so the fast stationary evaluator applies.
    daily_full, _ = evaluate_stationary_row_full_state(graph, daily[0], days, beta, gamma, L_day, c, v)

    rows = []
    for name, row in rl_rows.items():
        row = [np.asarray(lottery, dtype=float) for lottery in row]
        # RL plays the same row on every day, as in run_rl_benchmark.py.
        rl_model, _ = evaluate_lottery_table(graph, [row] * days, transition, L_day, c, v)
        rl_full, _ = evaluate_stationary_row_full_state(graph, row, days, beta, gamma, L_day, c, v)
        for start_name, start in start_sets:
            s = infected_to_index(start)
            rows.append({
                "policy": name,
                "start": start_name,
                "v": v,
                # Fill `...`: RL minus daily CE in the count model, on day 0
                # with one infected person (row 0, column k = 1 of the two
                # count-model arrays above).
                "in_model_gap": float(rl_model[0,1] - daily_model[0,1]),
                "lookahead_in_model_gap": float(look_model[0, 1] - daily_model[0, 1]),
                # Fill `...`: RL minus daily CE on the full state, on day 0
                # from this start set (column s of the two full-state arrays).
                "full_state_gap": float(rl_full[0,s] - daily_full[0,s]),
                "rl_full_payoff": float(rl_full[0, s]),
                "daily_full_payoff": float(daily_full[0, s]),
            })
    return rows


def new_infection_cost_by_day(values, L_day, gamma):
    """Price of one NEW infection created on day t, model vs the daily CE's price.

    Report 6 compared V_t(1) - V_t(2) with the daily CE's price L_day / gamma.
    Wayne pointed out these are different objects:
      - V_t(1) - V_t(2) is the cost of a person who is ALREADY infected at the
        start of day t (it includes today's recovery chance, and on the last
        day it is L_day (1 - gamma) = 8 plus transmission, hence 8.6).
      - The daily CE prices a person infected TODAY: they are counted infected
        at the end of day t (cost L_day today, as in realized_daily_payoffs)
        and enter tomorrow's state, so the model's price is
            L_day + V_{t+1}(1) - V_{t+1}(2).
    The finite-horizon version of the daily CE's isolated price (no onward
    transmission, recovery gamma per day, H = days - t days left including
    today) is the geometric sum
            L_day * (1 + (1 - gamma) + ... + (1 - gamma)^(H - 1))
          = L_day * (1 - (1 - gamma)^H) / gamma,
    which tends to L_day / gamma = 50 when H is large.

    values: (days + 1, N + 1) count-model values, e.g. the saved exact_values.
    Returns a list of dicts, one per day t = 0..days-1.
    """
    days = values.shape[0] - 1
    rows = []
    for t in range(days):
        days_left = days - t
        rows.append({
            "t": t,
            "already_infected": float(values[t, 1] - values[t, 2]),
            # Fill `...`: today's cost of the new case plus the change in
            # tomorrow's value when the count goes from 1 to 2 (row t + 1).
            "new_infection": float(L_day + values[t+1,1] - values[t+1,2]),
            # Fill `...`: the geometric sum above, with days_left in place of H.
            "isolated_finite_horizon": float(L_day * (1 - (1 - gamma) ** days_left) / gamma),
        })
    return rows


if __name__ == "__main__":
    from network_sis.sis_experiment import sis_step

    graph, _ = make_two_community_graph()
    beta, gamma = 0.04, 0.2

    # (a) One infected person on the bridge (node 4), everyone attends.
    infected = np.zeros(10, dtype=bool)
    infected[4] = True
    print("(a)", np.round(full_state_infection_probabilities(graph, infected, "A" * 10, beta, gamma), 4))

    # (b) Nodes 0 and 1 infected, node 1 stays home.
    infected = np.zeros(10, dtype=bool)
    infected[[0, 1]] = True
    profile = "AHAAAAAAAA"
    exact = full_state_infection_probabilities(graph, infected, profile, beta, gamma)
    print("(b)", np.round(exact, 4))

    # (c) Compare with the simulator itself: frequency over many sis_step draws.
    rng = np.random.default_rng(0)
    present = np.array([a == "A" for a in profile])
    runs = 50_000
    frequency = np.mean([sis_step(graph, infected, present, 0.3, gamma, rng) for _ in range(runs)], axis=0)
    exact = full_state_infection_probabilities(graph, infected, profile, 0.3, gamma)
    print("(c) max |sis_step frequency - exact| at beta=0.3:", round(float(np.abs(frequency - exact).max()), 4))

    # Step 2b checks.
    # (d) S = {4}, everyone attends (probabilities from (a)).
    infected = np.zeros(10, dtype=bool)
    infected[4] = True
    probabilities = full_state_infection_probabilities(graph, infected, "A" * 10, beta, gamma)
    distribution = next_state_distribution(probabilities)
    print("(d) length, total:", len(distribution), round(float(distribution.sum()), 12))
    print("(e) P(nobody infected), P(S' = {4}):",
          round(float(distribution[0]), 6), round(float(distribution[infected_to_index(infected)]), 6))
    marginals = np.array([distribution[[i for i in range(1024) if index_to_infected(i, 10)[person]]].sum()
                          for person in range(10)])
    print("(f) marginals equal probabilities:", np.allclose(marginals, probabilities))
    print("(g) mass on sets with anyone in 6..9:",
          float(distribution[[i for i in range(1024) if index_to_infected(i, 10)[6:].any()]].sum()))

    # Step 2c checks.
    import csv
    import time
    from reinforcement_learning.lookahead_ce import daily_ce_lottery_table

    n_profiles = len(all_action_profiles(graph))
    all_home = [i for i, p in enumerate(all_action_profiles(graph)) if "".join(p) == "H" * 10][0]
    start_4 = infected_to_index(np.arange(10) == 4)
    start_0 = infected_to_index(np.arange(10) == 0)

    # (h) Everyone always stays home: nobody can be infected, so from {4} the
    #     expected infected count after day t is 0.8^t.
    stay_home = [[np.eye(n_profiles)[all_home]] * 11] * 14
    values, infected_days = evaluate_table_full_state(graph, stay_home, beta, gamma, 10.0, 0.05, 0.14)
    print("(h) all-home from {4}: infected days, payoff:",
          round(float(infected_days[0, start_4]), 4), round(float(values[0, start_4]), 4))

    # (i) Daily CE vs the saved 500-run simulation (V1, last same phase belief).
    for v_value, tag in ((0.14, "014"), (0.28, "028")):
        started = time.time()
        table = daily_ce_lottery_table(graph, 14, beta, 10.0, gamma, 0.05, v_value)
        values, infected_days = evaluate_table_full_state(graph, table, beta, gamma, 10.0, 0.05, v_value)
        rows = [r for r in csv.DictReader(open(f"game/data/multiday_v1_last_same_phase_v{tag}.csv"))
                if r["policy"] == "daily_ce"]
        for case, start in (("4", start_4), ("0", start_0)):
            sim = np.array([float(r["group_payoff"]) for r in rows if r["initial_case"] == case])
            se = sim.std(ddof=1) / np.sqrt(len(sim))
            exact = values[0, start]
            print(f"(i) v={v_value} case {case}: exact {exact:.2f}, simulated {sim.mean():.2f} +- {3 * se:.2f}"
                  f" (3 SE), within: {abs(exact - sim.mean()) < 3 * se}")
        print(f"    ({time.time() - started:.1f}s)")

    # Step 2d checks.
    # Saved 500-run paired bootstrap CIs of lookahead_exact - daily_ce (V1),
    # from reinforcement_learning/data/lookahead_exact_log.txt.
    simulated_gap = {(0.0, "4"): (0.00, 0.00, 0.00), (0.0, "0"): (0.00, 0.00, 0.00),
                     (0.14, "4"): (-0.63, -2.50, 1.34), (0.14, "0"): (0.26, 0.18, 0.34),
                     (0.28, "4"): (-0.54, -1.66, 0.38), (0.28, "0"): (-0.61, -1.68, 0.12)}
    starts = [("4", np.arange(10) == 4), ("0", np.arange(10) == 0)]
    for v_value in (0.0, 0.14, 0.28):
        for row in full_state_policy_gap(graph, beta, gamma, 10.0, 0.05, v_value, starts):
            mean, low, high = simulated_gap[(v_value, row["start"])]
            gap = row["full_state_gap"]
            print(f"(j) v={v_value} case {row['start']}: in-model gap {row['in_model_gap']:+.2f}, "
                  f"full-state gap {gap:+.2f}, simulated {mean:+.2f} [{low:+.2f}, {high:+.2f}], "
                  f"inside CI: {low - 0.005 <= gap <= high + 0.005}")

    # Step 2e checks: saved exact-count values from the Report 6 step 2 runs.
    for tag in ("014", "028"):
        saved = np.load(f"reinforcement_learning/data/lookahead_exact_v1_v{tag}.npz")["exact_values"]
        cost = new_infection_cost_by_day(saved, 10.0, gamma)
        print(f"(k) v=0.{tag[1:]}: " + ", ".join(
            f"t={r['t']}: {r['already_infected']:.1f} / {r['new_infection']:.1f} / {r['isolated_finite_horizon']:.2f}"
            for r in cost if r["t"] in (0, 3, 6, 9, 11, 13)))
