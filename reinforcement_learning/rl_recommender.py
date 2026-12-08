"""Step 3 (Round 7): an RL recommender that approximates daily CE at any size.

Wayne's request: "RL should approximate daily CE at the 200-person scale, with
people free to ignore it. Confirm it matches CE on the 10-person network, then
compare with rotation and no-rec on the 200-person community network."

Why RL: the daily CE is a linear program over all 2^N attendance profiles,
which is 1024 columns at N = 10 but impossible at N = 200. The RL recommender
instead learns a lottery from a small family that scales.

Shared pieces (written once, every method plugs into them):
  - observation: the public day and start-of-day prevalence pi, the same
    information the daily CE uses,
  - objective: the daily CE's one-day objective, i.e. minus the group cost
    extra_cost_with_contact_value (each new infection priced at L_day / gamma),
  - response: later steps add the V1 rule (people may ignore the signal).

First mechanism, "community levels": for each community the recommender picks
a LEVEL, the number of its members told to attend; who exactly is told is
drawn uniformly inside the community. This keeps the correlation CE uses
(e.g. "exactly one person per clique attends" at pi = 0.1 on the 10-person
network) while the number of choices grows only with community size.

Run from the repository root (game/ must be on the path for its imports):
    PYTHONPATH=.:game .venv/bin/python reinforcement_learning/rl_recommender.py
"""

from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np
from scipy.optimize import linprog

from multiday_game import deviation_gain, make_two_community_graph
from network_game import count_attending_neighbors, extra_cost_with_contact_value
from reinforcement_learning.bandit_toy import grad_log_softmax, softmax_policy



def draw_profile_from_levels(groups, levels, rng):
    """Return an attendance profile (string of A/H) with levels[j] attendees in community j.

    groups: int array (N,), the community of each person (0..J-1).
    levels: int sequence (J,), how many people of each community are told A.
    Within a community every subset of that size is equally likely, so each
    member is told A with probability levels[j] / size_j, but the count is
    exact (not random), which is the within-community correlation we want.
    """
    groups = np.asarray(groups)
    profile = np.full(len(groups), "H")

    for community, level in enumerate(levels):
        # Indices of the people in this community, e.g. [0, 1, 2, 3, 4].
        members = np.flatnonzero(groups == community)
        if not 0 <= level <= len(members):
            raise ValueError(f"level {level} is outside 0..{len(members)} for community {community}.")

        # Fill `...`: pick `level` DIFFERENT members uniformly at random.
        # rng.choice(array, size=..., replace=...) draws from an array;
        # without replacement nobody can be picked twice.
        chosen = rng.choice(members, size=level, replace = False)

        # Fill `...`: mark the chosen people as attending (index the array
        # `profile` with `chosen` and assign the letter for attend).
        profile[chosen] = "A"

    return "".join(profile)


def exact_level_values(graph, groups, pi, beta, L_day, gamma, c, v):
    """Exact one-day value of every level vector, by listing all subsets (small networks only).

    Returns an array with one axis per community, of shape (size_0 + 1, size_1 + 1, ...):
    values[m_0, m_1, ...] = E[reward] when community j sends m_j people,
    the people drawn uniformly as in draw_profile_from_levels.

    The reward of one profile is the daily CE's objective, minus the group cost
        reward(profile) = -extra_cost_with_contact_value(graph, profile, ...),
    so the best level vector here is what a perfect learner should find in
    step 3a-3 (when everyone obeys). This is the exact answer key for RL; it
    lists every subset, so it is only feasible on the 10-person network.
    """
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == j) for j in range(groups.max() + 1)]
    sizes = [len(m) for m in members]
    values = np.zeros([size + 1 for size in sizes])

    # Every level vector, e.g. (0, 0), (0, 1), ..., (5, 5) on two cliques of 5.
    for levels in product(*[range(size + 1) for size in sizes]):
        rewards = []
        # Every way to pick who attends: one subset of each community.
        for chosen in product(*[combinations(m, level) for m, level in zip(members, levels)]):
            profile = ["H"] * len(groups)
            for subset in chosen:
                for person in subset:
                    profile[person] = "A"

            # Fill `...`: the reward of this profile (minus the group cost
            # from extra_cost_with_contact_value; pass profile, then
            # pi, beta, L_day, gamma, c, v in that order).
            rewards.append(-extra_cost_with_contact_value(graph, profile, pi, beta, L_day, gamma, c, v))

        # Fill `...`: every subset is equally likely, so the expected reward is
        # the plain average of the list `rewards`.
        values[levels] = np.mean(rewards)

    return values


def train_levels_obedient(graph, groups, pi, beta, L_day, gamma, c, v, n_steps, step_size, seed):
    """REINFORCE on community levels at one fixed pi, when everyone obeys.

    This is bandit_toy.py with two changes:
      1. The action is a level per community, and each community has its own
         softmax over 0..size_j. The lottery over level vectors is the product
         of these softmaxes, so
             log P(levels) = sum_j log pi_j(level_j),
         and the gradient for community j's logits is grad_log_softmax of
         ITS OWN logits at ITS OWN sampled level. Each community is updated
         with the same (reward - baseline) signal.
      2. The reward is not drawn from a toy Gaussian: draw who attends with
         draw_profile_from_levels and score the profile with the daily CE's
         objective, -extra_cost_with_contact_value.
    Everyone obeys here; step 3b lets people ignore the signal (V1).

    Returns the list of logits, one array (size_j + 1,) per community.
    """
    groups = np.asarray(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    params = dict(pi=pi, beta=beta, L_day=L_day, gamma=gamma, c=c, v=v)

    # Two random streams: choosing the levels and choosing who attends.
    level_seed, people_seed = np.random.SeedSequence(seed).spawn(2)
    level_rng = np.random.default_rng(level_seed)
    people_rng = np.random.default_rng(people_seed)

    # Logits start at 0: every level is equally likely before any reward.
    thetas = [np.zeros(size + 1) for size in sizes]
    running_mean = 0.0

    for step in range(n_steps):
        # The baseline is the average reward BEFORE this step (as in bandit_toy).
        baseline = running_mean

        # 1. Sample one level per community from its softmax.
        levels = [level_rng.choice(len(theta), p=softmax_policy(theta)) for theta in thetas]

        # 2. Draw who attends and score the day.
        profile = draw_profile_from_levels(groups, levels, people_rng)
        reward = -extra_cost_with_contact_value(graph, profile, **params)

        # 3. Policy-gradient step for every community.
        for j in range(len(thetas)):
            # Fill `...`: the REINFORCE update for community j, same form as
            # reinforce_step in bandit_toy.py:
            #     theta + step_size * (reward - baseline) * grad_log_softmax(theta, k)
            # with theta = thetas[j] and k = levels[j].
            thetas[j] = thetas[j] + step_size * (reward - baseline) * grad_log_softmax(thetas[j], levels[j])

        # Fill `...`: update the running average with this reward, exactly as
        # the last line of train_bandit in bandit_toy.py (1 / (step + 1) of the gap).
        running_mean += (reward - running_mean) / (step + 1)

    return thetas


def hypergeometric_pmf(population, successes, draws):
    """P(X = x) for x = 0..draws, X = successes seen when drawing `draws` of `population` without replacement."""
    return np.array([comb(successes, x) * comb(population - successes, draws - x) / comb(population, draws)
                     for x in range(draws + 1)])


@lru_cache(maxsize=None)
def hypergeometric_matrix(population, draws, n_levels, shift):
    """All the hypergeometric rows one community needs, as a (n_levels, draws + 1) array.

    Why: at N = 200, neighbor_count_distribution was looping over 26 levels for
    every person, signal, scenario and community (about 330,000 small arrays
    per gains table, 0.4 s). Row m is the count distribution when the level is
    m; stacking the rows turns the mixture over levels into ONE matrix product
        community = weights @ matrix,
    and the matrix depends only on (population, draws, n_levels, shift), which
    repeat across people and calls, so lru_cache builds each one once.

    Row m is hypergeometric_pmf(population, m - shift, draws): shift = 1 when
    the person is told A in their own community (the other members hold m - 1
    of the A signals), 0 otherwise. A row whose m - shift is outside
    0..population is left at zero; its level has weight 0 anyway.
    The returned array is read-only because the cache shares it between calls.
    """
    matrix = np.zeros((n_levels, draws + 1))
    for m in range(n_levels):
        successes = m - shift
        if 0 <= successes <= population:
            # Fill `...`: the count distribution for this level (one call to
            # hypergeometric_pmf with population, successes, draws).
            matrix[m] = hypergeometric_pmf(population, successes, draws)
    matrix.flags.writeable = False
    return matrix


def neighbor_count_distribution(graph, groups, person, signal, level_probs):
    """P(k = x) for the number x of `person`'s neighbors told A, given their own signal.

    This is what a person who may ignore the recommendation needs (step 3b):
    the public mechanism is the level lottery level_probs (level_probs[j] is
    community j's probability vector over 0..size_j), and the person sees only
    their own signal ("A" or "H"). Assuming everyone else obeys, as the CE
    obedience constraints do, the neighbors who attend are those told A.

    Two facts make this computable for any network size:
      1. Communities draw their levels independently, so the counts coming
         from different communities are independent: the total count's
         distribution is the CONVOLUTION of the per-community distributions.
      2. Inside a community with level m, the m people told A are a uniform
         subset. So the number of the person's d neighbors in that community
         who are told A is hypergeometric: d draws from the members (other
         than the person), of whom m (or m - 1) are told A.
    The person's own signal is informative about their OWN community's level
    (being told A is more likely when m is high), so that community's level
    is weighted by Bayes' rule first.
    """
    groups = np.asarray(groups)
    own = groups[person]
    distribution = np.ones(1)  # before any community: k = 0 for sure

    for j, probs in enumerate(level_probs):
        members = np.flatnonzero(groups == j)
        size = len(members)
        levels = np.arange(size + 1)
        d = sum(1 for neighbor in graph.neighbors(person) if groups[neighbor] == j)

        if j == own:
            # Bayes: P(m | signal) is proportional to P(m) * P(signal | m), and
            # P(told A | m) = m / size (a uniform subset of size m).
            # Fill `...`: P(signal | m) for every m at once, as an array over
            # `levels`: m / size when signal is "A", (size - m) / size when "H".
            likelihood = levels / size if signal == "A" else (size - levels) / size
            weights = probs * likelihood
            weights = weights / weights.sum()
            # The other size - 1 members contain m - 1 people told A if the
            # person is told A, and m if told H.
            population = size - 1
            shift = 1 if signal == "A" else 0
        else:
            # Another community: the signal says nothing about its level.
            weights = np.asarray(probs, dtype=float)
            population = size
            shift = 0

        # Mixture over levels of hypergeometric counts among the d neighbors.
        # Fill `...`: one matrix product, the level weights (shape (size + 1,))
        # times hypergeometric_matrix(population, d, size + 1, shift)
        # (shape (size + 1, d + 1)); the result has shape (d + 1,).
        community = weights @ hypergeometric_matrix(population, d, size + 1, shift)

        # Fill `...`: add this community's count to the running total. The
        # sum of two independent counts has the convolution of their
        # distributions: np.convolve(first, second).
        distribution = np.convolve(distribution, community)

    return distribution


def level_deviation_gains(graph, groups, level_probs, pi, beta, L_day, gamma, c, v):
    """Expected gain from switching, for every person and both signals: array (N, 2).

    Column 0 is the signal "A", column 1 the signal "H". Entry [i, s] is
        E[ deviation_gain(signal, k) | person i told signal ]
      = sum over x of P(k = x | signal) * deviation_gain(signal, x, ...),
    with P(k | signal) from neighbor_count_distribution. deviation_gain is the
    same function the benchmark's V1 rule uses (game/multiday_game.py), so a
    person facing the RL lottery reasons exactly like a person facing the CE.
    The gains depend only on the public lottery, not on today's draw, so the
    table is computed once per lottery and reused for every person.
    A signal that can never be sent (e.g. "H" when every level is full) gets
    gain 0: nobody receives it, so it cannot matter.
    """
    gains = np.zeros((graph.number_of_nodes(), 2))
    for person in graph.nodes:
        for column, signal in enumerate("AH"):
            try:
                distribution = neighbor_count_distribution(graph, groups, person, signal, level_probs)
            except (ZeroDivisionError, FloatingPointError):
                continue
            if not np.isfinite(distribution).all():
                continue
            # Fill `...`: the expected gain, sum over x of
            # distribution[x] * deviation_gain(signal, x, pi, beta, L_day, gamma, c, v).
            # A list comprehension over x = 0..len(distribution)-1 inside a dot product works.
            gains[person, column] = distribution @ np.array([deviation_gain(signal, x, pi, beta, L_day, gamma, c, v) for x in range(len(distribution))])
    return gains


def respond_v1(signals, gains):
    """V1 response: each person switches exactly when switching strictly pays."""
    actions = []
    for person, signal in enumerate(signals):
        gain = gains[person, 0 if signal == "A" else 1]
        # Fill `...`: keep the signal unless gain > 1e-12 (the same tolerance as
        # choose_actual_action in multiday_game.py with willingness 0); when it
        # pays, switch to the other letter.
        action = signal if gain < 1e-12 else ("A" if signal == "H" else "H")
        actions.append(action)
    return "".join(actions)


def last_same_signal_counts(graph, signals, recommendation_history, action_history):
    """Belief (b1): each person's forecast of attending neighbors, from the last day with the same signal.

    Round 8, step 3 (Wayne): people should still follow the RL "when their
    beliefs come from what neighbors actually did". This is the RL analog of
    the rotation's last-same-phase belief (rotation_forecast_profile in
    game/multiday_game.py). Under rotation the whole schedule is public, so
    "same phase" is a day with the same schedule. Under the RL a person sees
    only their OWN signal, so "same phase" is the most recent past day on
    which this person received today's signal (A or H). The person believes
    each neighbor will repeat what that neighbor actually did on that day,
    so the forecast is the number of neighbors who attended then.

    signals: today's recommendations, a string of A/H (one letter per person).
    recommendation_history[d], action_history[d]: the signals sent and the
        ACTUAL actions on past day d (strings of A/H), days before today only,
        so nobody looks at today or the future.
    Returns an int array (N,): the forecast count for each person, or -1 when
    the person has never received today's signal before. The caller then
    falls back to the lottery-based gain (neighbors follow their signals),
    the same fallback the last-same-phase rotation uses.
    """
    counts = np.full(graph.number_of_nodes(), -1, dtype=int)
    for person in graph.nodes:
        # Walk backward from yesterday to day 0 and stop at the first match,
        # so the MOST RECENT day with the same signal is used.
        for d in range(len(recommendation_history) - 1, -1, -1):
            # Fill `...`: the condition "on day d this person was told the
            # same letter as today" (compare one character of two strings).
            if recommendation_history[d][person] == signals[person]:
                # Fill `...`: how many of this person's neighbors actually
                # attended on day d (count_attending_neighbors takes the graph,
                # a profile string and the person).
                counts[person] = count_attending_neighbors(graph, action_history[d], person)
                break
    return counts


def respond_b1(signals, counts, fallback_gains, pi, beta, L_day, gamma, c, v):
    """V1 response under belief (b1): switch exactly when switching strictly pays.

    Same rule as respond_v1 (keep the signal unless the gain from switching is
    above 1e-12, the tolerance of choose_actual_action), only the gain comes
    from a different belief:
      - counts[i] >= 0: person i expects exactly counts[i] attending neighbors
        (last_same_signal_counts), a point forecast like the last-same-phase
        rotation, so the gain is deviation_gain at that count and at TODAY's
        prevalence pi (the prevalence is public, the forecast is about people);
      - counts[i] == -1: no earlier day with this signal, so person i falls
        back to the public lottery (neighbors follow their signals), whose
        expected gain is fallback_gains[i, column] from mixture_deviation_gains
        (column 0 = "A", 1 = "H").
    Returns the actual actions, a string of A/H.
    """
    actions = []
    for person, signal in enumerate(signals):
        column = 0 if signal == "A" else 1
        if counts[person] >= 0:
            # Fill `...`: the gain from switching at the forecast count, one
            # call to deviation_gain(recommendation, k, pi, beta, L_day, gamma, c, v)
            # with this person's signal and counts[person] as k.
            gain = deviation_gain(signal, counts[person], pi, beta, L_day, gamma, c, v)
        else:
            gain = fallback_gains[person, column]
        actions.append(signal if gain <= 1e-12 else ("A" if signal == "H" else "H"))
    return "".join(actions)


# ---------------------------------------------------------------------------
# Nash-repaired recommendations (Round 8, step 3).
#
# Why: Report 7 found the 200-person RL is not obedient (follow rate 0.53-0.79),
# and replaying its tables under belief (b1) does not help (world 0, v = 0.14:
# 0.79). A community-level lottery cannot tailor signals to who is next to whom.
# The fix: after drawing the signals, the recommender repairs them by
# asynchronous best responses at today's prevalence, so the profile it sends is
# a PURE Nash equilibrium of the one-day game: each person's signal is already
# their best action given what their neighbors are told. If people follow, a
# person's actual neighbors do exactly that, so following pays under ANY belief
# built from such profiles: the lottery belief (every profile it can send is an
# equilibrium) and (b1) (the last day with the same signal was one too).
# On 10 people the daily CE already does this: at every count k it puts all its
# weight on pure equilibria except at k = 1 (and k = 9) for v >= 0.135, where it
# gains at most 0.07 from a non-equilibrium profile.
# The repair always stops: the gain from attending changes sign once in the
# number of attending neighbors (attend iff at most a of them attend, checked on
# the 200-person world for every pi and v used), so
#     Phi(S) = (a + 1/2) |S| - (edges inside S),   S = people told A,
# rises with every profitable switch, and Phi takes finitely many values.
# ---------------------------------------------------------------------------


def best_response_repair(graph, signals, pi, beta, L_day, gamma, c, v, rng, max_sweeps=1000, movable=None):
    """Turn a profile into a pure Nash equilibrium by asynchronous best responses.

    One sweep visits every person once in a fresh random order (drawn from
    rng, the recommender's own stream). A visited person switches when the
    switch strictly pays given the CURRENT profile (deviation_gain at the
    count of currently attending neighbors and at today's pi), and the switch
    is applied at once, so later people in the sweep see it. Asynchronous
    updates matter: switching everyone at once can cycle (all attend -> all
    stay home -> all attend), as in the (b1) sanity check of run_rl_trajectory.
    The repair stops after the first sweep with no switch.

    Returns (profile string, converged): converged is False only if max_sweeps
    sweeps all had a switch, which the potential argument above rules out
    when the gain changes sign once.

    movable (Round 9, step 3): None (default) lets everyone switch, as before.
    Otherwise a boolean array (N,): only movable people may switch; the others
    keep their letter in `signals` and only enter their neighbors' counts.
    The result is then an equilibrium among the movable people GIVEN the fixed
    letters (the fixed people need not be best-responding). The permutation is
    still drawn over all N people and fixed people are skipped, so the random
    stream is consumed exactly as without the mask. The potential argument
    still holds: fixed attenders only add a constant to some movable people's
    counts, so the repair still stops.
    """
    profile = list(signals)
    if movable is None:
        movable = np.ones(graph.number_of_nodes(), dtype=bool)
    for _ in range(max_sweeps):
        switched = False
        for person in rng.permutation(graph.number_of_nodes()):
            # Fill `...`: skip a person who is not allowed to switch (one `if`
            # on movable[person], then `continue`), BEFORE anything else, so a
            # fixed person's letter is never changed.
            if not movable[person]:
                continue
            k = count_attending_neighbors(graph, profile, person)
            # Fill `...`: the condition "switching strictly pays for this
            # person now": the gain from deviating from their current letter
            # profile[person] at k attending neighbors, above 1e-12 (the same
            # tolerance as respond_v1 and choose_actual_action).
            if deviation_gain(profile[person], k, pi, beta, L_day, gamma, c, v) > 1e-12:
                # Fill `...`: apply the switch in place (the other letter).
                profile[person] = "A" if profile[person] == "H" else "H"
                switched = True
        if not switched:
            return "".join(profile), True
    return "".join(profile), False


# ---------------------------------------------------------------------------
# Round 9, step 2: a pure Nash benchmark without learning.
# A reviewer will ask how much of the repaired RL's gain comes from the learned
# lottery and how much from repairing each draw into a pure Nash equilibrium.
# This benchmark keeps the repair and drops the learning: each day every person
# is told A by an independent fair coin (p_attend = 0.5), and that random draw
# goes through the SAME best_response_repair at today's pi. It sees nothing:
# not the count, not the communities, not the past. So
#     RL (repaired) - this benchmark = value of the learned lottery,
#     this benchmark - no recommendation = value of sending any pure equilibrium.
# The coin and the repair order both come from the caller's rng (the
# recommender's own stream), so the benchmark never touches the SIS draws.
# ---------------------------------------------------------------------------


def draw_random_pure_nash(graph, pi, beta, L_day, gamma, c, v, rng, p_attend=0.5):
    """Return a pure Nash equilibrium of today's one-day game, found from a random start.

    Each person is told A independently with probability p_attend; the profile
    is then repaired by best_response_repair at today's pi. The result is not
    a uniform draw over all pure equilibria (repair from a random start favors
    some), but it uses no information, which is what the benchmark needs.
    Returns (profile string, converged), as best_response_repair does.
    """
    n_people = graph.number_of_nodes()

    # Fill `...`: the random starting profile, one letter per person. Draw
    # n_people uniforms from rng (rng.random(n_people)); a person is "A" when
    # their uniform is below p_attend, otherwise "H". np.where(condition,
    # "A", "H") gives the array of letters.
    start = np.where(rng.random(n_people) < p_attend, "A", "H")

    # Fill `...`: repair the start at TODAY's pi, one call to
    # best_response_repair with the same rng (it draws the sweep order).
    # Return what it returns.
    return best_response_repair(graph, start, pi, beta, L_day, gamma, c, v, rng)


# ---------------------------------------------------------------------------
# Round 10, step 2: a one-parameter rule between pure Nash and rotation (V3).
# Every equilibrium recommender only asks people to do what pays for them, so
# under V3 it keeps its Followers but never uses them to cut transmission.
# Rotation does the opposite: it sends half of each community home whatever it
# costs them, Followers obey (and later leave), and it wins on payoff over 14
# and 42 days at 0.5 and 0.75 v_dom. This rule moves between the two with one
# number p: take the day's random pure Nash profile and tell each person who was
# told A to stay home instead with probability p. p = 0 is the pure Nash
# benchmark itself; p > 0 asks Followers told A for a sacrifice, at random.
# The best fixed p is the bar a learned recommender (step 3) has to clear.
# ---------------------------------------------------------------------------


def switch_attenders_home(profile, switch_prob, uniforms):
    """Tell each person told A to stay home instead with probability switch_prob.

    profile: today's profile string of "A"/"H" (a repaired pure Nash).
    uniforms: array (N,) of Uniform[0, 1) draws, one per person, drawn by the
    caller EVERY day for everyone, including people told H. Two reasons:
    the stream is then consumed the same way whatever the profile is, and for
    the same profile and uniforms the set switched at a smaller p is contained
    in the set switched at a larger p (common random numbers across the grid).
    Person i is switched when told A and uniforms[i] < switch_prob, so p = 0
    switches nobody (the profile comes back unchanged) and p = 1 sends every
    A home. Returns the new profile string. The result is usually not an
    equilibrium: this rule is meant for V3, where Followers take their signal.
    """
    letters = np.array(list(profile))
    # Fill `...`: the boolean array (N,) of people to switch: told "A" today
    # AND uniform below switch_prob.
    switched = (letters == "A") & (uniforms < switch_prob)
    # Fill `...`: set the switched people's letters to "H" (boolean indexing).
    letters[switched] = "H"
    return "".join(letters)


# ---------------------------------------------------------------------------
# Round 10, step 3a: WHO is sent home. Step 2 found that sending a random share
# of the equilibrium attenders home uses up the Followers about as fast as
# rotation but cuts far fewer infections. A likely reason: in a pure Nash
# profile the attenders are people for whom attending pays, often people with
# few attending neighbors, so a random switch mostly removes low-risk contacts.
# This variant keeps the NUMBER of switches of switch_attenders_home (same
# uniforms, same p) and changes only who: it sends home, one at a time, the
# attender with the most attending neighbors in the current profile, which cuts
# the most active contacts per person sent home (a greedy edge cut).
# ---------------------------------------------------------------------------


def switch_attenders_by_contacts(graph, profile, switch_prob, uniforms):
    """Send home as many attenders as switch_attenders_home would, chosen by contacts.

    The number switched is n = #{i told A with uniforms[i] < switch_prob},
    exactly the number switch_attenders_home switches with the same arguments,
    so the two rules differ only in who goes home. The n people are chosen
    greedily: repeatedly switch the person still told A with the most
    attending neighbors in the CURRENT profile (counts are updated after each
    switch, since a switched person no longer counts for their neighbors).
    Ties go to the smaller uniform, so the choice is a deterministic function
    of (profile, uniforms) and uses no extra random numbers.
    p = 0 switches nobody and p = 1 sends every A home, as in the random rule.
    Returns the new profile string.
    """
    letters = np.array(list(profile))
    # Attending neighbors of every person in today's profile.
    counts = np.array([count_attending_neighbors(graph, profile, person)
                       for person in range(graph.number_of_nodes())])
    # Fill `...`: n, the number of people to switch: how many are told "A"
    # AND have a uniform below switch_prob (the same mask as in
    # switch_attenders_home, summed into an int).
    n_switch = int(((letters == "A") & (uniforms < switch_prob)).sum())
    for _ in range(n_switch):
        candidates = np.flatnonzero(letters == "A")
        # Most attending neighbors first; among equal counts, smallest uniform.
        # np.lexsort sorts by the LAST key first, so -counts is the main key.
        order = np.lexsort((uniforms[candidates], -counts[candidates]))
        person = candidates[order[0]]
        letters[person] = "H"
        # Fill `...`: the switched person no longer attends, so each of their
        # neighbors now has one attending neighbor fewer. One line: subtract 1
        # from counts at the indices list(graph.neighbors(person)).
        counts[list(graph.neighbors(person))] -=1
    return "".join(letters)


# ---------------------------------------------------------------------------
# Round 10, mechanism check (between steps 3a and 3b). Step 3a: no rule of the
# form "send some equilibrium attenders home" (any p, first T days, random or
# by contacts) gets within 118 of rotation even, although rotation has the
# same 42-day contact count as pure Nash. Two hypotheses for rotation's edge:
#   H-a, balanced burden: each Follower is told H only every other day, so
#       Followers earn about as much as self-deciders and stay longer;
#   H-b, fixed cohorts: the same half of each community attends together, so
#       chains stay inside a half instead of mixing the whole community.
# The rules below start from pure Nash and add rotation's structure:
#   cohort_ne: repair TODAY's rotation-even profile (instead of a fair coin)
#       into a pure Nash equilibrium: cohort structure, no sacrifice;
#   cohort_alt_p: random pure Nash, then each attender in TODAY's rotation
#       home group is sent home with probability p: cohort + sacrifice, the
#       burden alternating between the two groups (balanced);
#   cohort_fixed_p: the same, but the home group is always the group at home
#       on day 0: cohort + sacrifice, the burden always on the same people.
# ---------------------------------------------------------------------------


def rotation_home_mask(schedule, day, alternate):
    """Boolean array (N,): who is in the rotation's home group for this rule today.

    schedule: list of daily profile strings from fixed_rotation_actions.
    alternate=True uses today's row (the home group alternates, as in
    rotation); alternate=False always uses row 0 (one fixed home group).
    """
    # Fill `...`: pick the row (schedule[day] if alternate, else schedule[0]),
    # turn it into an array of letters with np.array(list(...)), and compare
    # with "H".
    return np.array(list(schedule[day] if alternate else schedule[0])) == "H"


def switch_attenders_in_group(profile, switch_prob, uniforms, eligible):
    """Like switch_attenders_home, but only people with eligible[i] can be switched.

    Person i is sent home when told A, eligible[i], and uniforms[i] <
    switch_prob. With every entry of eligible True this is exactly
    switch_attenders_home with the same uniforms.
    """
    # Fill `...`: reuse switch_attenders_home by giving every NON-eligible
    # person a uniform of 1.0, which is never below any switch_prob <= 1, so
    # they are never switched (np.where(eligible, uniforms, 1.0)).
    masked_uniforms = np.where(eligible, uniforms, 1.0)
    return switch_attenders_home(profile, switch_prob, masked_uniforms)


# ---------------------------------------------------------------------------
# Round 11, step 2: rotation OR pure Nash, chosen per community per day (V3).
# Round 10 found that over 42 days the best plan is "rotate early, then pure
# Nash": rotation spends Followers to cut transmission, pure Nash keeps them.
# With outside introductions (step 1) an outbreak can come back, so WHEN and
# WHERE to rotate becomes a real choice. The mechanism "community_rotation" of
# run_rl_trajectory takes a rule that, each morning, looks at every
# community's infected count and yesterday's follow rate and returns which
# communities rotate today. Those communities get today's rotation-even letters
# exactly as fixed rotation announces them; the others get a pure Nash profile
# GIVEN those letters (best_response_repair with only them movable). So
#     no community rotates  -> the random pure Nash benchmark (random_ne),
#     every community rotates -> rotation even,
# run for run, and every rule lies between the two. Wayne's simple rules are
# CommunityRotationRule objects; the RL of step 3 is another callable with the
# same signature, so rules and RL are played by the same code.
# ---------------------------------------------------------------------------


class CommunityRotationRule:
    """Callable (day, community_counts, community_follow) -> boolean (n_communities,): who rotates today.

    kind:
      "always"      every community rotates every day (rotation even);
      "never"       no community ever rotates (pure Nash);
      "first_days"  every community rotates on days 0..param-1, none later
                    (Round 10's rot_then_ne_T with T = param);
      "min_cases"   a community rotates today when it has at least param
                    infected people at the start of the day (param = m).
    Round 11, step 2b (a richer family, to measure how much room is left
    above min_cases before training RL):
      "follow_cases"  min_cases with a threshold that depends on trust:
                    m = 2 when the community's follow rate yesterday is below
                    param (= f*), m = 1 otherwise. A low follow rate after a
                    rotation day means few Followers are left, so the rule
                    keeps rotating only for a bigger outbreak.
      "hysteresis"  param = (m_on, m_off), m_on >= m_off: a community that
                    is not rotating starts when it has >= m_on cases; one that
                    is rotating keeps rotating while it has >= m_off cases.
                    (1, 1) is min_cases 1. The only rule here with memory.
      "exposure"    rotate when the community has >= 1 case OR at least param
                    edges from its members to infected people in OTHER
                    communities (a pre-emptive trigger). It uses network
                    information the other rules and the planned RL do not see,
                    so it measures the value of that information, not the
                    room for the RL.
    Round 12, step 3 (D8; they need a case_signal, see run_rl_trajectory,
    which passes the planner's own count O as community_counts plus
    neighbor = N and trend = T):
      "own_or_neighbor"  param = (m, n_star): rotate when the community sees
                    at least m cases OR its neighbor cases N reach n_star
                    (Wayne's "own or neighbor cases >= m", with N in its own
                    units: expected contacts with infected people in other
                    communities). n_star = inf is min_cases m.
      "trend_lower" param = m: min_cases m, with the threshold one lower while
                    the count rises: rotate when O >= m, or O = m - 1 and the
                    2-day trend T >= 1. With m = 1 this is min_cases 1 (T >= 1
                    is impossible at O = 0, since T = 0 - O(d - 2) <= 0).
    Round 12, D10 (E3, read from the greedy maps of the setting II PPO):
      "own_raised"  param = (m, c): rotate when O >= m + c * N. Neighbor cases
                    RAISE the own-case bar, the opposite of own_or_neighbor:
                    a community rotates for a LOCAL outbreak, not for one that
                    is already everywhere around it. Ties rotate. c = 0 is
                    min_cases ceil(m).
    The rules use no random numbers. Every call is recorded in `decisions`
    (one boolean row per day), for the rotating share and the plots.
    community_follow (yesterday's share of each community whose action equaled
    their signal) is used only by follow_cases (and later by the RL).
    """

    KINDS = ("always", "never", "first_days", "min_cases", "follow_cases", "hysteresis", "exposure",
             "own_or_neighbor", "trend_lower", "own_raised")
    # own_raised compares O with m + c * N. N is a multiple of 1/25 (integer
    # edges x integer cases / 25) and the grid's m, c are multiples of 1/4, so
    # m + c * N is a multiple of 1/100: O - (m + c * N) is either exactly 0 (a
    # tie, which rotates) or at least 0.01 away from 0. N arrives as
    # np.round(links @ shares, 9), a float that can sit one ulp away from k / 25,
    # so a tie can come out a hair above O and stop the rotation. The test
    # subtracts this tolerance on the bar side: far below 0.01, far above float
    # error. (On the D10 grid with N = round(k / 25, 9), O 0-19, k 0-400, a plain
    # comparison already agrees with the exact one; the tolerance keeps it so.)
    # Round 13 ring (20-person communities): N is a multiple of 1/20, so
    # m + c * N is a multiple of 1/80 = 0.0125, still far above the tolerance.
    TIE_TOL = 1e-9

    def __init__(self, kind, param=None):
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind!r}")
        if kind not in ("always", "never") and param is None:
            raise ValueError(f"kind {kind!r} needs param")
        self.kind, self.param = kind, param
        # run_rl_trajectory passes exposure=... only to rules that ask for it.
        self.needs_exposure = kind == "exposure"
        # Round 12: rules that read neighbor cases N and trend T (step 3 kinds)
        # set this; run_rl_trajectory then passes neighbor=..., trend=...
        self.needs_signal = kind in ("own_or_neighbor", "trend_lower", "own_raised")
        self.rotating = None          # hysteresis memory: who rotated yesterday
        self.decisions = []

    def __call__(self, day, community_counts, community_follow, exposure=None, neighbor=None, trend=None):
        if self.needs_signal and (neighbor is None or trend is None):
            raise ValueError(f"kind {self.kind!r} reads neighbor cases and trend: run it with a case_signal.")
        counts = np.asarray(community_counts)
        follow = np.asarray(community_follow)
        if self.kind == "always":
            rotate = np.ones(len(counts), dtype=bool)
        elif self.kind == "never":
            rotate = np.zeros(len(counts), dtype=bool)
        elif self.kind == "first_days":
            rotate = np.full(len(counts), day < self.param)
        elif self.kind == "min_cases":
            rotate = counts >= self.param
        elif self.kind == "follow_cases":
            # follow and counts have shape (n_communities,). The threshold is
            # per community: 2 where follow < f* (= self.param), 1 elsewhere.
            # Fill `...`: the integer array (n_communities,) of thresholds
            # (np.where on the condition follow < self.param).
            threshold = np.where(follow < self.param, 2, 1)
            rotate = counts >= threshold
        elif self.kind == "hysteresis":
            m_on, m_off = self.param
            if self.rotating is None:                  # day 0: nobody rotated yesterday
                self.rotating = np.zeros(len(counts), dtype=bool)
            # Fill `...`: one np.where over communities: where the community
            # rotated yesterday (self.rotating) it keeps rotating if counts >=
            # m_off; elsewhere it starts only if counts >= m_on.
            rotate = np.where(self.rotating, counts >= m_off, counts >= m_on)
            self.rotating = rotate.copy()
        elif self.kind == "own_or_neighbor":
            m, n_star = self.param
            neighbor = np.asarray(neighbor, dtype=float)
            # counts and neighbor have shape (n_communities,).
            # Fill `...`: rotate, bool (n_communities,): True where the
            # community's own count is at least m OR its neighbor cases are at
            # least n_star (two comparisons joined by the elementwise |).
            rotate = (counts >= m) | (neighbor >= n_star)
        elif self.kind == "trend_lower":
            m = self.param
            trend = np.asarray(trend)
            # Fill `...`: rotate, bool (n_communities,): True where counts >= m,
            # OR where the count is exactly one below m (counts == m - 1) AND
            # the trend is rising (trend >= 1). Use & inside, | between.
            rotate = (counts >= m) | ((counts == m - 1) & (trend >= 1))
        elif self.kind == "own_raised":
            m, c = self.param
            neighbor = np.asarray(neighbor, dtype=float)
            # counts and neighbor have shape (n_communities,).
            # Fill `...`: rotate, bool (n_communities,): True where the own
            # count reaches the raised bar m + c * neighbor, ties included.
            # One comparison; subtract self.TIE_TOL on the bar side so that an
            # exact tie computed as 1.0000000000000002 still rotates.
            rotate = counts - (m + c * neighbor) >= -self.TIE_TOL
        else:
            rotate = (counts >= 1) | (np.asarray(exposure) >= self.param)
        rotate = np.asarray(rotate, dtype=bool)
        self.decisions.append(rotate.copy())
        return rotate


def cross_community_edges(graph, communities):
    """Arrays (source_community, target_person) for every edge between two communities, both directions.

    exposure_j = number of these edges with source_community j whose target is
    infected today: edges from j's members to infected people outside j
    (np.bincount of source_community over the infected targets).
    """
    source, target = [], []
    for a, b in graph.edges:
        if communities[a] != communities[b]:
            source += [communities[a], communities[b]]
            target += [b, a]
    return np.array(source, dtype=int), np.array(target, dtype=int)


# ---------------------------------------------------------------------------
# Round 9, step 3: a recommender that plans for the people who ignore it (V3).
# Under V3 a self-decider (S) ignores the signal and plays the no-recommendation
# rule on yesterday's actual actions at today's prevalence. That rule is
# deterministic, and the recommender sees yesterday's actions and today's count,
# so it can compute exactly what each person WOULD do if they were S:
#     predicted_self[i] = actions_without_recommendations(...)[i].
# This gives a test of each person's type. On a day when i's signal differs from
# predicted_self[i], a follower (F) takes the signal and an S takes
# predicted_self[i], so the action reveals the type. On a day when the two
# agree, F and S act the same and nothing is learned.
# Imitation changes types over time, so the label is the type shown on the MOST
# RECENT informative day; a person never tested so far is UNKNOWN.
# Labels use the encoding of the V3 strategy array (1 = F, 0 = S), so accuracy
# is a direct comparison with the true strategies, plus -1 for unknown.
# ---------------------------------------------------------------------------

UNKNOWN_TYPE = -1


def update_type_labels(labels, signals, actions, predicted_self):
    """Return the type labels after one day: 1 = follower, 0 = self-decider, -1 = unknown.

    labels: int array (N,), the labels before today (all UNKNOWN_TYPE on day 0).
    signals, actions, predicted_self: strings of A/H, today's signal, today's
    actual action, and what each person would do as a self-decider today.
    A person is relabeled only on an informative day (signal != predicted_self);
    otherwise the old label is kept. The input array is not modified.
    """
    signals = np.array(list(signals))
    actions = np.array(list(actions))
    predicted_self = np.array(list(predicted_self))
    labels = np.asarray(labels).copy()

    # Fill `...`: the boolean array of people for whom today is informative,
    # i.e. their signal differs from what they would do as a self-decider.
    informative = signals != predicted_self

    # On an informative day the action equals either the signal (F) or
    # predicted_self (S); actions are A/H, so one of the two must hold.
    # Fill `...`: the new label of the informative people, 1 where their action
    # equals their signal and 0 otherwise (a boolean array .astype(int)).
    labels[informative] = (actions[informative] == signals[informative]).astype(int)
    return labels


# ---------------------------------------------------------------------------
# Round 9, exploration (H2, outside Wayne's steps). Step 3 showed that planning
# for self-deciders does not close the gap to rotation at high v under V3:
# rotation still has fewer infections. H2: rotation wins because its Followers
# obey signals that are good for the group but bad for themselves (stay home
# although attending pays), which cuts transmission. Every repair so far sends
# only best responses, so it can never do that. The test: a "social repair"
# that switches a person when the switch raises the GROUP's one-day payoff
# (the daily CE's objective, extra_cost_with_contact_value, with L/gamma per
# new case) instead of the person's own. Under V3 Followers obey anything, so
# they carry it out, as they carry out the rotation.
# ---------------------------------------------------------------------------


def social_switch_gain(graph, profile, person, pi, beta, L_day, gamma, c, v):
    """Return the change in the group's one-day expected payoff if `person` switches.

    The group payoff is the sum of expected_payoff_with_contact_value over all
    people, so this equals extra_cost(before) - extra_cost(after). Only the
    person and their attending neighbors change payoff:
      - the person gains attendance_gain(k) by attending, where k counts
        their attending neighbors (as deviation_gain does);
      - each attending neighbor j has one more attending neighbor, and gains
        attendance_gain(k_j + 1) - attendance_gain(k_j), where k_j counts j's
        attending neighbors OTHER than the person. This is the externality:
        v more contact value, minus the extra infection risk.
    A switch from A to H is the reverse, so its gain is minus the gain of
    attending computed with the person removed from everyone's counts.
    """
    from contact_value_payoff import attendance_gain
    from network_game import count_attending_neighbors

    # Counts without the person, whatever their current letter: k excludes
    # the person by definition; a neighbor's count includes the person only
    # if the person currently attends.
    person_attends = profile[person] == "A"
    k = count_attending_neighbors(graph, profile, person)
    gain_of_attending = attendance_gain(k, pi, beta, L_day, gamma, c, v)
    for neighbor in graph.neighbors(person):
        if profile[neighbor] != "A":
            continue
        k_neighbor = count_attending_neighbors(graph, profile, neighbor) - int(person_attends)
        # Fill `...`: add this neighbor's externality, the change in their
        # attendance_gain when their count goes from k_neighbor to k_neighbor + 1.
        gain_of_attending += attendance_gain(k_neighbor+1, pi, beta, L_day, gamma, c, v) - attendance_gain(k_neighbor, pi, beta, L_day, gamma, c, v)

    # The gain of SWITCHING: attending's gain if the person is now home,
    # minus it if they now attend.
    return gain_of_attending if not person_attends else -gain_of_attending


def social_repair(graph, signals, pi, beta, L_day, gamma, c, v, rng, max_sweeps=1000, movable=None):
    """Raise the group's one-day payoff by asynchronous single switches.

    The same loop as best_response_repair (a fresh random order over all N
    people each sweep from rng, fixed people skipped, switches applied at
    once, stop after a sweep with no switch), with one change: a movable
    person switches when the switch raises the GROUP payoff
    (social_switch_gain > 1e-12), not their own. The result is a local
    optimum of the daily CE's objective over the movable people, given the
    fixed letters: no single movable person's switch helps the group. It is
    usually NOT a Nash equilibrium: people told H may gain from attending.
    Every switch raises the group payoff and there are finitely many
    profiles, so the loop stops.

    Returns (profile string, converged), as best_response_repair does.
    """
    profile = list(signals)
    if movable is None:
        movable = np.ones(graph.number_of_nodes(), dtype=bool)
    for _ in range(max_sweeps):
        switched = False
        for person in rng.permutation(graph.number_of_nodes()):
            if not movable[person]:
                continue
            # Fill `...`: the condition "switching this person now strictly
            # raises the group payoff": social_switch_gain on the CURRENT
            # profile (graph, profile, person, pi, beta, L_day, gamma, c, v),
            # above 1e-12.
            if social_switch_gain(graph, profile, person, pi, beta, L_day, gamma, c, v) > 1e-12:
                profile[person] = "A" if profile[person] == "H" else "H"
                switched = True
        if not switched:
            return "".join(profile), True
    return "".join(profile), False


def train_scenarios_repaired(graph, groups, pi, beta, L_day, gamma, c, v, n_steps, seed, *,
                             n_scenarios=4, step_size=0.5, check_every=500, n_eval=400, init_noise=0.5):
    """REINFORCE for a scenario lottery whose draws are repaired into pure Nash equilibria.

    Same family and updates as train_scenarios_primal_dual (hidden scenario
    z, then one level per community, then who is told A), with one change:
    the drawn signals go through best_response_repair before they are sent,
    and the reward is the one-day objective of the REPAIRED profile (the
    daily CE's objective, minus extra_cost_with_contact_value).
    No obedience prices and no mu are needed: a repaired profile is a pure
    equilibrium, so nobody gains from ignoring it and the reward is what
    people actually get. The repair is part of the environment: its random
    order comes from its own stream and is not a choice of the policy, so
    the policy gradient still only involves log P(z) and log P(levels | z).
    The kept lottery is the one with the best score, the mean reward of
    n_eval fresh repaired draws.
    Returns (score, weights, components) of the kept lottery.
    """
    groups = np.asarray(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    params = dict(pi=pi, beta=beta, L_day=L_day, gamma=gamma, c=c, v=v)
    # Five streams: scenario/level choice, who is told A, initial logits,
    # evaluation draws, and the repair order during training.
    level_rng, people_rng, init_rng, eval_rng, repair_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]

    scenario_logits = np.zeros(n_scenarios)
    component_logits = [[init_rng.normal(0.0, init_noise, size + 1) for size in sizes]
                        for _ in range(n_scenarios)]
    baseline = 0.0
    best = (None, None, None)

    for step in range(n_steps):
        weights = softmax_policy(scenario_logits)
        components = [[softmax_policy(x) for x in comp] for comp in component_logits]
        z = level_rng.choice(n_scenarios, p=weights)
        levels = [level_rng.choice(len(q), p=q) for q in components[z]]
        signals = draw_profile_from_levels(groups, levels, people_rng)

        # Fill `...`: the profile actually sent, one call to
        # best_response_repair (graph, signals, **params, rng=repair_rng);
        # it returns (profile, converged), keep the profile.
        sent, _ = best_response_repair(graph, signals, **params, rng=repair_rng)
        # Fill `...`: the reward of the sent profile, the daily CE's one-day
        # objective (minus extra_cost_with_contact_value of `sent`, **params).
        reward = -extra_cost_with_contact_value(graph, sent, **params)

        # REINFORCE with a running-mean baseline, as in train_scenarios_primal_dual.
        advantage = reward - baseline
        scenario_logits = scenario_logits + step_size * advantage * grad_log_softmax(scenario_logits, z)
        for j in range(len(sizes)):
            component_logits[z][j] = component_logits[z][j] + step_size * advantage * grad_log_softmax(
                component_logits[z][j], levels[j])
        baseline += 0.01 * (reward - baseline)

        # The last step is always checked, so a short run still keeps a lottery.
        if step % check_every == check_every - 1 or step == n_steps - 1:
            weights = softmax_policy(scenario_logits)
            components = [[softmax_policy(x) for x in comp] for comp in component_logits]
            values = []
            for _ in range(n_eval):
                zz = eval_rng.choice(n_scenarios, p=weights)
                lv = [eval_rng.choice(len(q), p=q) for q in components[zz]]
                repaired, _ = best_response_repair(graph, draw_profile_from_levels(groups, lv, eval_rng),
                                                   **params, rng=eval_rng)
                values.append(-extra_cost_with_contact_value(graph, repaired, **params))
            score = float(np.mean(values))
            if best[0] is None or score > best[0]:
                best = (score, weights.copy(), [[q.copy() for q in comp] for comp in components])

    return best


def repaired_profile_lottery(graph, groups, weights, components, pi, beta, L_day, gamma, c, v, rng, n_orders=100):
    """The repaired mechanism as a lottery over all_action_profiles(graph) (small networks only).

    Why: on 10 people the daily CE, the lookahead bound and the exact
    full-state evaluator all take a lottery over the 1,024 profiles
    (compare_tables_replicates, rl_exact_gap). Writing the repaired RL in the
    same form scores it with the same code, runs and seeds as the daily CE.
    The repaired mechanism draws a profile s from the scenario lottery
    (exact probabilities from mixture_to_profile_lottery) and then repairs it
    in a random order, so
        P(send s') = sum over s of P(draw s) * P(repair(s) = s'),
    where the first factor is exact and the second is estimated from
    n_orders repairs of s (each order drawn from rng). Every profile in the
    support is a pure equilibrium at pi, whatever the sampling error.
    Returns an array (2^N,) that sums to 1, in the order of all_action_profiles.
    """
    from network_game import all_action_profiles

    # all_action_profiles gives tuples of letters; best_response_repair returns
    # strings, so the lookup is keyed by the joined string.
    profiles = ["".join(profile) for profile in all_action_profiles(graph)]
    index = {profile: i for i, profile in enumerate(profiles)}
    drawn = mixture_to_profile_lottery(graph, groups, weights, components)
    drawn = drawn / drawn.sum()

    sent = np.zeros(len(profiles))
    for s, q in zip(profiles, drawn):
        if q <= 0:
            continue
        for _ in range(n_orders):
            repaired, converged = best_response_repair(graph, s, pi, beta, L_day, gamma, c, v, rng)
            if not converged:
                raise RuntimeError(f"best_response_repair did not converge from {s}.")
            # Fill `...`: add this repair's share of P(draw s) to the entry of
            # the repaired profile: each of the n_orders repairs carries
            # q / n_orders (use `index` to find the entry).
            sent[index[repaired]] += q / n_orders
    return sent


def level_obedience_lp(graph, groups, pi, beta, L_day, gamma, c, v):
    """Best OBEDIENT lottery over level vectors: the CE LP with levels as columns (small networks only).

    Answer key for step 3b. The daily CE's LP has one column per profile; here
    each column is a level vector m = (m_0, m_1, ...), and inside a column who
    attends is a uniform subset (draw_profile_from_levels). The lottery q(m)
    is JOINT over communities, so it is the best any level mechanism can do.

    Objective (maximize): sum_m q(m) * values[m], values from exact_level_values.
    Obedience, one row per person i and signal s, the same form as the CE LP
    (game/network_game.py) before dividing by P(signal):
        sum_m q(m) * P(i told s | m) * E[deviation_gain(s, k_i) | i told s, m] <= 0.
    With m fixed, neighbor_count_distribution with point-mass level vectors
    gives P(k_i | i told s, m), and P(i told A | m) = m_own / size_own.

    Returns (value, q, columns): the optimal expected reward, the lottery q as
    an array over `columns`, and the list of level vectors in column order.
    """
    groups = np.asarray(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    columns = list(product(*[range(size + 1) for size in sizes]))
    values = exact_level_values(graph, groups, pi, beta, L_day, gamma, c, v)
    objective = np.array([values[m] for m in columns])

    rows = []
    for person in graph.nodes:
        own = groups[person]
        for signal in "AH":
            row = []
            for m in columns:
                told = m[own] / sizes[own] if signal == "A" else (sizes[own] - m[own]) / sizes[own]
                if told == 0:
                    row.append(0.0)   # nobody in this column gets this signal
                    continue
                point_masses = [np.eye(size + 1)[level] for size, level in zip(sizes, m)]
                distribution = neighbor_count_distribution(graph, groups, person, signal, point_masses)
                expected_gain = distribution @ np.array(
                    [deviation_gain(signal, x, pi, beta, L_day, gamma, c, v) for x in range(len(distribution))])
                # Fill `...`: this column's coefficient in the obedience row:
                # P(i told s | m) times the expected gain given (s, m).
                row.append(told * expected_gain)
            rows.append(row)

    # linprog MINIMIZES c @ q, so to maximize the expected reward pass its negative.
    # Fill `...`: the vector to minimize (built from `objective`).
    result = linprog(c=-objective, A_ub=np.array(rows), b_ub=np.zeros(len(rows)),
                     A_eq=np.ones((1, len(columns))), b_eq=np.array([1.0]), bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(f"level LP failed: {result.message}")
    q = np.maximum(result.x, 0.0)
    return float(objective @ q), q / q.sum(), columns


def exact_v1_value(graph, groups, level_probs, pi, beta, L_day, gamma, c, v):
    """Exact expected reward of a product level lottery when people respond with V1 (small networks only).

    Lists every level vector and every subset, applies respond_v1 with the
    gains of this lottery, and scores the ACTUAL actions. This is how every
    learned lottery is graded: obedience is not assumed.
    """
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == j) for j in range(groups.max() + 1)]
    gains = level_deviation_gains(graph, groups, level_probs, pi, beta, L_day, gamma, c, v)
    total = 0.0
    for levels in product(*[range(len(probs)) for probs in level_probs]):
        weight = np.prod([probs[m] for probs, m in zip(level_probs, levels)])
        if weight == 0:
            continue
        rewards = []
        for chosen in product(*[combinations(m, level) for m, level in zip(members, levels)]):
            signals = ["H"] * len(groups)
            for subset in chosen:
                for person in subset:
                    signals[person] = "A"
            actions = respond_v1(signals, gains)
            rewards.append(-extra_cost_with_contact_value(graph, actions, pi, beta, L_day, gamma, c, v))
        total += weight * np.mean(rewards)
    return float(total)


def obedience_rows(groups, level_probs, gains):
    """Unnormalized obedience terms P(i told s) * E[gain | i told s]: array (N, 2), the CE LP's rows."""
    groups = np.asarray(groups)
    rows = np.zeros(gains.shape)
    for person, community in enumerate(groups):
        probs = np.asarray(level_probs[community])
        told_a = probs @ (np.arange(len(probs)) / (len(probs) - 1))   # P(told A) = E[m] / size
        rows[person] = [told_a * gains[person, 0], (1 - told_a) * gains[person, 1]]
    return rows


def train_levels_primal_dual(graph, groups, pi, beta, L_day, gamma, c, v, n_steps, seed, *,
                             step_size=0.5, dual_step=2.0, margin=0.002, dual_every=20, check_every=500):
    """Constrained REINFORCE (primal-dual): learn an obedient level lottery.

    Plain REINFORCE fails once people may ignore the signal: at the uniform
    start everybody stays home whatever they are told, so the reward is flat
    and the gradient is zero. Instead we copy what the CE LP does, by sampling:
        maximize E[reward]  subject to  row_{i,s}(lottery) <= 0 for every i, s,
    where row_{i,s} = P(i told s) * E[deviation_gain | i told s] (obedience_rows).
    The Lagrangian turns the constraints into a penalty with prices lambda >= 0:
        L = E[ reward(profile) - sum_i lambda_{i, s_i} * deviation_gain(s_i, k_i) ],
    because the expectation of 1[s_i = s] * deviation_gain(s, k_i) over the
    lottery is exactly row_{i,s}. So the policy step is ordinary REINFORCE on
    the PENALIZED reward (everyone assumed to obey, as in the CE LP), and the
    dual step raises a price when its row is violated:
        lambda <- max(0, lambda + dual_step * (row + margin)).
    The margin asks for a little slack (row <= -margin), so that the learned
    lottery stays obedient after the small wobble of stochastic updates.

    Every check_every steps the exact gains are checked; the best lottery so
    far that is fully obedient (no strict gain from switching) is kept.
    Returns (best_value_assuming_obedience, best_level_probs) or (None, None).
    """
    groups = np.asarray(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    params = dict(pi=pi, beta=beta, L_day=L_day, gamma=gamma, c=c, v=v)
    level_seed, people_seed = np.random.SeedSequence(seed).spawn(2)
    level_rng = np.random.default_rng(level_seed)
    people_rng = np.random.default_rng(people_seed)

    thetas = [np.zeros(size + 1) for size in sizes]
    prices = np.zeros((len(groups), 2))   # lambda_{i, s}, column 0 = "A", 1 = "H"
    baseline = 0.0
    best_value, best_probs = None, None
    recent = []   # obedient-reward samples since the last check

    for step in range(n_steps):
        level_probs = [softmax_policy(theta) for theta in thetas]
        levels = [level_rng.choice(len(probs), p=probs) for probs in level_probs]
        signals = draw_profile_from_levels(groups, levels, people_rng)
        reward = -extra_cost_with_contact_value(graph, signals, **params)
        recent.append(reward)

        # Each person's gain from switching in this draw, if everyone else obeys.
        switch_gains = np.array([deviation_gain(signals[i], count_attending_neighbors(graph, signals, i), **params)
                                 for i in range(len(groups))])
        columns = np.array([0 if signal == "A" else 1 for signal in signals])

        # Fill `...`: the penalized reward, reward minus the sum over people of
        # (their price for the signal they got) * (their switch gain). The prices
        # for this draw are prices[np.arange(len(groups)), columns].
        penalized = reward - np.sum(prices[np.arange(len(groups)), columns] * switch_gains)

        for j in range(len(thetas)):
            thetas[j] = thetas[j] + step_size * (penalized - baseline) * grad_log_softmax(thetas[j], levels[j])
        # A moving average follows the penalized reward as the prices change.
        baseline += 0.01 * (penalized - baseline)

        if step % dual_every == 0:
            gains = level_deviation_gains(graph, groups, level_probs, **params)
            rows = obedience_rows(groups, level_probs, gains)
            # Fill `...`: the dual step from the docstring, kept at >= 0 with np.maximum.
            prices = np.maximum(0.0, prices + dual_step * (rows + margin))

        if step % check_every == check_every - 1:
            level_probs = [softmax_policy(theta) for theta in thetas]
            gains = level_deviation_gains(graph, groups, level_probs, **params)
            value = float(np.mean(recent))
            recent = []
            if gains.max() <= 1e-12 and (best_value is None or value > best_value):
                best_value, best_probs = value, [probs.copy() for probs in level_probs]

    return best_value, best_probs


def level_lottery_to_profile_lottery(graph, groups, level_probs):
    """Write a product level lottery as a lottery over all_action_profiles(graph) (small networks only).

    Why: the benchmark (compare_tables_once in lookahead_ce.py) runs any table
    of profile lotteries with the same SIS draws and the same V1 response as
    the daily CE. Writing the RL lottery in that form lets the RL recommender
    go through exactly the same simulator, paired with the daily CE.

    A profile whose community j has m_j people attending is drawn when
    community j picks level m_j (probability level_probs[j][m_j]) AND that
    exact subset is chosen among the C(size_j, m_j) equally likely subsets. The
    communities are independent, so
        P(profile) = prod_j level_probs[j][m_j] / C(size_j, m_j).
    """
    from network_game import all_action_profiles

    groups = np.asarray(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    probabilities = []
    for profile in all_action_profiles(graph):
        probability = 1.0
        for j, size in enumerate(sizes):
            # Number of community j's members who attend in this profile.
            m = sum(1 for person in np.flatnonzero(groups == j) if profile[person] == "A")
            # Fill `...`: multiply in community j's factor from the formula above
            # (math.comb is imported as comb).
            probability *= level_probs[j][m] / comb(size, m)
        probabilities.append(probability)
    return np.array(probabilities)


# ---------------------------------------------------------------------------
# Scenario lotteries (mixtures of product lotteries).
#
# Why: a product lottery draws each community's level independently, so it
# cannot avoid "every community low at once". At pi = 0.3..0.7 (v = 0.14) the
# best obedient level lottery puts zero weight on (0, 0) but positive weight
# on (0, 1) and (1, 0): the two cliques must be negatively correlated, and no
# product lottery is obedient there. A scenario lottery first draws a hidden
# scenario z (probability weights[z]) and then draws levels from the product
# lottery components[z]. With enough scenarios it can express any correlation
# between communities, and it still scales: Z x J small softmaxes.
# People see only their own signal and the public lottery, never z.
# ---------------------------------------------------------------------------


def signal_probability(groups, person, signal, level_probs):
    """P(person told `signal`) under one product lottery: E[m_own] / size, or its complement."""
    groups = np.asarray(groups)
    probs = np.asarray(level_probs[groups[person]], dtype=float)
    told_a = probs @ (np.arange(len(probs)) / (len(probs) - 1))
    return told_a if signal == "A" else 1.0 - told_a


def mixture_neighbor_count_distribution(graph, groups, person, signal, weights, components):
    """P(k = x | own signal) under a scenario lottery, for the neighbors told A.

    The person does not see z, so they first update their belief about it by
    Bayes' rule, exactly as neighbor_count_distribution updates the own
    community's level:
        P(z | signal) is proportional to weights[z] * P(signal | z).
    Given z, the lottery is the product lottery components[z], whose count
    distribution neighbor_count_distribution already gives. So
        P(k | signal) = sum_z P(z | signal) * P(k | signal, z).
    Every component gives an array of the same length (degree + 1), so the
    arrays can be added directly.
    Returns None when no scenario ever sends this signal to this person.
    """
    weights = np.asarray(weights, dtype=float)

    # Fill `...`: the Bayes numerator for every scenario, an array (Z,):
    # weights[z] * signal_probability(groups, person, signal, components[z]).
    numerators = np.array([weights[z] * signal_probability(groups, person, signal, components[z]) for z in range(len(components))])
    if numerators.sum() <= 0:
        return None
    posterior = numerators / numerators.sum()

    total = np.zeros(graph.degree(person) + 1)
    for z, component in enumerate(components):
        if posterior[z] > 0:
            # Fill `...`: add this scenario's count distribution, weighted by its
            # posterior. neighbor_count_distribution(graph, groups, person, signal, component)
            # is P(k | signal, z).
            total += posterior[z] * neighbor_count_distribution(graph, groups, person, signal, component)
    return total


def mixture_deviation_gains(graph, groups, weights, components, pi, beta, L_day, gamma, c, v):
    """Gains from switching and signal probabilities under a scenario lottery.

    Returns (gains, told), both arrays (N, 2) with column 0 = "A", 1 = "H":
        gains[i, s] = E[deviation_gain(s, k_i) | i told s]   (0 if never told s),
        told[i, s]  = P(i told s) = sum_z weights[z] * P(i told s | z).
    Same reasoning as level_deviation_gains, with the count distribution from
    mixture_neighbor_count_distribution.
    """
    n_people = graph.number_of_nodes()
    gains = np.zeros((n_people, 2))
    told = np.zeros((n_people, 2))
    for person in graph.nodes:
        for column, signal in enumerate("AH"):
            # Fill `...`: P(person told signal), averaged over scenarios with
            # their weights (signal_probability gives P(signal | z)).
            told[person, column] = sum(weights[z] * signal_probability(groups, person, signal, components[z]) for z in range(len(components)))
            distribution = mixture_neighbor_count_distribution(graph, groups, person, signal, weights, components)
            if distribution is None:
                continue
            gains[person, column] = distribution @ np.array(
                [deviation_gain(signal, x, pi, beta, L_day, gamma, c, v) for x in range(len(distribution))])
    return gains, told


def expected_ignores(gains, told):
    """Expected number of people per day who ignore their signal under V1.

    Person i told s ignores it exactly when gains[i, s] > 1e-12 (respond_v1),
    so the expected count is sum over i, s of P(i told s) * 1[gains[i, s] > 1e-12].
    The recommender is charged mu = 0.01 per expected ignore: small enough to
    only break ties between lotteries with nearly the same payoff, so among
    those it prefers the one people actually follow. mu = 0.001 was too weak
    to be learned through the REINFORCE noise (ignores did not fall); the
    benchmark runs mu = 0 next to mu = 0.01 to check no payoff is traded away.
    """
    # Fill `...`: the sum in the docstring, in one line with numpy (a boolean
    # array times a float array is fine: True counts as 1).
    return float(np.sum(told * (gains > 1e-12)))


def mixture_to_profile_lottery(graph, groups, weights, components):
    """A scenario lottery over all_action_profiles(graph): the weighted sum of its product expansions."""
    return sum(w * level_lottery_to_profile_lottery(graph, groups, comp) for w, comp in zip(weights, components))


def exact_v1_value_profiles(graph, probabilities, pi, beta, L_day, gamma, c, v):
    """Exact expected reward of ANY profile lottery under V1, using the benchmark's own gain function.

    Returns (value, expected_ignores). Used to grade the scenario RL with code
    it never saw: conditional_deviation_gain from game/multiday_game.py.
    """
    from multiday_game import conditional_deviation_gain
    from network_game import all_action_profiles

    profiles = all_action_profiles(graph)
    probabilities = np.asarray(probabilities, dtype=float)
    gains = {}
    for person in graph.nodes:
        for signal in "AH":
            mass = sum(q for prof, q in zip(profiles, probabilities) if prof[person] == signal)
            gains[person, signal] = (conditional_deviation_gain(graph, probabilities, person, signal,
                                                                pi, beta, L_day, gamma, c, v) if mass > 1e-15 else 0.0)
    value, ignores = 0.0, 0.0
    for prof, q in zip(profiles, probabilities):
        if q <= 0:
            continue
        actions = "".join(a if gains[i, a] <= 1e-12 else ("A" if a == "H" else "H") for i, a in enumerate(prof))
        value += q * -extra_cost_with_contact_value(graph, actions, pi, beta, L_day, gamma, c, v)
        ignores += q * sum(x != y for x, y in zip(actions, prof))
    return value / probabilities.sum(), ignores / probabilities.sum()


def train_scenarios_primal_dual(graph, groups, pi, beta, L_day, gamma, c, v, n_steps, seed, *,
                                n_scenarios=4, mu=0.01, step_size=0.5, dual_step=2.0, margin=0.002,
                                dual_every=20, check_every=500, n_eval=400, init_noise=0.5):
    """Primal-dual REINFORCE for a scenario lottery, with the follow-rate tie-breaker mu.

    Same as train_levels_primal_dual, plus:
      - the action is (scenario z, levels), so log P = log weights[z] +
        sum_j log components[z][j][m_j]; the scenario logits and the logits of
        the drawn scenario's components get REINFORCE updates, the other
        scenarios' components do not (their levels were not drawn);
      - the components start at small random logits (init_noise) so the
        scenarios are not identical copies at the start;
      - the penalized reward also subtracts mu per person whose signal would
        be ignored (gain > 1e-12 under the current gains table);
      - the kept lottery is the one with the best SCORE, an estimate of the
        V1 value (n_eval simulated days where people respond with respond_v1)
        minus mu * expected_ignores. Strict obedience is not required:
        people are free to ignore, and the score counts what they actually do.
    This needs only sampling plus the exact gains, so it also runs at N = 200.
    Returns (score, weights, components) of the kept lottery.
    """
    groups = np.asarray(groups)
    n_people = len(groups)
    sizes = [int((groups == j).sum()) for j in range(groups.max() + 1)]
    params = dict(pi=pi, beta=beta, L_day=L_day, gamma=gamma, c=c, v=v)
    # Four streams: scenario/level choice, who attends, initial logits, evaluation draws.
    level_rng, people_rng, init_rng, eval_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]

    scenario_logits = np.zeros(n_scenarios)
    component_logits = [[init_rng.normal(0.0, init_noise, size + 1) for size in sizes]
                        for _ in range(n_scenarios)]
    prices = np.zeros((n_people, 2))
    gains = np.zeros((n_people, 2))   # refreshed every dual_every steps
    baseline = 0.0
    best = (None, None, None)

    for step in range(n_steps):
        weights = softmax_policy(scenario_logits)
        components = [[softmax_policy(x) for x in comp] for comp in component_logits]
        z = level_rng.choice(n_scenarios, p=weights)
        levels = [level_rng.choice(len(q), p=q) for q in components[z]]
        signals = draw_profile_from_levels(groups, levels, people_rng)
        reward = -extra_cost_with_contact_value(graph, signals, **params)

        switch_gains = np.array([deviation_gain(signals[i], count_attending_neighbors(graph, signals, i), **params)
                                 for i in range(n_people)])
        columns = np.array([0 if signal == "A" else 1 for signal in signals])
        # People in this draw whose signal the current gains table says they ignore.
        ignored_now = np.sum(gains[np.arange(n_people), columns] > 1e-12)

        # Fill `...`: the penalized reward of train_levels_primal_dual (reward minus
        # prices times switch gains), minus mu times ignored_now.
        penalized = reward - np.sum(prices[np.arange(n_people), columns] * switch_gains) - mu * ignored_now

        advantage = penalized - baseline
        scenario_logits = scenario_logits + step_size * advantage * grad_log_softmax(scenario_logits, z)
        for j in range(len(sizes)):
            component_logits[z][j] = component_logits[z][j] + step_size * advantage * grad_log_softmax(
                component_logits[z][j], levels[j])
        baseline += 0.01 * (penalized - baseline)

        if step % dual_every == 0:
            gains, told = mixture_deviation_gains(graph, groups, weights, components, **params)
            prices = np.maximum(0.0, prices + dual_step * (told * gains + margin))

        # The last step is always checked, so a short run (n_steps < check_every) still keeps a lottery.
        if step % check_every == check_every - 1 or step == n_steps - 1:
            weights = softmax_policy(scenario_logits)
            components = [[softmax_policy(x) for x in comp] for comp in component_logits]
            gains, told = mixture_deviation_gains(graph, groups, weights, components, **params)
            # Monte Carlo V1 value: draw days from the lottery, let people respond.
            values = []
            for _ in range(n_eval):
                zz = eval_rng.choice(n_scenarios, p=weights)
                lv = [eval_rng.choice(len(q), p=q) for q in components[zz]]
                drawn = draw_profile_from_levels(groups, lv, eval_rng)
                values.append(-extra_cost_with_contact_value(graph, respond_v1(drawn, gains), **params))
            # Fill `...`: the score, the mean of `values` minus mu times the
            # expected ignores of this lottery (expected_ignores(gains, told)).
            score = float(np.mean(values)) - mu * expected_ignores(gains, told)
            if best[0] is None or score > best[0]:
                best = (score, weights.copy(), [[q.copy() for q in comp] for comp in components])

    return best


def nearest_cell(grid, k):
    """The trained infected count in `grid` closest to today's count k (ties go to the smaller one)."""
    grid = np.asarray(grid)
    # Fill `...`: the grid entry with the smallest |grid - k| (np.argmin returns
    # the first minimum, which is the smaller count on a tie).
    return int(grid[np.argmin(np.abs(grid - k))])


def run_rl_trajectory(graph, groups, initial_infected, table, days, beta, gamma, L_day, c, v,
                      recommendation_rng, sis_rng, *, infection_draws_by_day=None, recovery_draws_by_day=None,
                      belief="lottery", mechanism="lottery", strategies=None, imitation_rng=None,
                      label_expiry=None, case_price_scale=1.0, switch_prob=0.0, switch_rng=None,
                      switch_days=None, switch_target="random", cohort_groups=None, cohort_alternate=True,
                      rotation_days=None, switch_policy=None, introductions_by_day=None, type_flips_by_day=None,
                      community_rule=None, case_signal=None):
    """Play a scenario-lottery table on the simulator for `days` days, any network size.

    Round 11: introductions_by_day and type_flips_by_day are None or boolean
    arrays (days, N) from daily_event_mask (game/multiday_game.py), row d used
    on day d. Introductions go into run_one_day (outside infections at the end
    of the day). Type flips act only under V3 (strategies given), at the end
    of the day after imitation; under V1 there are no types, so they are ignored.

    table: dict {trained count k: (weights, components)}. Like the daily CE,
    the recommender sees only today's infected count k and uses the lottery
    trained at the nearest count in the table (at N = 200 only a grid of k is
    trained). People respond with the V1 rule using the TRUE prevalence
    pi = k / N and the public lottery: if the nearest cell's lottery is not
    obedient at the true pi, they ignore it where it pays, and that is scored.
    Disease and payoffs use run_one_day, the benchmark's code, with the paired
    SIS draws. Outputs match run_lookahead_trajectory (no willingness, V1),
    so summarize_trajectory can read them.

    belief (Round 8): what a person assumes about neighbors when deciding.
      "lottery" (default, Report 7): neighbors follow their signals, so the
          gain is the expected gain under the public lottery (gains_cache).
      "b1": neighbors repeat what they actually did on the person's last day
          with the same signal (last_same_signal_counts, respond_b1); the
          lottery gain is only the fallback for a signal never received before.
    The belief changes only how people respond; the recommender, its random
    draws and the SIS draws are the same, so the two beliefs are paired.

    mechanism (Round 8): what the recommender sends.
      "lottery" (default, Report 7): the drawn signals as they are.
      "repaired": the drawn signals after best_response_repair at today's pi,
          a pure Nash equilibrium (the table should come from
          train_scenarios_repaired). The repair order is drawn from
          recommendation_rng, so it needs no new stream. The fallback gain
          (lottery belief, or (b1) for a first-time signal) is then 0 for
          everyone: every profile this mechanism can send at today's pi is an
          equilibrium, so E[gain | own signal] averages terms that are all
          <= 1e-12, and following is a best response. Computing the
          expectation by sampling would give the same decisions.
      "random_repaired" (Round 9 benchmark): ignore the table; each day draw
          a fair-coin profile and repair it (draw_random_pure_nash). Same
          fallback gain of 0, same repair, same stream as "repaired".
      "follower_repaired" (Round 9, step 3; V3 only): like "random_repaired",
          but the recommender also sees past actual actions. It labels people
          by update_type_labels, fixes those labeled S at what they would do as
          self-deciders today, and repairs only the others (F or unknown)
          given those fixed actions. Two more outputs are returned (sixth and
          seventh): the labels used on each day 0..days-1 and who was fixed
          on each day, for the accuracy diagnostics.
          label_expiry: None (never) or m, the days an S label stays in force
          after the test that set it (see the comment in the loop). m = 0
          fixes nobody (every label is at least 1 day old when it is used),
          so the labels are kept for the diagnostics but never act.
      "social_repaired" (Round 9 exploration, test of H2; V3 only): exactly
          "follower_repaired", then one more step before sending: the
          repaired profile goes through social_repair over the same movable
          people, so it raises the group's one-day payoff (the daily CE
          objective) instead of stopping at an equilibrium. Fixed people keep
          their predicted actions. The result is usually not an equilibrium,
          so it is only meaningful under V3, where followers take their
          signal whatever it costs them (the zero fallback gain is never
          read). Same seven outputs as "follower_repaired".
          case_price_scale (Round 9 exploration, dynamic test): kappa >= 1
          multiplies the price of a new case in the social repair's objective
          only, from L_day / gamma to kappa * L_day / gamma (attendance_gain
          uses L_day only in that term, so passing kappa * L_day does exactly
          this). kappa = 1 is the one-day objective; kappa > 1 also charges a
          case for the onward cases it starts before the horizon ends, which
          the one-day objective ignores. Payoffs, the private repair and
          everyone's decisions keep the true L_day.
      "switched_repaired" (Round 10, step 2; V3 only): exactly
          "random_repaired" (same coins and repair order from
          recommendation_rng), then switch_attenders_home with switch_prob
          and N uniforms drawn from switch_rng every day. switch_prob = 0
          therefore reproduces "random_repaired" run for run. The sent profile
          is usually not an equilibrium, so it needs V3 (the zero fallback
          gain is never read there).
          switch_days (Round 10, step 3a): None switches on every day; T
          switches only on days 0..T-1 (switch_prob 0 afterwards). The
          uniforms are still drawn every day, so days >= T leave the stream
          where it would be and the rule is pure Nash from day T on.
          switch_target (Round 10, step 3a): "random" (switch_attenders_home,
          step 2) or "contacts" (switch_attenders_by_contacts: the same number
          of people, chosen by most attending neighbors).
          switch_policy (Round 10, step 3b): None, or a callable
          (day, k, follow_yesterday) -> share in [0, 1] that replaces
          switch_prob and switch_days on every day (see switch_policy_rl.py).
      "cohort_repaired" (Round 10, mechanism check; V3 only): each day start
          from TODAY's rotation profile of cohort_groups (fixed_rotation_actions)
          and repair it into a pure Nash equilibrium (repair order from
          recommendation_rng). Cohort structure without any sacrifice.
      "cohort_switched" (Round 10, mechanism check; V3 only): the
          "random_repaired" draw, then switch_attenders_in_group with
          switch_prob, N uniforms from switch_rng every day, and eligible =
          rotation_home_mask(schedule of cohort_groups, day, cohort_alternate).
      "rotation_then_ne" (Round 10, mechanism check; V3 only): on days
          0..rotation_days-1 send TODAY's rotation profile of cohort_groups
          as it is (no repair, exactly what fixed rotation announces); from
          day rotation_days on send the random pure Nash draw of
          "random_repaired" (coins and repair order from recommendation_rng,
          used only on those days). rotation_days=None sends rotation on
          every day, which must reproduce the rotation row run for run.
      "community_rotation" (Round 11, step 2; V3 only): each morning
          community_rule(day, counts, follow) says which communities rotate
          today (counts = infected per community at the start of the day,
          follow = yesterday's follow rate per community, 1.0 on day 0;
          `groups` holds each person's community). Rotating communities get
          TODAY's letters of the cohort_groups rotation, sent as they are.
          If every community rotates, that is the whole profile and no random
          number is used (as "rotation_then_ne" on its rotation days).
          Otherwise everyone gets the fair coin of draw_random_pure_nash, the
          rotating people's letters are overwritten by the rotation, and the
          profile is repaired with only the non-rotating people movable. With
          no community rotating this is draw_random_pure_nash itself, so the
          rule "never" reproduces "random_repaired" and "first_days" T
          reproduces "rotation_then_ne" T, run for run.

    strategies (Round 8, behavior V3): None is V1 (everyone responds with the
    belief above). Otherwise a 0/1 array from initial_willingness(..., "v3"):
    followers (1) take their signal, self-deciders (0) ignore it and use the
    no-recommendation rule on yesterday's actual actions (day 0: everyone
    attended), exactly as actions_from_strategies does for the daily CE and
    rotation. At the end of each day everyone copies the strategy of one
    random neighbor who earned strictly more (update_willingness, drawn from
    imitation_rng). Under V3 the belief is not used: followers follow.
    With strategies, a fifth output is returned: the strategy array used on
    each day 0..days (the last row is after the final update), as the
    willingness history of run_fixed_rotation_trajectory.

    case_signal (Round 12, step 2; "community_rotation" only): None keeps
    Round 11's signal (the true infected count per community). Otherwise a
    case_signal.CaseSignal built for THIS run: every morning, before the rule
    is asked, observe(day, infected) is called with the start-of-day state, and
    the rule gets the planner's own signal O (D7) as its case count. A rule (or
    policy) with needs_signal = True also gets neighbor=N (D5) and trend=T (D6).
    With detect_prob 1 and delay 0, O is the true count, so every Round 11 row
    is reproduced (gate R1). Only the planner's view changes: infections,
    payoffs, the follow rate, the pure Nash repair (people respond to the true
    risk, as in every round) and the exposure rule (step 2b) are untouched.
    """
    from multiday_game import actions_from_strategies, random_type_flips, run_one_day, update_willingness

    n_people = graph.number_of_nodes()
    grid = sorted(table)
    gains_cache = {}   # k -> gains table; it depends only on (cell lottery, pi = k / N)

    infected = initial_infected.copy()
    infection_history = [infected.copy()]
    payoff_history, recommendation_history, action_history = [], [], []
    if strategies is not None:
        if imitation_rng is None:
            raise ValueError("V3 (strategies given) needs imitation_rng.")
        strategies = np.asarray(strategies, dtype=float).copy()
        strategy_history = [strategies.copy()]
        # Day 0 starts from everyone attending, as in run_fixed_rotation_trajectory.
        previous_actions = "A" * n_people
    # Both mechanisms that label people from past behavior share one code path.
    labeling = mechanism in ("follower_repaired", "social_repaired")
    if mechanism in ("switched_repaired", "cohort_switched") and (strategies is None or switch_rng is None):
        raise ValueError(f"mechanism {mechanism!r} sends non-equilibrium profiles, so it needs V3 "
                         "strategies, and it needs switch_rng.")
    if mechanism in ("cohort_repaired", "cohort_switched", "rotation_then_ne", "community_rotation"):
        if strategies is None or cohort_groups is None:
            raise ValueError(f"mechanism {mechanism!r} is a V3 mechanism and needs cohort_groups.")
        from multiday_game import fixed_rotation_actions
        cohort_schedule = fixed_rotation_actions(cohort_groups, days)
    if case_signal is not None and mechanism != "community_rotation":
        raise ValueError("case_signal is only read by mechanism 'community_rotation'.")
    if mechanism == "community_rotation":
        if community_rule is None:
            raise ValueError("mechanism 'community_rotation' needs community_rule.")
        communities = np.asarray(groups, dtype=int)
        n_communities = int(communities.max()) + 1
        community_sizes = np.bincount(communities, minlength=n_communities)
        # Step 2b: only a rule that asks for it gets the cross-community exposure.
        if getattr(community_rule, "needs_exposure", False):
            cross_source, cross_target = cross_community_edges(graph, communities)
    if labeling:
        if strategies is None:
            raise ValueError(f"mechanism {mechanism!r} plans for self-deciders, so it needs V3 strategies.")
        from multiday_game import actions_without_recommendations
        # Everyone is untested on day 0. label_history[d] = labels used on day d,
        # fixed_history[d] = who was fixed as a likely self-decider on day d.
        labels = np.full(n_people, UNKNOWN_TYPE)
        label_history, fixed_history = [], []
        # Days since the test that set each label (meaningless while unknown).
        # A label set by the test on day d has age 1 on day d + 1.
        label_age = np.zeros(n_people, dtype=int)

    for day in range(days):
        infection_draws = None if infection_draws_by_day is None else infection_draws_by_day[day]
        recovery_draws = None if recovery_draws_by_day is None else recovery_draws_by_day[day]
        introductions = None if introductions_by_day is None else introductions_by_day[day]

        k = int(infected.sum())
        pi = k / n_people
        weights, components = table[nearest_cell(grid, k)]
        if k not in gains_cache:
            if mechanism == "lottery":
                gains_cache[k], _ = mixture_deviation_gains(graph, groups, weights, components,
                                                            pi, beta, L_day, gamma, c, v)
            elif mechanism in ("repaired", "random_repaired", "follower_repaired", "social_repaired",
                               "switched_repaired", "cohort_repaired", "cohort_switched", "rotation_then_ne",
                               "community_rotation"):
                gains_cache[k] = np.zeros((n_people, 2))   # see the docstring
            else:
                raise ValueError(f"Unknown mechanism {mechanism!r}; expected 'lottery', 'repaired', "
                                 "'random_repaired', 'follower_repaired', 'social_repaired' or "
                                 "'switched_repaired'.")

        if labeling:
            # Round 9, step 3. What each person would do today as a
            # self-decider: the no-recommendation rule on yesterday's actual
            # actions at today's pi, exactly the rule actions_from_strategies
            # applies to the true self-deciders below.
            predicted_self = np.array(list(actions_without_recommendations(
                graph, previous_actions, pi, beta, L_day, gamma, c, v)))
            # People labeled S are fixed at their predicted action: whatever
            # their true type, they then act as predicted (an F follows that
            # signal, an S plays it anyway). F and unknown people are movable.
            # A fixed person's signal equals predicted_self, so they are never
            # tested again; imitation can meanwhile turn them into followers.
            # label_expiry = m keeps an S label in force only for m days after
            # the test that set it; after that the person is movable again
            # (treated like F), so the next signal that differs from
            # predicted_self tests them. label_expiry = None never expires
            # (the recommender as Wayne specified it).
            if label_expiry is None:
                fixed = labels == 0
            else:
                # Fill `...`: the boolean array of people labeled S whose
                # label is at most label_expiry days old (labels == 0 and
                # label_age <= label_expiry).
                fixed = (labels == 0) & (label_age <= label_expiry)
            # Same fair coin as draw_random_pure_nash, so with nobody fixed the
            # random stream is used exactly as in "random_repaired".
            start = np.where(recommendation_rng.random(n_people) < 0.5, "A", "H")
            # Fill `...`: overwrite the fixed people's letters in `start` with
            # their predicted actions (boolean indexing on both sides).
            start[fixed] = predicted_self[fixed]
            recommendations, converged = best_response_repair(graph, start, pi, beta, L_day, gamma, c, v,
                                                              recommendation_rng, movable=~fixed)
            if not converged:
                raise RuntimeError(f"follower repair did not converge on day {day} (k = {k}).")
            if mechanism == "social_repaired":
                # Test of H2: from the equilibrium just found, keep switching
                # movable people while a switch raises the group payoff. The
                # fixed (likely S) people stay at predicted_self, because the
                # recommender expects them to act that way whatever it sends.
                # The switch order comes from recommendation_rng, after the
                # private repair, so the draws up to here are those of
                # "follower_repaired" with the same expiry on the same day.
                # Fill `...`: one call to social_repair (graph, the profile to
                # start from, pi, beta, L_day, gamma, c, v, recommendation_rng,
                # and the same movable mask as the private repair above); it
                # returns (profile, converged).
                # Dynamic test: the price of a case in the group objective is
                # case_price_scale * L_day / gamma (see the docstring).
                # Fill `...`: the L_day the social repair should score with,
                # L_day scaled by case_price_scale. Then pass social_L_day in
                # place of L_day in YOUR social_repair call just below.
                social_L_day = L_day * case_price_scale
                recommendations, converged = social_repair(graph, recommendations, pi, beta, social_L_day, gamma, c, v, recommendation_rng, movable=~fixed)
                if not converged:
                    raise RuntimeError(f"social repair did not converge on day {day} (k = {k}).")
            label_history.append(labels.copy())
            fixed_history.append(fixed.copy())
        elif mechanism == "community_rotation":
            # Round 11, step 2. What the rule sees this morning, per community:
            # the infected count at the start of the day, and yesterday's
            # follow rate (share of members whose action equaled their signal;
            # 1.0 on day 0, before any evidence, as in Round 10).
            community_counts = np.bincount(communities, weights=infected.astype(float),
                                           minlength=n_communities).astype(int)
            if action_history:
                followed = np.array(list(action_history[-1])) == np.array(list(recommendation_history[-1]))
                community_follow = (np.bincount(communities, weights=followed.astype(float),
                                                minlength=n_communities) / community_sizes)
            else:
                community_follow = np.ones(n_communities)
            extra = {}
            if case_signal is not None:
                # Round 12, step 2. The planner's own view replaces the true
                # count. observe must run EVERY morning, in order (it updates
                # the detection flags even while the delay hides that morning),
                # so it is called here, before anything can skip a day.
                # Fill `...`: one call to case_signal.observe for this morning:
                # today's day and the START-of-day infected state (the same
                # array the true counts above are computed from). It returns
                # (own, neighbor, trend).
                own, neighbor, trend = case_signal.observe(day, infected)
                # Fill `...`: what the rule sees as the case count from now on.
                community_counts = own
                if getattr(community_rule, "needs_signal", False):
                    extra["neighbor"], extra["trend"] = neighbor, trend
            if getattr(community_rule, "needs_exposure", False):
                # Edges from each community to people infected this morning in other communities.
                extra["exposure"] = np.bincount(cross_source[infected[cross_target]], minlength=n_communities)
            if getattr(community_rule, "needs_true_total", False):
                # Round 12, step 3 (D9): the PPO critic's privileged input, the
                # TRUE number of infected people this morning (start of day,
                # the array the true counts above come from), whatever the
                # planner's signal shows. Only the step 3 learner asks for it,
                # and it reaches only its critic (training), never a decision.
                extra["true_total"] = int(infected.sum())
            rotating_communities = np.asarray(community_rule(day, community_counts, community_follow, **extra),
                                              dtype=bool)
            if rotating_communities.all():
                # Everyone rotates: today's rotation profile as it is, no random
                # number used (so "always" is rotation even, and "first_days" T is
                # rotation_then_ne T on its rotation days).
                recommendations = cohort_schedule[day]
            else:
                # rotating_communities has shape (n_communities,), one entry per
                # community; communities has shape (N,), each person's community.
                # Fill `...`: the boolean array (N,) that is True for every person
                # whose community rotates today (index the community-level array
                # by each person's community).
                rotating_people = rotating_communities[communities]
                # Same fair coin as draw_random_pure_nash, so with no community
                # rotating the stream is used exactly as in "random_repaired".
                start = np.where(recommendation_rng.random(n_people) < 0.5, "A", "H")
                rotation_letters = np.array(list(cohort_schedule[day]))
                # Fill `...`: overwrite the rotating people's letters in `start`
                # with today's rotation letters (boolean indexing on both sides).
                start[rotating_people] = rotation_letters[rotating_people]
                # Only people in non-rotating communities may switch; the rotating
                # people keep their rotation letter and only enter their
                # neighbors' counts, so the result is an equilibrium among the
                # pure Nash communities GIVEN the rotation.
                recommendations, converged = best_response_repair(graph, start, pi, beta, L_day, gamma, c, v,
                                                                  recommendation_rng, movable=~rotating_people)
                if not converged:
                    raise RuntimeError(f"community repair did not converge on day {day} (k = {k}).")
        elif mechanism == "rotation_then_ne":
            # Mechanism check: is rotation's 42-day lead built in its first
            # days? Rotation while day < rotation_days, then pure Nash.
            # Fill `...`: True when rotation is sent today: rotation_days is
            # None (rotation on every day) OR day is below rotation_days.
            use_rotation = (rotation_days is None) or (day < rotation_days)
            if use_rotation:
                # Fill `...`: today's rotation profile string, the row `day`
                # of cohort_schedule (sent as it is, no repair).
                recommendations = cohort_schedule[day]
            else:
                recommendations, converged = draw_random_pure_nash(graph, pi, beta, L_day, gamma, c, v,
                                                                   recommendation_rng)
                if not converged:
                    raise RuntimeError(f"draw_random_pure_nash did not converge on day {day} (k = {k}).")
        elif mechanism == "cohort_repaired":
            # Mechanism check: today's rotation profile as the start, repaired
            # into a pure Nash equilibrium (same repair, its own order draws).
            recommendations, converged = best_response_repair(graph, cohort_schedule[day], pi, beta, L_day,
                                                              gamma, c, v, recommendation_rng)
            if not converged:
                raise RuntimeError(f"cohort repair did not converge on day {day} (k = {k}).")
        elif mechanism in ("random_repaired", "switched_repaired", "cohort_switched"):
            # Round 9 benchmark: no table, no learning. Every profile it can
            # send at today's pi is a pure equilibrium, so the zero fallback
            # gain above holds for it too.
            # Fill `...`: one call to draw_random_pure_nash at TODAY's pi, with
            # recommendation_rng (graph, pi, beta, L_day, gamma, c, v, rng); it
            # returns (profile, converged).
            recommendations, converged = draw_random_pure_nash(graph, pi, beta, L_day, gamma, c, v, recommendation_rng)
            if not converged:
                raise RuntimeError(f"draw_random_pure_nash did not converge on day {day} (k = {k}).")
            if mechanism == "switched_repaired":
                # Round 10, step 2: N uniforms from the rule's own stream every
                # day, whoever is told A (see switch_attenders_home), so the
                # equilibrium draw above is untouched and p = 0 is random_ne.
                uniforms = switch_rng.random(n_people)
                # Round 10, step 3a: switch only on the first switch_days days.
                prob_today = switch_prob if (switch_days is None or day < switch_days) else 0.0
                if switch_policy is not None:
                    # Round 10, step 3b: a learned rule picks today's share from
                    # what it observes: the day, today's infected count, and
                    # yesterday's follow rate (share of people whose action
                    # equaled their signal; 1.0 on day 0, before any evidence).
                    if action_history:
                        follow_yesterday = float(np.mean(np.array(list(action_history[-1]))
                                                         == np.array(list(recommendation_history[-1]))))
                    else:
                        follow_yesterday = 1.0
                    prob_today = switch_policy(day, k, follow_yesterday)
                if switch_target == "random":
                    recommendations = switch_attenders_home(recommendations, prob_today, uniforms)
                elif switch_target == "contacts":
                    recommendations = switch_attenders_by_contacts(graph, recommendations, prob_today, uniforms)
                else:
                    raise ValueError(f"switch_target must be 'random' or 'contacts', got {switch_target!r}")
            elif mechanism == "cohort_switched":
                # Mechanism check: only attenders in the rotation home group
                # (today's, or the fixed day-0 one) can be sent home. Same
                # uniforms stream as the p-rule, so at equal p the two rules
                # differ only in who is eligible.
                uniforms = switch_rng.random(n_people)
                eligible = rotation_home_mask(cohort_schedule, day, cohort_alternate)
                recommendations = switch_attenders_in_group(recommendations, switch_prob, uniforms, eligible)
        else:
            # Draw the hidden scenario, the levels, and who is told A.
            z = recommendation_rng.choice(len(weights), p=weights)
            levels = [recommendation_rng.choice(len(q), p=q) for q in components[z]]
            recommendations = draw_profile_from_levels(groups, levels, recommendation_rng)
        if mechanism == "repaired":
            # Fill `...`: repair today's draw at TODAY's pi before it is sent,
            # one call to best_response_repair (graph, recommendations, pi,
            # beta, L_day, gamma, c, v, recommendation_rng); it returns
            # (profile, converged).
            recommendations, converged = best_response_repair(graph, recommendations, pi, beta, L_day, gamma, c, v, recommendation_rng)
            if not converged:
                raise RuntimeError(f"best_response_repair did not converge on day {day} (k = {k}).")

        if strategies is not None:
            # Fill `...`: the V3 actions, one call to actions_from_strategies
            # (graph, today's recommendations, the strategy array, yesterday's
            # actual actions, then pi, beta, L_day, gamma, c, v).
            actions = actions_from_strategies(graph, recommendations, strategies, previous_actions, pi, beta, L_day, gamma, c, v)
        elif belief == "lottery":
            # Fill `...`: the actual actions under V1, from today's signals and the
            # gains table of this k (one call to respond_v1).
            actions = respond_v1(recommendations, gains_cache[k])
        elif belief == "b1":
            # recommendation_history and action_history hold days before today
            # only (today is appended below), so the forecast never peeks.
            # Fill `...`: two calls. First the forecast counts from
            # last_same_signal_counts (graph, today's recommendations, the two
            # histories); then the actions from respond_b1, with those counts,
            # gains_cache[k] as the fallback gains, and pi, beta, L_day, gamma, c, v.
            counts = last_same_signal_counts(graph, recommendations, recommendation_history, action_history)
            actions = respond_b1(recommendations, counts, gains_cache[k], pi, beta, L_day, gamma, c, v)
        else:
            raise ValueError(f"Unknown belief {belief!r}; expected 'lottery' or 'b1'.")

        infected, payoffs = run_one_day(graph, infected, actions, beta, gamma, L_day, c, v, sis_rng,
                                        infection_draws=infection_draws, recovery_draws=recovery_draws,
                                        introductions=introductions)
        infection_history.append(infected.copy())
        payoff_history.append(payoffs)
        recommendation_history.append(recommendations)
        action_history.append(actions)

        if labeling:
            # Fill `...`: tomorrow's labels from today's test, one call to
            # update_type_labels (today's labels, the signals sent, the actual
            # actions, predicted_self).
            labels = update_type_labels(labels, recommendations, actions, predicted_self)
            # Age the labels for tomorrow: a person tested today (signal !=
            # predicted_self) has a fresh label, age 1 tomorrow; everyone
            # else's label is one day older.
            tested = np.array(list(recommendations)) != predicted_self
            # Fill `...`: tomorrow's ages, 1 where tested and label_age + 1
            # elsewhere (np.where).
            label_age = np.where(tested, 1, label_age+1)

        if strategies is not None:
            previous_actions = actions
            # Fill `...`: tomorrow's strategies after one round of imitation, one
            # call to update_willingness (graph, today's strategies, today's
            # payoffs, imitation_rng); it returns the new array.
            strategies = update_willingness(graph, strategies, payoffs, imitation_rng)
            # Round 11: random type switches after imitation, as in
            # run_fixed_rotation_trajectory, so every V3 policy flips the same
            # people on the same days.
            if type_flips_by_day is not None:
                strategies = random_type_flips(strategies, type_flips_by_day[day])
            strategy_history.append(strategies.copy())

    if labeling:
        return (np.stack(infection_history), np.stack(payoff_history), recommendation_history, action_history,
                np.stack(strategy_history), np.stack(label_history), np.stack(fixed_history))
    if strategies is not None:
        return (np.stack(infection_history), np.stack(payoff_history), recommendation_history, action_history,
                np.stack(strategy_history))
    return np.stack(infection_history), np.stack(payoff_history), recommendation_history, action_history


def compare_world_once(graph, communities, initial_infected, rotation_groups, rl_table, days, seed,
                       beta, gamma, L_day, c, v, *, rotation_belief="last_same_phase", rl_belief="lottery",
                       rl_mechanism="lottery", behavior="v1", include_random_ne=False, include_follower_ne=False,
                       include_social_ne=False, include_social_price=False, include_switch_grid=False,
                       include_switch_schedule=False, include_cohort=False, include_rotation_hybrid=False,
                       intro_rate=0.0, flip_prob=0.0, include_community_rules=False, include_extra_rules=False,
                       detect_prob=1.0, detect_delay=0, include_signal_rules=False, include_e3_rules=False,
                       network="default"):
    """Run RL, rotation (one per group split) and no recommendation on the same seed: {policy: summary}.

    rl_table=None (Round 11) skips the "rl" row (the Round 9 learned lottery),
    e.g. on the training worlds, which have no trained table; every other row
    is unchanged, since the RL draws from its own stream.
    include_community_rules (Round 11, step 2; V3 only): also play Wayne's
    simple rules through mechanism "community_rotation" on the "even" split:
    "rule_always", "rule_never", "rule_first_T{T}" for T in RULE_FIRST_DAYS and
    "rule_cases_m{m}" for m in RULE_MIN_CASES. Each row gets a FRESH generator
    from the eighth stream (as random_ne and the hybrid rows), so
    rule_never == random_ne, rule_always == rotation_even and rule_first_T{T}
    == rot_then_ne_T{T}, run for run. Extra columns: rule_kind, rule_param,
    rotating_share (share of community-days rotating) and rotating_path (number
    of rotating communities on each day, joined with ";").
    include_extra_rules (Round 11, step 2b; V3 only): the richer family of
    CommunityRotationRule ("rule_follow_f{f}", "rule_hyst_on{a}_off{b}",
    "rule_expo_e{e}"; grids RULE_FOLLOW_THRESHOLDS, RULE_HYSTERESIS,
    RULE_EXPOSURE), plus rule_never, rule_cases_m1 and rule_cases_m2 when
    include_community_rules is off, so a step 2b file pairs with itself and
    with the step 2 file of the same seed. Same fresh eighth stream per row.
    include_signal_rules (Round 12, step 3, D8; V3 only): the extended rules
    "rule_e1_m{m}_n{n_star:.2f}" (own_or_neighbor) and "rule_e2_m{m}"
    (trend_lower), with the n_star grid of the setting (detect_prob,
    detect_delay) from RULE_E1_NEIGHBOR, plus rule_never, rule_cases_m1 and
    rule_cases_m2 when include_community_rules is off (pairing checks).
    include_e3_rules (Round 12, D10 stage 2; V3, setting II only): the E3 rows
    "rule_e3_m{m:g}_c{c:.2f}" (own_raised, rotate iff O >= m + c * N) for m in
    RULE_E3_MIN_CASES and c in RULE_E3_RAISE, plus rule_never, rule_cases_m1
    and rule_cases_m2 when no other rule family is on (pairing with the
    _signal file of the same seed). Same fresh eighth stream per row, so the
    order of the rows does not change any row. Round 13: E3 is allowed in
    both D8 settings (RULE_E3_SETTINGS), since D13-4 plays it in I and II.
    network (Round 13, step 2): the name of the network the world was built
    on ("default" = 8 x 25, "ring10" = the 10 x 20 ring, "uniform10" = the
    10 x 20 control with even outside links, explore 1). It only picks the
    E1 n_star grid (RULE_E1_NEIGHBOR_BY_NETWORK, quantiles of N measured on
    THAT network) and is checked against the number of communities, so a
    ring world can never be played with the 8 x 25 grid by mistake. The
    check cannot tell ring10 from uniform10 (both 10): the runners build the
    world from the same label they pass here, so the two always agree.

    Round 11, step 1 (outside events, see daily_event_mask in game/multiday_game.py):
    intro_rate = expected number of people infected from OUTSIDE the network
    per day, over the whole network (lambda); each person is hit with
    probability intro_rate / N per day, whatever they do. flip_prob = epsilon,
    each person's daily chance of switching type under V3 (must be 0 under V1,
    which has no types). Both masks come from two NEW streams, the eleventh and
    twelfth children of the seed, and are drawn once per run and shared by
    every policy, like the SIS draws. The draws are made even at rate 0, and
    the first ten streams are untouched, so intro_rate = flip_prob = 0
    reproduces every earlier row exactly.

    Round 12, step 2 (D7): every community-rule row sees the planner's case
    signal through its own case_signal.CaseSignal (built fresh per row):
    detected cases with probability detect_prob per infection episode, seen
    detect_delay days late. The detection coins are a (days + 1) x N uniform
    matrix from a NEW thirteenth stream, drawn even at detect_prob 1 and shared
    by every rule row. The defaults (1, 0) give the true counts, so every
    Round 11 row is reproduced (gate R1). Rows that are not community rules do
    not read cases, so they never change with these two settings.

    Paired like compare_policies_once in game/multiday_game.py: the same
    spawn(7) streams in the same order, the same SIS draws for every policy,
    V1 (willingness 0, no imitation). On the 10-person network with the two
    cliques as the rotation groups, the no-recommendation and rotation rows
    are therefore exactly the benchmark's rows for the same seed.
    rotation_groups: {split name: 0/1 group array}, e.g. the whole / random /
    even splits of build_community_world. Rotation people use the
    last-same-phase belief, the main comparison Wayne asked for.
    rl_belief: the RL respondents' belief, "lottery" (Report 7) or "b1"
    (Round 8, see run_rl_trajectory). It uses no random stream, so every
    other policy's row is unchanged by it. rl_mechanism: "lottery" or
    "repaired" (see run_rl_trajectory); the repair draws from the RL's own
    recommendation stream, so it does not touch the other policies either.
    behavior: "v1" (default) or "v3" (Round 8). Under V3 rotation and RL start
    from the same follower draw (initial_willingness(..., "v3") on the
    willingness stream) and imitate on fresh copies of the imitation stream,
    as compare_policies_once does on 10 people; no recommendation is the same
    under both behaviors.
    include_random_ne (Round 9, step 2): also play the pure Nash benchmark
    without learning (mechanism "random_repaired") as the row "random_ne",
    with the RL's belief and behavior. Its coins and repair order come from an
    EIGHTH stream, appended to the spawn so the first seven (and therefore
    every other row) are unchanged; with the flag off nothing changes at all.
    include_follower_ne (Round 9, step 3; V3 only): also play the recommender
    that plans for self-deciders (mechanism "follower_repaired") as the row
    "follower_ne", from a NINTH stream, with the same follower draw and
    imitation stream as rotation and RL, plus one row per S-label expiry in
    FOLLOWER_LABEL_EXPIRIES ("follower_ne_m1", ...). Each row adds
    label_coverage (share of person-days with a label), label_accuracy (share
    of labeled person-days whose label equals the true strategy that day),
    fixed_share (share of person-days fixed as likely S) and fixed_accuracy
    (share of fixed person-days on which the person really was S).
    include_social_ne (Round 9 exploration, test of H2; V3 only): also play
    mechanism "social_repaired" from the same ninth stream, as the rows
    "social_ne_m1" (S labels with expiry 1, so on each day it starts from
    the profile "follower_ne_m1" would send given the same history) and
    "social_ne_nolabels" (expiry 0: nobody fixed, everyone movable). Same
    diagnostic columns. The follower_ne rows do not depend on this flag.
    include_social_price (Round 9 exploration, dynamic test; V3 only): also
    play "social_ne_nolabels" with the case price in the social objective
    scaled by each kappa in SOCIAL_CASE_PRICE_SCALES, as the rows
    "social_ne_k1.25", "social_ne_k1.5", "social_ne_k2" (same ninth stream; kappa = 1 is
    "social_ne_nolabels" itself).
    include_switch_grid (Round 10, step 2; V3 only): also play the p-rule
    (mechanism "switched_repaired") once per p in SWITCH_PROBS, as the rows
    "switch_p0.0", ..., "switch_p1.0" (column switch_prob). Each row gets a
    FRESH generator from the eighth stream (so its equilibrium draws are those
    of random_ne until the trajectories differ) and a FRESH generator from a
    TENTH stream for the switch uniforms (common random numbers across p).
    "switch_p0.0" equals "random_ne" exactly. With the flag off nothing changes.
    include_switch_schedule (Round 10, step 3a; V3 only): the p-rule switched
    on only during the first T days, for every target in SWITCH_TARGETS,
    p in SWITCH_PROBS[1:] and T in SWITCH_DAYS (None = all days), as rows
    "sched_{target}_p{p}_T{T or 'all'}" (columns switch_prob, switch_days,
    switch_target). Same eighth and tenth streams, fresh per row, as
    include_switch_grid, so "sched_random_p{p}_Tall" equals "switch_p{p}".
    include_cohort (Round 10, mechanism check; V3 only): rows "cohort_ne"
    (mechanism "cohort_repaired", repair order from a fresh eighth stream)
    and "cohort_alt_p{p}" / "cohort_fixed_p{p}" for p in SWITCH_PROBS[1:]
    (mechanism "cohort_switched", same eighth and tenth streams as the
    p-rule), all built on the "even" split of rotation_groups.
    include_rotation_hybrid (Round 10, mechanism check; V3 only): rows
    "rot_then_ne_T{T}" for T in ROTATION_DAYS (mechanism "rotation_then_ne"
    on the "even" split; pure Nash draws from a fresh eighth stream).
    "rot_then_ne_Tall" must equal "rotation_even" run for run.
    """
    from multiday_game import (daily_event_mask, fixed_rotation_actions, initial_willingness,
                               run_fixed_rotation_trajectory, run_no_recommendation_trajectory, summarize_trajectory)

    params = dict(beta=beta, gamma=gamma, L_day=L_day, c=c, v=v)
    n_people = graph.number_of_nodes()
    # spawn(13) returns the same first children as spawn(7), ..., spawn(12)
    # (child i has spawn key (i,)), so the Report 7-11 rows are reproduced
    # exactly. The tenth child is the p-rule's switch stream (Round 10); the
    # eleventh and twelfth are the outside introductions and the type flips
    # (Round 11); the thirteenth is the detection coins (Round 12, D7).
    (sis_seed, decision_seed, _imitation_seed, recommendation_seed, revision_seed,
     willingness_seed, _shuffle_seed, random_ne_seed, follower_ne_seed,
     switch_seed, intro_seed, flip_seed, detect_seed) = np.random.SeedSequence(seed).spawn(13)
    rng = np.random.default_rng

    if behavior not in ("v1", "v3"):
        raise ValueError(f"behavior must be 'v1' or 'v3', got {behavior!r}")
    if flip_prob > 0 and behavior != "v3":
        raise ValueError("flip_prob > 0 needs behavior 'v3' (type flips switch Followers and Self-deciders).")
    if intro_rate < 0 or intro_rate > n_people:
        raise ValueError(f"intro_rate must be in [0, N], got {intro_rate}")
    willingness = initial_willingness(n_people, behavior, rng(willingness_seed))
    v3 = behavior == "v3"
    sis_draw_rng = rng(sis_seed)
    shared_draws = dict(infection_draws_by_day=sis_draw_rng.random((days, n_people)),
                        recovery_draws_by_day=sis_draw_rng.random((days, n_people)))
    # Round 11: one mask per event type, shared by every policy below (they all
    # take **shared_draws). Per-person daily chance of an outside infection =
    # expected outside cases per day / N.
    shared_draws["introductions_by_day"] = daily_event_mask(n_people, days, intro_rate / n_people, rng(intro_seed))
    shared_draws["type_flips_by_day"] = daily_event_mask(n_people, days, flip_prob, rng(flip_seed))
    # Round 12 (D7): detection coins U13, row t for the morning of day t. Only
    # the community-rule rows below read them.
    detect_uniforms = rng(detect_seed).random((days + 1, n_people))

    results = {}
    states, payoffs, actions = run_no_recommendation_trajectory(
        graph, initial_infected, "A" * n_people, days, **params, sis_rng=rng(sis_seed), **shared_draws,
        update_prob=1.0, revision_rng=rng(revision_seed))
    results["no_recommendation"] = summarize_trajectory(graph, states, payoffs, actions)

    for name, groups in rotation_groups.items():
        # Fill `...`: the announced schedule for this split, from
        # fixed_rotation_actions (group array, number of days).
        schedule = fixed_rotation_actions(groups, days)
        states, payoffs, actions, willingness_history = run_fixed_rotation_trajectory(
            graph, initial_infected, schedule, willingness, **params,
            decision_rng=rng(decision_seed), sis_rng=rng(sis_seed),
            imitation_rng=rng(_imitation_seed) if v3 else None,
            belief=rotation_belief, use_strategies=v3, **shared_draws)
        results[f"rotation_{name}"] = summarize_trajectory(graph, states, payoffs, actions, schedule, willingness_history)

    # Round 11: without a trained table the RL row is skipped, and the other
    # mechanisms (which never read the table, but look a cell up every day)
    # get a one-cell dummy.
    play_rl = rl_table is not None
    if not play_rl:
        rl_table = NO_TABLE

    # Fill `...`: the RL trajectory, run_rl_trajectory with a FRESH generator
    # built from recommendation_seed (rng(recommendation_seed)) and the same
    # sis stream and shared draws as the other policies.
    rl_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
               rng(recommendation_seed), rng(sis_seed))
    if not play_rl:
        pass
    elif v3:
        states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
            *rl_args, **shared_draws, belief=rl_belief, mechanism=rl_mechanism,
            strategies=willingness, imitation_rng=rng(_imitation_seed))
        results["rl"] = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
    else:
        states, payoffs, recommendations, actions = run_rl_trajectory(
            *rl_args, **shared_draws, belief=rl_belief, mechanism=rl_mechanism)
        results["rl"] = summarize_trajectory(graph, states, payoffs, actions, recommendations)

    if include_random_ne:
        # Same call as the RL above with two changes: a fresh generator from
        # the eighth stream instead of recommendation_seed, and mechanism
        # "random_repaired" (the table is passed but never read).
        # Fill `...`: the argument tuple, like rl_args but with
        # rng(random_ne_seed) in place of rng(recommendation_seed).
        random_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
               rng(random_ne_seed), rng(sis_seed))
        if v3:
            states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
                *random_args, **shared_draws, belief=rl_belief, mechanism="random_repaired",
                strategies=willingness, imitation_rng=rng(_imitation_seed))
            results["random_ne"] = summarize_trajectory(graph, states, payoffs, actions, recommendations,
                                                        strategy_history)
        else:
            states, payoffs, recommendations, actions = run_rl_trajectory(
                *random_args, **shared_draws, belief=rl_belief, mechanism="random_repaired")
            results["random_ne"] = summarize_trajectory(graph, states, payoffs, actions, recommendations)

    if include_switch_grid:
        if not v3:
            raise ValueError("include_switch_grid needs behavior 'v3' (the p-rule sends non-equilibrium profiles).")
        for p in SWITCH_PROBS:
            switch_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                           rng(random_ne_seed), rng(sis_seed))
            states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
                *switch_args, **shared_draws, belief=rl_belief, mechanism="switched_repaired",
                strategies=willingness, imitation_rng=rng(_imitation_seed),
                switch_prob=p, switch_rng=rng(switch_seed))
            summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
            summary["switch_prob"] = p
            results[f"switch_p{p:.1f}"] = summary

    if include_switch_schedule:
        if not v3:
            raise ValueError("include_switch_schedule needs behavior 'v3' (the p-rule sends non-equilibrium profiles).")
        for target in SWITCH_TARGETS:
            for p in SWITCH_PROBS[1:]:          # p = 0 is random_ne for every T and target
                for T in SWITCH_DAYS:
                    sched_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                                  rng(random_ne_seed), rng(sis_seed))
                    states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
                        *sched_args, **shared_draws, belief=rl_belief, mechanism="switched_repaired",
                        strategies=willingness, imitation_rng=rng(_imitation_seed),
                        switch_prob=p, switch_rng=rng(switch_seed), switch_days=T, switch_target=target)
                    summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
                    summary.update(switch_prob=p, switch_days=days if T is None else T, switch_target=target)
                    results[f"sched_{target}_p{p:.1f}_T{'all' if T is None else T}"] = summary

    if include_cohort:
        if not v3:
            raise ValueError("include_cohort needs behavior 'v3'.")
        cohort_rows = [("cohort_ne", "cohort_repaired", 0.0, True)]
        cohort_rows += [(f"cohort_{'alt' if alt else 'fixed'}_p{p:.1f}", "cohort_switched", p, alt)
                        for alt in (True, False) for p in SWITCH_PROBS[1:]]
        for name, mechanism, p, alt in cohort_rows:
            cohort_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                           rng(random_ne_seed), rng(sis_seed))
            states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
                *cohort_args, **shared_draws, belief=rl_belief, mechanism=mechanism,
                strategies=willingness, imitation_rng=rng(_imitation_seed),
                switch_prob=p, switch_rng=rng(switch_seed),
                cohort_groups=rotation_groups["even"], cohort_alternate=alt)
            summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
            summary.update(switch_prob=p, cohort_alternate=alt)
            results[name] = summary

    if include_rotation_hybrid:
        if not v3:
            raise ValueError("include_rotation_hybrid needs behavior 'v3'.")
        for T in ROTATION_DAYS:
            hybrid_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                           rng(random_ne_seed), rng(sis_seed))
            states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
                *hybrid_args, **shared_draws, belief=rl_belief, mechanism="rotation_then_ne",
                strategies=willingness, imitation_rng=rng(_imitation_seed),
                cohort_groups=rotation_groups["even"], rotation_days=T)
            summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
            summary["rotation_days"] = days if T is None else T
            results[f"rot_then_ne_T{'all' if T is None else T}"] = summary

    if (include_community_rules or include_extra_rules or include_signal_rules or include_e3_rules) and not v3:
        raise ValueError("include_community_rules / include_extra_rules / include_signal_rules / include_e3_rules "
                         "need behavior 'v3' (rotation days ask for sacrifices).")
    rules = []
    if include_community_rules:
        rules += [("rule_always", CommunityRotationRule("always")), ("rule_never", CommunityRotationRule("never"))]
        rules += [(f"rule_first_T{T}", CommunityRotationRule("first_days", T)) for T in RULE_FIRST_DAYS]
        rules += [(f"rule_cases_m{m}", CommunityRotationRule("min_cases", m)) for m in RULE_MIN_CASES]
    if include_extra_rules:
        # Step 2b. The three baselines again (identical to the step 2 rows of
        # the same seed, a pairing check across files), then the new families.
        if not include_community_rules:
            rules += [("rule_never", CommunityRotationRule("never")),
                      ("rule_cases_m1", CommunityRotationRule("min_cases", 1)),
                      ("rule_cases_m2", CommunityRotationRule("min_cases", 2))]
        rules += [(f"rule_follow_f{f:.2f}", CommunityRotationRule("follow_cases", f)) for f in RULE_FOLLOW_THRESHOLDS]
        rules += [(f"rule_hyst_on{a}_off{b}", CommunityRotationRule("hysteresis", (a, b))) for a, b in RULE_HYSTERESIS]
        rules += [(f"rule_expo_e{e}", CommunityRotationRule("exposure", e)) for e in RULE_EXPOSURE]
    if include_signal_rules:
        # Round 12, step 3 (D8). The n_star grid belongs to a setting (it is
        # the N quantiles of THAT signal), so only D8's two settings are allowed.
        setting = (float(detect_prob), int(detect_delay))
        neighbor_grid = RULE_E1_NEIGHBOR_BY_NETWORK[network]
        if setting not in neighbor_grid:
            raise ValueError(f"no n_star grid for network {network!r} and (detect_prob, detect_delay) = {setting}; "
                             f"known: {sorted(neighbor_grid)} (ring10: measured by the step 2d pre-pass)")
        if not include_community_rules:
            rules += [("rule_never", CommunityRotationRule("never")),
                      ("rule_cases_m1", CommunityRotationRule("min_cases", 1)),
                      ("rule_cases_m2", CommunityRotationRule("min_cases", 2))]
        # Fill `...`: the E1 rows, a list of (name, rule) pairs, one for every
        # (m, n_star) with m in RULE_E1_MIN_CASES (outer loop) and n_star in
        # RULE_E1_NEIGHBOR[setting] (inner loop). Name f"rule_e1_m{m}_n{n_star:.2f}",
        # rule CommunityRotationRule("own_or_neighbor", (m, n_star)). One list
        # comprehension with two `for` clauses, like the hysteresis line above.
        # E1 rows: one per (m, n_star), m outer, n_star inner (12 rows).
        rules += [(f"rule_e1_m{m}_n{n_star:.2f}", CommunityRotationRule("own_or_neighbor", (m, n_star)))
                  for m in RULE_E1_MIN_CASES for n_star in neighbor_grid[setting]]
        rules += [(f"rule_e2_m{m}", CommunityRotationRule("trend_lower", m)) for m in RULE_E2_MIN_CASES]
    if include_e3_rules:
        # Round 12, D10 stage 2. The E3 grid was read from the setting II PPO
        # maps; Round 13 (D13-4) plays the same grid in setting I too.
        if (float(detect_prob), int(detect_delay)) not in RULE_E3_SETTINGS:
            raise ValueError(f"E3 rows are defined for the D8 settings {RULE_E3_SETTINGS} only, "
                             f"got ({detect_prob}, {detect_delay}).")
        if not (include_community_rules or include_extra_rules or include_signal_rules):
            rules += [("rule_never", CommunityRotationRule("never")),
                      ("rule_cases_m1", CommunityRotationRule("min_cases", 1)),
                      ("rule_cases_m2", CommunityRotationRule("min_cases", 2))]
        # Fill `...`: the E3 rows, a list of (name, rule) pairs, one for every
        # (m, c) with m in RULE_E3_MIN_CASES (outer loop) and c in RULE_E3_RAISE
        # (inner loop). Name f"rule_e3_m{m:g}_c{c:.2f}" (the stage 1 names, so the
        # rows merge with the stage 1 validation files), rule
        # CommunityRotationRule("own_raised", (m, c)). Same shape as the E1 line.
        rules += [(f"rule_e3_m{m:g}_c{c:.2f}", CommunityRotationRule("own_raised", (m, c)))
                  for m in RULE_E3_MIN_CASES for c in RULE_E3_RAISE]
    if (detect_prob != 1.0 or detect_delay != 0) and not rules:
        raise ValueError("detect_prob / detect_delay only change community-rule rows; ask for some.")
    if rules:
        # Round 13: the network label must match the world (see the docstring).
        if network not in RULE_NETWORK_COMMUNITIES:
            raise ValueError(f"network must be one of {sorted(RULE_NETWORK_COMMUNITIES)}, got {network!r}")
        if int(np.max(communities)) + 1 != RULE_NETWORK_COMMUNITIES[network]:
            raise ValueError(f"network {network!r} has {RULE_NETWORK_COMMUNITIES[network]} communities, "
                             f"this world has {int(np.max(communities)) + 1}")
        from reinforcement_learning.case_signal import CaseSignal, community_link_matrix
        links = community_link_matrix(graph, communities)   # fixed per world, the same for every row
    for name, rule in rules:
        rule_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                     rng(random_ne_seed), rng(sis_seed))
        states, payoffs, recommendations, actions, strategy_history = run_rl_trajectory(
            *rule_args, **shared_draws, belief=rl_belief, mechanism="community_rotation",
            strategies=willingness, imitation_rng=rng(_imitation_seed),
            cohort_groups=rotation_groups["even"], community_rule=rule,
            case_signal=CaseSignal(communities, links, detect_uniforms, detect_prob, detect_delay))
        summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
        decisions = np.array(rule.decisions)          # (days, n_communities)
        summary.update(rule_kind=rule.kind, rule_param=rule.param,
                       rotating_share=float(decisions.mean()),
                       rotating_path=";".join(str(int(x)) for x in decisions.sum(axis=1)))
        results[name] = summary

    # (row name, mechanism, S-label expiry) for every labeling recommender asked for.
    # (row name, mechanism, S-label expiry, case-price scale of the social objective).
    labeling_rows = []
    if include_follower_ne:
        labeling_rows += [("follower_ne" if expiry is None else f"follower_ne_m{expiry}", "follower_repaired",
                           expiry, 1.0) for expiry in FOLLOWER_LABEL_EXPIRIES]
    if include_social_ne:
        labeling_rows += [("social_ne_m1", "social_repaired", 1, 1.0), ("social_ne_nolabels", "social_repaired", 0, 1.0)]
    if include_social_price:
        labeling_rows += [(f"social_ne_k{kappa:g}", "social_repaired", 0, float(kappa))
                          for kappa in SOCIAL_CASE_PRICE_SCALES]
    if labeling_rows and not v3:
        raise ValueError("include_follower_ne / include_social_ne / include_social_price need behavior 'v3' "
                         "(there are no self-deciders under V1).")
    # Every row gets a FRESH generator from the same ninth stream (common
    # random numbers, as all policies share the SIS and imitation streams):
    # until the rules differ on some day, the variants make identical draws,
    # so their differences come from the rule, not from noise.
    for name, mechanism, expiry, scale in labeling_rows:
        follower_args = (graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v,
                         rng(follower_ne_seed), rng(sis_seed))
        (states, payoffs, recommendations, actions, strategy_history, label_history,
         fixed_history) = run_rl_trajectory(
            *follower_args, **shared_draws, belief=rl_belief, mechanism=mechanism,
            strategies=willingness, imitation_rng=rng(_imitation_seed), label_expiry=expiry,
            case_price_scale=scale)
        summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
        # strategy_history[d] is the strategy used on day d (its last row is
        # after the final update), the same days as label_history.
        labeled = label_history != UNKNOWN_TYPE
        truth = strategy_history[:days].astype(int)
        summary["label_coverage"] = float(labeled.mean())
        summary["label_accuracy"] = (float((label_history[labeled] == truth[labeled]).mean())
                                     if labeled.any() else None)
        # The labels that act: who was fixed, and the share of fixed
        # person-days on which that person really was a self-decider.
        summary["fixed_share"] = float(fixed_history.mean())
        summary["fixed_accuracy"] = (float((truth[fixed_history] == 0).mean())
                                     if fixed_history.any() else None)
        results[name] = summary
    return results


# S-label expiries played by include_follower_ne: None = never (as specified),
# then 1, 2 and 3 days. Chosen before seeing any result, all reported.
FOLLOWER_LABEL_EXPIRIES = (None, 1, 2, 3)

# Case-price scales played by include_social_price. Origin: the social
# objective stops adding an attender next to one attending neighbor when
# kappa * (L / gamma)(1 - pi) * pi * beta exceeds c + v, i.e. at
# kappa ~ (0.05 + 0.07125) / (50 * 0.95 * 0.05 * 0.04) ~ 1.28 at the initial
# pi = 0.05 and 0.75 v_dom, rising as pi falls. A first look (world 0, run 0)
# found that every kappa >= 2 gives the same profiles (about 50-60 people
# told A, nearly an independent set), so 4 was dropped and the grid covers
# the transition: 1.25 (just below the threshold), 1.5, and 2 (saturated).
# For scale, R ~ 0.83 * beta * 6.4 / gamma ~ 1.06 there (6.4 attending
# neighbors, 83% of days attended), so kappa = 2 is about one onward generation.
SOCIAL_CASE_PRICE_SCALES = (1.25, 1.5, 2)

# Switch probabilities played by include_switch_grid (Round 10, step 2): Wayne
# asked for a grid of p from 0 to 1; steps of 0.1 give 11 rows, with p = 0 the
# pure Nash benchmark (a pairing check) and p = 1 every A sent home.
SWITCH_PROBS = tuple(round(0.1 * i, 1) for i in range(11))

# Step 3a (Round 10): who is switched, and on how many first days. Origin of
# the T grid: in step 1 rotation even is behind random pure Nash until about
# day 9 (0.75 v_dom) and day 14 (0.5 v_dom), its Followers are mostly gone by
# day 7-14, and its lead is built on days 8-21. So T = 3, 7, 10, 14 cover
# "cut only while prevalence is highest" to "cut while Followers last";
# None (all 42 days) is the step 2 rule.
SWITCH_TARGETS = ("random", "contacts")
SWITCH_DAYS = (3, 7, 10, 14, None)

# Mechanism check (Round 10): days of rotation before switching to pure Nash.
# Step 1: rotation is behind pure Nash until about day 9-14 and its lead is
# built on days 8-21, while its Followers last until about day 10-20. So T
# runs from "only the first cut" (3) to "until Followers are gone" (21);
# None (all 42 days) is rotation itself, a pairing check.
ROTATION_DAYS = (3, 5, 7, 10, 14, 21, None)

# Round 11, step 2: the grids of Wayne's two tuned rules (T and m are chosen
# on validation runs, never on the evaluation runs).
# T, "rotate every community on the first T days": Round 10's hybrid grid
# (3..21, where the 42-day lead was built) plus 30, 42, 60, 90 to reach into a
# 120-day horizon in which later waves can come; "always" and "never" are the
# ends (T = days and T = 0).
# m, "rotate a community while it has at least m cases": a community has 25
# people and starts with about 10 / 8 = 1.25 cases, so m = 1 means "any case"
# and m = 8 is about a third of the community; pure Nash itself self-limits
# around 5-7 cases in the whole network (attending is dominant below that).
RULE_FIRST_DAYS = (3, 5, 7, 10, 14, 21, 30, 42, 60, 90)
RULE_MIN_CASES = (1, 2, 3, 5, 8)

# Round 11, step 2b grids, fixed before any step 2b run.
# f*: yesterday's follow rate of a community with >= 1 case, after a rotation
# day, has 10th / 25th / 50th / 75th / 90th percentiles 0.48 / 0.52 / 0.56 /
# 0.64 / 0.76 (24 validation runs of rule_cases_m1, worlds 0-2, lambda 0.05,
# both v); after a pure Nash day it is about 1.0. So f* spans that range.
# (m_on, m_off): start at 2, 3 or 5 cases and stop only at 0 (m_off = 1), or
# start at 3 and stop below 2. (1, 1) would be rule_cases_m1 itself.
# e: each person has about 2 edges to other communities (P_OUT = 2/175 x 175),
# so e = 1 means "any infected cross-community contact"; 2 and 3 are stricter.
RULE_FOLLOW_THRESHOLDS = (0.5, 0.55, 0.65, 0.75)
RULE_HYSTERESIS = ((2, 1), (3, 1), (5, 1), (3, 2))
RULE_EXPOSURE = (1, 2, 3)
# Round 12, step 3 (D8). E1 "own_or_neighbor" (m, n_star): m from RULE_E1_MIN_CASES;
# n_star = the 75/90/95/99th percentiles of N on case-free community-days
# (O = 0) under m1, validation worlds 0-19 x 2 runs x 8 cells, measured per
# setting, keyed by (detect_prob, detect_delay): setting I = (1.0, 0),
# setting II = (0.5, 2). E2 "trend_lower" m from RULE_E2_MIN_CASES.
RULE_E1_MIN_CASES = (1, 2, 3)
RULE_E1_NEIGHBOR = {(1.0, 0): (1.44, 2.20, 2.64, 3.48), (0.5, 2): (0.80, 1.28, 1.56, 2.20)}
# Round 13, step 2 (D13-4). n_star is a property of the network AND the
# setting (quantiles of N on case-free days), so the grid is looked up by
# network name. "default" is the D8 grid above (8 x 25). The "ring10" grid is
# measured by the step 2d pre-pass (same definition as D8, on the ring's
# validation worlds) and typed here by hand, with its DECISIONS line, before
# any ring run with E1. Measured 2026-12-06 (`e1_neighbor_quantiles.py`,
# rl_community/ring10/e1_neighbor_signal_ring10_set{I,II}.npz, 384,000
# community-days per setting; every value is a data value, a multiple of 1/20).
RULE_E1_NEIGHBOR_BY_NETWORK = {
    "default": RULE_E1_NEIGHBOR,
    "ring10": {(1.0, 0): (0.80, 1.85, 2.65, 4.30), (0.5, 2): (0.50, 1.20, 1.70, 2.80)},
    # Round 13, explore 1 (the 10 x 20 control, even outside links): its own
    # pre-pass, same script and definition, measured 2026-12-07
    # (rl_community/uniform10/e1_neighbor_signal_uniform10_set{I,II}.npz,
    # 384,000 community-days per setting; data values, multiples of 1/20).
    "uniform10": {(1.0, 0): (1.10, 1.75, 2.15, 2.85), (0.5, 2): (0.60, 1.00, 1.20, 1.70)},
}
# The number of communities of each network, to catch a world played under
# the wrong label (network_communities: N_COMMUNITIES, RING_N_COMMUNITIES).
RULE_NETWORK_COMMUNITIES = {"default": 8, "ring10": 10, "uniform10": 10}
RULE_E2_MIN_CASES = (2, 3)
# Round 12, D10. E3 "own_raised" (m, c): rotate iff O >= m + c * N, setting II
# only. The grid was read from the greedy maps of the setting II PPO networks
# (N_cap(O) about (O - m) / c, m 0.5-0.7, c 1-1.3) before any E3 payoff was
# computed; stage 2 keeps it as run in stage 1 (c = 0 is m1 / m2 already).
RULE_E3_SETTING = (0.5, 2)
# Round 13 (D13-4): E3 is played in both D8 settings (I = true counts, II).
RULE_E3_SETTINGS = ((1.0, 0), (0.5, 2))
RULE_E3_MIN_CASES = (0.5, 1, 1.5)
RULE_E3_RAISE = (0.5, 0.75, 1, 1.25, 1.5)

# A one-cell table for mechanisms that ignore the table (run_rl_trajectory looks
# a cell up every day); same dummy as switch_policy_rl.DUMMY_TABLE.
NO_TABLE = {0: (np.array([1.0]), [[np.array([1.0])]])}


# Trained infected counts for the 200-person network: dense where 14-day runs
# from 10 infected people spend their time (k <= 40), sparse above. 20 cells.
COMMUNITY_K_GRID = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 50, 70, 100, 200)


def train_rl_table(graph, communities, grid, beta, gamma, L_day, c, v, n_steps, n_seeds, train_seed, *,
                   mu=0.01, dual_every=100, mechanism="lottery"):
    """Train one scenario lottery per count in `grid`: the table run_rl_trajectory plays.

    Each cell k is the one-day problem at pi = k / N, trained with
    train_scenarios_primal_dual on n_seeds seeds (child seeds of train_seed,
    never the evaluation seeds); the lottery with the best training score is
    kept, as in run_rl_benchmark.py. At N = 200 the gains table costs 0.045 s,
    so dual_every = 100 (instead of 20) keeps a 20,000-step run near 20 s.
    mechanism="repaired" trains with train_scenarios_repaired instead (no mu,
    no dual prices), for run_rl_trajectory(..., mechanism="repaired").
    Returns {k: (weights, components)} and {k: score}.
    """
    n_people = graph.number_of_nodes()
    table, scores = {}, {}
    for k, k_seed in zip(grid, np.random.SeedSequence(train_seed).spawn(len(grid))):
        best = None
        for child in k_seed.spawn(n_seeds):
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            # Fill `...`: the prevalence of this cell (k people out of n_people).
            pi = k / n_people
            if mechanism == "repaired":
                result = train_scenarios_repaired(graph, communities, pi, beta, L_day, gamma, c, v, n_steps, seed)
            else:
                result = train_scenarios_primal_dual(graph, communities, pi, beta, L_day, gamma, c, v, n_steps, seed,
                                                     mu=mu, dual_every=dual_every)
            if best is None or result[0] > best[0]:
                best = result
        # Fill `...`: store the kept lottery in table[k] as the pair
        # (weights, components); best is (score, weights, components).
        table[k] = (best[1], best[2])
        scores[k] = best[0]
    return table, scores


if __name__ == "__main__":
    graph, groups = make_two_community_graph()
    rng = np.random.default_rng(0)

    # (a) Exact counts in each clique.
    profile = draw_profile_from_levels(groups, [1, 3], rng)
    print("(a)", profile, "counts:", profile[:5].count("A"), profile[5:].count("A"))

    # (b) Extremes: level 0 everywhere and full levels.
    print("(b)", draw_profile_from_levels(groups, [0, 0], rng), draw_profile_from_levels(groups, [5, 5], rng))

    # (c) Uniform inside a community: with level 2 of 5, each member of
    #     clique 0 should be told A with probability 2/5 = 0.4.
    draws = np.array([[a == "A" for a in draw_profile_from_levels(groups, [2, 0], rng)] for _ in range(20_000)])
    print("(c) attend frequency per person:", np.round(draws.mean(axis=0), 2))

    # Step 3a-2 checks at pi = 0.1 (one infected person), v = 0.14.
    from network_game import social_optimum_with_contact_value, solve_best_correlated_equilibrium_with_contact_value
    params = dict(pi=0.1, beta=0.04, L_day=10.0, gamma=0.2, c=0.05, v=0.14)
    values = exact_level_values(graph, groups, **params)
    print("(d) shape:", values.shape, "| value of (0, 0):", round(float(values[0, 0]), 6))
    print("(e) (5, 5) equals the all-attend profile:",
          np.isclose(values[5, 5], -extra_cost_with_contact_value(graph, "A" * 10, **params)))
    print("(f) symmetric under swapping the cliques:", np.allclose(values, values.T))
    best = np.unravel_index(values.argmax(), values.shape)
    social_min, _ = social_optimum_with_contact_value(graph, **params)
    ce = solve_best_correlated_equilibrium_with_contact_value(graph, **params)
    print(f"(g) best levels {tuple(int(m) for m in best)} value {values.max():.4f} | "
          f"CE {-ce.fun:.4f} | social optimum {-social_min:.4f} | levels <= social optimum: "
          f"{values.max() <= -social_min + 1e-9}")

    # Step 3a-3 checks: learn at the same point as (g) and compare with the
    # exact answer key from exact_level_values (values, computed above).
    for seed in range(5):
        thetas = train_levels_obedient(graph, groups, **params, n_steps=10_000, step_size=0.5, seed=seed)
        p0, p1 = softmax_policy(thetas[0]), softmax_policy(thetas[1])
        learned = float(p0 @ values @ p1)   # exact value of the learned lottery
        print(f"(h) seed {seed}: most likely levels ({p0.argmax()}, {p1.argmax()}), "
              f"P = {p0.max():.2f} / {p1.max():.2f}, value {learned:.4f}, "
              f"within 0.002 of best {values.max():.4f}: {values.max() - learned < 0.002}")

    # Step 3b-1 checks: neighbor counts given one's own signal.
    def point_mass(level, size=5):
        return np.eye(size + 1)[level]

    one_each = [point_mass(1), point_mass(1)]
    print("(i) person 1 told A, levels (1, 1):", np.round(neighbor_count_distribution(graph, groups, 1, "A", one_each), 4))
    print("(j) person 4 told A, levels (1, 1):", np.round(neighbor_count_distribution(graph, groups, 4, "A", one_each), 4))
    print("(k) person 4 told H, levels (2, 5):",
          np.round(neighbor_count_distribution(graph, groups, 4, "H", [point_mass(2), point_mass(5)]), 4))

    # (l) Against simulation: a random (non-degenerate) lottery, condition on
    #     person 4's signal by keeping only the draws where they were told A.
    mix_rng = np.random.default_rng(7)
    mixed = [mix_rng.dirichlet(np.ones(6)), mix_rng.dirichlet(np.ones(6))]
    exact = neighbor_count_distribution(graph, groups, 4, "A", mixed)
    counts = []
    for _ in range(40_000):
        levels = [mix_rng.choice(6, p=q) for q in mixed]
        profile = draw_profile_from_levels(groups, levels, mix_rng)
        if profile[4] == "A":
            counts.append(sum(profile[n] == "A" for n in graph.neighbors(4)))
    frequency = np.bincount(counts, minlength=len(exact)) / len(counts)
    print("(l) length, total:", len(exact), round(float(exact.sum()), 12),
          "| max |simulated - exact|:", round(float(np.abs(frequency - exact).max()), 4))

    # Step 3b-2 checks.
    import warnings
    from multiday_game import conditional_deviation_gain
    from network_game import all_action_profiles

    # (m) Hand values at levels (1, 1), pi = 0.1, v = 0.14. Extra infection cost
    #     at k = 1 is (L_day / gamma)(1 - pi)(1 - (1 - pi beta)) = 50 * 0.9 * 0.004 = 0.18.
    gains = level_deviation_gains(graph, groups, one_each, **params)
    print("(m) person 1 told A:", round(float(gains[1, 0]), 6),
          "| person 4 told A:", round(float(gains[4, 0]), 6),
          "| person 0 told H:", round(float(gains[0, 1]), 6))

    # (n) Same gains from the benchmark's own code: write the level lottery as a
    #     lottery over all 1024 profiles and call conditional_deviation_gain.
    #     P(profile) = prod_j P(level m_j) / C(5, m_j), m_j = its A count in community j.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mixed_gains = level_deviation_gains(graph, groups, mixed, **params)
    profile_probs = np.array([
        np.prod([mixed[j][sum(prof[i] == "A" for i in range(10) if groups[i] == j)]
                 / comb(5, sum(prof[i] == "A" for i in range(10) if groups[i] == j)) for j in range(2)])
        for prof in all_action_profiles(graph)])
    benchmark = np.array([[conditional_deviation_gain(graph, profile_probs, person, signal, **params)
                           for signal in "AH"] for person in range(10)])
    print("(n) profile lottery sums to 1:", np.isclose(profile_probs.sum(), 1.0),
          "| max |levels - benchmark|:", float(np.abs(mixed_gains - benchmark).max()))

    # (o) The response rule on the hand case: at levels (1, 1) people told H gain
    #     +0.01 by attending, so they switch; people told A stay.
    print("(o)", respond_v1("HAHHHHHAHH", gains))

    # Step 3b-3 checks.
    # (p) Level lotteries are a subset of all lotteries and their obedience rows
    #     are the CE rows (check (n)), so the level LP can never beat the CE.
    level_value, q, columns = level_obedience_lp(graph, groups, **params)
    print(f"(p) pi=0.1 v=0.14: level LP {level_value:.4f} | CE {-ce.fun:.4f} | level <= CE: {level_value <= -ce.fun + 1e-9}")

    # (q) At v = 0.28, pi = 0.1 everyone attending is the social optimum and a
    #     Nash equilibrium, so the level column (5, 5) is the answer.
    params_28 = dict(params, v=0.28)
    value_28, q_28, _ = level_obedience_lp(graph, groups, **params_28)
    print("(q) v=0.28: level LP equals all-attend:",
          np.isclose(value_28, -extra_cost_with_contact_value(graph, "A" * 10, **params_28)))

    # (r) The LP's lottery is obedient when checked with the benchmark's code:
    #     expand q over the 1024 profiles, P(profile) = q(m) / (C(5, m_0) C(5, m_1)).
    expanded = np.zeros(len(all_action_profiles(graph)))
    for index, prof in enumerate(all_action_profiles(graph)):
        m = tuple(sum(prof[i] == "A" for i in range(10) if groups[i] == j) for j in range(2))
        expanded[index] = q[columns.index(m)] / (comb(5, m[0]) * comb(5, m[1]))
    worst = max(conditional_deviation_gain(graph, expanded, person, signal, **params)
                for person in range(10) for signal in "AH"
                if expanded[[i for i, prof in enumerate(all_action_profiles(graph)) if prof[person] == signal]].sum() > 1e-12)
    print(f"(r) largest conditional gain from switching under the level LP: {worst:.2e} (<= 1e-9: {worst <= 1e-9})")

    # Step 3b-4 checks: learn an obedient lottery at pi = 0.1, v = 0.14 and grade
    # it exactly under V1 (obedience is NOT assumed when grading).
    import warnings
    warnings.simplefilter("ignore")
    for seed in range(3):
        _, learned = train_levels_primal_dual(graph, groups, **params, n_steps=20_000, seed=seed)
        if learned is None:
            print(f"(s) seed {seed}: no obedient lottery found")
            continue
        graded = exact_v1_value(graph, groups, learned, **params)
        obeyed = float(learned[0] @ values @ learned[1])
        print(f"(s) seed {seed}: P(level) clique 0 {np.round(learned[0], 2)}, clique 1 {np.round(learned[1], 2)}")
        print(f"    exact V1 value {graded:.4f} | equals obedient value: {np.isclose(graded, obeyed)} | "
              f"between all-home -0.5 and level LP {level_value:.4f}: {-0.5 <= graded <= level_value + 1e-9} | CE {-ce.fun:.4f}")

    # Step 3c-1 checks.
    from network_game import attendance_probabilities
    expanded_point = level_lottery_to_profile_lottery(graph, groups, one_each)
    profile_index = {"".join(prof): i for i, prof in enumerate(all_action_profiles(graph))}
    print("(t) total:", round(float(expanded_point.sum()), 12), "| profiles with positive probability:",
          int((expanded_point > 0).sum()), "| P(HAHHHHHAHH):", round(float(expanded_point[profile_index["HAHHHHHAHH"]]), 6))
    expanded_mixed = level_lottery_to_profile_lottery(graph, groups, mixed)
    hand = [float(mixed[groups[i]] @ (np.arange(6) / 5)) for i in range(10)]
    print("(u) attendance per person equals E[level] / 5:",
          np.allclose(attendance_probabilities(graph, expanded_mixed), hand))
    benchmark_mixed = np.array([[conditional_deviation_gain(graph, expanded_mixed, person, signal, **params)
                                 for signal in "AH"] for person in range(10)])
    print("(v) benchmark gains on the expanded lottery equal level_deviation_gains:",
          np.allclose(benchmark_mixed, mixed_gains, atol=1e-12))

    # Step 3d-1 checks: scenario lotteries.
    # (w) One scenario is just the product lottery.
    single = mixture_neighbor_count_distribution(graph, groups, 4, "A", [1.0], [mixed])
    print("(w) one scenario equals the product lottery:",
          np.allclose(single, neighbor_count_distribution(graph, groups, 4, "A", mixed)))

    # (x) Two scenarios, half each: z = 0 sends exactly one person in clique 0,
    #     z = 1 exactly one person in clique 1.
    z0, z1 = [point_mass(1), point_mass(0)], [point_mass(0), point_mass(1)]
    print("(x) person 0 told A:", np.round(mixture_neighbor_count_distribution(graph, groups, 0, "A", [0.5, 0.5], [z0, z1]), 4))
    print("    person 4 told H:", np.round(mixture_neighbor_count_distribution(graph, groups, 4, "H", [0.5, 0.5], [z0, z1]), 4))

    # (y) Against simulation of a random three-scenario lottery.
    weights3 = mix_rng.dirichlet(np.ones(3))
    comps3 = [[mix_rng.dirichlet(np.ones(6)), mix_rng.dirichlet(np.ones(6))] for _ in range(3)]
    exact3 = mixture_neighbor_count_distribution(graph, groups, 4, "H", weights3, comps3)
    counts3 = []
    for _ in range(40_000):
        z = mix_rng.choice(3, p=weights3)
        levels = [mix_rng.choice(6, p=q) for q in comps3[z]]
        profile = draw_profile_from_levels(groups, levels, mix_rng)
        if profile[4] == "H":
            counts3.append(sum(profile[n] == "A" for n in graph.neighbors(4)))
    frequency3 = np.bincount(counts3, minlength=len(exact3)) / len(counts3)
    print("(y) total:", round(float(exact3.sum()), 12),
          "| max |simulated - exact|:", round(float(np.abs(frequency3 - exact3).max()), 4))

    # Step 3d-2 checks.
    # (z) One scenario gives the product lottery's gains.
    gains_one, told_one = mixture_deviation_gains(graph, groups, [1.0], [mixed], **params)
    print("(z) one scenario equals level_deviation_gains:", np.allclose(gains_one, mixed_gains))

    # (aa) The two-scenario example of (x): person 4 told H sees k = 0 with 4/9
    #      and k = 1 with 5/9; attending pays c = 0.05 at k = 0 and
    #      c + v - 0.18 = 0.01 at k = 1, so the gain is 4/9 * 0.05 + 5/9 * 0.01.
    gains_two, told_two = mixture_deviation_gains(graph, groups, [0.5, 0.5], [z0, z1], **params)
    print("(aa) person 4 told H: gain", round(float(gains_two[4, 1]), 6), "| P(told H)", round(float(told_two[4, 1]), 6))

    # (bb) Levels (1, 1): exactly 8 people are told H and all of them switch (check (o)).
    gains_11, told_11 = mixture_deviation_gains(graph, groups, [1.0], [one_each], **params)
    print("(bb) expected ignores at levels (1, 1):", round(expected_ignores(gains_11, told_11), 6))

    # (cc) Against the benchmark on a random three-scenario lottery: expand it over
    #      the 1024 profiles (a weighted sum of the product expansions).
    gains3, _ = mixture_deviation_gains(graph, groups, weights3, comps3, **params)
    expanded3 = sum(w * level_lottery_to_profile_lottery(graph, groups, comp) for w, comp in zip(weights3, comps3))
    benchmark3 = np.array([[conditional_deviation_gain(graph, expanded3, person, signal, **params)
                            for signal in "AH"] for person in range(10)])
    print("(cc) max |mixture - benchmark|:", float(np.abs(gains3 - benchmark3).max()))

    # Step 3d-3 checks: the tie-breaker. Train with and without mu at two
    # points and grade exactly with the benchmark's gains.
    for v_value, k in ((0.28, 0), (0.14, 1)):
        point = dict(params, pi=k / 10, v=v_value)
        for mu_value in (0.0, 0.001, 0.01):
            _, w_kept, comps_kept = train_scenarios_primal_dual(graph, groups, **point, n_steps=10_000, seed=1, mu=mu_value)
            value, ignores = exact_v1_value_profiles(
                graph, mixture_to_profile_lottery(graph, groups, w_kept, comps_kept), **point)
            print(f"(dd) v={v_value} k={k} mu={mu_value}: exact V1 value {value:.4f}, expected ignores {ignores:.3f}")

    # Step 3e-1 checks: the vectorized count distribution at N = 200.
    # (ee) Same gains as the loop version, saved before the change (one world,
    #      random four-scenario lottery), and the time per gains table.
    import time
    from network_communities import make_community_network
    reference = np.load("/private/tmp/claude-501/-Users-ngoleminh-Documents-network-research/"
                        "3d81dcab-076e-41c2-83e3-d89d5cbd8740/scratchpad/gains_reference_n200.npz")
    graph200, communities200 = make_community_network(1)
    point200 = dict(params, pi=0.05)
    started = time.time()
    gains200, told200 = mixture_deviation_gains(graph200, communities200, reference["weights"],
                                                [list(comp) for comp in reference["components"]], **point200)
    first = time.time() - started
    started = time.time()
    mixture_deviation_gains(graph200, communities200, reference["weights"],
                            [list(comp) for comp in reference["components"]], **point200)
    print(f"(ee) N=200 same gains as the loop version: {np.allclose(gains200, reference['gains'], atol=1e-12)}"
          f" | same signal probabilities: {np.allclose(told200, reference['told'])}"
          f" | time {first:.2f}s first call, {time.time() - started:.3f}s cached (loop version 0.39s)")

    # Step 3e-2 checks.
    from multiday_game import actions_from_private_recommendations, summarize_trajectory
    from reinforcement_learning.lookahead_ce import run_lookahead_trajectory

    # (ff) Nearest trained count, by hand: grid {0, 4, 10}.
    print("(ff) nearest cell for k = 0, 1, 2, 3, 7, 8:", [nearest_cell([0, 4, 10], k) for k in (0, 1, 2, 3, 7, 8)])

    # (gg) A deterministic lottery (clique 0 all told A, clique 1 all told H, at
    #      every k) sends the same signals every day in both simulators, so with
    #      the same SIS draws the RL trajectory must equal the benchmark's
    #      run_lookahead_trajectory exactly (V1, willingness 0).
    half = ([1.0], [[point_mass(5), point_mass(0)]])
    det_table = {k: half for k in range(11)}
    start = np.zeros(10, dtype=bool)
    start[4] = True
    draws_rng = np.random.default_rng(11)
    draws = dict(infection_draws_by_day=draws_rng.random((14, 10)), recovery_draws_by_day=draws_rng.random((14, 10)))
    rl = run_rl_trajectory(graph, groups, start, det_table, 14, 0.04, 0.2, 10.0, 0.05, 0.14,
                           np.random.default_rng(1), np.random.default_rng(2), **draws)
    one_hot = np.eye(1024)[profile_index["AAAAAHHHHH"]]
    bench = run_lookahead_trajectory(graph, start, [[one_hot] * 11] * 14, np.zeros(10), 0.04, 0.2, 10.0, 0.05, 0.14,
                                     np.random.default_rng(1), np.random.default_rng(3), np.random.default_rng(2), **draws)
    print("(gg) same states, payoffs, actions as the benchmark:",
          np.array_equal(rl[0], bench[0]), np.allclose(rl[1], bench[1]), rl[3] == bench[3])

    # (hh) A random four-scenario lottery at every k: every day, the benchmark's
    #      own response rule applied to the RL's signals and the expanded
    #      lottery must give the RL's actions.
    mixed_table = {k: (weights3 / 1.0, comps3) for k in range(11)}
    states, payoffs, recs, acts = run_rl_trajectory(graph, groups, start, mixed_table, 14, 0.04, 0.2, 10.0, 0.05, 0.14,
                                                    np.random.default_rng(5), np.random.default_rng(6), **draws)
    lottery3 = mixture_to_profile_lottery(graph, groups, weights3, comps3)
    agree = all(actions_from_private_recommendations(graph, recs[t], lottery3, np.zeros(10), states[t].mean(),
                                                     0.04, 10.0, 0.2, 0.05, 0.14, np.random.default_rng(0)) == acts[t]
                for t in range(14))
    summary = summarize_trajectory(graph, states, payoffs, acts, recs)
    print(f"(hh) benchmark response rule agrees on all 14 days: {agree} | follow rate {summary['follow_rate']:.3f}")

    # (ii) N = 200: one world, 10 people infected at the start, the random
    #      four-scenario lottery of (ee) at every count. Only runs and timing.
    from network_communities import build_community_world
    world_graph, world_communities, world_start, *_ = build_community_world(np.random.SeedSequence(2026))
    table200 = {k: (reference["weights"], [list(comp) for comp in reference["components"]]) for k in (0, 10, 20)}
    started = time.time()
    states200, payoffs200, recs200, acts200 = run_rl_trajectory(
        world_graph, world_communities, world_start, table200, 14, 0.04, 0.2, 10.0, 0.05, 0.14,
        np.random.default_rng(7), np.random.default_rng(8))
    print(f"(ii) N=200: start infected {int(world_start.sum())}, states shape {states200.shape}, "
          f"time {time.time() - started:.1f}s")

    # Step 3e-3 checks.
    # (jj) 10-person network, cliques as the rotation groups: no recommendation
    #      and rotation must equal the saved V1 last-same-phase benchmark rows
    #      (game/data/multiday_v1_last_same_phase_v014.csv, start node 4) for the
    #      same replicate seeds.
    import csv as csv_module
    saved_rows = [r for r in csv_module.DictReader(open("game/data/multiday_v1_last_same_phase_v014.csv"))
                  if r["initial_case"] == "4"]
    replicate_seeds = np.random.SeedSequence(123).spawn(3)
    matches = []
    for replicate, child in enumerate(replicate_seeds):
        seed = int(child.generate_state(1, dtype=np.uint64)[0])
        result = compare_world_once(graph, groups, start, {"cliques": np.asarray(groups)}, mixed_table, 14, seed,
                                    0.04, 0.2, 10.0, 0.05, 0.14)
        for ours, theirs in (("no_recommendation", "no_recommendation"), ("rotation_cliques", "fixed_rotation")):
            saved = [float(r["group_payoff"]) for r in saved_rows if r["policy"] == theirs][replicate]
            matches.append(abs(result[ours]["group_payoff"] - saved) < 1e-9)
    print("(jj) no-rec and rotation equal the saved benchmark on 3 replicates:", all(matches), len(matches))

    # (kk) N = 200, one world: every policy runs; RL on the random lottery of (ii).
    #      v = 0 here: at v = 0.14 attending pays for everybody until prevalence
    #      passes about 8.5%, so on this world all policies coincide (see chat).
    *_, world_groups, _controls, _simulation = build_community_world(np.random.SeedSequence(2026))
    started = time.time()
    result200 = compare_world_once(world_graph, world_communities, world_start, world_groups, table200, 14, 99,
                                   0.04, 0.2, 10.0, 0.05, 0.0)
    print(f"(kk) N=200 policies: {sorted(result200)} | time {time.time() - started:.1f}s")
    print("     infected person-days:", {name: r["infected_person_days"] for name, r in result200.items()})

    # Step 3e-4 checks: a tiny table on the 10-person network.
    small_table, small_scores = train_rl_table(graph, groups, (0, 5, 10), 0.04, 0.2, 10.0, 0.05, 0.28,
                                               n_steps=3000, n_seeds=1, train_seed=2026)
    w0, comps0 = small_table[0]
    print("(ll) cells:", sorted(small_table), "| scenario weights sum to 1:", np.isclose(np.sum(w0), 1.0),
          "| component shapes:", len(comps0), "x", len(comps0[0]), "x", len(comps0[0][0]))
    print("(mm) k = 0, v = 0.28 training score:", round(float(small_scores[0]), 4))
