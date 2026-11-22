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
                      recommendation_rng, sis_rng, *, infection_draws_by_day=None, recovery_draws_by_day=None):
    """Play a scenario-lottery table on the simulator for `days` days, any network size.

    table: dict {trained count k: (weights, components)}. Like the daily CE,
    the recommender sees only today's infected count k and uses the lottery
    trained at the nearest count in the table (at N = 200 only a grid of k is
    trained). People respond with the V1 rule using the TRUE prevalence
    pi = k / N and the public lottery: if the nearest cell's lottery is not
    obedient at the true pi, they ignore it where it pays, and that is scored.
    Disease and payoffs use run_one_day, the benchmark's code, with the paired
    SIS draws. Outputs match run_lookahead_trajectory (no willingness, V1),
    so summarize_trajectory can read them.
    """
    from multiday_game import run_one_day

    n_people = graph.number_of_nodes()
    grid = sorted(table)
    gains_cache = {}   # k -> gains table; it depends only on (cell lottery, pi = k / N)

    infected = initial_infected.copy()
    infection_history = [infected.copy()]
    payoff_history, recommendation_history, action_history = [], [], []

    for day in range(days):
        infection_draws = None if infection_draws_by_day is None else infection_draws_by_day[day]
        recovery_draws = None if recovery_draws_by_day is None else recovery_draws_by_day[day]

        k = int(infected.sum())
        pi = k / n_people
        weights, components = table[nearest_cell(grid, k)]
        if k not in gains_cache:
            gains_cache[k], _ = mixture_deviation_gains(graph, groups, weights, components,
                                                        pi, beta, L_day, gamma, c, v)

        # Draw the hidden scenario, the levels, and who is told A.
        z = recommendation_rng.choice(len(weights), p=weights)
        levels = [recommendation_rng.choice(len(q), p=q) for q in components[z]]
        recommendations = draw_profile_from_levels(groups, levels, recommendation_rng)

        # Fill `...`: the actual actions under V1, from today's signals and the
        # gains table of this k (one call to respond_v1).
        actions = respond_v1(recommendations, gains_cache[k])

        infected, payoffs = run_one_day(graph, infected, actions, beta, gamma, L_day, c, v, sis_rng,
                                        infection_draws=infection_draws, recovery_draws=recovery_draws)
        infection_history.append(infected.copy())
        payoff_history.append(payoffs)
        recommendation_history.append(recommendations)
        action_history.append(actions)

    return np.stack(infection_history), np.stack(payoff_history), recommendation_history, action_history


def compare_world_once(graph, communities, initial_infected, rotation_groups, rl_table, days, seed,
                       beta, gamma, L_day, c, v, *, rotation_belief="last_same_phase"):
    """Run RL, rotation (one per group split) and no recommendation on the same seed: {policy: summary}.

    Paired like compare_policies_once in game/multiday_game.py: the same
    spawn(7) streams in the same order, the same SIS draws for every policy,
    V1 (willingness 0, no imitation). On the 10-person network with the two
    cliques as the rotation groups, the no-recommendation and rotation rows
    are therefore exactly the benchmark's rows for the same seed.
    rotation_groups: {split name: 0/1 group array}, e.g. the whole / random /
    even splits of build_community_world. Rotation people use the
    last-same-phase belief, the main comparison Wayne asked for.
    """
    from multiday_game import (fixed_rotation_actions, initial_willingness, run_fixed_rotation_trajectory,
                               run_no_recommendation_trajectory, summarize_trajectory)

    params = dict(beta=beta, gamma=gamma, L_day=L_day, c=c, v=v)
    n_people = graph.number_of_nodes()
    (sis_seed, decision_seed, _imitation_seed, recommendation_seed, revision_seed,
     willingness_seed, _shuffle_seed) = np.random.SeedSequence(seed).spawn(7)
    rng = np.random.default_rng

    willingness = initial_willingness(n_people, "v1", rng(willingness_seed))
    sis_draw_rng = rng(sis_seed)
    shared_draws = dict(infection_draws_by_day=sis_draw_rng.random((days, n_people)),
                        recovery_draws_by_day=sis_draw_rng.random((days, n_people)))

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
            decision_rng=rng(decision_seed), sis_rng=rng(sis_seed), imitation_rng=None,
            belief=rotation_belief, **shared_draws)
        results[f"rotation_{name}"] = summarize_trajectory(graph, states, payoffs, actions, schedule, willingness_history)

    # Fill `...`: the RL trajectory, run_rl_trajectory with a FRESH generator
    # built from recommendation_seed (rng(recommendation_seed)) and the same
    # sis stream and shared draws as the other policies.
    states, payoffs, recommendations, actions = run_rl_trajectory(graph, communities, initial_infected, rl_table, days, beta, gamma, L_day, c, v, rng(recommendation_seed), rng(sis_seed), **shared_draws)
    results["rl"] = summarize_trajectory(graph, states, payoffs, actions, recommendations)
    return results


# Trained infected counts for the 200-person network: dense where 14-day runs
# from 10 infected people spend their time (k <= 40), sparse above. 20 cells.
COMMUNITY_K_GRID = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 50, 70, 100, 200)


def train_rl_table(graph, communities, grid, beta, gamma, L_day, c, v, n_steps, n_seeds, train_seed, *,
                   mu=0.01, dual_every=100):
    """Train one scenario lottery per count in `grid`: the table run_rl_trajectory plays.

    Each cell k is the one-day problem at pi = k / N, trained with
    train_scenarios_primal_dual on n_seeds seeds (child seeds of train_seed,
    never the evaluation seeds); the lottery with the best training score is
    kept, as in run_rl_benchmark.py. At N = 200 the gains table costs 0.045 s,
    so dual_every = 100 (instead of 20) keeps a 20,000-step run near 20 s.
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
