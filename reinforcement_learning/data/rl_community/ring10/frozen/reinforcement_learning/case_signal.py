"""Round 12, step 2: what the planner sees of the epidemic, per community.

Wayne (Round 12): "Add neighbor cases and the case trend to the state. Then
switch the observed signal to detected cases, e.g. half of cases detected with
a 2-day delay."

Round 11's rules and RL saw one case number per community: the TRUE number of
infected members at the start of the day. Step 2 replaces that number by the
planner's own case signal O_c(d) and adds two numbers built from it:
  O_c(d)  own cases. Setting I: the true count (Round 11). Setting II (D7):
          members infected at the start of day max(d - delay, 0) whose current
          infection episode was detected; each episode is detected with
          probability p, decided once when it starts.
  N_c(d)  neighbor cases (D5): sum over c' != c of e_cc' * O_c'(d) / 25, the
          expected number of contacts between c's members and infected people
          in other communities (e_cc' = contact edges between c and c').
  T_c(d)  trend (D6): O_c(d) - O_c(d - 2), with O_c(-1) = O_c(-2) = O_c(0).
Setting I is p = 1, delay 0: then O is exactly Round 11's count, which is the
nesting check of D7 (the Round 11 rule rows must come out unchanged).

Nothing here changes the epidemic: infections, payoffs and the follow rate are
the same in both settings. Only what the planner sees changes.

The detection coins come from a NEW stream 13, added at the end of the spawn
(spawn(12) -> spawn(13)), pre-drawn as a (days + 1) x N uniform matrix U13, so
every policy played on a seed sees the same coins. Row t is used for the
episodes that start at the start of day t (row 0: the initial outbreak).

Built one function at a time (Round 12 checklist in STATE.md). This file is
new so that it can be written while the step 1 batch (which imports
rl_recommender, community_rl and run_community_rules) is still running.
"""

import numpy as np


def update_detected(infected_now, infected_before, detected_before, uniforms_now, detect_prob):
    """Who is infected now AND has a detected current episode (D7), boolean (N,).

    Called once per start-of-day state, in order t = 0, 1, 2, ...
      infected_now     bool (N,)  infected at the start of day t
      infected_before  bool (N,)  infected at the start of day t - 1
                                  (day 0: all False, so the initial outbreak
                                  starts an episode for every infected person)
      detected_before  bool (N,)  this function's output for day t - 1
                                  (day 0: all False)
      uniforms_now     (N,)       row t of U13
      detect_prob      p in [0, 1]

    An infection episode is a run of consecutive days on which a person is
    infected at the start of the day. It starts on day t when the person is
    infected at the start of day t but was not at the start of day t - 1.
    The coin is thrown ONCE, when the episode starts: the episode is detected
    iff uniforms_now[i] < p. While the episode lasts the person keeps that flag,
    whatever later rows of U13 say. After recovery the person has no episode
    (False). A later reinfection is a new episode with a new coin.

    Why per episode (D7): Wayne's "half of cases detected" reads as half of
    the infections. A new coin every day would detect almost every long
    infection on some day, so far more than half would be seen.

    Daily snapshots only: a person who recovers and is re-infected from
    outside on the same day is infected in both snapshots, so this counts as
    one episode. The network itself cannot re-infect someone on the day they
    recover (sis_step skips infected people when it draws infections).

    p = 1 gives detected == infected on every day (U13 < 1 always). This is
    the base of the nesting check.
    """
    infected_now = np.asarray(infected_now, dtype=bool)
    infected_before = np.asarray(infected_before, dtype=bool)
    detected_before = np.asarray(detected_before, dtype=bool)
    uniforms_now = np.asarray(uniforms_now, dtype=float)
    # Fill `...`: new_episode, bool (N,): infected now AND not infected the
    # day before (elementwise & and ~ on the boolean arrays above).
    new_episode = infected_now & (~infected_before)
    # Fill `...`: detected_now, bool (N,). For each person:
    #   new episode        -> this episode's coin: uniforms_now < detect_prob
    #   episode continues  -> the flag from yesterday: detected_before
    #   not infected now   -> False
    # One np.where(new_episode, coin, detected_before) covers the first two
    # cases; then AND it with infected_now for the third.
    detected_now = np.where(new_episode, uniforms_now < detect_prob, detected_before) & infected_now
    return detected_now


def community_link_matrix(graph, communities):
    """e_cc' of D5, (n_communities, n_communities) int: contact edges between members of c and members of c'.

    The contact graph never changes within a run, so this is built once per
    world. Symmetric: an edge between a person in c and a person in c' links c
    to c' AND c' to c, so it adds 1 to both [c, c'] and [c', c]. Edges inside a
    community are left out, so the diagonal stays 0: N_c measures pressure from
    OTHER communities, and the community's own cases are already O_c.
    Row c then sums to the number of cross-community edges at c's members,
    the count that cross_community_edges (rl_recommender.py) gives per source
    community.
    """
    communities = np.asarray(communities, dtype=int)
    n_communities = int(communities.max()) + 1
    links = np.zeros((n_communities, n_communities), dtype=int)
    for a, b in graph.edges:
        ca, cb = communities[a], communities[b]
        if ca != cb:
            # Fill `...`: add this edge to the matrix in BOTH directions
            # (two `+= 1` statements: one at [ca, cb], one at [cb, ca]).
            links[ca, cb] +=1
            links[cb, ca] +=1
    return links


def neighbor_cases(links, own_cases, community_sizes):
    """N_c of D5, float (n_communities,): sum over c' != c of e_cc' * O_c' / n_c'.

    O_c' / n_c' is the share of c' that the planner sees infected. If those
    infected members were spread at random over c', each of the e_cc' edges
    from c to c' would end at an infected person with that probability. So N_c
    is the expected number of contacts between c's members and infected people
    in other communities: the community-level version of step 2b's exposure,
    built from community counts only (the same kind of information as own
    cases). In the 8 x 25 worlds one case in a typical other community adds
    about 7.2 / 25 = 0.29.
    The diagonal of links is 0, so summing over every c' is the same as summing
    over c' != c.
    """
    links = np.asarray(links, dtype=float)
    shares = np.asarray(own_cases, dtype=float) / np.asarray(community_sizes, dtype=float)
    # Fill `...`: for every c at once, the sum over c' of links[c, c'] *
    # shares[c']: one matrix-vector product (the @ operator).
    # N is a multiple of 1 / 25 (integer edges x integer cases / 25), and so
    # is every n_star of D8, so N can EQUAL a threshold. Summing floats can
    # land one bit below (66/25 came out as 2.6399999999999997), which would
    # turn N >= n_star into False at an exact tie. Rounding to 9 decimals
    # removes that noise; true values of N are at least 0.04 apart.
    return np.round(links @ shares, 9)


class CaseSignal:
    """The planner's case signal for ONE run: O, N, T per community every morning (D5, D6, D7).

    Build one per run (it holds that run's detection flags and history), then
    call observe(day, infected) every morning, in order day = 0, 1, 2, ...,
    with the infected state at the start of the day (bool (N,)). It returns
    three arrays (n_communities,):
      own       O_c(d) = detected cases at the start of day max(d - delay, 0)
      neighbor  N_c(d) = neighbor_cases of O (D5)
      trend     T_c(d) = O_c(d) - O_c(d - 2), with O_c(-1) = O_c(-2) = O_c(0) (D6)

    The detection flags are updated on EVERY morning, also while the delay
    still hides that morning from the planner: an episode's coin is thrown on
    the day the episode starts, whether or not anyone looks yet.

    communities      (N,) community of each person
    links            e_cc' from community_link_matrix (fixed per world)
    detect_uniforms  U13, (days + 1, N); row t is used on the morning of day t
    detect_prob, delay
                     setting I: 1 and 0, so O is the true count that Round 11's
                     rules saw (U13 never decides anything, since U < 1);
                     setting II (D7): 0.5 and 2.

    history[t] = detected cases per community at the start of day t (int),
    one row per call so far (what the planner WILL see `delay` days later).
    """

    def __init__(self, communities, links, detect_uniforms, detect_prob=1.0, delay=0):
        self.communities = np.asarray(communities, dtype=int)
        self.links = np.asarray(links)
        self.sizes = np.bincount(self.communities, minlength=len(self.links))
        self.uniforms = np.asarray(detect_uniforms, dtype=float)
        if self.uniforms.shape[1] != len(self.communities):
            raise ValueError(f"detect_uniforms must have one column per person, got shape {self.uniforms.shape}")
        if not 0.0 <= detect_prob <= 1.0 or int(delay) != delay or delay < 0:
            raise ValueError(f"need 0 <= detect_prob <= 1 and an integer delay >= 0, got {detect_prob}, {delay}")
        self.detect_prob, self.delay = float(detect_prob), int(delay)
        n_people = len(self.communities)
        self.infected_before = np.zeros(n_people, dtype=bool)   # day 0: nobody was infected "yesterday"
        self.detected = np.zeros(n_people, dtype=bool)
        self.history = []

    def observe(self, day, infected):
        # The flags and the history only make sense day after day, so a
        # skipped or repeated morning is an error, not something to guess around.
        if day != len(self.history):
            raise ValueError(f"observe must be called for day {len(self.history)} next, got day {day}")
        infected = np.asarray(infected, dtype=bool)
        self.detected = update_detected(infected, self.infected_before, self.detected,
                                        self.uniforms[day], self.detect_prob)
        self.infected_before = infected.copy()
        self.history.append(np.bincount(self.communities, weights=self.detected,
                                        minlength=len(self.links)).astype(int))
        # Fill `...`: own, the row of self.history the planner sees this
        # morning: the snapshot of `delay` days ago, but never before day 0
        # (D7: for d < delay the planner sees the day-0 snapshot).
        own = self.history[max(day - self.delay, 0)]
        # Fill `...`: trend = own minus O(d - 2), where O(d - 2) is what the
        # planner saw two mornings ago: apply the same rule as for `own` to
        # day d - 2. Check that your index also gives O(0) when d < 2
        # (D6: O(-1) = O(-2) = O(0), so T = 0 on days 0 and 1).
        trend = own - self.history[max(day - 2 - self.delay, 0)]
        return own, neighbor_cases(self.links, own, self.sizes), trend


if __name__ == "__main__":
    # Sanity check for update_detected. Every expected value below is worked
    # out by hand from the D7 definition or follows from a limit (p = 1, p = 0)
    # or an invariant. None of them comes from running the function.

    def run_history(infected_rows, uniform_rows, p):
        """Apply update_detected to every row in order, starting from all False."""
        n = infected_rows.shape[1]
        before, flags = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        out = []
        for infected, uniforms in zip(infected_rows, uniform_rows):
            flags = update_detected(infected, before, flags, uniforms, p)
            out.append(flags)
            before = infected
        return np.array(out)

    # (1) Hand example: 5 people, start of days 0-3, p = 0.5.
    infected_rows = np.array([[1, 1, 0, 0, 0],
                              [1, 0, 1, 0, 0],
                              [0, 0, 1, 1, 0],
                              [1, 0, 1, 1, 0]], dtype=bool)
    uniform_rows = np.array([[0.2, 0.7, 0.1, 0.9, 0.3],
                             [0.9, 0.1, 0.8, 0.1, 0.1],
                             [0.1, 0.1, 0.2, 0.3, 0.1],
                             [0.4, 0.9, 0.1, 0.9, 0.2]])
    # Worked by hand:
    # day 0: persons 0, 1 start episodes; coins 0.2 < 0.5 yes, 0.7 no -> [1 0 0 0 0]
    # day 1: person 0 continues, keeps 1 (0.9 is ignored); person 2 starts,
    #        coin 0.8 no; person 1 recovered -> [1 0 0 0 0]
    # day 2: person 0 recovered; person 2 continues, keeps 0 (0.2 is ignored);
    #        person 3 starts, coin 0.3 yes -> [0 0 0 1 0]
    # day 3: person 0 is re-infected, a NEW episode, coin 0.4 yes; person 2
    #        keeps 0 (0.1 ignored); person 3 keeps 1 (0.9 ignored) -> [1 0 0 1 0]
    # Person 4 is never infected, so always 0 despite low uniforms.
    expected = np.array([[1, 0, 0, 0, 0],
                         [1, 0, 0, 0, 0],
                         [0, 0, 0, 1, 0],
                         [1, 0, 0, 1, 0]], dtype=bool)
    got = run_history(infected_rows, uniform_rows, 0.5)
    print("(1) hand example        ", "PASS" if np.array_equal(got, expected) else f"FAIL\n{got.astype(int)}")

    # A random 200-person, 121-day history (a two-state Markov chain per
    # person, not the SIS model: the function must work on any history).
    rng = np.random.default_rng(12)
    n, rows = 200, 121
    history = np.zeros((rows, n), dtype=bool)
    history[0] = rng.random(n) < 0.1
    for t in range(1, rows):
        stay, catch = rng.random(n) >= 0.3, rng.random(n) < 0.05
        history[t] = np.where(history[t - 1], stay, catch)
    uniforms = rng.random((rows, n))

    # (2) p = 1: every episode is detected, so detected == infected on every day.
    print("(2) p = 1 -> infected    ", "PASS" if np.array_equal(run_history(history, uniforms, 1.0), history) else "FAIL")
    # (3) p = 0: nothing is ever detected.
    print("(3) p = 0 -> nothing     ", "PASS" if not run_history(history, uniforms, 0.0).any() else "FAIL")

    flags = run_history(history, uniforms, 0.5)
    # (4) Never detected without being infected.
    print("(4) detected => infected ", "PASS" if not (flags & ~history).any() else "FAIL")
    # (5) The flag is constant within an episode: infected on two days in a
    # row -> same flag on both days.
    both = history[1:] & history[:-1]
    print("(5) flag kept in episode ", "PASS" if np.array_equal(flags[1:][both], flags[:-1][both]) else "FAIL")
    # (6) About half of the episodes are detected. Episode starts: day 0
    # infected, or infected today and not yesterday. With E episodes the
    # detected share is Binomial(E, 0.5) / E: within 3 SE = 1.5 / sqrt(E) of 0.5.
    starts = np.vstack([history[:1], history[1:] & ~history[:-1]])
    share, n_episodes = flags[starts].mean(), int(starts.sum())
    ok = abs(share - 0.5) < 1.5 / np.sqrt(n_episodes)
    print(f"(6) share detected {share:.3f} of {n_episodes} episodes (0.5 +- {1.5 / np.sqrt(n_episodes):.3f})",
          "PASS" if ok else "FAIL")

    # Sanity check for community_link_matrix and neighbor_cases (2b). Expected
    # values: worked by hand, the D5 numbers recorded in DECISIONS.md (measured
    # earlier in a scratch script), or the existing cross_community_edges.
    import networkx as nx
    from reinforcement_learning.rl_recommender import cross_community_edges
    from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds

    # (7) Hand example: 5 people, communities [0, 0, 1, 1, 2] (sizes 2, 2, 1).
    # Edges: (0,1) inside c0, left out; (0,2), (1,2), (1,3) link c0-c1 -> e01 = 3;
    # (0,4) links c0-c2 -> e02 = 1; (3,4) links c1-c2 -> e12 = 1.
    toy = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (3, 4), (0, 4)])
    toy_links = community_link_matrix(toy, [0, 0, 1, 1, 2])
    expected_links = np.array([[0, 3, 1], [3, 0, 1], [1, 1, 0]])
    print("(7) hand link matrix     ", "PASS" if np.array_equal(toy_links, expected_links) else f"FAIL\n{toy_links}")
    # (8) Hand N with O = [2, 1, 1], sizes [2, 2, 1]:
    # N0 = 3 * 1/2 + 1 * 1/1 = 2.5;  N1 = 3 * 2/2 + 1 * 1/1 = 4.0;  N2 = 1 * 2/2 + 1 * 1/2 = 1.5.
    toy_n = neighbor_cases(expected_links, [2, 1, 1], [2, 2, 1])
    print("(8) hand neighbor cases  ", "PASS" if np.allclose(toy_n, [2.5, 4.0, 1.5]) else f"FAIL {toy_n}")

    # (9) The 40 validation + eval worlds: symmetric, zero diagonal, row sums
    # equal cross_community_edges' count per community; off-diagonal entries
    # match D5: all 2,240 pairs linked, mean 7.19, sd 2.69, range 1-15.
    off_diagonal, structure_ok = [], True
    for split in ("validation", "eval"):
        for w in range(N_WORLDS):
            (graph, communities, *_), _seeds = world_and_seeds(split, w, runs=1)
            links = community_link_matrix(graph, communities)
            source, _target = cross_community_edges(graph, np.asarray(communities))
            structure_ok &= (np.array_equal(links, links.T) and not np.diag(links).any()
                             and np.array_equal(links.sum(axis=1), np.bincount(source, minlength=len(links))))
            off_diagonal += list(links[~np.eye(len(links), dtype=bool)])
    off_diagonal = np.array(off_diagonal)
    print("(9a) symmetric, diag 0, row sums = cross_community_edges", "PASS" if structure_ok else "FAIL")
    d5 = (len(off_diagonal), round(off_diagonal.mean(), 2), round(off_diagonal.std(), 2),
          int(off_diagonal.min()), int(off_diagonal.max()))
    print(f"(9b) pairs {d5[0]}, mean {d5[1]}, sd {d5[2]}, range {d5[3]}-{d5[4]} (D5: 2240, 7.19, 2.69, 1-15)",
          "PASS" if d5 == (2240, 7.19, 2.69, 1, 15) else "FAIL")

    # (10) Limits on validation world 0: no cases -> N = 0; everyone infected ->
    # every cross edge ends at an infected person, so N = step 2b's exact
    # exposure with all infected = cross-community edges per community.
    (graph, communities, *_), _seeds = world_and_seeds("validation", 0, runs=1)
    communities = np.asarray(communities)
    links = community_link_matrix(graph, communities)
    sizes = np.bincount(communities)
    source, target = cross_community_edges(graph, communities)
    all_infected = np.ones(len(communities), dtype=bool)
    exposure_all = np.bincount(source[all_infected[target]], minlength=len(sizes))
    ok = (np.allclose(neighbor_cases(links, np.zeros(len(sizes)), sizes), 0)
          and np.allclose(neighbor_cases(links, sizes, sizes), exposure_all))
    print("(10) limits O = 0, O = everyone", "PASS" if ok else "FAIL")

    # (11) D5's meaning: N = the AVERAGE exact exposure when each community's
    # O_c cases sit on O_c members drawn at random. Monte Carlo over 4,000
    # placements (own stream), mean within 4 SE of N in every community.
    own = np.array([3, 0, 1, 5, 0, 2, 0, 1])
    place_rng = np.random.default_rng(1212)
    members = [np.flatnonzero(communities == c) for c in range(len(sizes))]
    samples = []
    for _ in range(4000):
        infected = np.zeros(len(communities), dtype=bool)
        for c, k in enumerate(own):
            infected[place_rng.choice(members[c], size=k, replace=False)] = True
        samples.append(np.bincount(source[infected[target]], minlength=len(sizes)))
    samples = np.array(samples, dtype=float)
    mc_mean, mc_se = samples.mean(axis=0), samples.std(axis=0) / np.sqrt(len(samples))
    n_formula = neighbor_cases(links, own, sizes)
    ok = np.all(np.abs(mc_mean - n_formula) < 4 * mc_se + 1e-12)
    print("(11) N = mean exposure    ", "PASS" if ok else "FAIL",
          "| N", np.round(n_formula, 2), "| MC", np.round(mc_mean, 2))

    # Sanity check for CaseSignal (2c). Expected values: worked by hand from
    # D5-D7, or the true counts of a saved-stream run computed with bincount,
    # or the decisions Round 11's m1 rule made on that run.
    from reinforcement_learning.community_rl import DAYS, community_policy_trajectory
    from reinforcement_learning.rl_recommender import CommunityRotationRule

    def replay(signal, states, days):
        """Call observe on mornings 0..days-1; stack own, neighbor, trend by day."""
        rows = [signal.observe(d, states[d]) for d in range(days)]
        return tuple(np.array([r[i] for r in rows]) for i in range(3))

    # (12) Hand example, setting II (p = 0.5, delay 2): 3 people, communities
    # [0, 0, 1] (sizes 2, 1), one edge between the communities (e01 = 1).
    hand_states = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=bool)
    hand_u = np.array([[0.1, 0.9, 0.9],    # day 0: person 0 starts, 0.1 < 0.5 detected
                       [0.9, 0.3, 0.9],    # day 1: person 1 starts, 0.3 detected
                       [0.9, 0.9, 0.4],    # day 2: person 2 starts, 0.4 detected; person 0 recovered
                       [0.9, 0.9, 0.9],    # day 3: persons 1, 2 continue (detected)
                       [0.8, 0.9, 0.9],    # day 4: person 0 re-infected, 0.8 NOT detected; person 1 recovered
                       [0.1, 0.1, 0.1]])   # day 5: nobody infected
    # Detected per community at the start of each day (history):
    # H0 [1,0]  H1 [2,0]  H2 [1,1]  H3 [1,1]  H4 [0,1]  H5 [0,0]
    # own O(d) = H[max(d-2, 0)]:  H0 H0 H0 H1 H2 H3
    # trend O(d) - O(d-2):        0, 0, H0-H0, H1-H0, H2-H0, H3-H1
    # neighbor: N_c0 = 1 * O_c1 / 1, N_c1 = 1 * O_c0 / 2
    exp_own = np.array([[1, 0], [1, 0], [1, 0], [2, 0], [1, 1], [1, 1]])
    exp_trend = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [-1, 1]])
    exp_neighbor = np.array([[0, 0.5], [0, 0.5], [0, 0.5], [0, 1.0], [1, 0.5], [1, 0.5]])
    hand = CaseSignal([0, 0, 1], [[0, 1], [1, 0]], hand_u, detect_prob=0.5, delay=2)
    own, neighbor, trend = replay(hand, hand_states, 6)
    ok = (np.array_equal(own, exp_own) and np.array_equal(trend, exp_trend) and np.allclose(neighbor, exp_neighbor)
          and np.array_equal(np.array(hand.history), [[1, 0], [2, 0], [1, 1], [1, 1], [0, 1], [0, 0]]))
    print("(12) hand O, N, T (p 0.5, delay 2)", "PASS" if ok else f"FAIL\nown {own.tolist()}\ntrend {trend.tolist()}")

    # One real run: validation world 0, first validation seed, 0.75 v_dom,
    # lambda 0.1, flips 0.01, played by Round 11's m1 rule (true counts).
    world, seeds = world_and_seeds("validation", 0, runs=1)
    communities = np.asarray(world[1])
    links = community_link_matrix(world[0], communities)
    m1 = CommunityRotationRule("min_cases", 1)
    states = np.asarray(community_policy_trajectory(world, DAYS, seeds[0], 0.07125, 0.1, 0.01, m1)[0])
    true_counts = np.array([np.bincount(communities, weights=s, minlength=8) for s in states[:DAYS]]).astype(int)
    u13 = np.random.default_rng(13).random((DAYS + 1, len(communities)))   # any uniforms: stream 13 is wired in 2e

    # (13) Setting I (p 1, delay 0): O = the true counts every morning, so
    # O >= 1 reproduces every decision the m1 rule made in that run; T = the
    # 2-day change of the true counts (0 on days 0-1); N = neighbor_cases of them.
    own, neighbor, trend = replay(CaseSignal(communities, links, u13, 1.0, 0), states, DAYS)
    lag2 = true_counts[np.maximum(np.arange(DAYS) - 2, 0)]
    ok = (np.array_equal(own, true_counts) and np.array_equal(own >= 1, np.array(m1.decisions))
          and np.array_equal(trend, true_counts - lag2)
          and np.allclose(neighbor, [neighbor_cases(links, c, np.bincount(communities)) for c in true_counts]))
    print("(13) p 1 / delay 0 = true counts, m1 decisions", "PASS" if ok else "FAIL")

    # (14) p 1, delay 2: O(d) = true counts of morning max(d - 2, 0).
    own, _, trend = replay(CaseSignal(communities, links, u13, 1.0, 2), states, DAYS)
    lag4 = true_counts[np.maximum(np.arange(DAYS) - 4, 0)]
    ok = np.array_equal(own, lag2) and np.array_equal(trend, lag2 - lag4) and not trend[:2].any()
    print("(14) p 1 / delay 2 = counts 2 days back", "PASS" if ok else "FAIL")

    # (15) p 0.5, delay 0: detected cases never exceed true cases, and some
    # infected community-days look smaller (the printed share is for this one
    # run with no delay, so it is not comparable with D7's 40%, which had delay 2).
    own, _, _ = replay(CaseSignal(communities, links, u13, 0.5, 0), states, DAYS)
    ok = (own <= true_counts).all() and (own < true_counts).any()
    print("(15) p 0.5: 0 <= O <= true, some missed", "PASS" if ok else "FAIL",
          f"| share of infected community-days seen as 0: {np.mean(own[true_counts > 0] == 0):.2f}")

    # (16) Mornings must come in order.
    try:
        bad = CaseSignal(communities, links, u13)
        bad.observe(0, states[0])
        bad.observe(2, states[2])
        print("(16) skipped day refused   FAIL")
    except ValueError:
        print("(16) skipped day refused   PASS")

    # Sanity check for the wiring (2d run_rl_trajectory, 2e stream 13 in
    # compare_world_once and community_policy_trajectory) = gates R1 and R2.
    # Expected values: the SAVED Round 11 rule file of validation world 0
    # (0.75 v_dom, lambda 0.1, eps 0.01), first 5 runs, and replays with
    # CaseSignal (checked in (12)-(16)) on stream 13 re-derived by hand.
    import csv
    from multiday_game import summarize_trajectory
    from reinforcement_learning.rl_recommender import compare_world_once
    from reinforcement_learning.run_community_rules import BETA, C, GAMMA, L_DAY, OUT, output_path

    V, LAM, EPS, RUNS = 0.07125, 0.1, 0.01, 5
    world, seeds = world_and_seeds("validation", 0, runs=RUNS)
    graph, communities, initial, groups = world[:4]
    communities = np.asarray(communities)
    saved_path = output_path("validation", V, LAM, EPS, 0, DAYS, OUT)
    saved = {(int(r["run"]), r["policy"]): r for r in csv.DictReader(saved_path.open()) if int(r["run"]) < RUNS}

    def play_world(**detect):
        """compare_world_once on the first RUNS validation seeds, as run_community_rules does."""
        return [compare_world_once(graph, communities, initial, groups, None, DAYS, seed, BETA, GAMMA, L_DAY, C, V,
                                   rl_belief="b1", behavior="v3", include_random_ne=True,
                                   include_community_rules=True, intro_rate=LAM, flip_prob=EPS, **detect)
                for seed in seeds]

    def same_as_saved(run, policy, summary):
        row = saved[(run, policy)]
        return (float(row["group_payoff"]) == float(summary["group_payoff"])
                and row.get("rotating_path", "") == str(summary.get("rotating_path", "")))

    # (17) Gate R1: defaults (p 1, delay 0) reproduce EVERY saved row
    # (23 policies x 5 runs): rules, pure Nash, rotations, no recommendation.
    setting_one = play_world()
    matches = [same_as_saved(run, p, s) for run, res in enumerate(setting_one) for p, s in res.items()]
    print(f"(17) R1: p 1 / delay 0 = saved Round 11 rows ({sum(matches)}/{len(matches)}, expect {len(saved)})",
          "PASS" if all(matches) and len(matches) == len(saved) else "FAIL")

    # (18) Gate R1, community_rl path: community_policy_trajectory (used by
    # REINFORCE and PPO) with m2 at the defaults = the saved m2 rows.
    ok = True
    for run, seed in enumerate(seeds):
        states, payoffs, recommendations, actions, strategy_history = community_policy_trajectory(
            world, DAYS, seed, V, LAM, EPS, CommunityRotationRule("min_cases", 2))
        summary = summarize_trajectory(graph, states, payoffs, actions, recommendations, strategy_history)
        ok &= float(saved[(run, "rule_cases_m2")]["group_payoff"]) == float(summary["group_payoff"])
    print("(18) R1: community_policy_trajectory m2 = saved rows", "PASS" if ok else "FAIL")

    # (19) Gate R2: setting II (p 0.5, delay 2). Rows that never read cases
    # (pure Nash, rotations, no recommendation, always, never, first T days)
    # stay equal to the saved rows; the m1 row changes in at least one run.
    setting_two = play_world(detect_prob=0.5, detect_delay=2)
    blind = [p for p in setting_two[0] if not p.startswith("rule_cases_")]
    ok = all(same_as_saved(run, p, res[p]) for run, res in enumerate(setting_two) for p in blind)
    changed = sum(not same_as_saved(run, "rule_cases_m1", res["rule_cases_m1"]) for run, res in enumerate(setting_two))
    print(f"(19) R2: case-blind rows unchanged ({len(blind)} policies), m1 changed in {changed}/{RUNS} runs",
          "PASS" if ok and changed > 0 else "FAIL")

    # (20) Setting II decisions: re-derive stream 13 by hand (13th child of
    # the seed, (days + 1) x N uniforms), replay CaseSignal on the run's own
    # states, and m1's decisions must be exactly O >= 1.
    links = community_link_matrix(graph, communities)
    u13 = np.random.default_rng(np.random.SeedSequence(seeds[0]).spawn(13)[12]).random((DAYS + 1, len(communities)))
    m1 = CommunityRotationRule("min_cases", 1)
    states = np.asarray(community_policy_trajectory(world, DAYS, seeds[0], V, LAM, EPS, m1, 0.5, 2)[0])
    own, neighbor, trend = replay(CaseSignal(communities, links, u13, 0.5, 2), states, DAYS)
    print("(20) setting II: m1 decisions = (replayed O >= 1)",
          "PASS" if np.array_equal(np.array(m1.decisions), own >= 1) else "FAIL")

    # (21) A rule with needs_signal = True receives O, N, T exactly as replayed.
    # It never rotates, so its run must also equal rule_never's run.
    class Recorder:
        needs_signal = True

        def __init__(self):
            self.seen = []

        def __call__(self, day, counts, follow, neighbor=None, trend=None):
            self.seen.append((np.array(counts), np.array(neighbor), np.array(trend)))
            return np.zeros(len(counts), dtype=bool)

    recorder = Recorder()
    states_rec = np.asarray(community_policy_trajectory(world, DAYS, seeds[0], V, LAM, EPS, recorder, 0.5, 2)[0])
    states_never = np.asarray(community_policy_trajectory(world, DAYS, seeds[0], V, LAM, EPS,
                                                          CommunityRotationRule("never"), 0.5, 2)[0])
    own_n, neighbor_n, trend_n = replay(CaseSignal(communities, links, u13, 0.5, 2), states_never, DAYS)
    seen = [np.array([s[i] for s in recorder.seen]) for i in range(3)]
    ok = (np.array_equal(states_rec, states_never) and np.array_equal(seen[0], own_n)
          and np.allclose(seen[1], neighbor_n) and np.array_equal(seen[2], trend_n))
    print("(21) needs_signal rule gets O, N, T", "PASS" if ok else "FAIL")

    # Sanity check for the D8 rule kinds (2f). Expected values: worked by hand,
    # or invariants that hold for ANY run (own_or_neighbor with n* = inf is
    # min_cases m; trend_lower 1 is min_cases 1 because T >= 1 is impossible at O = 0).
    # (22) Hand example, 5 communities:
    #   counts   [0, 1, 2, 0, 2]   neighbor [3.0, 0.1, 0, 1.5, 0]   trend [0, 1, 0, -1, 2]
    #   own_or_neighbor (1, 2.0): counts >= 1 [0 1 1 0 1] | N >= 2.0 [1 0 0 0 0]   -> [1 1 1 0 1]
    #   own_or_neighbor (2, 1.5): counts >= 2 [0 0 1 0 1] | N >= 1.5 [1 0 0 1 0]   -> [1 0 1 1 1]
    #   trend_lower 2: counts >= 2 [0 0 1 0 1] | (counts == 1 & T >= 1) [0 1 0 0 0] -> [0 1 1 0 1]
    #   trend_lower 3: counts >= 3 [0 0 0 0 0] | (counts == 2 & T >= 1) [0 0 0 0 1] -> [0 0 0 0 1]
    hand_in = dict(community_counts=np.array([0, 1, 2, 0, 2]), community_follow=np.ones(5),
                   neighbor=np.array([3.0, 0.1, 0.0, 1.5, 0.0]), trend=np.array([0, 1, 0, -1, 2]))
    cases = [(("own_or_neighbor", (1, 2.0)), [1, 1, 1, 0, 1]), (("own_or_neighbor", (2, 1.5)), [1, 0, 1, 1, 1]),
             (("trend_lower", 2), [0, 1, 1, 0, 1]), (("trend_lower", 3), [0, 0, 0, 0, 1])]
    got = [CommunityRotationRule(*kind)(0, **hand_in).astype(int).tolist() for kind, _ in cases]
    ok = all(g == e for g, (_, e) in zip(got, cases))
    print("(22) hand E1 / E2 decisions", "PASS" if ok else f"FAIL {got}")

    # (23) Invariants on a real run, both settings: own_or_neighbor (m, inf)
    # = min_cases m, and trend_lower 1 = min_cases 1, run for run (same states,
    # same decisions every day).
    ok = True
    for p_detect, delay in ((1.0, 0), (0.5, 2)):
        for new_kind, old_kind in ((("own_or_neighbor", (2, np.inf)), ("min_cases", 2)),
                                   (("trend_lower", 1), ("min_cases", 1))):
            new_rule, old_rule = CommunityRotationRule(*new_kind), CommunityRotationRule(*old_kind)
            s_new = np.asarray(community_policy_trajectory(world, DAYS, seeds[1], V, LAM, EPS, new_rule, p_detect, delay)[0])
            s_old = np.asarray(community_policy_trajectory(world, DAYS, seeds[1], V, LAM, EPS, old_rule, p_detect, delay)[0])
            ok &= np.array_equal(s_new, s_old) and np.array_equal(np.array(new_rule.decisions), np.array(old_rule.decisions))
    print("(23) E1 n* = inf == m rule, E2 m = 1 == m1 (settings I and II)", "PASS" if ok else "FAIL")

    # (24) The new kinds ask for the signal, and refuse to run without it.
    rule = CommunityRotationRule("own_or_neighbor", (1, 1.0))
    try:
        rule(0, [0, 1], [1.0, 1.0])
        refused = False
    except ValueError:
        refused = True
    ok = refused and rule.needs_signal and CommunityRotationRule("trend_lower", 2).needs_signal \
        and not CommunityRotationRule("min_cases", 1).needs_signal
    print("(24) needs_signal set, no-signal call refused", "PASS" if ok else "FAIL")

    # Sanity check for the signal-rule rows (2g). Expected values: the saved
    # Round 11 rows (validation world 0, runs 0-1) and the D8 grid as written
    # in DECISIONS.md (typed here by hand, not read from RULE_E1_NEIGHBOR).
    def play_signal(runs, **detect):
        return [compare_world_once(graph, communities, initial, groups, None, DAYS, seed, BETA, GAMMA, L_DAY, C, V,
                                   rl_belief="b1", behavior="v3", include_random_ne=True, include_community_rules=True,
                                   include_signal_rules=True, intro_rate=LAM, flip_prob=EPS, **detect)
                for seed in seeds[:runs]]

    d8_grid = {"I": ["1.44", "2.20", "2.64", "3.48"], "II": ["0.80", "1.28", "1.56", "2.20"]}
    for label, detect in (("I", {}), ("II", dict(detect_prob=0.5, detect_delay=2))):
        results = play_signal(2, **detect)
        expected_names = {f"rule_e1_m{m}_n{n}" for m in (1, 2, 3) for n in d8_grid[label]} | {"rule_e2_m2", "rule_e2_m3"}
        new_names = {p for p in results[0] if p.startswith(("rule_e1_", "rule_e2_"))}
        # Setting I: every row of the saved file is reproduced (R1). Setting II:
        # the case-blind rows are (R2).
        old_names = [p for p in results[0] if not p.startswith(("rule_e1_", "rule_e2_"))]
        if label == "II":
            old_names = [p for p in old_names if not p.startswith("rule_cases_")]
        same = all(same_as_saved(run, p, res[p]) for run, res in enumerate(results) for p in old_names)
        ok = new_names == expected_names and same and len(old_names) == (22 if label == "I" else 17)
        print(f"(25{'a' if label == 'I' else 'b'}) setting {label}: 14 E1/E2 rows with the D8 grid, "
              f"{len(old_names)} older rows = saved", "PASS" if ok else f"FAIL {sorted(new_names ^ expected_names)}")

    # (26) No n* grid outside D8's two settings.
    try:
        compare_world_once(graph, communities, initial, groups, None, DAYS, seeds[0], BETA, GAMMA, L_DAY, C, V,
                           rl_belief="b1", behavior="v3", include_signal_rules=True, intro_rate=LAM, flip_prob=EPS,
                           detect_prob=0.7, detect_delay=1)
        print("(26) unknown setting refused FAIL")
    except ValueError:
        print("(26) unknown setting refused PASS")
