"""Why the V3 follower share first rises under fixed rotation (Report 8, step 1).

Replays the fixed-rotation half of compare_policies_once under behavior v3,
with the same seeds and streams as the 2,000-run benchmark (root seed 123,
SeedSequence(seed).spawn(7) per run), and records by day and strategy type:
attendance, payoff, imitation switches S->F and F->S, and the share of
followers among people infected at the end of the day. Nothing is saved;
the benchmark CSVs keep only the daily follower share.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python game/v3_follower_bump.py
"""

import numpy as np

from multiday_game import (fixed_rotation_actions, initial_willingness, make_two_community_graph,
                           run_fixed_rotation_trajectory)

DAYS_SHOWN = (0, 1, 2, 5, 10)


def main(runs=2000, days=14):
    graph, groups = make_two_community_graph()
    n_people = graph.number_of_nodes()
    params = dict(beta=0.04, gamma=0.2, L_day=10.0, c=0.05)
    rng = np.random.default_rng

    for v in (0.0, 0.14, 0.28):
        stats = {}
        for start in (4, 0):
            initial = np.zeros(n_people, dtype=bool)
            initial[start] = True
            for child in np.random.SeedSequence(123).spawn(runs):
                seed = int(child.generate_state(1, dtype=np.uint64)[0])
                # Same stream order as compare_policies_once.
                sis, decision, imitation, _, _, willingness_seed, _ = np.random.SeedSequence(seed).spawn(7)
                strategies = initial_willingness(n_people, "v3", rng(willingness_seed))
                draw_rng = rng(sis)
                draws = dict(infection_draws_by_day=draw_rng.random((days, n_people)),
                             recovery_draws_by_day=draw_rng.random((days, n_people)))
                states, payoffs, actions, history = run_fixed_rotation_trajectory(
                    graph, initial, fixed_rotation_actions(groups, days), strategies, **params, v=v,
                    decision_rng=rng(decision), sis_rng=rng(sis), imitation_rng=rng(imitation),
                    use_strategies=True, **draws)
                for t in DAYS_SHOWN:
                    follower = history[t] == 1.0
                    attend = np.array([a == "A" for a in actions[t]])
                    infected = states[t + 1]
                    record = {
                        "F attend": attend[follower].mean() if follower.any() else np.nan,
                        "S attend": attend[~follower].mean() if (~follower).any() else np.nan,
                        "F payoff": payoffs[t][follower].mean() if follower.any() else np.nan,
                        "S payoff": payoffs[t][~follower].mean() if (~follower).any() else np.nan,
                        "S->F": float((~follower & (history[t + 1] == 1.0)).sum()),
                        "F->S": float((follower & (history[t + 1] == 0.0)).sum()),
                        "F among infected": follower[infected].mean() if infected.any() else np.nan,
                    }
                    for key, value in record.items():
                        stats.setdefault((t, key), []).append(value)

        print(f"\nv = {v:g} (fixed rotation, V3, {runs} runs x 2 starts)")
        for t in DAYS_SHOWN:
            print(f"  day {t:2d}: " + ", ".join(
                f"{key} {np.nanmean(stats[t, key]):.2f}" for key in
                ("F attend", "S attend", "F payoff", "S payoff", "S->F", "F->S", "F among infected")))


if __name__ == "__main__":
    main()
