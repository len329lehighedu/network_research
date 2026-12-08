"""Figure 4a: at 200 people, RL beats every rotation where the conflict exists.

Data: reinforcement_learning/data/rl_community (20 worlds x 50 runs per v, RL trained
separately on each world). Every run of a world is averaged first; the 95% intervals
resample whole worlds with the community experiments' helpers (seed 4040), so they
equal the numbers printed by reinforcement_learning/summarize_rl_community.py.

Figure 4a, v = 0: mean group payoff (left) and infected person-days (right) per
policy. Figure 4b (fig4b_community_by_v.py) shows the gap for every v.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, RL_DATA, dot_ci, save
from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci
from reinforcement_learning.summarize_rl_community import POLICIES, load_rows, world_means

NAMES = {
    "no_recommendation": "No rec",
    "rotation_whole": "Rotation\nwhole",
    "rotation_random": "Rotation\nrandom",
    "rotation_even": "Rotation\neven",
    "rl": "RL",
}


def main():
    rows = load_rows(RL_DATA / "rl_community")[0.0]
    payoff = world_means(rows, "group_payoff")[1]
    infected = world_means(rows, "infected_person_days")[1]

    fig, (ax_a, ax_i) = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, values, label in ((ax_a, payoff, "Group payoff"), (ax_i, infected, "Infected person-days")):
        for i, policy in enumerate(POLICIES):
            mean, (lower, upper) = bootstrap_world_mean_ci(values[policy])
            ax.bar(i, mean, color=COLORS[policy], alpha=0.85)
            ax.errorbar(i, mean, yerr=[[mean - lower], [upper - mean]], color="black", capsize=3)
        ax.set_xticks(range(len(POLICIES)))
        ax.set_xticklabels([NAMES[p] for p in POLICIES], fontsize=8)
        ax.set_ylabel(label)
        ax.axhline(0, color="black", linewidth=0.8)
    ax_a.set_title("(a) Group payoff (higher is better)")
    ax_i.set_title("(b) Infected person-days")
    fig.suptitle("200 people, v = 0, 14 days, V1; 20 worlds x 50 runs, 95% bootstrap intervals by world",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "round07/fig4a_community_v0")


if __name__ == "__main__":
    main()
