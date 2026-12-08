"""Figure 4b: at 200 people, RL beats every rotation where the conflict exists.

Data: reinforcement_learning/data/rl_community (20 worlds x 50 runs per v, RL trained
separately on each world). Every run of a world is averaged first; the 95% intervals
resample whole worlds with the community experiments' helpers (seed 4040), so they
equal the numbers printed by reinforcement_learning/summarize_rl_community.py.

Figure 4b: RL - best rotation (whole) and RL - no recommendation for each v,
with one dot per world behind the interval. Two panels with their own linear
scales: v = 0 (gaps of hundreds) and v in {0.14, 0.28} (gaps of a few units).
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


def plot_gaps(ax, payoff, v_values):
    """RL minus rotation whole and minus no rec at each v; dots are worlds."""
    rng = np.random.default_rng(1)   # jitter of the per-world dots only
    for offset, other, marker in ((-0.15, "rotation_whole", "o"), (0.15, "no_recommendation", "s")):
        for i, v in enumerate(v_values):
            differences = payoff[v]["rl"] - payoff[v][other]
            ax.scatter(i + offset + rng.uniform(-0.05, 0.05, len(differences)), differences,
                       s=8, color=COLORS[other], alpha=0.35, linewidths=0)
            mean, (lower, upper) = paired_world_mean_ci(payoff[v]["rl"], payoff[v][other])
            dot_ci(ax, i + offset, mean, lower, upper, COLORS[other],
                   f"RL − {NAMES[other].replace(chr(10), ' ').lower()}" if i == 0 else None, marker)
            print(f"v={v:g}: RL - {other} {mean:+.2f} [{lower:.2f}, {upper:.2f}]")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(v_values)))
    ax.set_xticklabels([f"v = {v:g}" for v in v_values])
    ax.set_xlim(-0.5, len(v_values) - 0.5)


def main():
    rows_by_v = load_rows(RL_DATA / "rl_community")
    payoff = {v: world_means(rows, "group_payoff")[1] for v, rows in rows_by_v.items()}

    fig, (ax_0, ax_v) = plt.subplots(1, 2, figsize=(9, 3.8), width_ratios=(1, 2))
    plot_gaps(ax_0, payoff, [0.0])
    plot_gaps(ax_v, payoff, [0.14, 0.28])
    ax_0.set_ylabel("Group payoff difference")
    ax_0.set_title("(a) v = 0: conflict, RL wins")
    ax_v.set_title("(b) v above v_dom: nothing to gain")
    ax_v.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("200 people, RL minus other policies; dots = worlds, 95% bootstrap intervals by world",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "round07/fig4b_community_by_v")


if __name__ == "__main__":
    main()
