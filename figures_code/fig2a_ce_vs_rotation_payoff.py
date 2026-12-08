"""Figure 2a: obedient recommendations beat rotation (10 people, payoff).

Paired payoff differences with 95% bootstrap intervals (by run, 2000 runs), for
V1 (people switch whenever switching pays) and V3 (strategy imitation, followers
vs self-deciders), at v in {0, 0.14, 0.28} and both start nodes. The intervals are
exactly those of game/summarize_multiday_benchmark.py: one default_rng(456) per
cell, contrasts in the order CE - rotation, CE - no rec, rotation - no rec.
Figure 2b (fig2b_follower_share.py) shows who keeps following under V3.
"""

from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, GAME_DATA, dot_ci, save
from multiday_game import paired_payoff_difference_ci
from summarize_multiday_benchmark import POLICIES, load_benchmark_groups

V_VALUES = (0.0, 0.14, 0.28)
TAGS = ("000", "014", "028")
FILES = {
    "v1": [GAME_DATA / f"multiday_v1_last_same_phase_v{tag}_r2000.csv" for tag in TAGS],
    "v3": [GAME_DATA / f"multiday_v3_v{tag}_r2000.csv" for tag in TAGS],
}
CONTRASTS = {
    ("daily_ce", "fixed_rotation"): ("CE − rotation", COLORS["daily_ce"], "o"),
    ("daily_ce", "no_recommendation"): ("CE − no rec", COLORS["no_recommendation"], "s"),
    ("fixed_rotation", "no_recommendation"): ("Rotation − no rec", COLORS["rotation"], "^"),
}


def contrast_table(paths):
    """{(v, start): {(a, b): (mean, lower, upper)}} with the summarizer's bootstrap stream."""
    groups, _settings = load_benchmark_groups(paths)
    table = {}
    for (_behavior, _belief, v, start), rows in groups.items():
        rng = np.random.default_rng(456)
        table[v, start] = {pair: paired_payoff_difference_ci(rows, *pair, rng)
                           for pair in combinations(POLICIES, 2)}
    return table


def plot_contrasts(ax, table, title):
    """Cells on the x axis (v, start node 4 then 0), one marker per contrast."""
    cells = [(v, start) for v in V_VALUES for start in (4, 0)]
    for offset, (pair, (name, color, marker)) in zip((-0.22, 0, 0.22), CONTRASTS.items()):
        for i, cell in enumerate(cells):
            mean, lower, upper = table[cell][pair]
            dot_ci(ax, i + offset, mean, lower, upper, color, name if i == 0 else None, marker)
    ax.axhline(0, color="black", linewidth=0.8)
    for boundary in (1.5, 3.5):
        ax.axvline(boundary, color="grey", linewidth=0.5)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"v={v:g}\nstart {start}" for v, start in cells], fontsize=8)
    ax.set_ylabel("Group payoff difference")
    ax.set_title(title)


def main():
    fig, (ax_v1, ax_v3) = plt.subplots(2, 1, figsize=(8.5, 7), sharey=True)
    plot_contrasts(ax_v1, contrast_table(FILES["v1"]), "(a) V1: switch whenever switching pays")
    plot_contrasts(ax_v3, contrast_table(FILES["v3"]), "(b) V3: followers and self-deciders imitate")
    ax_v1.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    fig.suptitle("Ten people, 14 days, 2000 runs; 95% paired bootstrap intervals by run", fontsize=10)
    fig.tight_layout()
    save(fig, "round07/fig2a_ce_vs_rotation_payoff")

    # Printed so the numbers can be checked against the outline tables.
    for behavior, paths in FILES.items():
        table = contrast_table(paths)
        for cell in sorted(table, key=lambda c: (c[0], -c[1])):
            mean, lower, upper = table[cell]["daily_ce", "fixed_rotation"]
            print(f"{behavior} v={cell[0]:g} start {cell[1]}: CE - rotation {mean:+.2f} [{lower:.2f}, {upper:.2f}]")


if __name__ == "__main__":
    main()
