"""Figure 2b: under imitation, CE keeps its followers and rotation loses them (10 people).

V3 follower share on every day 0..14, daily CE vs fixed rotation, one panel per v.
Lines are the mean over 2000 runs x 2 start nodes; bands are 95% bootstrap
intervals of that mean, resampling runs (a run = start node + replicate).
Panel titles give the day-14 paired difference CE - rotation with its paired
bootstrap interval (paired_column_difference_ci, bootstrap seed 456).

Read from the willingness_path column of
game/data/multiday_v3_v{000,014,028}_r2000_daily.csv (same runs as the _r2000
files, rerun with the daily path saved; checked identical on every other column).
Under V3 a person's "willingness" is 1 for a follower and 0 for a self-decider, so
its mean is the follower share.
"""

import csv

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, GAME_DATA, save
from multiday_game import paired_column_difference_ci

V_VALUES = (0.0, 0.14, 0.28)
TAGS = ("000", "014", "028")
POLICIES = (("daily_ce", "Daily CE", COLORS["daily_ce"]), ("fixed_rotation", "Fixed rotation", COLORS["rotation"]))


def read_rows(tag):
    path = GAME_DATA / f"multiday_v3_v{tag}_r2000_daily.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["policy"] in ("daily_ce", "fixed_rotation")]


def paths_by_policy(rows):
    """{policy: array (runs, 15)} of daily follower shares, runs sorted by (start, replicate)."""
    paths = {}
    for policy, _, _ in POLICIES:
        selected = sorted((r for r in rows if r["policy"] == policy),
                          key=lambda r: (r["initial_case"], int(r["replicate"])))
        paths[policy] = np.array([[float(x) for x in r["willingness_path"].split(";")] for r in selected])
    return paths


def mean_band(path_array, rng, draws=2000):
    """Mean share per day and its 95% bootstrap band (resampling whole runs)."""
    n = len(path_array)
    indices = rng.integers(0, n, size=(draws, n))
    # Resample whole runs, so the band respects the within-run correlation over days.
    boot = np.stack([path_array[i].mean(axis=0) for i in indices])
    lower, upper = np.quantile(boot, (0.025, 0.975), axis=0)
    return path_array.mean(axis=0), lower, upper


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, v, tag in zip(axes, V_VALUES, TAGS):
        rows = read_rows(tag)
        paths = paths_by_policy(rows)
        band_rng = np.random.default_rng(789)
        for policy, name, color in POLICIES:
            mean, lower, upper = mean_band(paths[policy], band_rng)
            days = np.arange(len(mean))
            ax.fill_between(days, lower, upper, color=color, alpha=0.2, linewidth=0)
            ax.plot(days, mean, marker="o", markersize=3, color=color, label=name)

        diff, low, high = paired_column_difference_ci(
            rows, "daily_ce", "fixed_rotation", "final_mean_willingness", np.random.default_rng(456))
        ax.set_title(f"v = {v:g}\nday 14, CE - rotation: {diff:+.2f} [{low:+.2f}, {high:+.2f}]", fontsize=9)
        ax.set_xticks(range(0, 15, 2))
        ax.set_xlabel("Day")
        print(f"v={v:g} day 14: CE {paths['daily_ce'][:, -1].mean():.3f}, "
              f"rotation {paths['fixed_rotation'][:, -1].mean():.3f}, "
              f"CE - rotation {diff:+.4f} [{low:+.4f}, {high:+.4f}]")

    axes[0].set_ylim(0, 0.75)
    axes[0].set_ylabel("Share of followers")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("V3 (imitation): share who keep following, start 0.5; 10 people, 2000 runs x 2 starts",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "round07/fig2b_follower_share")


if __name__ == "__main__":
    main()
