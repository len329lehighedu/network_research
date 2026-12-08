"""Round 10, step 1: does rotation's lead over pure Nash fade once its Followers leave?

V3 on the 200-person community network, 42 days, v / v_dom = 0.5 and 0.75.
Reads only the saved 42-day runs
reinforcement_learning/data/rl_community/rl_community_v3_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne_d42.csv
(20 worlds x 50 paired runs; every policy shares the SIS draws and the
imitation stream within a run).

Panels (Wayne's figure rules: axis labels, tick labels, legends and panel
letters only; everything else goes in the caption):
  (a), (b) cumulative group payoff after day d, rotation even minus random pure
           Nash and RL minus random pure Nash, at 0.5 and 0.75 v_dom;
  (c), (d) share of Followers on days 0..42 under rotation even, random pure
           Nash and RL, at 0.5 and 0.75 v_dom.
Bands are 95% intervals over worlds: runs are averaged within each world
first, then worlds are resampled (paired_world_mean_ci / bootstrap_world_mean_ci).
Rotation random is left out of the plot (its brown is too close to rotation
even's to tell apart) and printed instead.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_long_horizon.py
"""

import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import COLORS, RL_DATA, save
from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci

V_DOM = 0.095
V_VALUES = (0.0475, 0.07125)            # 0.5 and 0.75 of v_dom
PATTERN = "rl_community_v3_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne_d42.csv"
RANDOM_NE_COLOR = "#8e6bb8"             # same as Figure 5
COLOR = {"rotation_even": COLORS["rotation_even"], "random_ne": RANDOM_NE_COLOR, "rl": COLORS["rl"]}
LABEL = {"rotation_even": "Rotation, even", "random_ne": "Random pure Nash", "rl": "RL",
         "rotation_random": "Rotation, random"}


def path_matrix(column, dtype):
    """One row per run: the ';'-joined daily path of a CSV column as an array."""
    return np.stack(column.str.split(";").apply(lambda x: np.array(x, dtype)).values)


def world_means(rows, column, dtype, cumulative=False):
    """(worlds, days) array: the daily path averaged over the runs of each world."""
    rows = rows.sort_values(["world", "run"])
    paths = path_matrix(rows[column], dtype)
    if cumulative:
        # Cumulative payoff after day d, with 0 before day 0 so the curve starts at the origin.
        paths = np.concatenate([np.zeros((len(paths), 1)), np.cumsum(paths, axis=1)], axis=1)
    return pd.DataFrame(paths).groupby(rows.world.values).mean().values


def band(first, second=None):
    """Mean and 95% world interval on each day; paired difference if second is given."""
    out = [paired_world_mean_ci(first[:, d], second[:, d]) if second is not None
           else bootstrap_world_mean_ci(first[:, d]) for d in range(first.shape[1])]
    mean = np.array([m for m, _ in out])
    lower = np.array([ci[0] for _, ci in out])
    upper = np.array([ci[1] for _, ci in out])
    return mean, lower, upper


def main():
    data = pd.concat(pd.read_csv(f) for f in glob.glob(str(RL_DATA / "rl_community" / PATTERN)))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.5), sharex=True, sharey="row")

    for col, v in enumerate(V_VALUES):
        rows = data[np.isclose(data.v, v)]
        if rows.world.nunique() != 20:
            raise ValueError(f"expected 20 worlds at v = {v}, found {rows.world.nunique()}")
        cum = {p: world_means(rows[rows.policy == p], "payoff_path", float, cumulative=True)
               for p in ("rotation_even", "rotation_random", "random_ne", "rl")}
        share = {p: world_means(rows[rows.policy == p], "willingness_path", float)
                 for p in ("rotation_even", "rotation_random", "random_ne", "rl")}
        infected = {p: world_means(rows[rows.policy == p], "infected_path", int)
                    for p in ("rotation_even", "random_ne")}
        days = np.arange(cum["random_ne"].shape[1])

        # Top row: cumulative payoff differences against random pure Nash (the zero line).
        ax = axes[0, col]
        ax.axhline(0, color=RANDOM_NE_COLOR, linewidth=1.2)
        gaps = {}
        for policy, width in (("rotation_even", 1.8), ("rl", 1.2)):
            mean, lower, upper = band(cum[policy], cum["random_ne"])
            gaps[policy] = (mean, lower, upper)
            ax.fill_between(days, lower, upper, color=COLOR[policy], alpha=0.15, linewidth=0)
            ax.plot(days, mean, color=COLOR[policy], linewidth=width)
        gaps["rotation_random"] = band(cum["rotation_random"], cum["random_ne"])
        ax.text(0.02, 0.95, "ab"[col], transform=ax.transAxes, fontweight="bold", va="top")

        # Bottom row: share of Followers on days 0..42.
        ax = axes[1, col]
        shares = {}
        for policy, width, style in (("rotation_even", 1.8, "-"), ("random_ne", 1.8, "-"), ("rl", 1.2, "--")):
            mean, lower, upper = band(share[policy])
            shares[policy] = mean
            ax.fill_between(days, lower, upper, color=COLOR[policy], alpha=0.15, linewidth=0)
            ax.plot(days, mean, style, color=COLOR[policy], linewidth=width)
        shares["rotation_random"] = share["rotation_random"].mean(axis=0)
        ax.text(0.02, 0.95, "cd"[col], transform=ax.transAxes, fontweight="bold", va="top")
        ax.set_xlabel("Day")

        # Every plotted number at a few days, for the caption and the cross-check.
        print(f"\nv / v_dom = {v / V_DOM:g}: cumulative payoff minus random pure Nash, mean [95% world CI]")
        for d in (3, 7, 14, 21, 28, 42):
            cells = "  ".join(f"{LABEL[p]} {m[d]:+.0f} [{lo[d]:+.0f}, {hi[d]:+.0f}]"
                              for p, (m, lo, hi) in gaps.items())
            follow = " / ".join(f"{shares[p][d]:.2f}" for p in ("rotation_even", "rotation_random", "random_ne", "rl"))
            sick = " / ".join(f"{infected[p][:, d - 1].mean():.1f}" for p in ("rotation_even", "random_ne"))
            print(f"  day {d:2d}: {cells} | Followers even/random/NE/RL {follow} | infected end of day even/NE {sick}")

    axes[0, 0].set_ylabel("Cumulative payoff minus\nrandom pure Nash")
    axes[1, 0].set_ylabel("Share of Followers")
    axes[1, 0].set_ylim(0, 1)
    axes[0, 0].legend(handles=[Line2D([], [], color=COLOR["rotation_even"], linewidth=1.8, label="Rotation, even"),
                               Line2D([], [], color=COLOR["rl"], linewidth=1.2, label="RL"),
                               Line2D([], [], color=RANDOM_NE_COLOR, linewidth=1.2, label="Random pure Nash (0)")],
                      frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    axes[1, 0].legend(handles=[Line2D([], [], color=COLOR["rotation_even"], linewidth=1.8, label="Rotation, even"),
                               Line2D([], [], color=RANDOM_NE_COLOR, linewidth=1.8, label="Random pure Nash"),
                               Line2D([], [], color=COLOR["rl"], linewidth=1.2, linestyle="--", label="RL")],
                      frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "round10/fig_long_horizon_v3")


if __name__ == "__main__":
    main()
