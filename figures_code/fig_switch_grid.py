"""Round 10, step 2: the p-rule between pure Nash (p = 0) and sending every A home (p = 1).

V3 on the 200-person community network, v / v_dom = 0.5 and 0.75, 20 worlds
x 50 paired runs, 42 days. Each day the rule draws the random pure Nash profile
and tells each person told A to stay home instead with probability p.
Reads only the saved runs
reinforcement_learning/data/rl_community/*_with_random_ne_with_switch_grid_d42.csv
The 14-day payoff is the sum of the first 14 entries of payoff_path: a day's
actions never depend on later days, so it equals a 14-day run with the same draws.

Panels (axis labels, tick labels, legends and panel letters only):
  (a), (b) 14-day group payoff minus random pure Nash against p, at 0.5 and 0.75 v_dom;
  (c), (d) the same over 42 days.
Points are the p-rule, the zero line is random pure Nash, and the brown line
and band are rotation even. Bars and bands are 95% intervals over worlds
(runs averaged within each world, then worlds resampled).

Run from the repository root:
    PYTHONPATH=.:game:network_sis:figures_code .venv/bin/python figures_code/fig_switch_grid.py
"""

import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import COLORS, RL_DATA, save
from network_communities import paired_world_mean_ci

V_DOM = 0.095
V_VALUES = (0.0475, 0.07125)
PATTERN = "rl_community_v3_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne_with_switch_grid_d42.csv"
P_COLOR = "#8e6bb8"        # the random pure Nash color: the rule is pure Nash plus switches
P_VALUES = tuple(round(0.1 * i, 1) for i in range(11))


def main():
    data = pd.concat(pd.read_csv(f) for f in glob.glob(str(RL_DATA / "rl_community" / PATTERN)))
    daily = np.stack(data.payoff_path.str.split(";").apply(lambda x: np.array(x, float)).values)
    data["payoff_14"] = daily[:, :14].sum(axis=1)
    data["payoff_42"] = data.group_payoff
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.5), sharex=True)

    for row, column in enumerate(("payoff_14", "payoff_42")):
        for col, v in enumerate(V_VALUES):
            rows = data[np.isclose(data.v, v)]
            world = rows.groupby(["policy", "world"])[column].mean()
            if world.loc["random_ne"].size != 20:
                raise ValueError(f"expected 20 worlds at v = {v}")
            base = world.loc["random_ne"].values
            ax = axes[row, col]
            ax.axhline(0, color=P_COLOR, linewidth=1.0, alpha=0.6)
            m, (lo, hi) = paired_world_mean_ci(world.loc["rotation_even"].values, base)
            ax.axhspan(lo, hi, color=COLORS["rotation_even"], alpha=0.12, linewidth=0)
            ax.axhline(m, color=COLORS["rotation_even"], linewidth=1.6)
            print(f"\n{column}, v / v_dom = {v / V_DOM:g}: minus random pure Nash, mean [95% world CI]")
            print(f"  rotation even {m:+.0f} [{lo:+.0f}, {hi:+.0f}]")
            for p in P_VALUES:
                pm, (plo, phi) = paired_world_mean_ci(world.loc[f"switch_p{p:.1f}"].values, base)
                ax.errorbar(p, pm, yerr=[[pm - plo], [phi - pm]], fmt="o", color=P_COLOR, ecolor=P_COLOR,
                            elinewidth=1.4, capsize=3, markersize=5)
                print(f"  p = {p:.1f}  {pm:+.0f} [{plo:+.0f}, {phi:+.0f}]")
            ax.text(0.02, 0.95, "abcd"[2 * row + col], transform=ax.transAxes, fontweight="bold", va="top")
            if row == 1:
                ax.set_xlabel("p (share of attenders sent home)")

    axes[0, 0].set_ylabel("14-day payoff minus\nrandom pure Nash")
    axes[1, 0].set_ylabel("42-day payoff minus\nrandom pure Nash")
    axes[0, 0].legend(handles=[Line2D([], [], color=P_COLOR, marker="o", linestyle="none", label="p-rule"),
                               Line2D([], [], color=COLORS["rotation_even"], linewidth=1.6, label="Rotation, even")],
                      frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    fig.tight_layout()
    save(fig, "sub_fig/fig_switch_grid_v3")


if __name__ == "__main__":
    main()
