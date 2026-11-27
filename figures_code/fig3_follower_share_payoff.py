"""Main Figure 3 (Wayne, 2026-11-23): V3 follower share over 14 days plus the payoff gap, daily CE vs rotation.

10 people, V3 (followers and self-deciders with imitation, follower share 0.5 on
day 0), v = 0, 0.045, 0.09, 0.135 (0 to 0.75 of v_dom = 0.18), 2000 runs per
initial case (node 4, the bridge, and node 0, within a group).
  (a) Follower share on days 0..14, mean over 2000 runs x 2 initial cases, daily
      CE vs fixed rotation, at v / v_dom = 0 and 0.75, with 95% bootstrap bands
      over runs (default_rng(789)). The paths at 0.25 and 0.5 v_dom stay within
      0.021 of the v = 0 path on every day (asserted) and are not drawn.
  (b) Group payoff, daily CE - fixed rotation, paired by run with 95% bootstrap
      intervals, one default_rng(456) per (v, start) cell in the summarizer's
      contrast order, so the numbers equal the Report 8 V3 table.
Wayne's figure rules: axis labels, tick labels, legends and panel letters only.

Data: game/data/multiday_v3_v{000,0045,0090,0135}_r2000_daily.csv (the v = 0 file is
the same runs as multiday_v3_v000_r2000.csv, with the daily path saved).
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig3_follower_share_payoff.py
"""

import csv
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COLORS, GAME_DATA, save
from multiday_game import paired_payoff_difference_ci
from summarize_multiday_benchmark import POLICIES, load_benchmark_groups
from fig2b_follower_share import mean_band, paths_by_policy

V_DOM = 0.18
V_VALUES = (0.0, 0.045, 0.09, 0.135)
TAGS = ("000", "0045", "0090", "0135")
STARTS = ((4, "Start: bridge node", "o", -0.02), (0, "Start: within-group node", "s", 0.02))
SHOWN = {0.0: "-", 0.135: "--"}   # panel (a): the two ends of the v grid, by line style
MIDDLE_GAP = 0.021                 # bound on how far v = 0.045, 0.09 paths sit from v = 0


def read_daily(tag):
    """Rows for daily_ce and fixed_rotation from the _daily file of this v."""
    with (GAME_DATA / f"multiday_v3_v{tag}_r2000_daily.csv").open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["policy"] in ("daily_ce", "fixed_rotation")]


def payoff_gaps():
    """{(v, start): (mean, lower, upper)} of daily CE - fixed rotation."""
    paths = [GAME_DATA / f"multiday_v3_v{tag}_r2000_daily.csv" for tag in TAGS]
    groups, _ = load_benchmark_groups(paths)
    out = {}
    for (_behavior, _belief, v, start), rows in groups.items():
        rng = np.random.default_rng(456)
        contrasts = {pair: paired_payoff_difference_ci(rows, *pair, rng) for pair in combinations(POLICIES, 2)}
        out[v, start] = contrasts[("daily_ce", "fixed_rotation")]
    return out


def main():
    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 7.6))

    # Panel (a) shows the two ends of the v grid. The middle values (0.25 and 0.5
    # v_dom) stay within MIDDLE_GAP of the v = 0 path on every day (checked below),
    # because behavior does not change until v passes 0.09; the caption says so.
    means = {}
    for v, tag in zip(V_VALUES, TAGS):
        paths = paths_by_policy(read_daily(tag))
        band_rng = np.random.default_rng(789)
        for policy, color_key in (("daily_ce", "daily_ce"), ("fixed_rotation", "rotation")):
            mean, lower, upper = mean_band(paths[policy], band_rng)
            means[v, policy] = mean
            if v in SHOWN:
                days = np.arange(len(mean))
                ax_a.fill_between(days, lower, upper, color=COLORS[color_key], alpha=0.2, linewidth=0)
                ax_a.plot(days, mean, SHOWN[v], marker="o", markersize=2.5, linewidth=1.8, color=COLORS[color_key])
        print(f"v = {v:g}: day 14 follower share CE {paths['daily_ce'][:, -1].mean():.2f}, "
              f"rotation {paths['fixed_rotation'][:, -1].mean():.2f}")
    middle = max(float(np.abs(means[v, p] - means[0.0, p]).max())
                 for v in V_VALUES if v not in SHOWN for p in ("daily_ce", "fixed_rotation"))
    assert middle <= MIDDLE_GAP, middle
    print(f"middle v values: largest daily gap to the v = 0 path {middle:.3f}")
    ax_a.set_xlabel("Day")
    ax_a.set_ylabel("Share of followers")
    ax_a.set_xticks(range(0, 15, 2))
    ax_a.set_ylim(0, 0.65)
    policy_handles = [Line2D([], [], color=COLORS["daily_ce"], linewidth=2, label="Daily CE"),
                      Line2D([], [], color=COLORS["rotation"], linewidth=2, label="Fixed rotation")]
    v_handles = [Line2D([], [], color="#444444", linestyle=style, linewidth=1.8,
                        label=rf"$v/v_{{dom}}$ = {v / V_DOM:g}") for v, style in SHOWN.items()]
    first = ax_a.legend(handles=policy_handles, frameon=False, fontsize=8, loc="lower left")
    ax_a.add_artist(first)
    ax_a.legend(handles=v_handles, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.33, 0.0))

    gaps = payoff_gaps()
    x = np.array(V_VALUES) / V_DOM
    for start, name, marker, dx in STARTS:
        cells = np.array([gaps[v, start] for v in V_VALUES])
        ax_b.errorbar(x + dx, cells[:, 0], yerr=[cells[:, 0] - cells[:, 1], cells[:, 2] - cells[:, 0]],
                      fmt=marker, linestyle="-", color=COLORS["daily_ce"], ecolor=COLORS["daily_ce"],
                      elinewidth=1.4, capsize=3, markersize=6,
                      markerfacecolor=COLORS["daily_ce"] if marker == "o" else "white", label=name)
        print(f"start {start}: " + ", ".join(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in cells))
    ax_b.axhline(0, color="#888888", linewidth=0.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{t:g}" for t in x])
    ax_b.set_xlabel(r"$v / v_{dom}$")
    ax_b.set_ylabel("Daily CE − fixed rotation (payoff)")
    ax_b.set_ylim(0, None)
    ax_b.legend(frameon=False, fontsize=8, loc="lower right")

    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig3_follower_share_payoff")


if __name__ == "__main__":
    main()
