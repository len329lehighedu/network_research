"""Round 11, step 4, figure (b): when the per-community RL rotates, by case count and follow rate.

Wayne asked (Round 11) for a policy map of when the RL rotates against the
case count and the follow rate. The RL is a table: 6 case bins (infected in the
community at the start of the day) x 6 follow bins (the community's follow
rate yesterday). Its greedy play, which is what was evaluated, rotates in a
cell when theta > 0. Each cell of the map shows that decision as its color and,
as text, the share of all community-days of the eval runs spent in the cell.

A cell met on fewer than RARE of the community-days is hatched: REINFORCE
barely updates such a cell, so its decision says little about what the RL
learned. RARE = 0.1% of community-days is about one visit per community per 8
runs (0.001 x 120 days = 0.12 per community-run). The dashed line is the best
tuned rule's threshold in that cell ("rotate a community while it has >= m
cases", picked on validation): the RL agrees with the rule in every cell
below and above the line that has the rule's color.

Panels, stacked vertically: (a) v = 0.5 v_dom, (b) v = 0.75 v_dom, both at
lambda = 0.05 and eps = 0.01, the cell of figure (a).

Reads only saved data:
    reinforcement_learning/data/rl_community/community_rl_visits_<cell>_d120.csv   (community_rl_visits.py)
    reinforcement_learning/data/rl_community/community_rl_<chosen run>.npz        (theta, cross-checked)
    and, through fig_community_rl_paths.load_cell, the eval and validation rows.
Also prints, for every cell that has a visits file, how often the greedy RL
decides differently from m1 and from the cell's best rule.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_community_rl_policy.py
"""

import argparse
import glob
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import COLORS, save
from fig_community_rl_paths import DATA, DAYS, PURE_NASH_COLOR, cell_tag, load_cell

CELLS = [(0.0475, 0.05), (0.07125, 0.05)]      # (v, lambda) of panels a and b
V_DOM = 0.095
N_COMMUNITIES = 8
RARE = 0.001                                    # share of community-days; see the docstring
# Pale fills, so the dark text inside every cell stays readable (contrast 8.0
# and 6.8 against #1a1a1a): the rotation orange and the pure Nash purple of the
# other figures mixed 70% with white. dataviz validator on the pair: CVD
# Delta E 17.0, normal vision 17.3; every cell also carries a text label.
ROTATE_FILL, NASH_FILL = "#e1a362", "#b097cd"
ROTATE_LINE, NASH_LINE = COLORS["rotation"], PURE_NASH_COLOR     # hatch colors of rare cells
TEXT = "#1a1a1a"
THRESHOLD = "#333333"


def read_visits(v, intro_rate, input_dir=DATA):
    """The visits table of one cell as two (6, 6) int arrays, theta, and the chosen run's name."""
    table = pd.read_csv(Path(input_dir) / f"community_rl_visits_{cell_tag(v, intro_rate)}_d{DAYS}.csv")
    table = table.sort_values(["case_bin", "follow_bin"])
    shape = (table.case_bin.max() + 1, table.follow_bin.max() + 1)
    as_grid = lambda column: table[column].to_numpy().reshape(shape)
    return {"visits": as_grid("visits"), "rotations": as_grid("rotations"), "theta": as_grid("theta"),
            "greedy": as_grid("greedy_rotate").astype(bool), "runs": int(table.runs.iloc[0]),
            "chosen_run": table.chosen_run.iloc[0], "chosen_mode": table.chosen_mode.iloc[0],
            "case_labels": list(table.case_label.iloc[::shape[1]]),
            "follow_labels": list(table.follow_label.iloc[:shape[1]])}


def rule_decisions(best_rule, shape):
    """(6, 6) bool: where 'rotate at >= m cases' rotates. Case bins 0..3 are exact counts, so m <= 3 fits the bins."""
    m = int(best_rule.removeprefix("rule_cases_m"))
    if m > 3:
        raise ValueError(f"{best_rule}: m = {m} does not fall on a case-bin edge")
    decisions = np.zeros(shape, dtype=bool)
    decisions[m:, :] = True
    return decisions


def check_cell(v, intro_rate, table, rows, full=True):
    """Cross-checks between the visits file, the saved theta and the saved eval rows; raises on any mismatch.

    full=False (smoke files, which replay only the first runs of each world)
    skips the comparison with the whole eval file.
    """
    theta = np.load(DATA / f"{table['chosen_run']}.npz")["theta"]
    rl = rows[rows.policy == "community_rl"]
    problems = []
    if table["chosen_run"] != rl.chosen_run.iloc[0]:
        problems.append(f"visits file replays {table['chosen_run']}, eval file used {rl.chosen_run.iloc[0]}")
    if not np.array_equal(theta, table["theta"]):
        problems.append("theta in the visits file differs from the .npz")
    if not np.array_equal(table["greedy"], theta > 0):
        problems.append("greedy_rotate is not theta > 0")
    if table["visits"].sum() != table["runs"] * DAYS * N_COMMUNITIES:
        problems.append(f"{table['visits'].sum()} community-days, expected {table['runs']} x {DAYS} x {N_COMMUNITIES}")
    if table["chosen_mode"] == "greedy" and not np.array_equal(table["rotations"], table["visits"] * table["greedy"]):
        problems.append("greedy play should rotate on every visit of a rotate cell and on none elsewhere")
    if full:
        share = table["rotations"].sum() / table["visits"].sum()
        if table["runs"] != len(rl):
            problems.append(f"visits file covers {table['runs']} runs, the eval file {len(rl)} (smoke file?)")
        elif abs(share - rl.rotating_share.mean()) > 1e-9:
            problems.append(f"rotating share {share:.6f} vs eval rows {rl.rotating_share.mean():.6f}")
    if problems:
        raise ValueError(f"{cell_tag(v, intro_rate)}: " + "; ".join(problems))


def plot_policy_map(ax, table, best_rule):
    """One panel: the greedy decision per cell (fill), the visit share (text), rare cells hatched, the rule threshold."""
    visits, greedy = table["visits"], table["greedy"]
    share = visits / visits.sum()
    n_case, n_follow = visits.shape
    for i in range(n_case):
        for j in range(n_follow):
            rotate = greedy[i, j]
            if share[i, j] >= RARE:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=ROTATE_FILL if rotate else NASH_FILL, linewidth=0))
            else:
                # Rare: white with a hatch in the decision's color, so the
                # decision is still readable but marked as barely trained.
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", hatch="////", linewidth=0,
                                       edgecolor=ROTATE_LINE if rotate else NASH_LINE))
            # A 2 px white gap between cells.
            ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor="white", linewidth=2))
            # Two decimals below 1% so a cell just above RARE does not read as 0.1%.
            text = ("0" if visits[i, j] == 0 else "<0.1%" if share[i, j] < RARE
                    else f"{100 * share[i, j]:.1f}%" if share[i, j] >= 0.01 else f"{100 * share[i, j]:.2f}%")
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=7.5, color=TEXT,
                    bbox=None if share[i, j] >= RARE else dict(boxstyle="round,pad=0.15", facecolor="white",
                                                               edgecolor="none"))
    m = int(best_rule.removeprefix("rule_cases_m"))
    ax.plot([0, n_follow], [m, m], color=THRESHOLD, linewidth=1.6, linestyle="--")
    ax.set_xlim(0, n_follow)
    ax.set_ylim(0, n_case)
    pretty = lambda label: label.replace(">=", "\u2265").replace("-", "\u2013")   # >= and en dash
    ax.set_xticks(np.arange(n_follow) + 0.5, [pretty(x) for x in table["follow_labels"]], fontsize=8)
    ax.set_yticks(np.arange(n_case) + 0.5, [pretty(x) for x in table["case_labels"]], fontsize=8)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylabel("Infected in the community\n(start of day)")


def print_cell(v, intro_rate, table, best_rule):
    """The numbers behind one map, and how often the RL decides unlike m1 and unlike the best rule."""
    visits, greedy = table["visits"], table["greedy"]
    share = visits / visits.sum()
    shape = visits.shape
    unlike_m1 = share[greedy != rule_decisions("rule_cases_m1", shape)].sum()
    unlike_best = share[greedy != rule_decisions(best_rule, shape)].sum()
    print(f"\nv / v_dom = {v / V_DOM:g}, lambda = {intro_rate:g}: RL {table['chosen_run'].split('_lr')[1]} "
          f"{table['chosen_mode']}, {table['runs']} eval runs, best rule {best_rule}")
    print(f"  community-days where the greedy RL decides unlike m1: {100 * unlike_m1:.2f}% | "
          f"unlike the best rule ({best_rule.removeprefix('rule_')}): {100 * unlike_best:.2f}% | "
          f"in rare cells (< {100 * RARE:g}%): {100 * share[share < RARE].sum():.3f}%")
    print("  cases \\ follow  " + "  ".join(f"{label:>11s}" for label in table["follow_labels"]))
    for i in range(shape[0] - 1, -1, -1):
        cells = "  ".join(f"{'R' if greedy[i, j] else 'N'} {100 * share[i, j]:5.2f}% {table['theta'][i, j]:+5.1f}"
                          for j in range(shape[1]))
        print(f"  {table['case_labels'][i]:>5s}            {cells}")


def main():
    parser = argparse.ArgumentParser(description="Figure (b): the community RL's policy map.")
    parser.add_argument("--input-dir", type=Path, default=DATA, help="folder of the visits files (smoke tests)")
    args = parser.parse_args()
    smoke = args.input_dir.resolve() != DATA.resolve()

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 7.6), sharex=True)
    for ax, letter, (v, intro_rate) in zip(axes, "ab", CELLS):
        table = read_visits(v, intro_rate, args.input_dir)
        rows, best_rule = load_cell(v, intro_rate)
        check_cell(v, intro_rate, table, rows, full=not smoke)
        plot_policy_map(ax, table, best_rule)
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")
        print_cell(v, intro_rate, table, best_rule)
    axes[-1].set_xlabel("Follow rate of the community yesterday")
    handles = [Patch(facecolor=ROTATE_FILL, label="RL rotates"),
               Patch(facecolor=NASH_FILL, label="RL plays pure Nash"),
               Patch(facecolor="white", edgecolor="#777777", hatch="////", linewidth=0,
                     label=f"Met on < {100 * RARE:g}% of community-days"),
               Line2D([], [], color=THRESHOLD, linewidth=1.6, linestyle="--",
                      label="Best rule: rotate at ≥ m cases")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if smoke:
        out = args.input_dir / "fig_community_rl_policy_smoke.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSmoke run: saved {out}, not figures/")
    else:
        save(fig, "round11/fig_community_rl_policy")

    # Every cell that has a visits file: how far the RL is from m1 and from the
    # best rule, for the report (only the two cells above are drawn).
    if not smoke:
        name = re.compile(r"community_rl_visits_v(\d{5})_lam(\d{4})_eps(\d{3})_d\d+\.csv$")
        print("\nAll cells with a visits file: share of community-days where the greedy RL decides unlike ...")
        for path in sorted(glob.glob(str(DATA / "community_rl_visits_*.csv"))):
            match = name.search(path)
            v, intro_rate = int(match.group(1)) / 100_000, int(match.group(2)) / 1000
            table = read_visits(v, intro_rate)
            rows, best_rule = load_cell(v, intro_rate)
            check_cell(v, intro_rate, table, rows)
            share = table["visits"] / table["visits"].sum()
            unlike = {rule: 100 * share[table["greedy"] != rule_decisions(rule, share.shape)].sum()
                      for rule in ("rule_cases_m1", best_rule)}
            print(f"  v / v_dom {v / V_DOM:.2f}, lambda {intro_rate:<5g}: m1 {unlike['rule_cases_m1']:5.2f}% | "
                  f"best rule {best_rule.removeprefix('rule_')} {unlike[best_rule]:5.2f}% | "
                  f"rare cells hold {100 * share[share < RARE].sum():.3f}% of community-days")


if __name__ == "__main__":
    main()
