"""Figure 3: RL is a faithful stand-in for the daily CE (10 people).

For each v in {0, 0.14, 0.28} and start node (4, 0), three differences on one axis:
  RL - daily CE           RL with mu = 0.01, V1, 1000 runs, paired bootstrap by run
                          (reinforcement_learning/data/rl_scenarios_v1_v{000,014,028}_r1000.csv;
                          the interval reproduces run_rl_benchmark.py: default_rng(456)
                          per start node, rl_mu0 - CE drawn first, then rl_mu001 - CE)
  lookahead - daily CE    exact full-state backward induction, no sampling error
                          (reinforcement_learning/data/full_state_gap.csv)
  daily CE - rotation     V1 last same phase, 2000 runs (Figure 2a), for scale:
                          how big a gap that matters looks
RL follows at rate 1.000 in every cell, like the CE.
"""

import csv

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, RL_DATA, dot_ci, save
from fig2a_ce_vs_rotation_payoff import FILES, contrast_table
from multiday_game import paired_payoff_difference_ci

V_VALUES = (0.0, 0.14, 0.28)
STARTS = (4, 0)


def rl_minus_ce():
    """{(v, start): (mean, lower, upper)} for rl_mu001 - daily_ce."""
    table = {}
    for v in V_VALUES:
        path = RL_DATA / f"rl_scenarios_v1_v{round(v * 100):03d}_r1000.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [{"replicate": int(r["replicate"]), "policy": r["policy"], "start": int(r["initial_case"]),
                     "group_payoff": float(r["group_payoff"])} for r in csv.DictReader(handle)]
        for start in STARTS:
            cell_rows = [r for r in rows if r["start"] == start]
            rng = np.random.default_rng(456)
            # Same stream order as the runner: the mu = 0 contrast uses the first draws.
            paired_payoff_difference_ci(cell_rows, "rl_mu0", "daily_ce", rng)
            table[v, start] = paired_payoff_difference_ci(cell_rows, "rl_mu001", "daily_ce", rng)
    return table


def lookahead_minus_ce():
    """{(v, start): full-state lookahead payoff - daily CE payoff}."""
    with (RL_DATA / "full_state_gap.csv").open(newline="", encoding="utf-8") as handle:
        return {(float(r["v"]), int(r["start"])): float(r["full_state_gap"]) for r in csv.DictReader(handle)}


def main():
    rl = rl_minus_ce()
    lookahead = lookahead_minus_ce()
    ce_rotation = contrast_table(FILES["v1"])

    fig, ax = plt.subplots(figsize=(9, 4))
    cells = [(v, start) for v in V_VALUES for start in STARTS]
    for i, cell in enumerate(cells):
        first = i == 0
        dot_ci(ax, i - 0.2, *rl[cell], COLORS["rl"], "RL − daily CE" if first else None)
        ax.plot(i, lookahead[cell], "D", color="black", markersize=5,
                label="Exact lookahead − daily CE" if first else None)
        dot_ci(ax, i + 0.2, *ce_rotation[cell]["daily_ce", "fixed_rotation"], COLORS["daily_ce"],
               "Daily CE − rotation (scale)" if first else None, marker="s")
    ax.axhline(0, color="black", linewidth=0.8)
    for boundary in (1.5, 3.5):
        ax.axvline(boundary, color="grey", linewidth=0.5)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"v={v:g}\nstart {start}" for v, start in cells], fontsize=8)
    ax.set_ylabel("Group payoff difference")
    ax.set_title("RL matches the daily CE; looking ahead adds little (10 people, V1)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "round07/fig3_rl_vs_ce")

    for cell in cells:
        mean, lower, upper = rl[cell]
        print(f"v={cell[0]:g} start {cell[1]}: RL - CE {mean:+.2f} [{lower:.2f}, {upper:.2f}], "
              f"lookahead - CE {lookahead[cell]:+.2f}")


if __name__ == "__main__":
    main()
