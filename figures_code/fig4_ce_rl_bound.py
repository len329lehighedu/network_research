"""Main Figure 4 (Wayne, 2026-11-23): daily CE, RL and the count-model bound across v (10 people).

v is a share of v_dom = 0.18 (v_dom at the initial prevalence 0.1): v = 0, 0.045,
0.09, 0.135. RL is the mu = 0.01 table (V1, followed 100%). Two panels, one x-axis:
  (a) count model, exact: bound - daily CE and RL - daily CE. The count model is
      the lookahead's own model (state = number infected, start k = 1). The bound
      is the best recommender that sees only the number infected (the lookahead),
      so RL - daily CE <= bound - daily CE must hold in every cell.
  (b) the network, from each start node: RL - daily CE simulated on 1000 paired
      runs (95% paired bootstrap interval by run, default_rng(456) per start, the
      mu = 0 contrast drawn first, as run_rl_benchmark.py), and the exact
      full-state value (backward induction over the 1,024 infected sets).
Wayne's figure rules: only axis labels, tick labels, legends and panel letters in
the figure; everything else goes in the caption (printed at the end).

Data: reinforcement_learning/data/rl_scenarios_v1_v{000,0045,0090,0135}_r1000.{csv,npz}.
The exact columns are computed by rl_exact_gap (about 20 seconds, no sampling).
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig4_ce_rl_bound.py
"""

import csv

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, RL_DATA, BETA, GAMMA, L_DAY, C, save
from multiday_game import make_two_community_graph, paired_payoff_difference_ci
from reinforcement_learning.full_state_evaluation import rl_exact_gap

V_DOM = 0.18
V_VALUES = (0.0, 0.045, 0.09, 0.135)
TAGS = ("000", "0045", "0090", "0135")
STARTS = (("4", "Start: bridge node", "o", -0.025), ("0", "Start: within-group node", "s", 0.025))


def simulated_gap(tag):
    """{start: (mean, lower, upper)} of rl_mu001 - daily_ce over the saved 1000 runs."""
    with (RL_DATA / f"rl_scenarios_v1_v{tag}_r1000.csv").open(newline="", encoding="utf-8") as handle:
        rows = [{"replicate": int(r["replicate"]), "policy": r["policy"], "start": r["initial_case"],
                 "group_payoff": float(r["group_payoff"])} for r in csv.DictReader(handle)]
    out = {}
    for start, *_ in STARTS:
        cell = [r for r in rows if r["start"] == start]
        rng = np.random.default_rng(456)
        paired_payoff_difference_ci(cell, "rl_mu0", "daily_ce", rng)   # same stream order as the runner
        out[start] = paired_payoff_difference_ci(cell, "rl_mu001", "daily_ce", rng)
    return out


def main():
    graph, _ = make_two_community_graph()
    start_sets = [(name, np.arange(10) == int(name)) for name, *_ in STARTS]
    x = np.array(V_VALUES) / V_DOM
    model_rl, model_bound, full, sim = [], [], {s[0]: [] for s in STARTS}, {s[0]: [] for s in STARTS}
    for v, tag in zip(V_VALUES, TAGS):
        saved = np.load(RL_DATA / f"rl_scenarios_v1_v{tag}_r1000.npz")
        rows = rl_exact_gap(graph, BETA, GAMMA, L_DAY, C, v, {"rl_mu001": saved["rl_mu001"]}, start_sets)
        # Both starts are k = 1 in the count model, so the two rows agree there.
        model_rl.append(rows[0]["in_model_gap"])
        model_bound.append(rows[0]["lookahead_in_model_gap"])
        for r in rows:
            full[r["start"]].append(r["full_state_gap"])
        gaps = simulated_gap(tag)
        for start, *_ in STARTS:
            sim[start].append(gaps[start])

    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True)

    ax_a.axhline(0, color=COLORS["daily_ce"], linewidth=1.2, label="Daily CE")
    ax_a.plot(x, model_bound, "-D", color="black", markersize=5, linewidth=2, label="Bound")
    ax_a.plot(x, model_rl, "-o", color=COLORS["rl"], markersize=6, linewidth=2, label="RL")
    ax_a.set_ylabel("Payoff relative to daily CE")
    ax_a.legend(frameon=False, fontsize=8, loc="lower left")

    ax_b.axhline(0, color=COLORS["daily_ce"], linewidth=1.2, label="Daily CE")
    for start, name, marker, dx in STARTS:
        means = np.array([m for m, _, _ in sim[start]])
        lows = np.array([lo for _, lo, _ in sim[start]])
        highs = np.array([hi for _, _, hi in sim[start]])
        ax_b.errorbar(x + dx, means, yerr=[means - lows, highs - means], fmt=marker, color=COLORS["rl"],
                      ecolor=COLORS["rl"], elinewidth=1.4, capsize=3, markersize=6, label=f"RL, {name.lower()}")
        ax_b.plot(x + dx, full[start], marker, markerfacecolor="none", markeredgecolor="black", markersize=9,
                  linestyle="none", label=f"Exact, {name.lower()}")
    ax_b.set_ylabel("Payoff relative to daily CE")
    ax_b.legend(frameon=False, fontsize=7, loc="lower left")

    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t:g}" for t in x])
        ax.tick_params(labelbottom=True)
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax_b.set_xlabel(r"$v / v_{dom}$")
    fig.tight_layout()
    save(fig, "outline/fig4_ce_rl_bound")

    for i, v in enumerate(V_VALUES):
        cells = ", ".join(f"start {s}: sim {sim[s][i][0]:+.2f} [{sim[s][i][1]:+.2f}, {sim[s][i][2]:+.2f}], "
                          f"exact {full[s][i]:+.2f}" for s, *_ in STARTS)
        print(f"v = {v:g}: count model RL - CE {model_rl[i]:+.3f}, bound - CE {model_bound[i]:+.3f} | {cells}")


if __name__ == "__main__":
    main()
