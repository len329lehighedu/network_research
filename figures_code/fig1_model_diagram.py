"""Main Figure 1 (Wayne, 2026-11-23): the model (network, daily recommendation, follow decision).

  (a) The 10-person network (two five-person cliques joined by the bridge 4-5) on
      day 0, initial case at the bridge node 4, with the daily CE's signal at
      v = 0.09 (v / v_dom = 0.5). At the initial prevalence pi = 0.1 the CE puts
      all its mass on one profile, so the drawn profile is not a random example.
  (b) The same day under fixed rotation (whole): one clique attends.
      A contact is active when both ends attend.
  (c) The daily loop: prevalence -> signals -> follow or ignore -> contacts and
      infection -> next day's prevalence, for 14 days.
  (d) The follow decision: gain from attending minus staying home against the
      number k of attending neighbors at pi = 0.1, for v / v_dom = 0, 0.5, 1
      (attendance_gain, the payoff every experiment uses). A person told A
      follows when the gain at the neighbors they expect is >= 0, a person told H
      when it is <= 0.
Wayne's figure rules: axis labels, tick labels, legends and panel letters only;
panel (c) is a schematic and needs its box labels. Everything else is in the caption.
No saved data is read; the CE is solved here (one small LP).
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig1_model_diagram.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import BETA, C, COLORS, GAMMA, L_DAY, save
from contact_value_payoff import attendance_gain
from multiday_game import fixed_rotation_actions, make_two_community_graph
from network_game import all_action_profiles, solve_best_correlated_equilibrium_with_contact_value

PI0 = 0.1                    # 10-person initial prevalence (1 of 10 infected)
V_DOM = 0.18                 # v_dom at PI0 (Report 8)
V_SHOWN = 0.5 * V_DOM        # v used for the CE signal in panel (a)
START = 4                    # initial case: the bridge node
INFECTED_RED = "#c0392b"


def node_positions():
    """Two regular pentagons; nodes 4 and 5 face each other across the bridge."""
    positions = {}
    for clique, (center, first_angle) in enumerate(((-1.5, 0.0), (1.5, np.pi))):
        for i in range(5):
            angle = first_angle + 2 * np.pi * i / 5 * (1 if clique == 0 else -1)
            node = 4 - i if clique == 0 else 5 + i
            positions[node] = (center + np.cos(angle), np.sin(angle))
    return positions


def most_likely_ce_profile(graph):
    """Today's CE at PI0 and V_SHOWN; return its most probable profile and that probability."""
    result = solve_best_correlated_equilibrium_with_contact_value(graph, PI0, BETA, L_DAY, GAMMA, C, V_SHOWN)
    probabilities = np.maximum(result.x, 0.0)
    probabilities /= probabilities.sum()
    best = int(np.argmax(probabilities))
    return "".join(all_action_profiles(graph)[best]), probabilities[best]


def draw_network(ax, graph, profile, positions):
    for u, w in graph.edges():
        active = profile[u] == "A" and profile[w] == "A"
        (x0, y0), (x1, y1) = positions[u], positions[w]
        ax.plot([x0, x1], [y0, y1], color="black" if active else "#c8c8c8",
                linewidth=2.2 if active else 0.9, zorder=1)
    for node, (x, y) in positions.items():
        attend = profile[node] == "A"
        ax.scatter(x, y, s=260, color=COLORS["daily_ce"] if attend else "white",
                   edgecolors=INFECTED_RED if node == START else "#555555",
                   linewidths=3 if node == START else 1.2, zorder=2)
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_loop(ax):
    """Four boxes on a clockwise cycle: today's prevalence back to tomorrow's."""
    labels = ("Prevalence $\\pi_t$", "Signal A or H\nto each person",
              "Each person follows\nor ignores the signal", "Attenders meet:\ninfection $\\beta$, recovery $\\gamma$")
    centers = ((0.25, 0.76), (0.75, 0.76), (0.75, 0.24), (0.25, 0.24))
    width, height = 0.42, 0.3
    for (x, y), label in zip(centers, labels):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                    boxstyle="round,pad=0.01,rounding_size=0.03",
                                    facecolor="#f2f2f2", edgecolor="#555555", linewidth=1))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5)
    hw, hh = width / 2, height / 2
    ends = (((0.25 + hw, 0.76), (0.75 - hw, 0.76)),      # prevalence -> signal
            ((0.75, 0.76 - hh), (0.75, 0.24 + hh)),      # signal -> decision
            ((0.75 - hw, 0.24), (0.25 + hw, 0.24)),      # decision -> contacts
            ((0.25, 0.24 + hh), (0.25, 0.76 - hh)))      # contacts -> next day's prevalence
    for start, stop in ends:
        ax.add_patch(FancyArrowPatch(start, stop, arrowstyle="-|>", mutation_scale=12, color="#333333"))
    ax.text(0.23, 0.5, "next day", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def main():
    graph, groups = make_two_community_graph()
    positions = node_positions()
    ce_profile, ce_mass = most_likely_ce_profile(graph)
    rotation_profile = fixed_rotation_actions(groups, 1)[0]
    print(f"CE at pi = {PI0}, v = {V_SHOWN:.3f}: {ce_profile} (probability {ce_mass:.3f}); "
          f"rotation day 0: {rotation_profile}")

    fig = plt.figure(figsize=(10, 6.0))
    grid = fig.add_gridspec(2, 2, height_ratios=(0.8, 1), hspace=0.25, wspace=0.3)
    ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_c, ax_d = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

    draw_network(ax_a, graph, ce_profile, positions)
    draw_network(ax_b, graph, rotation_profile, positions)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=10, markerfacecolor=COLORS["daily_ce"],
               markeredgecolor="#555555", label="Told to attend (A)"),
        Line2D([], [], marker="o", linestyle="none", markersize=10, markerfacecolor="white",
               markeredgecolor="#555555", label="Told to stay home (H)"),
        Line2D([], [], marker="o", linestyle="none", markersize=10, markerfacecolor="white",
               markeredgecolor=INFECTED_RED, markeredgewidth=2.5, label="Infected"),
        Line2D([], [], color="black", linewidth=2.2, label="Active contact"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.99))

    draw_loop(ax_c)

    k = np.arange(0, 6)   # the bridge nodes have 5 neighbors, the others 4
    for share, style in ((0.0, ":"), (0.5, "--"), (1.0, "-")):
        ax_d.plot(k, attendance_gain(k, PI0, BETA, L_DAY, GAMMA, C, share * V_DOM), style, marker="o",
                  markersize=4, color="black", linewidth=1.6, label=f"$v/v_{{dom}}$ = {share:g}")
    ax_d.axhline(0, color="#888888", linewidth=0.8)
    ax_d.set_xlabel("Attending neighbors $k$")
    ax_d.set_ylabel("Gain from attending")
    ax_d.set_xticks(k)
    ax_d.legend(frameon=False, fontsize=8, loc="lower left")

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        ax.text(-0.02 if ax is not ax_d else -0.16, 1.02, letter, transform=ax.transAxes,
                fontsize=12, fontweight="bold")
    save(fig, "outline/fig1_model_diagram")


if __name__ == "__main__":
    main()
