"""Main Figure 6 (Wayne, Round 10): infected person-days against active contacts, one point per policy and v.

Same setting as Figure 5: 200 people (8 communities of 25), 20 worlds
(np.random.SeedSequence(2026).spawn(20)), 50 paired runs per world, 14 days,
v = 0, 0.02375, 0.0475, 0.07125 (0 to 0.75 of v_dom = 0.095).
  x: active contacts per person per day = 2 x active edge-days / (200 x 14).
     An edge is active on a day when both ends attend, and each active edge is
     a contact for both people, hence the factor 2.
  y: infected person-days over days 1..14 (end-of-day counts, as in the
     summaries behind Figure 5).
  (a) V1, (b) V3. Color = policy, marker = v / v_dom; the points of one policy
  are joined in order of v. Bars are 95% world intervals on each axis
  (runs averaged within each world, then the 20 world means resampled with
  bootstrap_world_mean_ci). RL is drawn small and hollow, as in Figure 5.
Rotation random is printed, not drawn (no color for it stays apart from the
other two rotations; see Figure 5). Wayne's figure rules: axis labels, tick
labels, legends and panel letters only; everything else goes in the caption.

Data: the Figure 5 files, reinforcement_learning/data/rl_community/
rl_community_{v1,v3}_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne.csv
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig6_infection_contacts.py
"""

from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COLORS, save
from fig5_community_comparison import LABELS, N_WORLDS, RANDOM_NE_COLOR, V_DOM, V_VALUES, load_runs
from network_communities import bootstrap_world_mean_ci

N_PEOPLE, DAYS = 200, 14
DRAWN = ("no_recommendation", "rotation_whole", "rotation_even", "random_ne", "rl")
PRINTED_ONLY = ("rotation_random",)
COLOR = {**{p: COLORS[p] for p in ("no_recommendation", "rotation_whole", "rotation_even", "rl")},
         "random_ne": RANDOM_NE_COLOR}
V_MARKERS = dict(zip(V_VALUES, ("o", "s", "^", "D")))


def world_cells(rows, column):
    """{(v, policy): array of the 20 world means of `column`}, runs averaged within each world first."""
    sums = defaultdict(lambda: np.zeros(N_WORLDS))
    counts = defaultdict(lambda: np.zeros(N_WORLDS))
    for r in rows:
        key = (float(r["v"]), r["policy"])
        sums[key][int(r["world"])] += float(r[column])
        counts[key][int(r["world"])] += 1
    return {key: sums[key] / counts[key] for key in sums}


def points(rows):
    """{(v, policy): ((x, x_lo, x_hi), (y, y_lo, y_hi))} with world intervals on both axes."""
    contacts = world_cells(rows, "active_edge_days")
    infected = world_cells(rows, "infected_person_days")
    scale = 2.0 / (N_PEOPLE * DAYS)   # edge-days -> contacts per person per day
    out = {}
    for key in contacts:
        mx, (lx, hx) = bootstrap_world_mean_ci(contacts[key] * scale)
        my, (ly, hy) = bootstrap_world_mean_ci(infected[key])
        out[key] = ((mx, lx, hx), (my, ly, hy))
    return out


def draw(ax, cells):
    for policy in DRAWN:
        small = policy == "rl"
        xs = [cells[v, policy][0][0] for v in V_VALUES]
        ys = [cells[v, policy][1][0] for v in V_VALUES]
        ax.plot(xs, ys, "-", color=COLOR[policy], linewidth=0.8 if small else 1.2, alpha=0.6, zorder=1)
        for v in V_VALUES:
            (mx, lx, hx), (my, ly, hy) = cells[v, policy]
            ax.errorbar(mx, my, xerr=[[mx - lx], [hx - mx]], yerr=[[my - ly], [hy - my]],
                        fmt=V_MARKERS[v], color=COLOR[policy], ecolor=COLOR[policy],
                        elinewidth=0.8, capsize=0, markersize=4 if small else 6.5,
                        markerfacecolor="white" if small else COLOR[policy], zorder=3 if small else 2)
    ax.set_xlabel("Active contacts per person per day")
    ax.set_ylabel("Infected person-days")


def main():
    cells = {"V1": points(load_runs("v1")), "V3": points(load_runs("v3"))}

    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 8.6), sharex=True, sharey=True)
    for ax, behavior in zip(axes, ("V1", "V3")):
        draw(ax, cells[behavior])
        ax.tick_params(labelbottom=True)
    policy_handles = [Line2D([], [], color=COLOR[p], marker="o", linestyle="-", linewidth=1.2,
                             markersize=4 if p == "rl" else 6, markerfacecolor="white" if p == "rl" else COLOR[p],
                             label=LABELS[p].replace("Random pure Nash", "Pure Nash")) for p in DRAWN]
    v_handles = [Line2D([], [], color="#555555", marker=m, linestyle="none", markersize=6,
                        label=rf"$v/v_{{dom}}$ = {v / V_DOM:g}") for v, m in V_MARKERS.items()]
    first = axes[0].legend(handles=policy_handles, frameon=False, fontsize=8, loc="upper left")
    axes[0].add_artist(first)
    axes[1].legend(handles=v_handles, frameon=False, fontsize=8, loc="upper left")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig6_infection_contacts")

    for behavior, table in cells.items():
        print(f"\n{behavior}: active contacts per person per day | infected person-days (95% world intervals)")
        for v in V_VALUES:
            for policy in DRAWN + PRINTED_ONLY:
                (mx, lx, hx), (my, ly, hy) = table[v, policy]
                print(f"  v/v_dom = {v / V_DOM:.2f} {policy:18s} {mx:5.2f} [{lx:.2f}, {hx:.2f}] | "
                      f"{my:6.1f} [{ly:.1f}, {hy:.1f}]")

    print("""
Caption draft:
Figure 6. Infections against contacts on the 200-person community network (the setting of Figure 5:
20 worlds x 50 paired runs, 14 days, beta = 0.04). Each point is one policy at one contact value:
x is the mean number of active contacts per person per day (a contact is active when both people
attend), y the infected person-days over the 14 days. Marker shape gives v / v_dom, and the points of
one policy are joined in order of v. (a) V1, (b) V3. Bars are 95% intervals from resampling worlds.
RL (small hollow markers) sits on top of the pure Nash recommendation. Rotation with a random split is
not drawn (numbers in Report 10).
""")


if __name__ == "__main__":
    main()
