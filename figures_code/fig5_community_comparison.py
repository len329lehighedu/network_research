"""Main Figure 5 (Wayne, Round 9): the 200-person comparison, RL minus each comparison, V1 and V3.

200 people (8 communities of 25), 20 worlds (np.random.SeedSequence(2026).spawn(20)),
50 paired runs per world, 14 days, v = 0, 0.02375, 0.0475, 0.07125 (0 to 0.75 of
v_dom = 0.095, v_dom at the initial prevalence 0.05). RL is the Nash-repaired
lottery with the b1 belief (Round 8), its table trained under V1 and replayed
under V3. Three panels:
  (a) V1: RL - {no recommendation, rotation whole / random / even, random pure
      Nash} by v / v_dom, 95% world intervals (runs averaged within each world,
      then paired_world_mean_ci: worlds resampled, seed 4040, 10,000 draws).
  (b) V3: the same contrasts.
  (c) V3: Follower share on days 0..14, rotation even and RL at v / v_dom = 0
      and 0.75, with 95% world bands.
Wayne's figure rules: axis labels, tick labels, legends and panel letters only;
everything else goes in the caption (printed at the end).

Data: reinforcement_learning/data/rl_community/
rl_community_{v1,v3}_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne.csv
(Round 9, step 2; every row but random_ne equals the Round 8 run of the same seed).
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig5_community_comparison.py
"""

import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COLORS, RL_DATA, save
from network_communities import bootstrap_world_mean_ci, paired_world_mean_ci

V_DOM = 0.095
V_VALUES = (0.0, 0.02375, 0.0475, 0.07125)
N_WORLDS = 20
COMPARISONS = ("no_recommendation", "rotation_whole", "rotation_random", "rotation_even", "random_ne")
LABELS = {"no_recommendation": "No recommendation", "rotation_whole": "Rotation, whole",
          "rotation_random": "Rotation, random", "rotation_even": "Rotation, even", "random_ne": "Random pure Nash",
          "rl": "RL"}
RANDOM_NE_COLOR = "#8e6bb8"   # new policy color; drawn hollow so the near-zero series stays in the background
OFFSETS = np.linspace(-0.05, 0.05, len(COMPARISONS))   # x jitter in units of v / v_dom
SHARE_POLICIES = ("rotation_even", "rl")
SHARE_V = {0.0: "-", 0.07125: "--"}   # panel (c): the two ends of the v grid, by line style


def load_runs(behavior):
    """Every saved row of the step-2 files for one behavior, as a list of dicts.

    One file per (v, world); the policy rows of a run share its seed, so
    differences between policies are paired by run and by world.
    """
    pattern = f"rl_community_{behavior}_repaired_b1_v*_w??_from_v1_repaired_b1_v*_w??_with_random_ne.csv"
    paths = sorted((RL_DATA / "rl_community").glob(pattern))
    if len(paths) != len(V_VALUES) * N_WORLDS:
        raise FileNotFoundError(f"expected {len(V_VALUES) * N_WORLDS} files for {behavior}, found {len(paths)}")
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def world_means(rows):
    """{(v, policy): array of the 20 world means of group_payoff, ordered by world}.

    The world is the unit of uncertainty (Wayne, Round 4): runs are averaged
    within each world first, so a world with more noise does not count more.
    """
    sums = defaultdict(lambda: np.zeros(N_WORLDS))
    counts = defaultdict(lambda: np.zeros(N_WORLDS))
    for r in rows:
        key = (float(r["v"]), r["policy"])
        sums[key][int(r["world"])] += float(r["group_payoff"])
        counts[key][int(r["world"])] += 1
    return {key: sums[key] / counts[key] for key in sums}


def world_gaps(means, comparison):
    """RL minus `comparison` at each v in V_VALUES: three arrays (mean, lower, upper).

    Paired by world: for each world the two policies saw the same graph, the
    same initial infections and the same 50 seeds, so subtracting within the
    world removes the world-to-world spread before the worlds are resampled.
    """
    mean, lower, upper = [], [], []
    for v in V_VALUES:
        rl, other = means[(v, "rl")], means[(v, comparison)]
        m, (lo, hi) = paired_world_mean_ci(rl, other)
        mean.append(m)
        lower.append(lo)
        upper.append(hi)
    return np.array(mean), np.array(lower), np.array(upper)


def follower_band(rows, v, policy):
    """Follower share on days 0..14 for one (v, policy): mean, lower, upper (arrays of 15).

    willingness_path holds the share on each day 0..days (the last entry is
    after the final imitation round). Runs are averaged within each world,
    then each day's 20 world means are resampled (bootstrap_world_mean_ci),
    the same uncertainty unit as panels (a) and (b).
    """
    paths = defaultdict(list)
    for r in rows:
        if float(r["v"]) == v and r["policy"] == policy:
            paths[int(r["world"])].append([float(x) for x in r["willingness_path"].split(";")])
    by_world = np.array([np.mean(paths[w], axis=0) for w in range(N_WORLDS)])   # (worlds, days + 1)
    cells = [bootstrap_world_mean_ci(by_world[:, d]) for d in range(by_world.shape[1])]
    return (np.array([m for m, _ in cells]), np.array([lo for _, (lo, _) in cells]),
            np.array([hi for _, (_, hi) in cells]))


def draw_gaps(ax, means):
    """Panels (a) and (b): RL minus each comparison, one jittered series per comparison."""
    x = np.array(V_VALUES) / V_DOM
    ax.axhline(0, color="black", linewidth=0.8)
    gaps = {}
    for comparison, dx in zip(COMPARISONS, OFFSETS):
        mean, lower, upper = world_gaps(means, comparison)
        gaps[comparison] = (mean, lower, upper)
        hollow = comparison == "random_ne"
        color = RANDOM_NE_COLOR if hollow else COLORS[comparison]
        ax.errorbar(x + dx, mean, yerr=[mean - lower, upper - mean], fmt="o", color=color, ecolor=color,
                    elinewidth=1.4, capsize=2.5, markersize=5, alpha=0.75 if hollow else 1.0,
                    markerfacecolor="white" if hollow else color, label=f"RL \u2212 {LABELS[comparison][0].lower() + LABELS[comparison][1:]}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}" for t in x])
    ax.set_xlabel(r"$v / v_{dom}$")
    return gaps


def main():
    v1_rows, v3_rows = load_runs("v1"), load_runs("v3")
    v1_means, v3_means = world_means(v1_rows), world_means(v3_rows)

    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(10.0, 11.0))
    ax_b.sharey(ax_a)
    gaps = {"V1": draw_gaps(ax_a, v1_means), "V3": draw_gaps(ax_b, v3_means)}
    ax_a.set_ylabel("Group payoff difference")
    ax_b.set_ylabel("Group payoff difference")
    ax_a.legend(frameon=False, fontsize=7.5, loc="upper right")

    bands = {}
    days = None
    for policy in SHARE_POLICIES:
        for v, style in SHARE_V.items():
            mean, lower, upper = follower_band(v3_rows, v, policy)
            bands[(policy, v)] = (mean, lower, upper)
            days = np.arange(len(mean))
            ax_c.fill_between(days, lower, upper, color=COLORS[policy], alpha=0.15, linewidth=0)
            ax_c.plot(days, mean, style, color=COLORS[policy], linewidth=1.8)
    ax_c.set_xlabel("Day")
    ax_c.set_ylabel("Follower share")
    ax_c.set_ylim(0, 1)
    ax_c.set_xticks(days[::2])
    handles = [Line2D([], [], color=COLORS[p], linewidth=1.8, label=LABELS[p]) for p in SHARE_POLICIES]
    handles += [Line2D([], [], color="gray", linestyle=style, linewidth=1.8, label=f"$v/v_{{dom}}$ = {v / V_DOM:g}")
                for v, style in SHARE_V.items()]
    ax_c.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper left")

    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig5_community_comparison")

    # Numbers behind the figure, for the caption, the report and the cross-check.
    for behavior, table in gaps.items():
        print(f"\n{behavior}: RL minus comparison, mean [95% world interval]")
        for i, v in enumerate(V_VALUES):
            cells = ", ".join(f"{c} {table[c][0][i]:+.1f} [{table[c][1][i]:+.1f}, {table[c][2][i]:+.1f}]"
                              for c in COMPARISONS)
            print(f"  v/v_dom = {v / V_DOM:.2f}: {cells}")
    print("\nV3 Follower share, days 0 / 3 / 7 / 14, mean [world interval on day 14]")
    for v in V_VALUES:
        for policy in SHARE_POLICIES + ("random_ne",):
            mean, lower, upper = bands.get((policy, v)) or follower_band(v3_rows, v, policy)
            print(f"  v/v_dom = {v / V_DOM:.2f} {policy:14s} " + " ".join(f"{mean[d]:.3f}" for d in (0, 3, 7, 14))
                  + f"  [{lower[14]:.3f}, {upper[14]:.3f}]")

    print("""
Caption draft:
Figure 5. The 200-person community network. 8 communities of 25 people, 20 random worlds, 50 paired
runs per world, 14 days, 10 people infected on day 0, beta = 0.04, gamma = 0.2, L = 10, c = 0.05.
v is shown as a share of v_dom = 0.095, the contact value at which attending pays for everyone at the
initial prevalence 0.05. RL is the Nash-repaired lottery with the b1 belief, trained under V1. Random
pure Nash draws a fair-coin profile each day and repairs it into a pure Nash equilibrium (no
learning). Rotation follows a fixed two-group schedule (whole, random or even split); people use
the last-same-phase belief. (a) V1, people follow only when it pays. (b) V3, Followers take their
signal and Self-deciders use the no-recommendation rule; everyone imitates a better-paid neighbor
each day (Follower share 0.5 on day 0). Points are RL minus each comparison in group payoff over
14 days; bars are 95% intervals from resampling worlds (runs averaged within each world first).
(c) V3, share of Followers on days 0 to 14 under rotation even and RL, at v / v_dom = 0 and 0.75;
bands are 95% world intervals. Random pure Nash stays within 0.006 of RL on every day at every v
(not drawn). At v / v_dom = 0.25 and 0.5 (not drawn) the Follower share on day 14 is 0.39 and 0.12
under rotation even, 0.35 and 0.47 under RL.
""")


if __name__ == "__main__":
    main()
