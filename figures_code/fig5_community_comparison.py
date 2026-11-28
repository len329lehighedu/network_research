"""Main Figure 5 (Wayne, Round 10 version): the 200-person comparison, random pure Nash minus each comparison.

200 people (8 communities of 25), 20 worlds (np.random.SeedSequence(2026).spawn(20)),
50 paired runs per world, 14 days, v = 0, 0.02375, 0.0475, 0.07125 (0 to 0.75 of
v_dom = 0.095, v_dom at the initial prevalence 0.05). Wayne (Round 10): RL and
random pure Nash are nearly identical, so the pure Nash recommendation is the
main policy and RL is kept as one small comparison. Three panels, one per row:
  (a) V1: random pure Nash - {no recommendation, rotation whole, rotation even}
      by v / v_dom, plus RL - random pure Nash (small hollow markers), 95% world
      intervals (runs averaged within each world, then paired_world_mean_ci:
      worlds resampled, seed 4040, 10,000 draws).
  (b) V3: the same contrasts.
  (c) V3: Follower share on days 0..14, rotation even and random pure Nash at
      v / v_dom = 0 and 0.75, with 95% world bands.
Rotation random is printed, not drawn: no color for it stays apart from both
other rotations (dataviz validator, normal-vision floor), and it stays within 22
of rotation even at every v. Wayne's figure rules: axis labels, tick labels, legends
and panel letters only; everything else goes in the caption (printed at the end).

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
MAIN = "random_ne"                                                   # the policy every panel is about
COMPARISONS = ("no_recommendation", "rotation_whole", "rotation_even")  # drawn as MAIN minus each
PRINTED_ONLY = ("rotation_random",)                                    # numbers printed, not drawn
MARKERS = {"no_recommendation": "s", "rotation_whole": "^", "rotation_even": "o", "rl": "D"}
LABELS = {"no_recommendation": "No recommendation", "rotation_whole": "Rotation, whole",
          "rotation_random": "Rotation, random", "rotation_even": "Rotation, even", "random_ne": "Random pure Nash",
          "rl": "RL"}
RANDOM_NE_COLOR = "#8e6bb8"   # same purple as the Round 9 version and the 42-day figures
OFFSETS = np.linspace(-0.045, 0.045, len(COMPARISONS) + 1)   # x jitter in units of v / v_dom; last slot = RL
SHARE_POLICIES = ("rotation_even", "random_ne")
SHARE_COLORS = {"rotation_even": COLORS["rotation_even"], "random_ne": RANDOM_NE_COLOR}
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


def world_gaps(means, first, second):
    """`first` minus `second` at each v in V_VALUES: three arrays (mean, lower, upper).

    Paired by world: for each world the two policies saw the same graph, the
    same initial infections and the same 50 seeds, so subtracting within the
    world removes the world-to-world spread before the worlds are resampled.
    """
    mean, lower, upper = [], [], []
    for v in V_VALUES:
        m, (lo, hi) = paired_world_mean_ci(means[(v, first)], means[(v, second)])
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
    """Panels (a) and (b): random pure Nash minus each comparison, and RL minus random pure Nash.

    The comparisons are filled markers in the policy's color; RL is a small
    hollow marker, so it reads as a side check rather than a main series.
    """
    x = np.array(V_VALUES) / V_DOM
    ax.axhline(0, color="black", linewidth=0.8)
    gaps = {}
    for comparison, dx in zip(COMPARISONS, OFFSETS):
        mean, lower, upper = world_gaps(means, MAIN, comparison)
        gaps[comparison] = (mean, lower, upper)
        color = COLORS[comparison]
        ax.errorbar(x + dx, mean, yerr=[mean - lower, upper - mean], fmt=MARKERS[comparison], color=color,
                    ecolor=color, elinewidth=1.4, capsize=2.5, markersize=5.5,
                    label=f"Pure Nash \u2212 {LABELS[comparison][0].lower() + LABELS[comparison][1:]}")
    for comparison in PRINTED_ONLY:
        gaps[comparison] = world_gaps(means, MAIN, comparison)
    mean, lower, upper = world_gaps(means, "rl", MAIN)
    gaps["rl"] = (mean, lower, upper)
    ax.errorbar(x + OFFSETS[-1], mean, yerr=[mean - lower, upper - mean], fmt=MARKERS["rl"], color=COLORS["rl"],
                ecolor=COLORS["rl"], elinewidth=1.0, capsize=1.5, markersize=3.5, markerfacecolor="white",
                label="RL \u2212 pure Nash")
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
            ax_c.fill_between(days, lower, upper, color=SHARE_COLORS[policy], alpha=0.15, linewidth=0)
            ax_c.plot(days, mean, style, color=SHARE_COLORS[policy], linewidth=1.8)
    ax_c.set_xlabel("Day")
    ax_c.set_ylabel("Follower share")
    ax_c.set_ylim(0, 1)
    ax_c.set_xticks(days[::2])
    handles = [Line2D([], [], color=SHARE_COLORS[p], linewidth=1.8, label=LABELS[p].replace("Random pure Nash", "Pure Nash"))
               for p in SHARE_POLICIES]
    handles += [Line2D([], [], color="gray", linestyle=style, linewidth=1.8, label=f"$v/v_{{dom}}$ = {v / V_DOM:g}")
                for v, style in SHARE_V.items()]
    ax_c.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper left")

    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig5_community_comparison")

    # Numbers behind the figure, for the caption, the report and the cross-check.
    for behavior, table in gaps.items():
        print(f"\n{behavior}: random pure Nash minus comparison (rl row: RL minus random pure Nash), "
              f"mean [95% world interval]")
        for i, v in enumerate(V_VALUES):
            cells = ", ".join(f"{c} {table[c][0][i]:+.1f} [{table[c][1][i]:+.1f}, {table[c][2][i]:+.1f}]"
                              for c in COMPARISONS + PRINTED_ONLY + ("rl",))
            print(f"  v/v_dom = {v / V_DOM:.2f}: {cells}")
    print("\nV3 Follower share, days 0 / 3 / 7 / 14, mean [world interval on day 14]")
    for v in V_VALUES:
        for policy in SHARE_POLICIES + ("rl",):
            mean, lower, upper = bands.get((policy, v)) or follower_band(v3_rows, v, policy)
            print(f"  v/v_dom = {v / V_DOM:.2f} {policy:14s} " + " ".join(f"{mean[d]:.3f}" for d in (0, 3, 7, 14))
                  + f"  [{lower[14]:.3f}, {upper[14]:.3f}]")

    print("""
Caption draft:
Figure 5. The 200-person community network. 8 communities of 25 people, 20 random worlds, 50 paired
runs per world, 14 days, 10 people infected on day 0, beta = 0.04, gamma = 0.2, L = 10, c = 0.05.
v is shown as a share of v_dom = 0.095, the contact value at which attending pays for everyone at the
initial prevalence 0.05. The pure Nash recommendation draws a fair-coin profile each day, repairs it
into a pure Nash equilibrium of that day's game and sends each person their action. Rotation follows
a fixed two-group schedule (whole or even split); people use the last-same-phase belief. (a) V1,
people follow only when it pays. (b) V3, Followers take their signal and Self-deciders use the
no-recommendation rule; everyone imitates a better-paid neighbor each day (Follower share 0.5 on day
0). Filled points are pure Nash minus each comparison in group payoff over 14 days; small hollow
diamonds are RL (the learned lottery over repaired profiles) minus pure Nash. Bars are 95% intervals
from resampling worlds (runs averaged within each world first). Rotation with a random split stays
within 22 of the even split at every v and is not drawn (numbers in Report 10). (c) V3, share of Followers on days 0 to 14 under
rotation even and pure Nash, at v / v_dom = 0 and 0.75; bands are 95% world intervals.
""")



if __name__ == "__main__":
    main()
