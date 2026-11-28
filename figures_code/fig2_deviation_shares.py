"""Main Figure 2 (Wayne, Round 10 version): deviation shares against v/v_dom, beta = 0.04, 14 days.

Wayne (Round 10): Figure 2 used beta = 0.085, 84 days and v/v*, while every other
figure uses beta = 0.04, 14 days and v/v_dom; use one setup throughout. This
version keeps the Report 5 analysis (section "Deviations from zero contact value
to welfare break-even") and changes only the setting:
  source: the saved 200-person archive network_sis/data/beta0040_20w50r.npz
          (beta = 0.04, gamma = 0.2, the same 20 worlds as Figures 5 and 6,
          50 runs per world, 10 people infected on day 0), first 14 days of
          each saved 84-day path. The SIS is Markov, so the first 14 days of an
          84-day run are a 14-day run.
  x-axis: v / v_dom with v_dom = 0.095 (Figure 5), from 0 to 1.
Rotation is obeyed in the archive, with daily switching. Attendance schedules
and SIS paths are fixed as v changes, so each person-day has a contact-value
threshold and the deviation share at any v is a count against that threshold
(collect_all_world_thresholds, L_day = 10, c = 0.05).
  (a) home days with at least one attending neighbor: share for whom attending pays;
  (b) attendance days: share for whom staying home pays.
Home days with no attending neighbor always prefer attending (c > 0) and are
left out of (a); their share is printed for the caption.
Wayne's figure rules: only axis labels, tick labels, legends and panel letters in
the figure; everything else goes in the caption.

Check before drawing: in world 0, the threshold counts at v / v_dom = 0, 0.5 and
1 must equal a direct recount with evaluate_one_day, which compares the sign of
each person's attendance gain instead of a threshold.
    PYTHONPATH=.:network_sis .venv/bin/python figures_code/fig2_deviation_shares.py
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, ROOT, save
from network_sis.community_obedience import collect_all_world_thresholds, evaluate_one_day
from network_sis.network_communities import build_community_world

ARCHIVE = ROOT / "network_sis/data/beta0040_20w50r.npz"
DAYS = 14                       # the main setting (Figures 3-6)
V_DOM = 0.095                   # v_dom at the initial prevalence 0.05 (Figure 5)
SWITCH_DAYS = 1
L_DAY_SIM, C_SIM = 10.0, 0.05   # the Report 5 values (same as common.L_DAY, common.C)
SPLITS = (("whole", "Whole", "-", COLORS["rotation_whole"]),
          ("even", "Even", "--", COLORS["rotation_even"]))

def shares(thresholds, v):
    """(home k>0 share, attend share) with a profitable deviation at contact value v.

    Same strict inequalities as deviation_counts_from_thresholds: a home slot with
    k > 0 deviates when v > its threshold, an attending slot when v < its threshold.
    """
    home, attend, _home_zero, attend_zero = thresholds
    home_share = np.count_nonzero(v > home) / len(home)
    attend_share = np.count_nonzero(v < attend) / (len(attend) + attend_zero)
    return home_share, attend_share


def first_days(data):
    """The archive with every path cut to days 0..DAYS (DAYS decision days), as a plain dict."""
    out = {key: data[key] for key in data.files}
    for key in data.files:
        if key.startswith("paths_"):
            out[key] = data[key][..., :DAYS + 1]
    return out


def direct_recount(data, split, v, world_index=0):
    """(home k>0 deviators, home k>0 days, attend deviators, attend days) in one world, by gain sign."""
    sequence = np.random.SeedSequence(2026).spawn(int(data["number_worlds"]))[world_index]
    graph, _, _, groups, _, _ = build_community_world(sequence)
    runs = int(data["runs_per_world"])
    home_dev = home_days = attend_dev = attend_days = 0
    for rep, path in enumerate(data[f"paths_{split}_rotating_{SWITCH_DAYS}"][world_index]):
        start_day = (world_index * runs + rep) % 14   # the archive's staggered start
        for day in range(len(path) - 1):
            _pi, present, counts, _g, home, attend = evaluate_one_day(
                graph, groups[split], path, day, start_day, SWITCH_DAYS,
                float(data["beta"]), L_DAY_SIM, float(data["gamma"]), C_SIM, v)
            home_dev += int(np.count_nonzero(home & (counts > 0)))
            home_days += int(np.count_nonzero((~present) & (counts > 0)))
            attend_dev += int(np.count_nonzero(attend))
            attend_days += int(np.count_nonzero(present))
    return home_dev, home_days, attend_dev, attend_days


def main():
    fractions = np.linspace(0, 1, 101)
    curves, home_zero_share = {}, {}
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        data = first_days(archive)
    one_world = {**data, "number_worlds": data["number_worlds"]}
    for split, *_ in SPLITS:
        thresholds = collect_all_world_thresholds(data, split, SWITCH_DAYS, L_day=L_DAY_SIM, c=C_SIM)
        curves[split] = np.array([shares(thresholds, f * V_DOM) for f in fractions])
        home_zero_share[split] = thresholds[2] / (len(thresholds[0]) + thresholds[2])
        # Independent recount in world 0 (sign of the gain, no thresholds).
        from network_sis.community_obedience import collect_saved_world_thresholds
        world0 = collect_saved_world_thresholds(one_world, 0, split, SWITCH_DAYS, L_day=L_DAY_SIM, c=C_SIM)
        for f in (0.0, 0.5, 1.0):
            v = f * V_DOM
            home_dev, home_days, attend_dev, attend_days = direct_recount(data, split, v)
            assert home_days == len(world0[0]), (split, home_days, len(world0[0]))
            assert attend_days == len(world0[1]) + world0[3], (split, attend_days)
            assert home_dev == np.count_nonzero(v > world0[0]), (split, f, home_dev)
            assert attend_dev == np.count_nonzero(v < world0[1]), (split, f, attend_dev)
    print("World 0: threshold counts equal the direct recount at v/v_dom = 0, 0.5, 1 for whole and even.")

    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True, sharey=True)
    for column, ax in enumerate(axes):
        for split, name, style, color in SPLITS:
            ax.plot(fractions, curves[split][:, column], style, color=color, linewidth=2, label=name)
        ax.set_xticks((0, 0.25, 0.5, 0.75, 1))
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Share with a profitable deviation")
        ax.tick_params(labelbottom=True)
    axes[-1].set_xlabel(r"$v / v_{dom}$")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig2_deviation_shares")

    for split, *_ in SPLITS:
        cells = ", ".join(f"{f:g}: ({curves[split][round(f * 100), 0]:.3f}, {curves[split][round(f * 100), 1]:.3f})"
                          for f in (0, 0.25, 0.5, 0.75, 1))
        print(f"{split}: home days with no attending neighbor {home_zero_share[split]:.3f}; "
              f"v/v_dom -> ((a) home k>0, (b) attend) {cells}")


if __name__ == "__main__":
    main()
