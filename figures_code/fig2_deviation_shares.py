"""Main Figure 2 (Wayne, 2026-11-23): deviation shares against v/v* for the whole and even splits.

This is the Report 5 analysis (section "Deviations from zero contact value to
welfare break-even") drawn on a fine grid of v instead of five sampled points.
Source: the saved 200-person community archive network_sis/data/beta0085_20w50r.npz
(beta = 0.085, gamma = 0.2, 20 worlds x 50 runs, 84 days), daily switching.
Attendance schedules and SIS trajectories are fixed as v changes, so each
person-day has a contact-value threshold and the deviation share at any v is a
count against that threshold (collect_all_world_thresholds, L_day = 10, c = 0.05).
v* = 0.456395 is the welfare break-even of whole versus even (welfare_break_even_v):
below v*, even has the higher welfare; above it, whole does.
  (a) home days with at least one attending neighbor: share for whom attending pays;
  (b) attendance days: share for whom staying home pays.
Home days with no attending neighbor always prefer attending (c > 0) and are
left out of (a); their share is given in the caption.
Wayne's figure rules: only axis labels, tick labels, legends and panel letters in
the figure; everything else goes in the caption.

The five sampled points are checked against the Report 5 table (saved numbers,
not recomputed here) before the figure is drawn. Run from the repository root:
    PYTHONPATH=.:network_sis .venv/bin/python figures_code/fig2_deviation_shares.py
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, ROOT, save
from network_sis.community_obedience import collect_all_world_thresholds, welfare_break_even_v

ARCHIVE = ROOT / "network_sis/data/beta0085_20w50r.npz"
SWITCH_DAYS = 1
L_DAY_SIM, C_SIM = 10.0, 0.05   # the Report 5 values (same as common.L_DAY, common.C)
SPLITS = (("whole", "Whole", "-", COLORS["rotation_whole"]),
          ("even", "Even", "--", COLORS["rotation_even"]))

# Report 5, "Daily switching: whole versus even": v/v* -> (Home k>0, Attend).
REPORT5 = {
    "whole": {0: (0.097, 0.920), 0.25: (0.244, 0.816), 0.5: (0.501, 0.573), 0.75: (0.711, 0.327), 1: (0.853, 0.162)},
    "even": {0: (0.623, 0.369), 0.25: (0.880, 0.116), 0.5: (0.991, 0.008), 0.75: (1.000, 0.000), 1: (1.000, 0.000)},
}


def shares(thresholds, v):
    """(home k>0 share, attend share) with a profitable deviation at contact value v.

    Same strict inequalities as deviation_counts_from_thresholds: a home slot with
    k > 0 deviates when v > its threshold, an attending slot when v < its threshold.
    """
    home, attend, _home_zero, attend_zero = thresholds
    home_share = np.count_nonzero(v > home) / len(home)
    attend_share = np.count_nonzero(v < attend) / (len(attend) + attend_zero)
    return home_share, attend_share


def main():
    fractions = np.linspace(0, 1, 101)
    curves, home_zero_share = {}, {}
    with np.load(ARCHIVE, allow_pickle=False) as data:
        v_star = welfare_break_even_v(data, "whole", "even", SWITCH_DAYS, L_day=L_DAY_SIM)
        for split, *_ in SPLITS:
            thresholds = collect_all_world_thresholds(data, split, SWITCH_DAYS, L_day=L_DAY_SIM, c=C_SIM)
            curves[split] = np.array([shares(thresholds, f * v_star) for f in fractions])
            home_zero_share[split] = thresholds[2] / (len(thresholds[0]) + thresholds[2])
            for f, expected in REPORT5[split].items():
                got = np.round(shares(thresholds, f * v_star), 3)
                assert np.allclose(got, expected, atol=1e-9), (split, f, got, expected)
    print(f"v* = {v_star:.6f}; Report 5 points reproduced for whole and even.")

    # One panel per row, so each panel is printed large (Le Minh, Round 9).
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True, sharey=True)
    for column, ax in enumerate(axes):
        for split, name, style, color in SPLITS:
            ax.plot(fractions, curves[split][:, column], style, color=color, linewidth=2, label=name)
        ax.set_xticks((0, 0.25, 0.5, 0.75, 1))
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Share with a profitable deviation")
        ax.tick_params(labelbottom=True)
    axes[-1].set_xlabel(r"$v / v^*$")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "outline/fig2_deviation_shares")

    for split, *_ in SPLITS:
        print(f"{split}: home days with no attending neighbor {home_zero_share[split]:.3f}; "
              f"(a) {curves[split][0, 0]:.3f} -> {curves[split][-1, 0]:.3f}, "
              f"(b) {curves[split][0, 1]:.3f} -> {curves[split][-1, 1]:.3f}")


if __name__ == "__main__":
    main()
