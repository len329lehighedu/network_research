"""Figure 1: where a recommendation can matter (the dominance threshold v_dom).

(a) Attendance gain c + k v - (L_day/gamma)(1 - pi)[1 - (1 - pi beta)^k] against the
    number k of attending neighbors, at the 10-person starting prevalence pi = 0.1,
    for several v. Below zero, staying home pays; above zero, attending pays.
(b) The threshold v_dom(pi) = beta (L_day/gamma) pi (1 - pi). For v >= v_dom the
    gain is >= c > 0 for every k (because 1 - (1 - pi beta)^k <= k pi beta), so
    attending is dominant and no recommendation that people may ignore can keep
    anyone home. The grid values of v and the starting prevalences are marked.

Uses attendance_gain from game/contact_value_payoff.py (the payoff every
experiment uses); no saved data needed.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import BETA, C, GAMMA, L_DAY, save
from contact_value_payoff import attendance_gain


def v_dom(pi):
    """Contact value above which attending pays for every number of attending neighbors."""
    return BETA * (L_DAY / GAMMA) * pi * (1 - pi)


def check_threshold():
    """At v = v_dom the gain is >= c for every k, and just below it some k makes it negative."""
    k = np.arange(0, 2001)
    for pi in (0.05, 0.1, 0.3):
        at = attendance_gain(k, pi, BETA, L_DAY, GAMMA, C, v_dom(pi))
        below = attendance_gain(k, pi, BETA, L_DAY, GAMMA, C, 0.9 * v_dom(pi))
        assert at.min() >= C - 1e-12, (pi, at.min())
        assert below.min() < 0, (pi, below.min())


def main():
    check_threshold()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 3.8))

    # (a) gain against k at the 10-person start.
    pi = 0.1
    k = np.arange(0, 21)
    values = (0.0, 0.10, 0.14, v_dom(pi), 0.28)
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(values)))
    for v, color in zip(values, colors):
        name = f"v = {v:.2f}" + (" = v_dom" if np.isclose(v, v_dom(pi)) else "")
        style = "--" if np.isclose(v, v_dom(pi)) else "-"
        ax_a.plot(k, attendance_gain(k, pi, BETA, L_DAY, GAMMA, C, v), style, marker="o",
                  markersize=3, color=color, label=name)
    ax_a.axhline(0, color="black", linewidth=0.8)
    ax_a.set_xticks(range(0, 21, 4))
    ax_a.set_xlabel("Attending neighbors k")
    ax_a.set_ylabel("Gain from attending vs home")
    ax_a.set_title(f"(a) Attendance gain at prevalence π = {pi}")
    ax_a.legend(frameon=False, fontsize=8)

    # (b) v_dom against prevalence.
    grid = np.linspace(0, 0.5, 201)
    ax_b.plot(grid, v_dom(grid), color="black", linewidth=2, label="v_dom = β(L/γ)π(1−π)")
    ax_b.fill_between(grid, 0, v_dom(grid), color="#1763a6", alpha=0.12,
                      label="Conflict possible (v < v_dom)")
    for v in (0.14, 0.28):
        ax_b.axhline(v, color="#d47b1f", linewidth=1, linestyle=":")
        ax_b.text(0.505, v, f"v = {v}", va="center", fontsize=8, color="#d47b1f")
    # 200-person mean prevalence at v = 0.14: 181.81 infected person-days over
    # 200 people x 14 days (summarize_rl_community.py, no recommendation).
    # Labels sit in the empty lower-right area (data coordinates) and point back.
    starts = ((0.1, "10 people, start", (0.24, 0.20)),
              (181.81 / (200 * 14), "200 people, mean at v = 0.14", (0.24, 0.095)),
              (0.05, "200 people, start", (0.24, 0.02)))
    for pi_mark, name, position in starts:
        ax_b.plot(pi_mark, v_dom(pi_mark), "o", color="#1763a6")
        ax_b.annotate(f"{name}: π = {pi_mark:.3f}, v_dom = {v_dom(pi_mark):.3f}",
                      (pi_mark, v_dom(pi_mark)), xytext=position, textcoords="data", fontsize=7,
                      bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"),
                      arrowprops=dict(arrowstyle="-", color="grey", linewidth=0.6))
    ax_b.set_xlim(0, 0.5)
    ax_b.set_ylim(0, 0.55)
    ax_b.set_xlabel("Prevalence π")
    ax_b.set_ylabel("Contact value v")
    ax_b.set_title("(b) Dominance threshold")
    ax_b.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    save(fig, "round07/fig1_dominance_threshold")


if __name__ == "__main__":
    main()
