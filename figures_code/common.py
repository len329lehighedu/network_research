"""Shared paths, colors and small plotting helpers for the outline figures.

Every figure script reads saved data only (game/data, reinforcement_learning/data)
and never reruns a simulation. Run from the repository root, for example:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig1_dominance_threshold.py
Figures are written to figures/ as .png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
GAME_DATA = ROOT / "game/data"
RL_DATA = ROOT / "reinforcement_learning/data"
FIGURES = ROOT / "figures"

# The model parameters shared by every experiment in the outline.
BETA, GAMMA, L_DAY, C = 0.04, 0.2, 10.0, 0.05

# One color per policy, used in every figure so a policy always looks the same.
COLORS = {
    "daily_ce": "#1763a6",
    "rl": "#2a9d5c",
    "rotation": "#d47b1f",
    "rotation_whole": "#d47b1f",
    "rotation_random": "#b5651d",
    "rotation_even": "#8c4a12",
    "no_recommendation": "#3d3d3d",   # dark gray: stays apart from the pure Nash purple (dataviz validator)
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
})


def dot_ci(ax, x, mean, lower, upper, color, label=None, marker="o"):
    """One point estimate with its 95% interval drawn as a vertical bar."""
    ax.errorbar(x, mean, yerr=[[mean - lower], [upper - mean]], fmt=marker, color=color,
                ecolor=color, elinewidth=1.6, capsize=3, markersize=5, label=label)


def save(fig, name):
    """Write figures/<name>.png and close the figure (name may hold a folder, e.g. round13/fig_policy_map)."""
    (FIGURES / name).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{name}.png")
