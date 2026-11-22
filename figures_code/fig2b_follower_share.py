"""Figure 2b: under imitation, CE keeps its followers and rotation loses them (10 people).

V3 follower share on every day 0..14, daily CE vs fixed rotation, mean over 2000
runs and both start nodes. Read from the willingness_path column of
game/data/multiday_v3_v{000,014,028}_r2000_daily.csv (same runs as the _r2000
files, rerun with the daily path saved; checked identical on every other column).
Under V3 a person's "willingness" is 1 for a follower and 0 for a self-decider, so
its mean is the follower share.
"""

import csv

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, GAME_DATA, save

V_VALUES = (0.0, 0.14, 0.28)
DAILY_FILES = [GAME_DATA / f"multiday_v3_v{tag}_r2000_daily.csv" for tag in ("000", "014", "028")]


def follower_shares():
    """{(policy, v): mean follower share on days 0..14} under V3."""
    sums, counts = {}, {}
    for path in DAILY_FILES:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["policy"] not in ("daily_ce", "fixed_rotation"):
                    continue
                key = (row["policy"], float(row["v"]))
                path_values = np.array([float(x) for x in row["willingness_path"].split(";")])
                sums[key] = sums.get(key, 0) + path_values
                counts[key] = counts.get(key, 0) + 1
    return {key: sums[key] / counts[key] for key in sums}


def main():
    shares = follower_shares()
    fig, ax = plt.subplots(figsize=(6, 4))
    for v, style in zip(V_VALUES, ("-", "--", ":")):
        for policy, name in (("daily_ce", "CE"), ("fixed_rotation", "Rotation")):
            color = COLORS["daily_ce"] if policy == "daily_ce" else COLORS["rotation"]
            values = shares[policy, v]
            ax.plot(range(len(values)), values, style, marker="o", markersize=3, color=color,
                    label=f"{name}, v = {v:g}")
    ax.set_xticks(range(0, 15, 2))
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("Day")
    ax.set_ylabel("Share of followers")
    ax.set_title("V3: share who keep following (start 0.5); 10 people, 2000 runs", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    fig.tight_layout()
    save(fig, "fig2b_follower_share")

    for v in V_VALUES:
        print(f"v={v:g} day 14: CE {shares['daily_ce', v][-1]:.3f}, rotation {shares['fixed_rotation', v][-1]:.3f}")


if __name__ == "__main__":
    main()
