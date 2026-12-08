"""Round 12, step 4, figure (b): when the step 3 PPO rotates, by own cases O and neighbor cases N.

Wayne asked (Round 12, request 4b) for the policy map with neighbor cases on an
axis. The PPO reads four numbers per community and day (D9): own cases O,
yesterday's follow rate, neighbor cases N (a multiple of 1/25, D5) and the
2-day trend T. The map is the slice at follow 0.7 and T = 0 (T = 0 on 83-88% of
community-days): the shade is the picked network's P(rotate) at each (N, O),
N on a 1/25 grid from 0 to 4, O from 0 to 6 (98.8-100% of the eval
community-days fall in this window; the log prints the share per panel).

Lines (all on the same grid, decisions computed by the repo rule class
CommunityRotationRule, not re-implemented here):
    green solid      the PPO's P = 0.5 boundary (its greedy play; two of the four
                     picked networks are evaluated in sampled play, the title says which);
    purple dashed    the best E1 rule, rotate iff O >= m or N >= n* (neighbor cases LOWER the bar);
    pink dash-dot    the best E3 rule, rotate iff O >= m + c * N (neighbor cases RAISE the bar).
Both rules are this cell's picks on validation, recomputed here. In setting II
at 0.75 v_dom, lambda 0.1 the E1/E2 family pick of figure (a) is E2 m2, which at
T = 0 is the m2 rule; the map draws the best E1 member so the two directions can
be compared.

Rare states are hatched, as in Round 11's map: an (O, 0.25-wide N bin) cell met
on fewer than RARE = 0.1% of the eval community-days (fewer than 960 of 960,000)
is barely trained, so the network's shade there says little. The counts come
from community_ppo_visits.py, which replayed the picked network on the 1000 eval
runs and reproduced every saved rotating_path.

Panels, stacked: (a) setting I and (b) setting II at 0.75 v_dom, (c) setting I
and (d) setting II at 0.50 v_dom, all at lambda = 0.1, eps = 0.01.

Reads only saved data:
    rl_community/ppo_step3_sig/community_ppo_visits_<cell>_ent0b60sig[_p050_lag2]_d120.csv
    rl_community/ppo_step3_sig/<chosen run>.npz and the eval file that names it
    the validation rows of fig_round12_summary.load_setting (for the rule picks).
Also prints, per panel, the share of community-days on which the PPO's actual
eval decisions differ from each rule's, over all states (not only the window).

Round 13 (the professor's request): inside the figure only axis labels, tick
labels, legends and panel letters. The two lines above each panel (setting, v,
lambda, PPO seed and play, rule picks) moved to the caption
(figures/round13/README.md); the log prints them per panel as 'caption:'. The
figure as sent in Round 12 is figures/round12/fig_round12_policy_map.png (code
at git 2010043); this script now writes figures/round13/fig_policy_map.png.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round12_policy_map.py | tee figures/round13/fig_policy_map_log.txt
"""

import csv
import re

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import reinforcement_learning.community_ppo as cp
from common import save
from fig_round12_summary import DAYS, E3_RULES, FAMILIES, PPO_DIR, SETTINGS, cell_tag, load_setting
from reinforcement_learning.rl_recommender import CommunityRotationRule
from reinforcement_learning.summarize_community_rules import M_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules, pick_best, run_mean

PANELS = [("I", (0.07125, 0.1, 0.01)), ("II", (0.07125, 0.1, 0.01)),
          ("I", (0.0475, 0.1, 0.01)), ("II", (0.0475, 0.1, 0.01))]
# The picks as read on validation earlier in the session (synthesis master table
# and the D10 / D10-I readings); the script recomputes them and stops if they differ.
EXPECTED_PICKS = {("I", 0.07125): ("rule_e1_m2_n2.64", "rule_e3_m0.5_c1.25"),
                  ("II", 0.07125): ("rule_e1_m2_n2.20", "rule_e3_m1_c0.50"),
                  ("I", 0.0475): ("rule_e1_m1_n2.20", "rule_e3_m0.5_c0.50"),
                  ("II", 0.0475): ("rule_e1_m1_n1.56", "rule_e3_m0.5_c0.50")}
COMMUNITY_SIZE = 25           # N = neighbor_k / 25 (D5)
K_MAX, O_MAX = 100, 6         # window: N 0..4, O 0..6
FOLLOW, TREND = 0.7, 0.0
BIN = 0.25                    # N width of a rare-state cell
LAST_BIN = 15                 # N = 4 exactly (k = 100) joins the bin 3.75-4, so no 1/25-wide sliver bin
RARE = 0.001                  # share of community-days, as in Round 11's map
N_COMMUNITIES = 8
# Shade: one neutral hue, light (P = 0) to dark (P = 1), so the three colored
# boundaries stay apart from it; it stops at a mid-dark gray so lines and
# hatching remain visible on the darkest cells.
SHADE = LinearSegmentedColormap.from_list("p_rotate", ["#f7f7f7", "#4d4d4d"])
LINES = {"ppo": {"color": FAMILIES["PPO"]["color"], "linestyle": "-", "linewidth": 2.0},
         "e1": {"color": FAMILIES["best E1/E2"]["color"], "linestyle": (0, (4, 2)), "linewidth": 2.0},
         "e3": {"color": FAMILIES["E3"]["color"], "linestyle": (0, (5, 2, 1.5, 2)), "linewidth": 2.0}}
HALO = [pe.withStroke(linewidth=4, foreground="white")]


def grid():
    """O (rows) and N (columns) of the map, and N as the simulation passes it (rounded to 9 decimals)."""
    k = np.arange(K_MAX + 1)
    o = np.arange(O_MAX + 1)
    return o, k, np.round(k / COMMUNITY_SIZE, 9)


def ppo_probability(params):
    """(O_MAX + 1, K_MAX + 1): the network's P(rotate) at every (O, N), follow FOLLOW, trend TREND."""
    o, k, n = grid()
    oo, nn = np.meshgrid(o, n, indexing="ij")
    x = cp.signal_policy_inputs(oo.ravel(), np.full(oo.size, FOLLOW), nn.ravel(), np.full(oo.size, TREND))
    logits, _ = cp.mlp_forward(params, x)
    return (1 / (1 + np.exp(-logits))).reshape(oo.shape)


def rule_decisions(name, o, n):
    """Bool array of the rule's decision at every (o, n) pair (same shapes), from CommunityRotationRule itself."""
    m = re.fullmatch(r"rule_e1_m(\d+)_n([\d.]+)", name)
    if m:
        rule = CommunityRotationRule("own_or_neighbor", (int(m.group(1)), float(m.group(2))))
    elif (m := re.fullmatch(r"rule_e3_m([\d.]+)_c([\d.]+)", name)):
        rule = CommunityRotationRule("own_raised", (float(m.group(1)), float(m.group(2))))
    elif (m := re.fullmatch(r"rule_cases_m(\d+)", name)):
        rule = CommunityRotationRule("min_cases", int(m.group(1)))
    else:
        raise ValueError(name)
    o, n = np.asarray(o), np.asarray(n, dtype=float)
    return rule(0, o.ravel(), np.full(o.size, FOLLOW), neighbor=n.ravel(), trend=np.zeros(o.size)).reshape(o.shape)


def boundary_segments(decide):
    """Line segments ((x0, y0), (x1, y1)) along the cell edges where a (O, k) bool grid changes value.

    Cell (o, k) spans N in [(k - 0.5) / 25, (k + 0.5) / 25] and O in [o - 0.5, o + 0.5].
    Neighbouring edges on one line are merged, so a dashed line is not cut at every cell.
    """
    rows, cols = decide.shape
    x = lambda k: (k - 0.5) / COMMUNITY_SIZE
    segments = []
    for o in range(rows - 1):                       # horizontal edges between row o and o + 1
        change = decide[o] != decide[o + 1]
        k = 0
        while k < cols:
            if change[k]:
                start = k
                while k < cols and change[k]:
                    k += 1
                segments.append(((x(start), o + 0.5), (x(k), o + 0.5)))
            k += 1
    for k in range(cols - 1):                       # vertical edges between column k and k + 1
        change = decide[:, k] != decide[:, k + 1]
        o = 0
        while o < rows:
            if change[o]:
                start = o
                while o < rows and change[o]:
                    o += 1
                segments.append(((x(k + 1), start - 0.5), (x(k + 1), o - 0.5)))
            o += 1
    return segments


def read_visits(setting, cell):
    """The visits table of one panel, checked against its eval file; returns (table, eval rows)."""
    tag = SETTINGS[setting]["ppo_tag"]
    table = pd.read_csv(PPO_DIR / f"community_ppo_visits_{cell_tag(cell)}_{tag}_d{DAYS}.csv")
    rows = list(csv.DictReader(open(PPO_DIR / f"community_ppo_eval_{cell_tag(cell)}_{tag}_d{DAYS}.csv")))
    problems = []
    if {(r["chosen_run"], r["chosen_mode"]) for r in rows} != {(table.chosen_run.iloc[0], table.chosen_mode.iloc[0])}:
        problems.append("chosen run / mode differs from the eval file")
    if table.runs.iloc[0] != len(rows) or table.visits.sum() != len(rows) * DAYS * N_COMMUNITIES:
        problems.append(f"{table.visits.sum()} community-days, expected {len(rows)} x {DAYS} x {N_COMMUNITIES}")
    share = table.rotations.sum() / table.visits.sum()
    eval_share = np.mean([float(r["rotating_share"]) for r in rows])
    if abs(share - eval_share) > 1e-9:
        problems.append(f"rotating share {share:.6f} vs eval rows {eval_share:.6f}")
    if problems:
        raise SystemExit(f"setting {setting} {cell_tag(cell)}: " + "; ".join(problems))
    return table, rows


def rare_cells(table):
    """[(o, k_first, k_last, share)]: the (O, 0.25 N bin) cells of the window, with their share of community-days."""
    total = table.visits.sum()
    inside = table[(table.own <= O_MAX) & (table.neighbor_k <= K_MAX)]
    # Integer arithmetic for bin = floor(N / 0.25) = floor(4 k / 25), so no float edge decides a bin.
    bins = np.minimum((4 * inside.neighbor_k) // COMMUNITY_SIZE, LAST_BIN)
    counts = inside.groupby([inside.own, bins]).visits.sum()
    cells = []
    for o in range(O_MAX + 1):
        for b in range(LAST_BIN + 1):
            ks = [k for k in range(K_MAX + 1) if min((4 * k) // COMMUNITY_SIZE, LAST_BIN) == b]
            if ks:
                cells.append((o, ks[0], ks[-1], counts.get((o, b), 0) / total))
    return cells


def disagreement(table, name):
    """Share of all eval community-days on which the PPO's actual decision differs from the rule's."""
    rule = rule_decisions(name, table.own.to_numpy(), np.round(table.neighbor_k.to_numpy() / COMMUNITY_SIZE, 9))
    differ = np.where(rule, table.visits - table.rotations, table.rotations)
    return differ.sum() / table.visits.sum()


def check_against_saved_maps(params, prob):
    """The grid's greedy decision at the saved map points (cp.greedy_map, follow column 0.7) must agree."""
    o_index = {o: i for i, o in enumerate(cp.MAP_CASES)}
    f_col = cp.MAP_FOLLOW.index(FOLLOW)
    checked = 0
    for n in cp.MAP_NEIGHBOR:
        saved = cp.greedy_map(params, neighbor=n)[:, f_col]
        k = round(n * COMMUNITY_SIZE)
        for o, i in o_index.items():
            if o <= O_MAX and saved[i] != (prob[o, k] > 0.5):
                raise SystemExit(f"greedy map differs at O {o}, N {n}")
            checked += o <= O_MAX
    return checked


def draw_panel(ax, prob, table, picks, letter):
    """Shade = P(rotate); hatching = rare cells; the PPO, E1 and E3 boundaries; returns the image for a colorbar.

    The only text is the ticks, the axis label and the panel letter (the
    professor's rule, Round 13); which cell, network and picks go in the caption.
    """
    o, k, n = grid()
    extent = (-0.5 / COMMUNITY_SIZE, (K_MAX + 0.5) / COMMUNITY_SIZE, -0.5, O_MAX + 0.5)
    image = ax.imshow(prob, origin="lower", aspect="auto", extent=extent, cmap=SHADE, vmin=0, vmax=1,
                      interpolation="nearest")
    for o_row, k0, k1, share in rare_cells(table):
        if share < RARE:
            # Hatch only (the shade stays the network's true P): white on dark cells, gray on light ones.
            dark = prob[o_row, k0:k1 + 1].mean() > 0.5
            ax.add_patch(Rectangle(((k0 - 0.5) / COMMUNITY_SIZE, o_row - 0.5), (k1 - k0 + 1) / COMMUNITY_SIZE, 1,
                                   facecolor="none", edgecolor="#ffffff" if dark else "#777777", hatch="////",
                                   linewidth=0))
    oo, nn = np.meshgrid(o, n, indexing="ij")
    layers = [("ppo", prob > 0.5), ("e1", rule_decisions(picks[0], oo, nn)), ("e3", rule_decisions(picks[1], oo, nn))]
    for key, decide in layers:
        for (x0, y0), (x1, y1) in boundary_segments(decide):
            ax.plot([x0, x1], [y0, y1], solid_capstyle="butt", path_effects=HALO, **LINES[key], zorder=3)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_yticks(range(O_MAX + 1))
    ax.set_xticks(np.arange(0, 4.01, 0.5))
    ax.grid(False)
    ax.set_ylabel("Own cases O")
    ax.text(-0.1, 1.01, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left", fontsize=12)
    return image


def pretty(name):
    m = re.fullmatch(r"rule_e1_m(\d+)_n([\d.]+)", name)
    if m:
        return f"E1 m {m.group(1)}, n* {m.group(2)}"
    m = re.fullmatch(r"rule_e3_m([\d.]+)_c([\d.]+)", name)
    return f"E3 m {m.group(1)}, c {float(m.group(2)):g}"


def main():
    loaded = {}
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(7.0, 13.0), sharex=True)
    for ax, letter, (setting, cell) in zip(axes, "abcd", PANELS):
        if setting not in loaded:
            loaded[setting] = load_setting(setting)[0]          # validation rows only
        val = loaded[setting][cell]
        key = SIGNAL_SETTINGS[setting][1]
        scores = {p: run_mean(val, p) for p in e1_rules(key) + E3_RULES + M_RULES}
        picks = (pick_best(scores, e1_rules(key)), pick_best(scores, E3_RULES))
        best_m = pick_best(scores, M_RULES)
        if picks != EXPECTED_PICKS[setting, cell[0]]:
            raise SystemExit(f"setting {setting} {cell_tag(cell)}: picks {picks}, expected {EXPECTED_PICKS[setting, cell[0]]}")
        table, rows = read_visits(setting, cell)
        chosen_run, mode = table.chosen_run.iloc[0], table.chosen_mode.iloc[0]
        params, _ = cp.load_networks(PPO_DIR / f"{chosen_run}.npz")
        prob = ppo_probability(params)
        checked = check_against_saved_maps(params, prob)
        caption = (f"({letter}) Setting {setting}, v = {cell[0] / V_DOM:.2f} v_dom, λ = {cell[1]:g}: "
                   f"PPO {chosen_run.rsplit('_', 1)[1].replace('seed', 'seed ')}, "
                   f"{'sampled' if mode == 'sample' else mode} play; best {pretty(picks[0])}; best {pretty(picks[1])}")
        image = draw_panel(ax, prob, table, picks, letter)

        total = table.visits.sum()
        inside = table[(table.own <= O_MAX) & (table.neighbor_k <= K_MAX)].visits.sum() / total
        cells = rare_cells(table)
        print(f"\n({letter}) setting {setting}, v / v_dom {cell[0] / V_DOM:.2f}, lambda {cell[1]:g}: {chosen_run} "
              f"({mode}); picks on validation {picks[0]}, {picks[1]}, best m {best_m} (= expected); "
              f"{table.runs.iloc[0]} eval runs, {total} community-days, rotating share = eval rows; "
              f"greedy grid = saved greedy_map at {checked} points")
        print(f"  caption: {caption}")
        print(f"  window O 0-{O_MAX}, N 0-{K_MAX / COMMUNITY_SIZE:g} holds {100 * inside:.2f}% of community-days; "
              f"rare cells (< {100 * RARE:g}%) hold {100 * sum(s for *_, s in cells if s < RARE):.3f}%")
        print("  share of community-days where the PPO's eval decision differs from: "
              + " | ".join(f"{name.removeprefix('rule_')} {100 * disagreement(table, name):.2f}%"
                           for name in dict.fromkeys(("rule_cases_m1", best_m) + picks)))
        print("  P(rotate) at follow 0.7, T 0 (rows O, columns N):  N = "
              + " ".join(f"{x:5.2f}" for x in np.arange(0, 4.01, 0.5)))
        for o in range(O_MAX, -1, -1):
            print(f"    O {o}: " + " ".join(f"{prob[o, round(x * COMMUNITY_SIZE)]:5.2f}" for x in np.arange(0, 4.01, 0.5)))
        print("  visit share % per (O, N bin of 0.25), columns N from 0:")
        for o in range(O_MAX, -1, -1):
            print(f"    O {o}: " + " ".join(f"{100 * s:6.2f}" for oo, *_, s in cells if oo == o))
    axes[-1].set_xlabel("Neighbor cases N")
    handles = [Line2D([], [], **LINES["ppo"], label="PPO boundary, P(rotate) = 0.5"),
               Line2D([], [], **LINES["e1"], label="Best E1: rotate iff O ≥ m or N ≥ n*"),
               Line2D([], [], **LINES["e3"], label="Best E3: rotate iff O ≥ m + c·N"),
               Patch(facecolor="white", edgecolor="#777777", hatch="////", linewidth=0,
                     label=f"Rare state (< {100 * RARE:g}% of community-days)")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout(rect=(0, 0, 0.88, 0.955), h_pad=3.0)
    # The colorbar gets its own axes right of the panels, so it never takes width from one panel only.
    top, bottom = axes[0].get_position().y1, axes[-1].get_position().y0
    bar = fig.colorbar(image, cax=fig.add_axes([0.9, bottom + 0.3 * (top - bottom), 0.02, 0.4 * (top - bottom)]))
    bar.set_label("PPO P(rotate)")
    save(fig, "round13/fig_policy_map")


if __name__ == "__main__":
    main()
