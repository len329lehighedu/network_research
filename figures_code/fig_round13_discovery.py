"""Round 13, step 3: the discovery figure - PPO's policy map, the E3 boundary read from it, and E3's gain.

The professor asked (Round 13, request 3) for one figure that shows how E3 was
found: the PPO policy map, the E3 boundary drawn from it, and E3's gain over
the best earlier rule in each cell. Spec: DECISIONS D13-6, plus the three
choices Le Minh approved on 2026-12-07 (the other seeds' boundaries in (a); the
build order in the caption; ring results added to (b) only after step 2 is read).

Panels, stacked:
  (a) The map of the cell where PPO beat every earlier rule and E3 was read off:
      setting II (half of the cases detected, 2 days late), v = 0.75 v_dom,
      lambda = 0.1, eps = 0.01; slice at follow 0.7 and trend 0, as Round 12's
      figure (b), panel (b). Shade = the picked network's P(rotate); green solid =
      its P = 0.5 boundary; thin green dotted = the P = 0.5 boundaries of the
      other three seeds of the same cell (same training, other seeds), so the
      reader sees the rising bar is not one lucky network; pink dash-dot = the
      cell's E3 pick on validation (rotate iff O >= m + c N), decisions from the
      repo rule class; hatched = states met on < 0.1% of eval community-days.
  (b) E3 pick minus the best earlier rule, eval, world-paired 95% CI, in all 16
      cells: settings I (filled) and II (open) x v = 0.5 / 0.75 v_dom (top axis)
      x lambda (bottom axis). Best earlier rule = the validation pick over always,
      pure Nash, first T, m, E1 and E2 (the Round 12 'previous best'); E3 pick =
      the validation pick over the 15 E3 rules. Zero line = the best earlier rule.

Only axis labels, tick labels, legends and panel letters are inside the figure
(figures/README.md rule 1); the caption is in figures/round13/README.md, and the
log prints every plotted number.

Checks (any failure stops the script):
  - all rule, E3 and PPO rows complete and paired (fig_round12_summary.load_setting);
  - (a): the picked network and the E3 pick are those of Round 12's map
    (seed 2, sampled play; rule_e3_m1_c0.50); its greedy grid equals the saved
    greedy_map; its eval decisions differ from the E3 pick on 4.2% of
    community-days, as Report 12 states;
  - (b): at 0.75 v_dom the best earlier rule, the E3 pick and E3 - best earlier
    (mean and CI, rounded) equal Report 12's table 3c, typed in below from the
    report (an independent record, not recomputed here).

Reads only saved data (the same files as fig_round12_summary.py and
fig_round12_policy_map.py, plus the four seed networks of the map cell).

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round13_discovery.py | tee figures/round13/fig_discovery_log.txt
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import reinforcement_learning.community_ppo as cp
from common import save
from fig_round12_policy_map import (COMMUNITY_SIZE, HALO, K_MAX, LINES, O_MAX, RARE, SHADE, boundary_segments,
                                    check_against_saved_maps, disagreement, grid, ppo_probability, rare_cells,
                                    read_visits, rule_decisions)
from fig_round12_summary import E3_RULES, FAMILIES, PPO_DIR, REFERENCE, SETTINGS, cell_tag, load_setting, x_positions
from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, SIGNAL_SETTINGS, V_DOM, e1_rules,
                                                              paired, pick_best, run_mean)

MAP_SETTING, MAP_CELL = "II", (0.07125, 0.1, 0.01)
MAP_EXPECTED = {"chosen_run": "community_ppo_v07125_lam0100_eps010_ent0b60sig_p050_lag2_lr0.003_seed2",
                "mode": "sample", "e3": "rule_e3_m1_c0.50", "e3_disagree_pct": 4.2}
SEEDS = range(4)

# Report 12, table 3c (0.75 v_dom, eval): (best earlier rule, E3 pick, mean, low, high), typed from the report.
REPORT12_3C = {
    ("I", 0.0): ("rule_cases_m2", "rule_e3_m0.5_c0.75", 377, 141, 594),
    ("I", 0.025): ("rule_e1_m2_n2.64", "rule_e3_m0.5_c0.50", 343, 68, 611),
    ("I", 0.05): ("rule_e1_m1_n2.64", "rule_e3_m0.5_c1.50", 396, 146, 648),
    ("I", 0.1): ("rule_e1_m2_n2.64", "rule_e3_m0.5_c1.25", 31, -218, 293),
    ("II", 0.0): ("rule_cases_m1", "rule_e3_m0.5_c0.75", 298, 23, 566),
    ("II", 0.025): ("rule_e2_m2", "rule_e3_m0.5_c0.75", 388, 158, 631),
    ("II", 0.05): ("rule_cases_m2", "rule_e3_m0.5_c0.50", 299, 109, 479),
    ("II", 0.1): ("rule_cases_m2", "rule_e3_m1_c0.50", 178, 65, 293),
}

E3_COLOR = FAMILIES["E3"]["color"]
# Other seeds: the PPO green, thin and dotted, with a narrow white halo so it
# stays visible on the dark cells without competing with the picked network.
OTHER_SEEDS = {"color": FAMILIES["PPO"]["color"], "linestyle": (0, (1, 1.2)), "linewidth": 1.3}
THIN_HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
SERIES = {"I": {"marker": "o", "face": E3_COLOR, "label": "Setting I"},
          "II": {"marker": "o", "face": "white", "label": "Setting II"}}


def gains_per_cell(setting, val, ev):
    """{cell: (best earlier rule, E3 pick, mean, low, high, worlds ahead)}: E3 pick - best earlier rule on eval."""
    earlier = ALL_RULES + e1_rules(SIGNAL_SETTINGS[setting][1]) + E2_RULES
    out = {}
    for cell in sorted(ev):
        scores = {p: run_mean(val[cell], p) for p in earlier + E3_RULES}
        best_earlier, e3 = pick_best(scores, earlier), pick_best(scores, E3_RULES)
        mean, (low, high), ahead = paired(ev[cell], e3, best_earlier)
        out[cell] = (best_earlier, e3, mean, low, high, ahead)
    return out


def check_against_report(setting, gains):
    """The 0.75 v_dom cells must equal Report 12's table 3c (names exactly, numbers to the rounding)."""
    for cell, (best_earlier, e3, mean, low, high, _) in gains.items():
        expected = REPORT12_3C.get((setting, cell[1])) if abs(cell[0] / V_DOM - 0.75) < 1e-9 else None
        if expected is None:
            continue
        got = (best_earlier, e3, round(mean), round(low), round(high))
        if got != expected:
            raise SystemExit(f"setting {setting} {cell_tag(cell)}: {got}, Report 12 table 3c says {expected}")
    return sum(abs(c[0] / V_DOM - 0.75) < 1e-9 for c in gains)


def threshold_row(prob, n_values):
    """Smallest O with P(rotate) > 0.5 at each N (None if no O in 0..O_MAX rotates)."""
    rows = []
    for n in n_values:
        k = round(n * COMMUNITY_SIZE)
        over = [o for o in range(O_MAX + 1) if prob[o, k] > 0.5]
        rows.append(over[0] if over else None)
    return rows


def draw_map(ax, prob, others, table, e3):
    """Panel (a): shade, rare-state hatching, the other seeds' boundaries, the picked network's, the E3 pick's."""
    o, k, n = grid()
    extent = (-0.5 / COMMUNITY_SIZE, (K_MAX + 0.5) / COMMUNITY_SIZE, -0.5, O_MAX + 0.5)
    image = ax.imshow(prob, origin="lower", aspect="auto", extent=extent, cmap=SHADE, vmin=0, vmax=1,
                      interpolation="nearest")
    for o_row, k0, k1, share in rare_cells(table):
        if share < RARE:
            dark = prob[o_row, k0:k1 + 1].mean() > 0.5
            ax.add_patch(Rectangle(((k0 - 0.5) / COMMUNITY_SIZE, o_row - 0.5), (k1 - k0 + 1) / COMMUNITY_SIZE, 1,
                                   facecolor="none", edgecolor="#ffffff" if dark else "#777777", hatch="////",
                                   linewidth=0))
    oo, nn = np.meshgrid(o, n, indexing="ij")
    # Drawing order: other seeds under the picked network, E3 on top.
    for other in others:
        for (x0, y0), (x1, y1) in boundary_segments(other > 0.5):
            ax.plot([x0, x1], [y0, y1], solid_capstyle="butt", path_effects=THIN_HALO, **OTHER_SEEDS, zorder=3)
    for key, decide in (("ppo", prob > 0.5), ("e3", rule_decisions(e3, oo, nn))):
        for (x0, y0), (x1, y1) in boundary_segments(decide):
            ax.plot([x0, x1], [y0, y1], solid_capstyle="butt", path_effects=HALO, **LINES[key], zorder=4)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_yticks(range(O_MAX + 1))
    ax.set_xticks(np.arange(0, 4.01, 0.5))
    ax.grid(False)
    ax.set_xlabel("Neighbor cases N")
    ax.set_ylabel("Own cases O")
    ax.text(-0.1, 1.01, "a", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left", fontsize=12)
    return image


def draw_gains(ax, gains):
    """Panel (b): E3 pick - best earlier rule per cell, setting I filled and II open, v on a top tick axis."""
    cells = sorted(gains["I"])
    xs = x_positions(cells)
    ax.axhline(0, color=REFERENCE, linewidth=1, linestyle="--", zorder=1)
    for offset, setting in zip((-0.16, 0.16), ("I", "II")):
        style = SERIES[setting]
        for cell in cells:
            _, _, mean, low, high, _ = gains[setting][cell]
            x = xs[cell] + offset
            ax.plot([x, x], [low, high], color=E3_COLOR, linewidth=1.6, solid_capstyle="round", zorder=2)
            ax.plot(x, mean, marker=style["marker"], markersize=6.5, markerfacecolor=style["face"],
                    markeredgecolor=E3_COLOR, markeredgewidth=1.4, linestyle="none", zorder=3)
    ax.axvline(3.85, color="#bbbbbb", linewidth=0.8, zorder=0)
    ax.set_xticks([xs[c] for c in cells], [f"{c[1]:g}" for c in cells])
    ax.set_xlim(-0.6, max(xs.values()) + 0.6)
    ax.grid(axis="x", visible=False)
    vs = sorted({c[0] for c in cells})
    top = ax.secondary_xaxis("top")
    top.set_xticks([np.mean([xs[c] for c in cells if c[0] == v]) for v in vs], [f"{v / V_DOM:.2f}" for v in vs])
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)
    top.set_xlabel("$v\\,/\\,v_\\mathrm{dom}$")
    ax.set_xlabel("Outside introductions λ (expected outside cases per day)")
    ax.set_ylabel("E3 minus the best earlier rule\n(group payoff, 200 people, 120 days)")
    handles = [Line2D([], [], color=E3_COLOR, marker="o", markersize=6.5, markerfacecolor=SERIES[s]["face"],
                      markeredgecolor=E3_COLOR, markeredgewidth=1.4, linewidth=1.6, label=SERIES[s]["label"])
               for s in ("I", "II")]
    handles.append(Line2D([], [], color=REFERENCE, linewidth=1, linestyle="--", label="Best earlier rule (zero line)"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left")
    ax.text(-0.13, 1.0, "b", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left", fontsize=12)


def main():
    # ---- panel (b) numbers first: they need every setting's rows, and panel (a) reuses setting II's validation rows.
    gains, validation = {}, {}
    for setting in ("I", "II"):
        val, ev = load_setting(setting)
        validation[setting] = val
        gains[setting] = gains_per_cell(setting, val, ev)
        checked = check_against_report(setting, gains[setting])
        print(f"Setting {setting}: {checked} cells at 0.75 v_dom equal Report 12 table 3c (picks, mean, CI)")
    print("\n## (b) E3 pick - best earlier rule, eval, world-paired 95% CI, worlds ahead / 20\n")
    print("| setting | v/vdom | lam | best earlier rule | E3 pick | E3 - best earlier |")
    print("|---|---|---|---|---|---|")
    for setting in ("I", "II"):
        for cell, (best_earlier, e3, mean, low, high, ahead) in gains[setting].items():
            print(f"| {setting} | {cell[0] / V_DOM:.2f} | {cell[1]:g} | {best_earlier.removeprefix('rule_')} | "
                  f"{e3.removeprefix('rule_')} | {mean:+.0f} [{low:+.0f}, {high:+.0f}], {ahead}/20 |")
    for v in (0.5, 0.75):
        rows = [g for s in ("I", "II") for c, g in gains[s].items() if abs(c[0] / V_DOM - v) < 1e-9]
        above = sum(g[3] > 0 for g in rows)
        below = sum(g[4] < 0 for g in rows)
        print(f"v = {v} v_dom: CI above 0 in {above}/8, below 0 in {below}/8, covering 0 in {8 - above - below}/8; "
              f"means {min(g[2] for g in rows):+.0f} to {max(g[2] for g in rows):+.0f}")

    # ---- panel (a): the picked network of the map cell, and the other seeds.
    val = validation[MAP_SETTING][MAP_CELL]
    e3 = pick_best({p: run_mean(val, p) for p in E3_RULES}, E3_RULES)
    if e3 != gains[MAP_SETTING][MAP_CELL][1] or e3 != MAP_EXPECTED["e3"]:
        raise SystemExit(f"map cell E3 pick {e3}, expected {MAP_EXPECTED['e3']}")
    table, rows = read_visits(MAP_SETTING, MAP_CELL)
    chosen_run, mode = table.chosen_run.iloc[0], table.chosen_mode.iloc[0]
    if (chosen_run, mode) != (MAP_EXPECTED["chosen_run"], MAP_EXPECTED["mode"]):
        raise SystemExit(f"map cell picked network {chosen_run} ({mode}), expected {MAP_EXPECTED}")
    tag = SETTINGS[MAP_SETTING]["ppo_tag"]
    names = [f"community_ppo_{cell_tag(MAP_CELL)}_{tag}_lr0.003_seed{s}" for s in SEEDS]
    if chosen_run not in names:
        raise SystemExit(f"{chosen_run} is not one of the cell's seeds {names}")
    probs = {}
    for name in names:
        params, _ = cp.load_networks(PPO_DIR / f"{name}.npz")
        probs[name] = ppo_probability(params)
        if name == chosen_run:
            checked = check_against_saved_maps(params, probs[name])
    prob = probs[chosen_run]
    e3_disagree = 100 * disagreement(table, e3)
    if round(e3_disagree, 1) != MAP_EXPECTED["e3_disagree_pct"]:
        raise SystemExit(f"picked network differs from the E3 pick on {e3_disagree:.2f}%, Report 12 says 4.2%")
    print(f"\n## (a) setting {MAP_SETTING}, v / v_dom {MAP_CELL[0] / V_DOM:.2f}, lambda {MAP_CELL[1]:g}: "
          f"picked network {chosen_run} ({mode} play; greedy grid = saved greedy_map at {checked} points); "
          f"E3 pick {e3} (validation); the picked network's eval decisions differ from the E3 pick on "
          f"{e3_disagree:.2f}% of community-days (Report 12: 4.2%)")
    n_values = np.arange(0, 3.01, 0.5)
    print("  smallest O with P(rotate) > 0.5 at follow 0.7, trend 0;  N = " + " ".join(f"{n:4.1f}" for n in n_values))
    rising = 0
    for name in names:
        row = threshold_row(probs[name], n_values)
        known = [r for r in row if r is not None]
        up = all(b >= a for a, b in zip(known, known[1:])) and known[-1] > known[0]
        rising += up
        mark = " (picked)" if name == chosen_run else ""
        print(f"    seed {name[-1]}{mark}: " + " ".join(f"{'-' if r is None else r:>4}" for r in row)
              + f"   bar rises with N: {'yes' if up else 'no'}")
    o, _, n = grid()
    e3_row = threshold_row(rule_decisions(e3, *np.meshgrid(o, n, indexing="ij")).astype(float), n_values)
    print(f"    E3 pick {e3.removeprefix('rule_')}: " + " ".join(f"{'-' if r is None else r:>4}" for r in e3_row))
    print(f"  seeds whose bar rises with N: {rising}/{len(names)}")

    # ---- the figure: (a) map over (b) gains; colorbar beside (a) only.
    fig, (ax_map, ax_gain) = plt.subplots(2, 1, figsize=(7.2, 9.4), gridspec_kw={"height_ratios": [1.05, 1]})
    image = draw_map(ax_map, prob, [probs[n] for n in names if n != chosen_run], table, e3)
    draw_gains(ax_gain, gains)
    handles = [Line2D([], [], **LINES["ppo"], label="PPO boundary, P(rotate) = 0.5"),
               Line2D([], [], **OTHER_SEEDS, label="PPO boundary, other seeds"),
               Line2D([], [], **LINES["e3"], label="E3: rotate iff O ≥ m + c·N"),
               Patch(facecolor="white", edgecolor="#777777", hatch="////", linewidth=0,
                     label=f"Rare state (< {100 * RARE:g}% of community-days)")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout(rect=(0, 0, 0.88, 0.95), h_pad=3.0)
    box = ax_map.get_position()
    bar = fig.colorbar(image, cax=fig.add_axes([0.9, box.y0 + 0.15 * box.height, 0.02, 0.7 * box.height]))
    bar.set_label("PPO P(rotate)")
    save(fig, "round13/fig_discovery")


if __name__ == "__main__":
    main()
