"""Round 12, step 4, figure (a): what each rule family and the PPO gain over pure Nash, cell by cell, in both settings.

Wayne asked (Round 12, request 4a) for one summary figure: per cell, the gain
over pure Nash of every family. A family's member is picked on VALIDATION (20
training worlds x 25 runs) and judged on EVAL (20 eval worlds x 50 runs, the
same seeds for every policy), as in every Round 12 table:
    always        rule_always (rotation even);
    best T        rotate on days 1..T, best T;
    best m        rotate a community while it has >= m own cases, best m;
    best E1/E2    own OR neighbor cases (E1, m x n*) or the trend rule (E2), best of both;
    E3            rotate iff O >= m + c * N (own_raised, m x c), best (m, c);
    PPO           the step 3 PPO network picked on validation (its eval file's chosen run).
Each point is the eval mean of (family pick - pure Nash) with a 95% CI from the
paired world bootstrap (summarize_community_rules.paired). Pure Nash =
rule_never (equal to random_ne run for run, CODE_MAP). Panels, stacked: setting
I (true counts) and setting II (half of the cases detected, 2 days late). The
case-blind families (always, best T) do not read the signal, so they are the
same in both panels. A second figure zooms in: E1/E2, E3 and PPO minus the best
m rule, the strongest Round 11 rule.

Reads only saved data:
    rl_community/community_rules_{validation,eval}_*_d120_signal.csv            (setting I rules)
    rl_community/community_rules_{validation,eval}_*_d120_p050_lag2_signal.csv  (setting II rules)
    rl_community/e3_diag/e3_validation_*_d120_setI.csv, e3_eval_*_d120_setI.csv  (E3, setting I)
    rl_community/e3_diag/e3_validation_*_d120_p050_lag2.csv                     (E3 validation, setting II)
    rl_community/community_rules_eval_*_d120_p050_lag2_e3.csv                   (E3 eval, setting II)
    rl_community/ppo_step3_sig/community_ppo_eval_<cell>_ent0b60sig[_p050_lag2]_d120.csv
Checks before plotting (any failure stops the script): every policy has 20
worlds x 25 runs on validation and 20 x 50 on eval; the rule_never rows inside
the E3 files equal the saved rule_never rows run for run; the PPO rows pair
with the rule_never rows (same world, run). The printed table is the master
table of reports/round12-synthesis.md.

Round 13 (the professor's request): inside the figure only axis labels, tick
labels, legends and panel letters. The setting name above each panel and the v
label over each half are gone: v is a top tick axis, and each panel's setting
is in the caption (figures/round13/README.md). The figures as sent in Round 12
are in figures/round12/ (code at git 2010043); this script now writes
figures/round13/.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_round12_summary.py | tee figures/round13/fig_summary_log.txt
"""

import csv
import glob
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import COLORS, RL_DATA, save
from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, M_RULES, SIGNAL_SETTINGS, T_RULES,
                                                              V_DOM, e1_rules, load, paired, pick_best, run_mean)

DATA = RL_DATA / "rl_community"
E3_DIR = DATA / "e3_diag"
PPO_DIR = DATA / "ppo_step3_sig"
DAYS = 120
PURE_NASH = "rule_never"
E3_RULES = [f"rule_e3_m{m:g}_c{c:.2f}" for m in (0.5, 1, 1.5) for c in (0.5, 0.75, 1, 1.25, 1.5)]
EXPECTED = {"validation": (20, 25), "eval": (20, 50)}         # worlds, runs per world

# Where each setting's E3 rows and PPO eval file are. The setting I E3 rows sit
# in e3_diag (scratch runner, D10-I); setting II's eval rows came from the repo
# runner (--e3-rules, suffix _e3).
SETTINGS = {
    "I": {"e3_validation": E3_DIR / "e3_validation_*_d120_setI.csv",
          "e3_eval": E3_DIR / "e3_eval_*_d120_setI.csv",
          "ppo_tag": "ent0b60sig",
          "caption": "Setting I: true case counts"},  # caption text, never drawn
    "II": {"e3_validation": E3_DIR / "e3_validation_*_d120_p050_lag2.csv",
           "e3_eval": DATA / "community_rules_eval_*_d120_p050_lag2_e3.csv",
           "ppo_tag": "ent0b60sig_p050_lag2",
           "caption": "Setting II: half of the cases detected, reported 2 days late"},  # caption text, never drawn
}

# Colors: always = rotation even and PPO = rl as in every outline figure, best
# m = the best-rule blue of the Round 11 figures. dataviz validator on the six
# (light mode, adjacent pairs in this order): all checks PASS, worst CVD Delta E
# 9.1 (E3 pink vs PPO green, deutan); every series also has its own marker.
FAMILIES = {
    "always": {"color": COLORS["rotation_even"], "marker": "s", "size": 6, "label": "Always rotate"},
    "best T": {"color": "#b07d00", "marker": "v", "size": 7, "label": "Best T: rotate on days 1..T"},
    "best m": {"color": "#155a9c", "marker": "o", "size": 6.5, "label": "Best m: rotate at ≥ m own cases"},
    "best E1/E2": {"color": "#6a4ce2", "marker": "D", "size": 6, "label": "Best E1/E2: own or neighbor cases; trend"},
    "E3": {"color": "#db6aa3", "marker": "P", "size": 8.5, "label": "Best E3: rotate iff O ≥ m + c·N"},
    "PPO": {"color": COLORS["rl"], "marker": "*", "size": 11, "label": "PPO (picked network)"},
}
ZOOM = ("best E1/E2", "E3", "PPO")
REFERENCE = "#555555"


def cell_tag(cell):
    v, intro_rate, flip_prob = cell
    return f"v{round(v * 1e5):05d}_lam{round(intro_rate * 1000):04d}_eps{round(flip_prob * 1000):03d}"


def family_candidates(setting):
    """{family: candidate policy names}, in grid order (pick_best keeps the first on a tie)."""
    key = SIGNAL_SETTINGS[setting][1]
    return {"always": ["rule_always"], "best T": list(T_RULES), "best m": list(M_RULES),
            "best E1/E2": e1_rules(key) + list(E2_RULES), "E3": list(E3_RULES), "PPO": ["ppo"]}


def add_e3_rows(target, pattern, split, check_against=None):
    """Add the E3 rows of the files matching pattern to target[cell][policy][world].

    check_against (eval only): the saved rows of the same split; every
    rule_never row in the E3 files must equal the saved one run for run, so the
    E3 rows pair with the rule rows they are compared with. Returns the number
    of rule_never rows checked.
    """
    name = re.compile(r"_v(\d{5})_lam(\d{4})_eps(\d{3})_w(\d{2})_d120")
    files = sorted(glob.glob(str(pattern)))
    if len(files) != 160:
        raise SystemExit(f"{pattern}: {len(files)} files, expected 160 (8 cells x 20 worlds)")
    checked = 0
    for path in files:
        m = name.search(path)
        cell = (int(m.group(1)) / 100_000, int(m.group(2)) / 1000, int(m.group(3)) / 1000)
        world = int(m.group(4))
        for row in csv.DictReader(open(path, encoding="utf-8")):
            if int(row["world"]) != world:
                raise SystemExit(f"{path}: row of world {row['world']}")
            if row["policy"] in E3_RULES:
                target[cell][row["policy"]][world].append(row)
            elif check_against is not None and row["policy"] == PURE_NASH:
                saved = {r["run"]: r for r in check_against[cell][PURE_NASH][world]}
                ref = saved.get(row["run"])
                if ref is None or float(ref["group_payoff"]) != float(row["group_payoff"]):
                    raise SystemExit(f"{path}: rule_never run {row['run']} differs from the saved rule rows")
                checked += 1
    return checked


def load_setting(setting):
    """(validation, eval) as {cell: {policy: {world: [rows]}}}: rules, E3 and PPO of one setting, checked."""
    spec = SETTINGS[setting]
    saved = load(DATA, DAYS, SIGNAL_SETTINGS[setting][0])
    val, ev = saved["validation"], saved["eval"]
    add_e3_rows(val, spec["e3_validation"], "validation")
    checked = add_e3_rows(ev, spec["e3_eval"], "eval", check_against=ev)
    pairs_ok = 0
    for cell in ev:
        ev[cell]["ppo"] = defaultdict(list)
        rows = list(csv.DictReader(open(PPO_DIR / f"community_ppo_eval_{cell_tag(cell)}_{spec['ppo_tag']}_d{DAYS}.csv")))
        for r in rows:
            ev[cell]["ppo"][int(r["world"])].append(r)
        ppo_pairs = {(int(r["world"]), r["run"]) for r in rows}
        nash_pairs = {(w, r["run"]) for w, rs in ev[cell][PURE_NASH].items() for r in rs}
        if ppo_pairs != nash_pairs:
            raise SystemExit(f"setting {setting} {cell_tag(cell)}: PPO (world, run) pairs differ from rule_never's")
        pairs_ok += 1
    policies = [p for cands in family_candidates(setting).values() for p in cands if p != "ppo"] + [PURE_NASH]
    for split, data, extra in (("validation", val, []), ("eval", ev, ["ppo"])):
        worlds, runs = EXPECTED[split]
        for cell in data:
            for p in policies + extra:
                sizes = [len(data[cell][p].get(w, [])) for w in range(worlds)]
                if len(data[cell][p]) != worlds or set(sizes) != {runs}:
                    raise SystemExit(f"setting {setting} {split} {cell_tag(cell)} {p}: worlds/runs {sizes}")
    if len(ev) != 8 or set(val) != set(ev):
        raise SystemExit(f"setting {setting}: cells {sorted(ev)}")
    print(f"Setting {setting}: 8 cells complete ({len(policies) + 1} policies, 20 x 25 validation, 20 x 50 eval); "
          f"{checked} rule_never rows in the E3 eval files = saved rows; PPO pairs = rule_never pairs in "
          f"{pairs_ok}/8 cells")
    return val, ev


def summarize(setting, val, ev):
    """{cell: {family: (pick, mean, low, high)}} vs pure Nash, and {cell: {family: (mean, low, high)}} vs best m."""
    candidates = family_candidates(setting)
    rules = [p for name, cands in candidates.items() if name != "PPO" for p in cands]
    d8 = ALL_RULES + e1_rules(SIGNAL_SETTINGS[setting][1]) + E2_RULES
    gain, zoom, best = {}, {}, {}
    for cell in sorted(ev):
        scores = {p: run_mean(val[cell], p) for p in rules}
        gain[cell] = {}
        for name, cands in candidates.items():
            pick = "ppo" if name == "PPO" else pick_best(scores, cands)
            mean, (low, high), _ = paired(ev[cell], pick, PURE_NASH)
            gain[cell][name] = (pick, mean, low, high)
        best_m = gain[cell]["best m"][0]
        zoom[cell] = {name: paired(ev[cell], gain[cell][name][0], best_m)[:2] for name in ZOOM}
        # The best rule of all (D8 + E3) on validation, as in the synthesis table.
        best[cell] = pick_best({p: run_mean(val[cell], p) for p in d8 + E3_RULES}, d8 + E3_RULES)
    return gain, zoom, best


def print_tables(setting, gain, zoom, best, ev):
    """The synthesis master table (same text, so it can be diffed), then the zoom numbers."""
    print(f"\n## Setting {setting}: eval gain over pure Nash (mean [95% CI]); family pick on validation\n")
    print("| v/vdom | lam | " + " | ".join(FAMILIES) + " | best of all rules (pick) |")
    print("|---|---|" + "---|" * (len(FAMILIES) + 1))
    for cell, fams in gain.items():
        cells = []
        for name, (pick, mean, low, high) in fams.items():
            text = f"{mean:+.0f} [{low:+.0f}, {high:+.0f}]"
            single = name in ("always", "PPO")
            cells.append(text if single else f"{text} {pick.removeprefix('rule_')}")
        mb = paired(ev[cell], best[cell], PURE_NASH)[0]
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | " + " | ".join(cells)
              + f" | {mb:+.0f} {best[cell].removeprefix('rule_')} |")
    print(f"\n## Setting {setting}: minus the best m rule (eval, world-paired, mean [95% CI])\n")
    print("| v/vdom | lam | best m | " + " | ".join(f"{name} - best m" for name in ZOOM) + " |")
    print("|---|---|---|" + "---|" * len(ZOOM))
    for cell, fams in zoom.items():
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {gain[cell]['best m'][0].removeprefix('rule_')} | "
              + " | ".join(f"{m:+.0f} [{ci[0]:+.0f}, {ci[1]:+.0f}]" for m, ci in fams.values()) + " |")


def x_positions(cells):
    """x of each cell: the 4 introduction rates of v = 0.5 v_dom, a gap, then those of 0.75 v_dom."""
    vs = sorted({c[0] for c in cells})
    return {c: vs.index(c[0]) * 4.7 + sorted({d[1] for d in cells if d[0] == c[0]}).index(c[1]) for c in cells}


def draw_panel(ax, values, names, letter):
    """One panel: a dot with its 95% CI per family and cell, offset within the cell; a dashed zero line.

    Text inside the panel is limited to ticks, axis labels and the panel letter
    (the professor's rule, Round 13): v is a top tick axis, not a label over each half.
    """
    cells = sorted(values)
    xs = x_positions(cells)
    offsets = np.linspace(-0.33, 0.33, len(names)) if len(names) > 1 else [0.0]
    ax.axhline(0, color=REFERENCE, linewidth=1, linestyle="--", zorder=1)
    for offset, name in zip(offsets, names):
        style = FAMILIES[name]
        for cell in cells:
            mean, low, high = values[cell][name]
            x = xs[cell] + offset
            ax.plot([x, x], [low, high], color=style["color"], linewidth=1.6, solid_capstyle="round", zorder=2)
            ax.plot(x, mean, marker=style["marker"], color=style["color"], markersize=style["size"],
                    markeredgecolor="white", markeredgewidth=0.5, linestyle="none", zorder=3)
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
    ax.text(-0.13, 1.0, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left", fontsize=12)


def figure(panels, names, ylabel, reference_label, name):
    """Two stacked panels (setting I, setting II) sharing the y axis, one legend on top."""
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 8.0), sharey=True)
    for ax, letter, (setting, values) in zip(axes, "ab", panels.items()):
        draw_panel(ax, values, names, letter)
        ax.set_ylabel(ylabel)
    axes[-1].set_xlabel("Outside introductions λ (expected outside cases per day)")
    handles = [Line2D([], [], color=FAMILIES[n]["color"], marker=FAMILIES[n]["marker"], linewidth=1.6,
                      markersize=FAMILIES[n]["size"], markeredgecolor="white", markeredgewidth=0.5,
                      label=FAMILIES[n]["label"]) for n in names]
    # The zero line is named in the legend, not on the plot, where its label would sit on the first CI bar.
    handles.append(Line2D([], [], color=REFERENCE, linewidth=1, linestyle="--", label=f"{reference_label} (zero line)"))
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    rows = (len(handles) + 1) // 2
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.03 * rows), h_pad=2.5)
    save(fig, name)


def main():
    gains, zooms = {}, {}
    for setting in SETTINGS:
        val, ev = load_setting(setting)
        gain, zoom, best = summarize(setting, val, ev)
        print_tables(setting, gain, zoom, best, ev)
        gains[setting] = {cell: {n: fam[1:] for n, fam in fams.items()} for cell, fams in gain.items()}
        zooms[setting] = {cell: {n: (m, ci[0], ci[1]) for n, (m, ci) in fams.items()} for cell, fams in zoom.items()}
    print()
    figure(gains, list(FAMILIES), "Group payoff minus pure Nash\n(200 people, 120 days)", "Pure Nash",
           "round13/fig_gain_over_nash")
    figure(zooms, list(ZOOM), "Group payoff minus the best m rule\n(200 people, 120 days)", "Best m rule",
           "round13/fig_minus_best_m")


if __name__ == "__main__":
    main()
