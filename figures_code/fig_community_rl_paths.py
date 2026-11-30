"""Round 11, step 4, figure (a): the per-community RL, the best tuned rule, always rotate and pure Nash over 120 days.

Wayne asked (Round 11) for cumulative payoff and Follower share over time for
the RL, the best rule, always rotate and pure Nash, with the waves visible.

V3 on the 200-person community network, 120 days, eps = 0.01, one cell
(v, lambda); the figure uses v = 0.5 v_dom, lambda = 0.05 (chosen with Le Minh,
2026-11-30: the middle introduction rate, where the best rule is m1 as in
every v = 0.5 cell). Panels, stacked vertically, x = days elapsed:
  1. infected at the end of each day in ONE eval run (pick_example_run), where
     the waves show because all policies share that run's introduction days;
  2. cumulative payoff minus pure Nash, mean over the 1000 eval runs, 95% world band;
  3. share of Followers, mean over the 1000 eval runs, 95% world band.
Reads only saved eval runs (20 eval worlds x 50 paired runs):
    reinforcement_learning/data/rl_community/community_rl_eval_<cell>_d120.csv
    reinforcement_learning/data/rl_community/community_rules_eval_<cell>_w??_d120.csv
and the validation runs of the rules, only to pick the best rule:
    reinforcement_learning/data/rl_community/community_rules_validation_<cell>_w??_d120.csv
Every policy row of one (world, run) shares the SIS draws, the introduction
days and the type flips, so the curves are paired run for run.

Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python figures_code/fig_community_rl_paths.py
"""

import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLORS, RL_DATA, save
from fig_long_horizon import band, world_means
from reinforcement_learning.summarize_community_rules import ALL_RULES

DATA = RL_DATA / "rl_community"
DAYS = 120
N_WORLDS, N_RUNS = 20, 50          # eval split: SeedSequence(2026).spawn(20) worlds x 50 runs
PURE_NASH = "rule_never"           # equals random_ne run for run (pairing check in CODE_MAP)

# Colors. A policy keeps the color it has in the earlier figures: rule_always
# plays exactly like rotation_even and rule_never like random pure Nash (run for
# run), so they reuse those colors. The best rule (m1 or m2) is new; its blue was
# checked together with the other three by the dataviz validator
# (validate_palette.js, light mode, white surface, all pairs): worst CVD
# Delta E 9.4 (>= 8), worst normal-vision Delta E 16.9 (>= 15), contrast >= 3:1.
PURE_NASH_COLOR = "#8e6bb8"        # the random pure Nash purple of Figures 5-6 and fig_long_horizon
BEST_RULE_COLOR = "#155a9c"
# (color, line width, line style) per policy; "best_rule" stands for m1 or m2.
# RL is drawn last, thinner and dashed: where it plays exactly like the best
# rule, the rule's solid line shows through the gaps, so both stay visible.
STYLE = {PURE_NASH: (PURE_NASH_COLOR, 1.6, "-"),
         "rule_always": (COLORS["rotation_even"], 1.6, "-"),
         "best_rule": (BEST_RULE_COLOR, 2.2, "-"),
         "community_rl": (COLORS["rl"], 1.4, "--")}


def plot_order(best_rule):
    """Policies from back to front, so the RL is drawn on top."""
    return [PURE_NASH, "rule_always", best_rule, "community_rl"]


def style(policy):
    """(color, line width, line style) of a policy; any rule_cases_m* is the best rule here."""
    return STYLE[policy if policy in STYLE else "best_rule"]


def cell_tag(v, intro_rate, flip_prob=0.01):
    """File tag of one cell, e.g. v04750_lam0050_eps010, as written by the runners."""
    return f"v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}_eps{round(flip_prob * 1000):03d}"


def load_cell(v, intro_rate, flip_prob=0.01):
    """Eval rows of the four plotted policies in one cell, and the name of the best rule.

    Returns (rows, best_rule):
      rows      DataFrame, one row per (policy, world, run), for community_rl,
                the best rule, rule_always and rule_never (pure Nash);
      best_rule e.g. "rule_cases_m1".
    The best rule is picked exactly as summarize_community_rules.py --rl picks
    "best Wayne rule": the highest mean group payoff on the VALIDATION runs
    among always / never / first T / min cases m. Picking it on the eval runs
    that we then plot would favour the rule (winner's curse), and the figure
    would no longer match the table in the report.
    """
    tag = cell_tag(v, intro_rate, flip_prob)

    # Validation runs: only two columns are needed, which keeps the read fast
    # (each row also carries four 120-day paths as long strings).
    # `_w??_d120.csv` does not match the step 2b `_d120_extra.csv` files.
    validation_files = sorted(glob.glob(str(DATA / f"community_rules_validation_{tag}_w??_d120.csv")))
    validation = pd.concat(pd.read_csv(f, usecols=["policy", "group_payoff"]) for f in validation_files)
    scores = validation.groupby("policy").group_payoff.mean()
    # The rule in ALL_RULES with the highest mean validation payoff. max keeps
    # the first on a tie, i.e. the grid order of ALL_RULES, as pick_best does.
    best_rule = max(ALL_RULES, key=lambda p: scores[p])

    eval_files = sorted(glob.glob(str(DATA / f"community_rules_eval_{tag}_w??_d120.csv")))
    rules = pd.concat(pd.read_csv(f) for f in eval_files)
    rl = pd.read_csv(DATA / f"community_rl_eval_{tag}_d120.csv")
    rows = pd.concat([rl, rules[rules.policy.isin([best_rule, "rule_always", PURE_NASH])]], ignore_index=True)

    # Coverage check: every policy must have the same eval (world, run) pairs,
    # N_WORLDS x N_RUNS of them, or the paired bands of the figure would mix
    # different runs. One set of (world, run) pairs per policy:
    pairs = rows.groupby("policy").apply(lambda g: frozenset(zip(g.world, g.run)), include_groups=False)
    # True when all four policies are present, every set in `pairs` equals the
    # first one, and that set has N_WORLDS * N_RUNS elements.
    complete = (len(pairs) == 4 and all(s == pairs.iloc[0] for s in pairs)
            and len(pairs.iloc[0]) == N_WORLDS * N_RUNS)
    if not complete:
        raise ValueError(f"{tag}: the policies do not cover the same {N_WORLDS} x {N_RUNS} eval runs")
    return rows, best_rule


def pick_example_run(rows):
    """(world, run) of the one eval run shown in panel 1.

    Rule, fixed before looking at any policy's curve: the run whose PURE NASH
    infected person-days is closest to the median over the 1000 eval runs.
    It uses the baseline's epidemic only, so it cannot favour the RL or a rule,
    and the median gives a typical epidemic, not the largest wave. Ties go to
    the first run in (world, run) order, so the pick is reproducible.
    """
    nash = rows[rows.policy == PURE_NASH].sort_values(["world", "run"])
    target = nash.infected_person_days.median()
    # The row closest to the median. idxmin returns the first label on a tie,
    # which is the first (world, run) because nash is sorted.
    chosen = nash.loc[(nash.infected_person_days - target).abs().idxmin()]
    return int(chosen.world), int(chosen.run)


def plot_infected_example(ax, rows, world, run, best_rule):
    """Panel 1: the number infected at the end of each day in one eval run, one line per policy.

    Averages over runs hide the waves: introductions land on different days in
    different runs, so the mean curve is smooth. Within one run every policy
    faces the same introduction days and the same SIS draws (common random
    numbers), so the waves line up and the policies can be compared wave by wave.
    Returns {policy: infected path (array of DAYS ints)} for the printed caption numbers.
    """
    # The start of day 0 (x = 0) is the world's initial infected set, the same
    # for every policy and run of a world; the RL rows do not store it, so it
    # is read from the pure Nash row.
    nash_row = rows[(rows.policy == PURE_NASH) & (rows.world == world) & (rows.run == run)]
    start = int(nash_row.initial_infected.iloc[0])
    paths = {}
    for policy in plot_order(best_rule):
        row = rows[(rows.policy == policy) & (rows.world == world) & (rows.run == run)]
        if len(row) != 1:
            raise ValueError(f"{policy}: expected one row for world {world}, run {run}, found {len(row)}")
        path = np.array(row.iloc[0].infected_path.split(";"), dtype=int)
        # infected_path[d] is the count at the END of day d (days are 0-based),
        # i.e. after d + 1 days. All three panels put "days elapsed" on the x
        # axis, like the cumulative payoff, which is 0 before day 0; so the path
        # sits at x = 1..DAYS, after the initial count at x = 0.
        days = np.arange(1, DAYS + 1)
        color, width, line = style(policy)
        ax.plot(np.concatenate([[0], days]), np.concatenate([[start], path]),
                color=color, linewidth=width, linestyle=line)
        paths[policy] = path
    ax.set_ylabel("Infected (one run)")
    ax.set_xlim(0, DAYS)
    ax.set_ylim(0, max(start, max(p.max() for p in paths.values())) + 1)
    return paths


CELL = (0.0475, 0.05)              # (v, lambda): 0.5 v_dom, the middle introduction rate
V_DOM = 0.095
LABEL = {PURE_NASH: "Pure Nash", "rule_always": "Always rotate", "community_rl": "RL"}


def rule_label(best_rule):
    """Legend text of the best rule, e.g. 'Rotate at >= 1 case (best rule)'."""
    m = int(best_rule.removeprefix("rule_cases_m"))
    return f"Rotate at \u2265 {m} case{'s' if m > 1 else ''} (best rule)"


def plot_cumulative_gap(ax, rows, best_rule):
    """Panel 2: cumulative group payoff after d days, each policy minus pure Nash, mean and 95% world band.

    Runs are averaged within each world first, then the paired difference is
    bootstrapped over the 20 worlds (paired_world_mean_ci, seed 4040), exactly
    as the tables do, so the value at day 120 is the table's "minus pure Nash"
    entry. Pure Nash itself is the zero line.
    Returns {policy: (mean, lower, upper)}, arrays of DAYS + 1 values (day 0..120).
    """
    cumulative = {p: world_means(rows[rows.policy == p], "payoff_path", float, cumulative=True)
                  for p in plot_order(best_rule)}
    ax.axhline(0, color=PURE_NASH_COLOR, linewidth=STYLE[PURE_NASH][1])
    days = np.arange(DAYS + 1)                 # 0 before day 0, then after each day
    gaps = {}
    for policy in plot_order(best_rule)[1:]:
        mean, lower, upper = band(cumulative[policy], cumulative[PURE_NASH])
        color, width, line = style(policy)
        ax.fill_between(days, lower, upper, color=color, alpha=0.15, linewidth=0)
        ax.plot(days, mean, color=color, linewidth=width, linestyle=line)
        gaps[policy] = (mean, lower, upper)
    ax.set_ylabel("Cumulative payoff\nminus pure Nash")
    return gaps


def plot_follower_share(ax, rows, best_rule):
    """Panel 3: share of Followers at the start of each day, mean and 95% world band.

    willingness_path has DAYS + 1 entries: entry d is the mean type used on day
    d (under V3, 1 = Follower), i.e. after d days, and the last one is after
    the final update. So x = 0..DAYS, the same days-elapsed axis as panel 2.
    Returns {policy: (mean, lower, upper)}.
    """
    days = np.arange(DAYS + 1)
    shares = {}
    for policy in plot_order(best_rule):
        share = world_means(rows[rows.policy == policy], "willingness_path", float)
        if share.shape[1] != DAYS + 1:
            raise ValueError(f"{policy}: willingness_path has {share.shape[1]} entries, expected {DAYS + 1}")
        mean, lower, upper = band(share)
        color, width, line = style(policy)
        ax.fill_between(days, lower, upper, color=color, alpha=0.15, linewidth=0)
        ax.plot(days, mean, color=color, linewidth=width, linestyle=line)
        shares[policy] = (mean, lower, upper)
    ax.set_ylabel("Share of Followers")
    ax.set_ylim(0, 1)
    return shares


def main():
    v, intro_rate = CELL
    rows, best_rule = load_cell(v, intro_rate)
    world, run = pick_example_run(rows)

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.2, 1.0]})
    infected = plot_infected_example(axes[0], rows, world, run, best_rule)
    gaps = plot_cumulative_gap(axes[1], rows, best_rule)
    shares = plot_follower_share(axes[2], rows, best_rule)
    for ax, letter in zip(axes, "abc"):
        ax.text(0.01, 0.97, letter, transform=ax.transAxes, fontweight="bold", va="top")
    axes[2].set_xlabel("Day")
    axes[2].set_xticks(range(0, DAYS + 1, 20))

    from matplotlib.lines import Line2D
    handles = []
    for policy in plot_order(best_rule):
        color, width, line = style(policy)
        handles.append(Line2D([], [], color=color, linewidth=width, linestyle=line,
                              label=LABEL.get(policy) or rule_label(policy)))
    # One legend for the three panels, above them, so it covers no data.
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "sub_fig/fig_community_rl_paths")

    # Every plotted number at a few days, for the caption and the cross-check
    # against the report tables (day 120 of panel 2 = "minus pure Nash" entries;
    # day 120 of panel 3 = "Followers end").
    order = plot_order(best_rule)
    print(f"\nCell v / v_dom = {v / V_DOM:g}, lambda = {intro_rate:g}; best rule (validation) = {best_rule}; "
          f"{rows.world.nunique()} worlds x {rows.groupby('world').run.nunique().iloc[0]} runs per policy")
    print(f"(a) example run: world {world}, run {run} (pure Nash infected person-days closest to the median "
          f"{rows[rows.policy == PURE_NASH].infected_person_days.median():g})")
    for policy in order:
        path = infected[policy]
        print(f"    {policy:14s} infected person-days {path.sum():4d} | peak {path.max():2d} at x = {path.argmax() + 1:3d} "
              f"| days with 0 infected {int((path == 0).sum()):3d}")
    print("(b) cumulative payoff minus pure Nash, mean [95% world CI]")
    for d in (7, 14, 30, 60, 90, 120):
        cells = "  ".join(f"{LABEL.get(p) or p.removeprefix('rule_')} {m[d]:+.0f} [{lo[d]:+.0f}, {hi[d]:+.0f}]"
                          for p, (m, lo, hi) in gaps.items())
        print(f"    day {d:3d}: {cells}")
    print("(c) share of Followers, mean [95% world CI]")
    for d in (0, 7, 14, 30, 60, 90, 120):
        cells = "  ".join(f"{LABEL.get(p) or p.removeprefix('rule_')} {m[d]:.2f} [{lo[d]:.2f}, {hi[d]:.2f}]"
                          for p, (m, lo, hi) in shares.items())
        print(f"    day {d:3d}: {cells}")

    # Consistency checks on the saved data behind the figure, run by run (all
    # must hold): each daily path adds up to, or ends at, the run's own total.
    for policy in order:
        r = rows[rows.policy == policy]
        pay = r.payoff_path.str.split(";").apply(lambda x: np.array(x, float).sum()).values
        inf = r.infected_path.str.split(";").apply(lambda x: np.array(x, int).sum()).values
        last = r.willingness_path.str.split(";").apply(lambda x: float(x[-1])).values
        print(f"check {policy:14s}: max |sum(payoff_path) - group_payoff| "
              f"{np.abs(pay - r.group_payoff.values).max():.4f} (6-decimal rounding only) | "
              f"sum(infected_path) == infected_person_days {bool((inf == r.infected_person_days.values).all())} | "
              f"last willingness == final_mean_willingness "
              f"{bool(np.allclose(last, r.final_mean_willingness.values, atol=1e-6))}")


if __name__ == "__main__":
    main()
