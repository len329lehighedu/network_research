"""Round 11, step 4, figure (a): the per-community RL, the best tuned rule, always rotate and pure Nash over 120 days.

Wayne: "plot cumulative payoff and Follower share over time for RL, the best
rule, always rotate, and pure Nash, so we can see the waves."

V3 on the 200-person community network, 120 days, eps = 0.01, one cell
(v, lambda). Reads only saved eval runs (20 eval worlds x 50 paired runs):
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

import pandas as pd

from common import RL_DATA
from reinforcement_learning.summarize_community_rules import ALL_RULES

DATA = RL_DATA / "rl_community"
DAYS = 120
N_WORLDS, N_RUNS = 20, 50          # eval split: SeedSequence(2026).spawn(20) worlds x 50 runs
PURE_NASH = "rule_never"           # equals random_ne run for run (pairing check in CODE_MAP)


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
    # Fill `...`: the rule in ALL_RULES with the highest mean validation payoff
    # in `scores` (a Series indexed by policy name). Keep the grid order of
    # ALL_RULES on a tie, as pick_best does: max(..., key=...) keeps the first.
    best_rule = ...

    eval_files = sorted(glob.glob(str(DATA / f"community_rules_eval_{tag}_w??_d120.csv")))
    rules = pd.concat(pd.read_csv(f) for f in eval_files)
    rl = pd.read_csv(DATA / f"community_rl_eval_{tag}_d120.csv")
    rows = pd.concat([rl, rules[rules.policy.isin([best_rule, "rule_always", PURE_NASH])]], ignore_index=True)

    # Coverage check: every policy must have the same eval (world, run) pairs,
    # N_WORLDS x N_RUNS of them, or the paired bands of the figure would mix
    # different runs. One set of (world, run) pairs per policy:
    pairs = rows.groupby("policy").apply(lambda g: frozenset(zip(g.world, g.run)), include_groups=False)
    # Fill `...`: True when all four policies are present, every set in `pairs`
    # equals the first one, and that set has N_WORLDS * N_RUNS elements.
    complete = ...
    if not complete:
        raise ValueError(f"{tag}: the policies do not cover the same {N_WORLDS} x {N_RUNS} eval runs")
    return rows, best_rule


if __name__ == "__main__":
    # Sanity check against numbers computed by other code paths:
    #   best rule   = "best Wayne rule" column of summarize_community_rules.py --rl
    #                 (csv.DictReader + pick_best, not pandas);
    #   RL mean     = "mean payoff ... on 1000 runs" printed by community_rl.py
    #                 evaluate in log_round11_community_rl_p4.txt;
    #   RL - best   = "RL - best Wayne rule" mean of the --rl table (run mean ==
    #                 mean of world means, since every world has 50 runs).
    expected = {(0.0475, 0.05): ("rule_cases_m1", 3801.7, -32),
                (0.07125, 0.0): ("rule_cases_m2", 7154.2, +51),
                (0.07125, 0.1): ("rule_cases_m2", 3055.2, -235)}
    for (v, lam), (rule, rl_mean, gap) in expected.items():
        rows, best = load_cell(v, lam)
        means = rows.groupby("policy").group_payoff.mean()
        print(f"v {v:g}, lambda {lam:g}: best rule {best} (expected {rule}) | rows per policy "
              f"{rows.groupby('policy').size().to_dict()} | RL mean {means['community_rl']:.1f} (expected {rl_mean}) "
              f"| RL - best {means['community_rl'] - means[best]:+.0f} (expected {gap:+d})")
