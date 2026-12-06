"""Round 12, D10 stage 1 (a DIAGNOSTIC): E3 rules on the setting II validation runs.

E3 "own_raised" (m, c): a community rotates today iff O >= m + c * N, where O is
the planner's own-case count and N the neighbor cases (D5), both DETECTED in
setting II (detect_prob 0.5, delay 2). Neighbor cases RAISE the own-case bar,
the opposite of E1 (O >= m OR N >= n*). The grid (DECISIONS 2026-12-04 'D10')
comes from the greedy maps of the step 3 setting II PPO networks
(ppo_step3_sig/readings_n_caps.txt), fixed before any E3 payoff was computed.

How it runs without changing a repo file (the GAE batch imports them):
compare_world_once with include_signal_rules=True and include_community_rules=False
plays rule_never, rule_cases_m1, rule_cases_m2 (the pairing rows), then one
CommunityRotationRule("own_or_neighbor", (m, n_star)) per m in RULE_E1_MIN_CASES
(outer) and n_star in RULE_E1_NEIGHBOR[setting] (inner), then the E2 rows for
RULE_E2_MIN_CASES. Inside THIS process only, those three module globals are set
to the E3 grid (m values, c values, no E2), and the module's CommunityRotationRule
name points to a factory that builds an OwnRaisedRule for "own_or_neighbor" and
the original class for every other kind. Rows are renamed rule_e3_m{m:g}_c{c:.2f}.
Every row keeps compare_world_once's seeds (a fresh eighth-stream generator per
row, the shared SIS and detection draws), so E3 rows pair run for run with the
saved validation rows of every D8 rule.

One job = one (v, lambda, world): 25 validation runs, one CSV in this folder,
skipped if it exists (saved data is never overwritten). Gates: `--gate` (G2, G3,
and G1 on 2 runs of world 0); the full G1 (never / m1 / m2 = saved rows on all
500 runs per cell) is checked by e3_readings.py.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/run_e3_validation.py \
        --v 0.07125 --intro-rate 0.1 --world 0
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

import reinforcement_learning.rl_recommender as rr
from reinforcement_learning.run_community_rules import BETA, C, GAMMA, L_DAY, N_WORLDS, world_and_seeds

HERE = Path(__file__).resolve().parent
SAVED = HERE.parent                               # rl_community/: the saved rule files
SETTING = (0.5, 2)                                # setting II (detect_prob, detect_delay), D7
COMMUNITY_SIZE = 25                               # 8 x 25 worlds: N is a multiple of 1/25
E3_M = (0.5, 1, 1.5)
E3_C = (0.5, 0.75, 1, 1.25, 1.5)


class OwnRaisedRule(rr.CommunityRotationRule):
    """E3: rotate iff O >= m + c * N (ties rotate). Same interface and records as the repo rules.

    N = k / 25 for an integer k (integer edges x integer cases / 25, rounded to
    9 decimals by neighbor_cases), and m, c are multiples of 1/4 here, so the
    test is done exactly as 25 * O >= 25 * m + c * k: every term is a dyadic
    rational, with no float noise at a tie (e.g. O = 2, m = 1, c = 0.5, N = 2).
    """

    def __init__(self, m, c):
        super().__init__("own_or_neighbor", (m, c))    # sets needs_signal and the decision record
        self.kind = "own_raised"

    def __call__(self, day, community_counts, community_follow, exposure=None, neighbor=None, trend=None):
        if neighbor is None:
            raise ValueError("own_raised reads neighbor cases: run it with a case_signal.")
        m, c = self.param
        counts = np.asarray(community_counts)
        k_float = np.asarray(neighbor, dtype=float) * COMMUNITY_SIZE
        k = np.rint(k_float)
        if not np.allclose(k_float, k, atol=1e-6):
            raise ValueError(f"N is not a multiple of 1/{COMMUNITY_SIZE}: {neighbor}")
        rotate = COMMUNITY_SIZE * counts >= COMMUNITY_SIZE * m + c * k
        rotate = np.asarray(rotate, dtype=bool)
        self.decisions.append(rotate.copy())
        return rotate


_ORIGINAL_RULE = rr.CommunityRotationRule


def _rule_factory(kind, param=None):
    """Stands in for rr.CommunityRotationRule inside compare_world_once: E3 for 'own_or_neighbor'."""
    if kind == "own_or_neighbor":
        return OwnRaisedRule(*param)
    return _ORIGINAL_RULE(kind, param)


def install_e3(m_values, c_values):
    """Point compare_world_once's E1 slot at the E3 grid (this process only). Returns nothing."""
    rr.CommunityRotationRule = _rule_factory
    rr.RULE_E1_MIN_CASES = tuple(m_values)
    rr.RULE_E1_NEIGHBOR = {SETTING: tuple(c_values)}
    rr.RULE_E2_MIN_CASES = ()


def e3_name(m, c):
    return f"rule_e3_m{m:g}_c{c:.2f}"


def play(v, intro_rate, flip_prob, world, runs, days=120):
    """{run: {policy: summary}} for the rule rows only, E3 rows renamed."""
    (graph, communities, initial, groups, _controls, _sim), seeds = world_and_seeds("validation", world, runs)
    out = {}
    for run, seed in enumerate(seeds):
        results = rr.compare_world_once(graph, communities, initial, groups, None, days, seed,
                                        BETA, GAMMA, L_DAY, C, v, rl_belief="b1", behavior="v3",
                                        include_random_ne=True, include_community_rules=False,
                                        intro_rate=intro_rate, flip_prob=flip_prob,
                                        detect_prob=SETTING[0], detect_delay=SETTING[1],
                                        include_signal_rules=True)
        renamed = {}
        for name, summary in results.items():
            if not name.startswith("rule_"):
                continue
            if summary["rule_kind"] == "own_raised":
                name = e3_name(*summary["rule_param"])
            renamed[name] = summary
        out[run] = renamed
    return out


def saved_rows(v, intro_rate, flip_prob, world, days=120):
    """The saved setting II validation rows of the D8 batch for one world: {(run, policy): row}."""
    path = SAVED / (f"community_rules_validation_v{round(v * 100_000):05d}_lam{round(intro_rate * 1000):04d}"
                    f"_eps{round(flip_prob * 1000):03d}_w{world:02d}_d{days}_p050_lag2_signal.csv")
    return {(int(r["run"]), r["policy"]): r for r in csv.DictReader(open(path))}


def gate():
    """G3 hand decisions; G2 c = 0 equals the m rules; G1 pairing rows equal the saved rows (world 0, 2 runs)."""
    # G3. O = [0, 1, 1, 2, 3], N = [0, 0.48, 0.52, 1.60, 2.00] (k = 0, 12, 13, 40, 50). Thresholds m + c * N by hand:
    #   (0.5, 1)    0.50 0.98 1.02 2.10 2.50 -> rotate [0 1 0 0 1]
    #   (1.5, 0.75) 1.50 1.86 1.89 2.70 3.00 -> rotate [0 0 0 0 1]  (3 >= 3.00: a tie rotates)
    #   (1, 0.5)    1.00 1.24 1.26 1.80 2.00 -> rotate [0 0 0 1 1]  (2 >= 2.00: a tie rotates)
    #   (1, 0)      1 everywhere              -> rotate [0 1 1 1 1]  (= min_cases 1)
    O = np.array([0, 1, 1, 2, 3])
    N = np.array([0.0, 0.48, 0.52, 1.60, 2.00])
    hand = {(0.5, 1): [0, 1, 0, 0, 1], (1.5, 0.75): [0, 0, 0, 0, 1], (1, 0.5): [0, 0, 0, 1, 1], (1, 0): [0, 1, 1, 1, 1]}
    got = {mc: OwnRaisedRule(*mc)(0, O, np.ones(5), neighbor=N, trend=np.zeros(5)).astype(int).tolist() for mc in hand}
    print("G3 hand decisions:", "PASS" if got == hand else f"FAIL {got}")

    # G2 + G1 on world 0, 2 runs, the cell 0.75 v_dom / lambda 0.1.
    v, lam, eps = 0.07125, 0.1, 0.01
    install_e3((1, 1.5), (0,))
    started = time.time()
    rows = play(v, lam, eps, 0, 2)
    seconds = time.time() - started
    g2 = all(rows[r][e3_name(1, 0)]["group_payoff"] == rows[r]["rule_cases_m1"]["group_payoff"]
             and rows[r][e3_name(1, 0)]["rotating_path"] == rows[r]["rule_cases_m1"]["rotating_path"]
             and rows[r][e3_name(1.5, 0)]["group_payoff"] == rows[r]["rule_cases_m2"]["group_payoff"]
             and rows[r][e3_name(1.5, 0)]["rotating_path"] == rows[r]["rule_cases_m2"]["rotating_path"]
             for r in rows)
    print("G2 E3 (1, 0) = m1 and (1.5, 0) = m2, run for run:", "PASS" if g2 else "FAIL")
    saved = saved_rows(v, lam, eps, 0)
    g1 = all(float(saved[r, p]["group_payoff"]) == rows[r][p]["group_payoff"]
             and saved[r, p]["rotating_path"] == rows[r][p]["rotating_path"]
             for r in rows for p in ("rule_never", "rule_cases_m1", "rule_cases_m2"))
    print("G1 never / m1 / m2 = saved setting II validation rows (world 0, runs 0-1):", "PASS" if g1 else "FAIL")
    print(f"timing: 2 runs x {len(rows[0])} rule rows in {seconds:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="E3 rules, setting II validation, one world and cell.")
    parser.add_argument("--gate", action="store_true", help="run gates G1-G3 and exit")
    parser.add_argument("--v", type=float)
    parser.add_argument("--intro-rate", type=float)
    parser.add_argument("--flip-prob", type=float, default=0.01)
    parser.add_argument("--world", type=int)
    parser.add_argument("--runs", type=int, default=25)
    args = parser.parse_args()
    if args.gate:
        gate()
        return
    if args.v is None or args.intro_rate is None or args.world is None or not 0 <= args.world < N_WORLDS:
        parser.error("need --v, --intro-rate and --world in 0..19 (or --gate)")
    output = HERE / (f"e3_validation_v{round(args.v * 100_000):05d}_lam{round(args.intro_rate * 1000):04d}"
                     f"_eps{round(args.flip_prob * 1000):03d}_w{args.world:02d}_d120_p050_lag2.csv")
    if args.runs != 25:
        output = output.with_name(output.stem + f"_r{args.runs}.csv")
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return

    install_e3(E3_M, E3_C)
    started = time.time()
    played = play(args.v, args.intro_rate, args.flip_prob, args.world, args.runs)
    rows = [{"split": "validation", "world": args.world, "run": run, "policy": policy, "days": 120,
             "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": args.v, "behavior": "v3",
             "intro_rate": args.intro_rate, "flip_prob": args.flip_prob,
             "detect_prob": SETTING[0], "detect_delay": SETTING[1], **summary}
            for run, results in played.items() for policy, summary in results.items()]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    means = {p: np.mean([r["group_payoff"] for r in rows if r["policy"] == p]) for p in played[0]}
    best = max((p for p in means if p.startswith("rule_e3_")), key=means.get)
    print(f"[{output.stem}] {len(played)} runs in {time.time() - started:.0f}s | m1 {means['rule_cases_m1']:.1f}, "
          f"m2 {means['rule_cases_m2']:.1f}, best E3 {best} {means[best]:.1f}", flush=True)


if __name__ == "__main__":
    main()
