"""Round 13 explore 1 readings: E3 on the control network uniform10 (the step 2e reading on a third network).

The reading was fixed in DECISIONS 'Explore 1 reading' (2026-12-07, before the uniform10 batch): the same gate, picks,
CIs and thresholds as 'Step 2e reading' + 'Step 2e threshold confirmed' on the ring. This script is
`ring10/ring10_readings.py` with the network as an argument; with `--network ring10` it must print
`ring10/readings_ring10.txt` byte for byte (that is its gate: the reading code is the 2e code). Only the uniform10
output adds the ring's counts next to 8 x 25's and the fixed interpretation line.

Data: rl_community/<network>/community_rules_<network>_{validation,eval}_v..._lam..._eps010_wNN_d120<suffix>.csv,
suffix _signal / _e3 (setting I, true counts) and _p050_lag2_signal / _p050_lag2_e3 (setting II, detect 0.5,
delay 2). The _signal files hold the Round 12 rules (always / never / first T / m / E1 with the network's n_star
grid / E2); the _e3 files hold never / m1 / m2 (pairing rows) and the 15 E3 rules (rotate iff O >= m + c N).

Gate, before anything is read (per setting and split):
  G1 every rule of every cell has 20 worlds x 25 (validation) / 50 (eval) runs, and every row names the network;
  G2 never / m1 / m2 rows of the _e3 files = the _signal rows of the same seed, run for run (group_payoff and
     rotating_path);
  G3 rule_never = random_ne, run for run (both rotate nobody).
Readings, per setting and cell, picks on VALIDATION (run means):
  old best = best of always / first T / m / E1 / E2; E3 pick = best of the 15 E3 rules; new best = best of both.
Judged on EVAL with the world-paired bootstrap (95% CI, worlds ahead / 20): E3 pick - old best (main),
E3 pick - m1, new best - old best; decomposition of E3 pick - old best into contact (2v dE), home (c dA) and
infection (-L dI). Counts per setting next to 8 x 25 (Round 12 eval: I 3 / 1 / 4, II 4 / 3 / 1) and, for uniform10,
the ring (step 2e: I 1 / 5 / 2, II 0 / 7 / 1).
Replication reading over the 8 cells at 0.75 v_dom (settings I and II together): E3 'holds' if its CI is above 0 in
>= 5 and below 0 in none; 'fails' if above 0 in <= 2; else 'partial'. On uniform10: holds -> the ring's local links
caused the ring fail; fails -> the number / size of communities did; partial -> the two are not separated.

From the repository root (repo code: only rule names, grids and the bootstrap are imported):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/uniform10_readings.py \
        > reinforcement_learning/data/rl_community/uniform10/readings_uniform10.txt
Gate of this script (no uniform10 data needed):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/uniform10_readings.py \
        --network ring10 | diff - reinforcement_learning/data/rl_community/ring10/readings_ring10.txt && echo SAME
"""
import argparse
import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

from reinforcement_learning.rl_recommender import (RULE_E1_MIN_CASES, RULE_E1_NEIGHBOR_BY_NETWORK, RULE_E3_MIN_CASES,
                                                   RULE_E3_RAISE)
from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, V_DOM, fmt, paired, pick_best,
                                                              run_mean)

DATA = Path(__file__).resolve().parent.parent  # rl_community/
SETTINGS = {"I": ("", (1.0, 0)), "II": ("_p050_lag2", (0.5, 2))}  # file infix before _signal / _e3
E3_RULES = [f"rule_e3_m{m:g}_c{c:.2f}" for m in RULE_E3_MIN_CASES for c in RULE_E3_RAISE]
PAIRING = ("rule_never", "rule_cases_m1", "rule_cases_m2")
WORLDS, RUNS = 20, {"validation": 25, "eval": 50}
REFERENCE_8X25 = {"I": (3, 1, 4), "II": (4, 3, 1)}  # Round 12 eval counts: CI above / covering / below 0
REFERENCE_RING = {"I": (1, 5, 2), "II": (0, 7, 1)}  # step 2e eval counts (ring10/readings_ring10.txt)
# Text that differs by network. The ring10 entries are the words of ring10_readings.py, so its saved output is
# reproduced byte for byte; the uniform10 entries add the ring next to 8 x 25 and the fixed interpretation.
TEXT = {
    "ring10": {"name": "the ring", "counts_ref": lambda label: "",
               "picks_ref": "8 x 25: m 0.5 with c 0.5-1.5, once m 1 c 0.5", "meaning": None},
    "uniform10": {"name": "uniform10",
                  "counts_ref": lambda label: "; ring, step 2e: {} / {} / {}".format(*REFERENCE_RING[label]),
                  "picks_ref": "8 x 25: m 0.5 with c 0.5-1.5, once m 1 c 0.5; ring: m 0.5 with c 0.5-1.5",
                  "meaning": {"holds": "the ring's LOCAL links caused the ring fail (10 communities of 20 alone do not stop E3)",
                              "fails": "the number / size of communities (thinner links per community pair) caused the ring "
                                       "fail; locality is not needed",
                              "partial": "the two causes are not separated by this run"}},
}


def e1_names(network, setting_key):
    """E1 row names in grid order (m outer, n_star inner), as compare_world_once names them on `network`."""
    return [f"rule_e1_m{m}_n{n:.2f}" for m in RULE_E1_MIN_CASES for n in RULE_E1_NEIGHBOR_BY_NETWORK[network][setting_key]]


def tree():
    return defaultdict(lambda: defaultdict(lambda: defaultdict(list)))


def load(network, folder, suffix):
    """{split: {cell: {policy: {world: [rows]}}}} from the network's files with this exact suffix (e.g. '_p050_lag2_e3')."""
    name = re.compile(rf"community_rules_{network}_(validation|eval)_v(\d{{5}})_lam(\d{{4}})_eps(\d{{3}})_w(\d{{2}})_d120"
                      + re.escape(suffix) + r"\.csv$")
    data = {"validation": tree(), "eval": tree()}
    for path in sorted(glob.glob(str(Path(folder) / f"community_rules_{network}_*_d120{suffix}.csv"))):
        match = name.search(path)
        if match is None:
            continue
        cell = (int(match.group(2)) / 100_000, int(match.group(3)) / 1000, int(match.group(4)) / 1000)
        for row in csv.DictReader(open(path, encoding="utf-8")):
            data[match.group(1)][cell][row["policy"]][int(row["world"])].append(row)
    return data


def merge_e3(signal, e3):
    """Add the E3 rows of `e3` to `signal` (in place); return (pairing rows compared, rows that differ) for G2."""
    compared = differ = 0
    for split in signal:
        for cell, policies in e3[split].items():
            for policy, worlds in policies.items():
                for world, rows in worlds.items():
                    if policy in E3_RULES:
                        signal[split][cell][policy][world].extend(rows)
                    elif policy in PAIRING:
                        ref = {r["run"]: r for r in signal[split][cell][policy][world]}
                        for r in rows:
                            compared += 1
                            old = ref.get(r["run"])
                            differ += (old is None or float(old["group_payoff"]) != float(r["group_payoff"])
                                       or old["rotating_path"] != r["rotating_path"])
    return compared, differ


def never_vs_random_ne(data):
    """G3: (runs compared, runs where rule_never and random_ne differ in group_payoff)."""
    compared = differ = 0
    for split in data:
        for cell, policies in data[split].items():
            for world, rows in policies["rule_never"].items():
                ref = {r["run"]: r["group_payoff"] for r in policies["random_ne"][world]}
                for r in rows:
                    compared += 1
                    differ += ref.get(r["run"]) != r["group_payoff"]
    return compared, differ


def complete(network, data, split, cell, policies):
    """G1 for one cell: every policy has WORLDS worlds x RUNS[split] runs, and every row names the network."""
    cell_data = data[split][cell]
    return all(len(cell_data[p]) == WORLDS
               and all(len(rows) == RUNS[split] and all(r.get("network") == network for r in rows)
                       for rows in cell_data[p].values())
               for p in policies)


def family(policy):
    """The rule family of a row name: always, never, first T, m, E1, E2, E3."""
    for prefix, label in (("rule_first_T", "first T"), ("rule_cases_m", "m"), ("rule_e1_", "E1"), ("rule_e2_", "E2"),
                          ("rule_e3_", "E3"), ("rule_always", "always"), ("rule_never", "never")):
        if policy.startswith(prefix):
            return label
    return policy


def read_setting(val, ev, old_rules, e3_rules):
    """The fixed reading of one setting. val, ev: {cell: {policy: {world: [rows]}}} (validation, eval).

    Returns one dict per cell (sorted cells): the three picks (made on validation run means) and, on eval,
    the world-paired (mean, (low, high), worlds ahead) of E3 pick - old best, E3 pick - m1, new best - old best,
    plus the contact / home / infection parts of E3 pick - old best (run means, group units).
    """
    out = []
    for cell in sorted(ev):
        scores = {p: run_mean(val[cell], p) for p in old_rules + e3_rules}
        old, e3, new = pick_best(scores, old_rules), pick_best(scores, e3_rules), pick_best(scores, old_rules + e3_rules)
        e = ev[cell]
        row0 = next(iter(e[e3].values()))[0]
        v, c, L = float(row0["v"]), float(row0["c"]), float(row0["L_day"])
        diff = {col: run_mean(e, e3, col) - run_mean(e, old, col)
                for col in ("group_payoff", "active_edge_days", "attendance_person_days", "infected_person_days")}
        out.append({"cell": cell, "old": old, "e3": e3, "new": new,
                    "e3_old": paired(e, e3, old), "e3_m1": paired(e, e3, "rule_cases_m1"), "new_old": paired(e, new, old),
                    "d_payoff": diff["group_payoff"], "contact": 2 * v * diff["active_edge_days"],
                    "home": c * diff["attendance_person_days"], "infection": -L * diff["infected_person_days"]})
    return out


def side(result):
    """'above', 'covers' or 'below': where the 95% CI of E3 pick - old best lies relative to 0."""
    low, high = result["e3_old"][1]
    return "above" if low > 0 else "below" if high < 0 else "covers"


def counts(results):
    """(above, covers, below) over the given cells."""
    sides = [side(r) for r in results]
    return sides.count("above"), sides.count("covers"), sides.count("below")


def replication(results_by_setting, v_high=0.07125):
    """The fixed replication reading over the 0.75 v_dom cells of both settings: (verdict, above, below, cells)."""
    high = [r for results in results_by_setting.values() for r in results if abs(r["cell"][0] - v_high) < 1e-12]
    above, _, below = counts(high)
    verdict = "holds" if above >= 5 and below == 0 else "fails" if above <= 2 else "partial"
    return verdict, above, below, len(high)


def short(policy):
    return policy.removeprefix("rule_")


def print_setting(label, results, text):
    print(f"\n## Setting {label}: picks on validation, judged on eval (world-paired; mean [95% CI], worlds ahead / 20)\n")
    print("| v/vdom | lam | old best (family) | E3 pick | new best | E3 - old best | CI | E3 - m1 | new - old |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        v, lam, _ = r["cell"]
        print(f"| {v / V_DOM:.2f} | {lam:g} | {short(r['old'])} ({family(r['old'])}) | {short(r['e3'])} | {short(r['new'])} "
              f"| {fmt(*r['e3_old'])} | {side(r)} | {fmt(*r['e3_m1'])} | {fmt(*r['new_old'])} |")
    above, covers, below = counts(results)
    ref = REFERENCE_8X25[label]
    print(f"\nSetting {label}, E3 pick - old best: CI above 0 in {above}, covering 0 in {covers}, below 0 in {below} of "
          f"{len(results)} cells (8 x 25, Round 12: {ref[0]} / {ref[1]} / {ref[2]}{text['counts_ref'](label)}).")


def print_decomposition(results_by_setting):
    print("\n## Decomposition of E3 pick - old best on eval (run means, group units)\n")
    print("| setting | v/vdom | lam | E3 pick - old best | d payoff | contact 2v dE | home c dA | infection -L dI |")
    print("|---|---|---|---|---|---|---|---|")
    for label, results in results_by_setting.items():
        for r in results:
            v, lam, _ = r["cell"]
            print(f"| {label} | {v / V_DOM:.2f} | {lam:g} | {short(r['e3'])} - {short(r['old'])} | {r['d_payoff']:+.0f} "
                  f"| {r['contact']:+.0f} | {r['home']:+.0f} | {r['infection']:+.0f} |")


def read_network(network):
    """Gate and read one network's folder. Prints the gate lines; returns {setting: results} or exits on a gate fail."""
    folder = DATA / network
    results_by_setting, gate_ok = {}, True
    for label, (infix, key) in SETTINGS.items():
        data = load(network, folder, f"{infix}_signal")
        e3 = load(network, folder, f"{infix}_e3")
        compared, differ = merge_e3(data, e3)
        never_n, never_bad = never_vs_random_ne(data)
        old_rules = ALL_RULES + e1_names(network, key) + E2_RULES
        cells = sorted(set(data["validation"]) | set(data["eval"]))
        done = [c for c in cells if all(complete(network, data, s, c, old_rules + E3_RULES + ["random_ne"]) for s in RUNS)]
        print(f"Setting {label} gate: G1 {len(done)} of {len(cells)} cells complete (expect 8 of 8); "
              f"G2 {differ} of {compared} pairing rows differ (expect 0 of {8 * WORLDS * 3 * sum(RUNS.values())}); "
              f"G3 {never_bad} of {never_n} runs with rule_never != random_ne (expect 0 of {8 * WORLDS * sum(RUNS.values())})")
        if len(done) != 8 or len(cells) != 8 or differ or never_bad or compared != 8 * WORLDS * 3 * sum(RUNS.values()):
            gate_ok = False
            continue
        results_by_setting[label] = read_setting(data["validation"], data["eval"], old_rules, E3_RULES)
    if not gate_ok:
        raise SystemExit("gate failed: nothing is read.")
    return results_by_setting


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--network", choices=sorted(TEXT), default="uniform10")
    network = parser.parse_args().network
    text = TEXT[network]
    results_by_setting = read_network(network)

    for label, results in results_by_setting.items():
        print_setting(label, results, text)
    verdict, above, below, n = replication(results_by_setting)
    print(f"\nReplication reading (0.75 v_dom, settings I and II together): E3 pick - old best CI above 0 in {above} "
          f"of {n} cells, below 0 in {below} -> E3 {verdict.upper()} on {text['name']} "
          f"(holds: >= 5 above and none below; fails: <= 2 above; else partial).")
    if text["meaning"] is not None:
        print(f"Fixed interpretation (DECISIONS 'Explore 1 reading'): {verdict} -> {text['meaning'][verdict]}.")
    picks = sorted({short(r["e3"]) for results in results_by_setting.values() for r in results})
    print(f"E3 picks on {text['name']}: {', '.join(picks)} ({text['picks_ref']}).")
    print_decomposition(results_by_setting)


if __name__ == "__main__":
    main()
