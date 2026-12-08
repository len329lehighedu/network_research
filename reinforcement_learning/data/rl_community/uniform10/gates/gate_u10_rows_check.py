"""Checks for gate_u10_rows.sh. Expected values come from SAVED files (Round 11-12 data, e3_diag, ring10 step 2e)
or from hand counts; never from the code under test."""
import csv
import sys
from pathlib import Path

import numpy as np

OUTD = Path(sys.argv[1])
SAVED = Path("reinforcement_learning/data/rl_community")
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def same_rows(new_path, saved_path, runs=(0, 1)):
    """Every (run, policy) row of the new file equals the saved row, column by column (as written)."""
    if not new_path.exists():
        return False, "no new file"
    new = {(r["run"], r["policy"]): r for r in rows(new_path)}
    old = {(r["run"], r["policy"]): r for r in rows(saved_path) if int(r["run"]) in runs}
    if set(new) != set(old):
        return False, f"row keys differ: {len(new)} new vs {len(old)} saved"
    new_cols, old_cols = set(next(iter(new.values()))), set(next(iter(old.values())))
    # Round 11 files predate the Round 12 detection columns (gate_2c compared on the common columns for that reason);
    # any other column difference fails.
    extra = new_cols - old_cols
    if old_cols - new_cols or extra - {"detect_prob", "detect_delay"}:
        return False, f"columns differ: {sorted(new_cols ^ old_cols)}"
    if extra and any((r["detect_prob"], r["detect_delay"]) != ("1.0", "0") for r in new.values()):
        return False, "Round 12 detection columns not at their default (1.0, 0)"
    cols = new_cols & old_cols
    bad = [(k, c) for k in new for c in cols - {"split"} if new[k][c] != old[k][c]]
    note = f" (+ {sorted(extra)} = default, not in the Round 11 file)" if extra else ""
    return not bad, f"{len(new)} rows x {len(cols)} columns, {len(bad)} cells differ{note}" + (f", e.g. {bad[0]}" if bad else "")


def compare(name, stem, saved):
    ok, detail = same_rows(OUTD / f"{stem}_r2.csv", saved)
    check(name, ok, detail)


# C1: 8 x 25 with the edited code = saved rows (runs 0-1 of the saved 25 / 50-run files); same column set.
for name, stem in (("C1a 8x25 step 2 rules", "community_rules_validation_v04750_lam0050_eps010_w00_d120"),
                   ("C1b 8x25 signal I", "community_rules_validation_v04750_lam0050_eps010_w00_d120_signal"),
                   ("C1c 8x25 signal II", "community_rules_validation_v04750_lam0050_eps010_w00_d120_p050_lag2_signal"),
                   ("C1d 8x25 E3 II eval", "community_rules_eval_v07125_lam0100_eps010_w00_d120_p050_lag2_e3")):
    compare(name, stem, SAVED / f"{stem}.csv")
compare("C1e 8x25 E3 I eval = e3_diag", "community_rules_eval_v04750_lam0000_eps010_w00_d120_e3",
        SAVED / "e3_diag/e3_eval_v04750_lam0000_eps010_w00_d120_setI.csv")

# C2: ring10 with the edited code = the saved step 2e rows.
for name, stem in (("C2a ring signal I val", "community_rules_ring10_validation_v07125_lam0025_eps010_w03_d120_signal"),
                   ("C2b ring signal II eval", "community_rules_ring10_eval_v04750_lam0100_eps010_w07_d120_p050_lag2_signal"),
                   ("C2c ring E3 I eval", "community_rules_ring10_eval_v07125_lam0050_eps010_w12_d120_e3"),
                   ("C2d ring E3 II val", "community_rules_ring10_validation_v07125_lam0000_eps010_w19_d120_p050_lag2_e3")):
    compare(name, stem, SAVED / "ring10" / f"{stem}.csv")

# C3: uniform10 files.
stem = "community_rules_uniform10_validation_v07125_lam0100_eps010_w00_d120"
plain, e3_i, e3_ii = (OUTD / f"{stem}{s}_r2.csv" for s in ("", "_e3", "_p050_lag2_e3"))
check("C3a uniform10 file names", plain.exists() and e3_i.exists() and e3_ii.exists(),
      ", ".join(p.name for p in (plain, e3_i, e3_ii) if p.exists()))
if plain.exists() and e3_i.exists() and e3_ii.exists():
    P, EI, EII = rows(plain), rows(e3_i), rows(e3_ii)
    check("C3b network column = uniform10", all(r.get("network") == "uniform10" for r in P + EI + EII))
    # rule_always rotates every community every day: 10 per day.
    always = [r for r in P if r["policy"] == "rule_always"]
    vals = {int(x) for r in always for x in r["rotating_path"].split(";")}
    check("C3c rule_always rotates 10 communities", vals == {10}, f"rotating_path values {sorted(vals)}")
    # Hand: never / m1 / m2 + 15 E3 rows = 18 rule rows per run in each E3 file.
    n_rules = {f: sum(r["policy"].startswith("rule_") and r["run"] == "0" for r in R) for f, R in (("I", EI), ("II", EII))}
    check("C3d 18 rule rows per run in E3 files", n_rules == {"I": 18, "II": 18}, str(n_rules))

    def get(R, run, pol, col="group_payoff"):
        return next(r[col] for r in R if r["run"] == run and r["policy"] == pol)
    pairs = all(get(P, run, "rule_never") == get(P, run, "random_ne") for run in ("0", "1"))
    cross = all(get(P, run, pol, col) == get(EI, run, pol, col)
                for run in ("0", "1") for pol in ("rule_never", "rule_cases_m1", "rule_cases_m2")
                for col in ("group_payoff", "rotating_path"))
    check("C3e uniform10 pairing rows (never = random_ne; never/m1/m2 plain = E3 I)", pairs and cross)
    check("C3f setting II m1 differs from setting I m1",
          any(get(EI, run, "rule_cases_m1", "rotating_path") != get(EII, run, "rule_cases_m1", "rotating_path")
              for run in ("0", "1")))
    # Same world seeds as the ring: initial infected count 10 (5% of 200) in every row.
    check("C3g initial infected 10", {r["initial_infected"] for r in P} == {"10"})
    # The uniform10 world is not the ring world: some payoff differs from the saved ring10 row of the same seed
    # (validation, 0.75 v_dom, lambda 0.1, world 0, E3 setting I file).
    ring = {(r["run"], r["policy"]): r["group_payoff"] for r in
            rows(SAVED / "ring10/community_rules_ring10_validation_v07125_lam0100_eps010_w00_d120_e3.csv")
            if r["run"] in ("0", "1")}
    check("C3h uniform10 rows differ from the ring10 rows of the same seed",
          any(ring[(r["run"], r["policy"])] != r["group_payoff"] for r in EI))
    nr = [float(get(P, run, "no_recommendation")) for run in ("0", "1")]
    check("C3i payoffs finite", all(np.isfinite(nr)), f"{nr}")

# C4: guard.
text = (OUTD / "c4a.log").read_text()
check("C4 E1 refused before the uniform10 n_star grid", "no n_star grid for network 'uniform10'" in text,
      text.strip().splitlines()[-1][:110] if text.strip() else "empty log")
check("C4 no file from the guard", not list(OUTD.glob("*_w01_*.csv")))

# C5: compare_world_once refuses a uniform10 world under the 8 x 25 label.
from reinforcement_learning.rl_recommender import compare_world_once
from reinforcement_learning.run_community_rules import world_and_seeds
(graph, comm, init, groups, _, _), seeds = world_and_seeds("validation", 0, 1, network="uniform10")
try:
    compare_world_once(graph, comm, init, groups, None, 10, seeds[0], 0.04, 0.2, 10.0, 0.05, 0.07125, rl_belief="b1",
                       behavior="v3", include_community_rules=True, network="default")
    check("C5 label mismatch refused", False, "no error")
except ValueError as error:
    check("C5 label mismatch refused", "has 8 communities, this world has 10" in str(error), str(error))

print("ALL PASS" if ok_all else "SOME FAIL")
