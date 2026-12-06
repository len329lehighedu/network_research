"""D10 stage 2 gate S2-3: the repo runner's --e3-rules rows = the stage 1 scratch rows, run for run, every column.

Jobs: validation worlds 0 and 19 x the 8 setting II cells x 25 runs (jobs_gate.txt), written here by
run_community_rules.py --e3-rules. Compared with e3_diag/e3_validation_*_w{00,19}_*.csv (stage 1, run_e3_validation.py):
every rule row (never, m1, m2, 15 E3) and every column of the stage 1 file. PASS = 0 differences over 16 x 25 x 18 rows.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/gate_stage2/compare_gate.py
"""
import csv
import glob
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
rows = diffs = files = 0
first = []
for path in sorted(glob.glob(str(HERE / "community_rules_validation_*_p050_lag2_e3.csv"))):
    files += 1
    cell = Path(path).name.removeprefix("community_rules_validation_").removesuffix("_d120_p050_lag2_e3.csv")
    old = {(r["run"], r["policy"]): r for r in csv.DictReader(open(STAGE1 / f"e3_validation_{cell}_d120_p050_lag2.csv"))}
    new = [r for r in csv.DictReader(open(path)) if r["policy"].startswith("rule_")]
    assert {(r["run"], r["policy"]) for r in new} == set(old), f"row sets differ in {cell}"
    for r in new:
        o = old[r["run"], r["policy"]]
        rows += 1
        for col, val in o.items():
            same = r[col] == val
            if not same:
                try:
                    same = float(r[col]) == float(val)
                except ValueError:
                    pass
            if not same:
                diffs += 1
                if len(first) < 5:
                    first.append((cell, r["run"], r["policy"], col, val, r[col]))
print(f"S2-3 gate: {files} files, {rows} rule rows, {diffs} differing cells (every stage 1 column) -> "
      + ("PASS" if files == 16 and rows == 16 * 25 * 18 and diffs == 0 else "FAIL"), first)
