"""Round 13 step 2f readings: the Round 12 D9 PPO on the 10 x 20 ring.

The reading was fixed in DECISIONS 'Step 2f PPO on the ring' (2026-12-07, before the batch):
  R1 D3 on the ring: PPO pick (evaluate's validation pick of 4 seeds x greedy / sampled) - ring best rule
     (validation pick over always / first T / m / E1 with the ring grid / E2 / E3) on eval, world-paired 95% CI;
     match = CI contains 0 or lies above 0 (upper >= 0), beats = CI above 0; k/8 per setting next to Round 12's
     match 3/8 (I) and 6/8 (II).
  R2 PPO - m1 and PPO - E3 pick per cell.
  R3 map shape, as Round 12's ppo_step3_sig/check_ii.py: networks whose greedy play rotates at O = 1 when N = 0 but
     not when N = 1 (follow 0.6, T = 0), of 32 per setting (Round 12: 2/32 I, 23/32 II); and networks that rotate at
     O = 0 for some N <= 3.5 (N on a 0.05 grid, follow 0.6, T = 0).
  Interpretation over the 8 cells at 0.75 v_dom (both settings): PPO beats the ring best rule in >= 3 -> 'PPO finds
  more on the ring'; in <= 1 -> 'nothing beyond the simple rules on the ring'; 2 -> partial.
  Amendment (DECISIONS 'Step 2f reading amendment', before any data): a cell counts as 'beats' only if PPO - best
  rule has its CI above 0 AND PPO - m1 has a mean above 0 (a PPO that only equals m1 must not 'beat' a validation pick
  that falls below m1 on eval). The strict count (PPO - m1 CI above 0 as well) is printed for information only.
Gate before reading: 64 npz, 16 eval files; every eval file has 20 worlds x 50 runs, network ring10 and the setting's
detection; its (world, run) keys are the rule files' keys.

The pure parts (d3_rows, map_shape) are checked on the saved Round 12 8 x 25 data by a scratch gate: D8 rules +
ppo_step3_sig must give match 3/8 and 6/8 and Round 12's PPO - best rule CIs; the 64 Round 12 networks must give
2/32 and 23/32, and none rotates at O = 0 for N 0-3; with the amendment Round 12 has 3 beats at 0.75 (setting II
lambda 0.025 / 0.05 / 0.1) and 0 strict.

From the repository root (repo code; the PPO functions used are identical to the frozen copy's):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_ring10/ppo_ring10_readings.py \
        > reinforcement_learning/data/rl_community/ppo_ring10/readings_ppo_ring10.txt
"""
import csv
import glob
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np

from reinforcement_learning.community_ppo import load_networks, mlp_forward, signal_policy_inputs
from reinforcement_learning.summarize_community_rules import V_DOM, fmt, paired, pick_best, run_mean

HERE = Path(__file__).resolve().parent
RING = HERE.parent / "ring10"
spec = importlib.util.spec_from_file_location("ring10_readings", RING / "ring10_readings.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

TAG = "ent0b60sig_ring10"
SETTINGS = {"I": ("", (1.0, 0)), "II": ("_p050_lag2", (0.5, 2))}
ROUND12_MATCH = {"I": 3, "II": 6}
ROUND12_RAISE = {"I": 2, "II": 23}
N_GRID = np.round(np.arange(0.0, 3.5 + 1e-9, 0.05), 2)


def cell_tag(cell):
    v, lam, eps = cell
    return f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"


def ppo_eval_rows(folder, cell, tag):
    """{world: [rows]} of a cell's PPO eval file, or None if the file is missing."""
    path = Path(folder) / f"community_ppo_eval_{cell_tag(cell)}_{tag}_d120.csv"
    if not path.exists():
        return None
    out = defaultdict(list)
    for row in csv.DictReader(open(path, encoding="utf-8")):
        out[int(row["world"])].append(row)
    return out


def d3_rows(val, ev, candidates, e3_rules=None):
    """R1 / R2 for every cell that has PPO eval rows under ev[cell]['ppo'].

    val, ev: {cell: {policy: {world: [rows]}}}; candidates: the rules the best rule is picked from (validation run
    means). Returns one dict per cell: best rule, E3 pick (if e3_rules), and the world-paired (mean, (low, high), k)
    of PPO - best, PPO - m1 and PPO - E3 pick; match = PPO - best upper >= 0; beats = PPO - best lower > 0 and
    PPO - m1 mean > 0 (the amendment); strict = beats and PPO - m1 lower > 0.
    """
    out = []
    for cell in sorted(ev):
        if "ppo" not in ev[cell]:
            continue
        scores = {p: run_mean(val[cell], p) for p in candidates}
        best = pick_best(scores, candidates)
        e = ev[cell]
        row = {"cell": cell, "best": best, "ppo_best": paired(e, "ppo", best), "ppo_m1": paired(e, "ppo", "rule_cases_m1"),
               "chosen": next(iter(e["ppo"].values()))[0]["chosen_run"][-5:] + " " + next(iter(e["ppo"].values()))[0]["chosen_mode"]}
        if e3_rules:
            e3 = pick_best({p: run_mean(val[cell], p) for p in e3_rules}, e3_rules)
            row.update(e3=e3, ppo_e3=paired(e, "ppo", e3))
        low, high = row["ppo_best"][1]
        m1_mean, (m1_low, _m1_high) = row["ppo_m1"][0], row["ppo_m1"][1]
        beats = low > 0 and m1_mean > 0
        row.update(match=high >= 0, beats=beats, strict=beats and m1_low > 0)
        out.append(row)
    return out


def rotate_prob(params, own, follow, neighbor):
    """P(rotate) of a signal network at one state (trend 0)."""
    x = signal_policy_inputs(np.array([own]), np.array([follow]), np.array([neighbor]), np.array([0.0]))
    return float(1 / (1 + np.exp(-mlp_forward(params, x)[0].ravel()[0])))


def map_shape(npz_paths, n_max=3.5):
    """R3 over the given networks: (raise, o0, n): rotate at O = 1 when N = 0 but not N = 1 (follow 0.6), as
    check_ii; rotate at O = 0 for some N <= n_max on N_GRID (follow 0.6); number of networks."""
    raise_n = o0 = 0
    for path in npz_paths:
        params = load_networks(path)[0]
        raise_n += rotate_prob(params, 1, 0.6, 0.0) > 0.5 and rotate_prob(params, 1, 0.6, 1.0) < 0.5
        o0 += any(rotate_prob(params, 0, 0.6, n) > 0.5 for n in N_GRID if n <= n_max + 1e-9)
    return raise_n, o0, len(npz_paths)


def main():
    npz = sorted(glob.glob(str(HERE / f"community_ppo_*_{TAG}*_lr*_seed*.npz")))
    evals = sorted(glob.glob(str(HERE / f"community_ppo_eval_*_{TAG}*_d120.csv")))
    print(f"Gate: {len(npz)} npz (expect 64), {len(evals)} eval files (expect 16)")
    results, gate_ok = {}, len(npz) == 64 and len(evals) == 16
    for label, (infix, (p, delay)) in SETTINGS.items():
        data = rr.load(rr.HERE, f"{infix}_signal")
        rr.merge_e3(data, rr.load(rr.HERE, f"{infix}_e3"))
        val, ev = data["validation"], data["eval"]
        old_rules = rr.ALL_RULES + rr.e1_names("ring10", (p, delay)) + rr.E2_RULES
        bad = []
        for cell in sorted(ev):
            rows = ppo_eval_rows(HERE, cell, TAG + infix)
            if rows is None:
                bad.append(f"{cell_tag(cell)} missing")
                continue
            keys = {(w, r["run"]) for w, rs in rows.items() for r in rs}
            rule_keys = {(w, r["run"]) for w, rs in ev[cell]["rule_cases_m1"].items() for r in rs}
            flat = [r for rs in rows.values() for r in rs]
            if not (len(rows) == 20 and all(len(rs) == 50 for rs in rows.values()) and keys == rule_keys
                    and all(r.get("network") == "ring10" and float(r["detect_prob"]) == p and int(r["detect_delay"]) == delay
                            for r in flat)):
                bad.append(f"{cell_tag(cell)} rows / keys / network / detection")
            ev[cell]["ppo"] = rows
        print(f"Gate setting {label}: {8 - len(bad)} of 8 eval files complete and paired" + (f"; {bad}" if bad else ""))
        gate_ok &= not bad
        results[label] = d3_rows(val, ev, old_rules + rr.E3_RULES, rr.E3_RULES)
    if not gate_ok:
        raise SystemExit("gate failed: nothing is read.")

    for label, rows in results.items():
        print(f"\n## Setting {label}: PPO pick vs the ring's best rule (incl. E3), eval, world-paired (mean [95% CI], worlds ahead / 20)\n")
        print("| v/vdom | lam | PPO pick | best rule | PPO - best | D3 | PPO - m1 | E3 pick | PPO - E3 pick |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            v, lam, _ = r["cell"]
            d3 = "beats (strict)" if r["strict"] else "beats" if r["beats"] else "match" if r["match"] else "below"
            print(f"| {v / V_DOM:.2f} | {lam:g} | {r['chosen']} | {rr.short(r['best'])} | {fmt(*r['ppo_best'])} | {d3} "
                  f"| {fmt(*r['ppo_m1'])} | {rr.short(r['e3'])} | {fmt(*r['ppo_e3'])} |")
        print(f"\nSetting {label}: match (CI upper >= 0) {sum(r['match'] for r in rows)}/8, beats (CI above 0 and PPO - m1 "
              f"mean > 0) {sum(r['beats'] for r in rows)}/8, strict (PPO - m1 CI above 0 too) {sum(r['strict'] for r in rows)}/8 "
              f"(Round 12, 8 x 25, vs the best D8 rule: match {ROUND12_MATCH[label]}/8)")

    print("\n## Map shape (R3; greedy, follow 0.6, T 0)\n")
    for label, (infix, _) in SETTINGS.items():
        paths = [x for x in npz if (f"_{TAG}{infix}_lr" in x)]
        raise_n, o0, n = map_shape(paths)
        print(f"Setting {label}: own-case threshold rises with N (rotate at O = 1, N = 0, not at N = 1) in {raise_n}/{n} "
              f"networks (Round 12: {ROUND12_RAISE[label]}/32); rotate at O = 0 for some N <= 3.5 in {o0}/{n}")

    high = [r for rows in results.values() for r in rows if abs(r["cell"][0] - 0.07125) < 1e-12]
    beats = sum(r["beats"] for r in high)
    strict = sum(r["strict"] for r in high)
    verdict = ("PPO FINDS MORE ON THE RING (distil its map)" if beats >= 3 else
               "NOTHING BEYOND THE SIMPLE RULES ON THE RING" if beats <= 1 else "PARTIAL")
    print(f"\nFixed reading (0.75 v_dom, settings I and II together): PPO beats the ring best rule in {beats} of "
          f"{len(high)} cells (CI above 0 and PPO - m1 mean > 0) -> {verdict} (>= 3 more; <= 1 nothing beyond; 2 partial). "
          f"Strict count (PPO - m1 CI above 0 too), for information: {strict} of {len(high)}.")


if __name__ == "__main__":
    main()
