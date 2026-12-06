"""Morning read of the step 3 night batch (ppo_step3_sig), readings (a)-(c) fixed in D9.

(a) eval: PPO (validation pick) - the setting's best rule (validation pick among every
    rule family, E1 / E2 included), world-paired bootstrap; D3 bar = CI upper >= 0 in 8/8.
(b) setting I: new PPO - step 1 C PPO (ppo_step1_b60) on the same eval runs; greedy
    P(rotate) vs N at O = 0 (and O = 1) for the chosen network and all 4 seeds.
(c) setting II: PPO - best rule II (in (a)); PPO II - PPO I, paired across batches.
Plus: pairing checks, collapse count per cell (validation rotating share of each seed).
"""
import csv
import glob
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np

from reinforcement_learning.summarize_community_rules import (ALL_RULES, E2_RULES, M_RULES, SIGNAL_SETTINGS, V_DOM,
                                                              e1_rules, fmt, load, paired, paired_across, pick_best,
                                                              run_mean, world_means)

ROOT = Path("reinforcement_learning/data/rl_community")
NIGHT = ROOT / "ppo_step3_sig"
STEP1 = ROOT / "ppo_step1_b60"
spec = importlib.util.spec_from_file_location("ppo_frozen", NIGHT / "community_ppo_frozen.py")
ppo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppo)

DET = {"I": "", "II": "_p050_lag2"}


def cell_tag(cell):
    v, lam, eps = cell
    return f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps{round(eps * 1000):03d}"


def add_rows(cell_data, policy, path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        cell_data[policy][int(r["world"])].append(r)
    return rows


def p_rotate(params, cases, follow, neighbor, trend=0.0):
    x = ppo.signal_policy_inputs(np.array([cases]), np.array([follow]), np.array([neighbor]), np.array([trend]))
    logits, _ = ppo.mlp_forward(params, x)
    return float(1 / (1 + np.exp(-logits.ravel()[0])))


MISSING = set()
data = {label: load(ROOT, 120, suffix) for label, (suffix, _k) in SIGNAL_SETTINGS.items()}
results = {}
print("## Pairing checks (eval): PPO rows cover exactly rule_never's (world, run) pairs\n")
for label in ("I", "II"):
    for cell in sorted(data[label]["eval"]):
        ev = data[label]["eval"][cell]
        tag = cell_tag(cell)
        night = NIGHT / f"community_ppo_eval_{tag}_ent0b60sig{DET[label]}_d120.csv"
        if not night.exists():
            print(f"- {label} {tag}: NO PPO EVAL FILE YET"); MISSING.add((label, cell)); continue
        rows = add_rows(ev, "ppo", night)
        add_rows(ev, "ppo1", STEP1 / f"community_ppo_eval_{tag}_ent0b60_d120.csv")
        keys = lambda p: sorted((w, int(r["run"])) for w, rs in ev[p].items() for r in rs)
        ok = keys("ppo") == keys("rule_never") == keys("ppo1")
        det = {(r["detect_prob"], r["detect_delay"], r["signal"]) for r in rows}
        print(f"- {label} {tag}: {len(rows)} rows, pairs match {ok}, (detect_prob, delay, signal) {det}, "
              f"chosen {rows[0]['chosen_run'].split('_lr0.003_')[1]} {rows[0]['chosen_mode']}")

for label, (suffix, key) in SIGNAL_SETTINGS.items():
    e1 = e1_rules(key)
    candidates = ALL_RULES + e1 + E2_RULES
    print(f"\n## (a) Setting {label}: PPO - best rule on eval (world-paired), D3 bar CI upper >= 0\n")
    print("| v/vdom | lam | best rule | PPO - best rule | PPO - best m | PPO - best E1 | PPO - never | rot PPO / best "
          "| same path as best |")
    print("|---|---|---|---|---|---|---|---|---|")
    passes = 0
    for cell in sorted(data[label]["eval"]):
        if (label, cell) in MISSING: continue
        val, ev = data[label]["validation"][cell], data[label]["eval"][cell]
        scores = {p: run_mean(val, p) for p in candidates}
        best, bm, be1 = pick_best(scores, candidates), pick_best(scores, M_RULES), pick_best(scores, e1)
        d = paired(ev, "ppo", best)
        passes += d[1][1] >= 0
        rot = [run_mean(ev, p, "rotating_share") for p in ("ppo", best)]
        same = np.mean([a["rotating_path"] == b["rotating_path"]
                        for w in ev["ppo"] for a, b in zip(sorted(ev["ppo"][w], key=lambda r: int(r["run"])),
                                                           sorted(ev[best][w], key=lambda r: int(r["run"])))])
        results[label, cell] = dict(best=best, d=d)
        print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {best.removeprefix('rule_')} | {fmt(*d)} "
              f"| {fmt(*paired(ev, 'ppo', bm))} | {fmt(*paired(ev, 'ppo', be1))} | {fmt(*paired(ev, 'ppo', 'rule_never'))} "
              f"| {rot[0]:.3f} / {rot[1]:.3f} | {same:.2f} |")
    print(f"\nD3 (CI upper >= 0): {passes}/{8 - sum(l == label for l, _ in MISSING)}")

print("\n## (b) Setting I: new PPO (O, N, T) - step 1 C PPO (O only), same eval runs\n")
print("| v/vdom | lam | new - step 1 | rot new / step 1 |")
print("|---|---|---|---|")
for cell in sorted(data["I"]["eval"]):
    ev = data["I"]["eval"][cell]
    rot = [run_mean(ev, p, "rotating_share") for p in ("ppo", "ppo1")]
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {fmt(*paired(ev, 'ppo', 'ppo1'))} | {rot[0]:.3f} / {rot[1]:.3f} |")

print("\n## (c) PPO II - PPO I (same runs, each setting's own pick); and PPO II - step 1 C (true O)\n")
print("| v/vdom | lam | PPO II - PPO I | PPO II - step 1 C | best rule II - best rule I |")
print("|---|---|---|---|---|")
for cell in sorted(data["II"]["eval"]):
    if ("II", cell) in MISSING: continue
    ev1, ev2 = data["I"]["eval"][cell], data["II"]["eval"][cell]
    b1, b2 = results["I", cell]["best"], results["II", cell]["best"]
    print(f"| {cell[0] / V_DOM:.2f} | {cell[1]:g} | {fmt(*paired_across(ev2, 'ppo', ev1, 'ppo'))} "
          f"| {fmt(*paired_across(ev2, 'ppo', ev1, 'ppo1'))} | {fmt(*paired_across(ev2, b2, ev1, b1))} |")

print("\n## Seeds: validation greedy / sampled payoff and greedy rotating share (collapse = greedy share < 0.02)\n")
for label in ("I", "II"):
    for cell in sorted(data[label]["eval"]):
        rows = [r for p in sorted(glob.glob(str(NIGHT / f"community_ppo_{cell_tag(cell)}_ent0b60sig{DET[label]}_lr*_val.csv")))
                for r in csv.DictReader(open(p))]
        by_seed = defaultdict(dict)
        for r in rows:
            by_seed[int(r["seed_id"])][r["mode"]] = (float(r["val_payoff"]), float(r["val_rotating_share"]))
        never = run_mean(data[label]["validation"][cell], "rule_never")
        collapsed = sum(s["greedy"][1] < 0.02 for s in by_seed.values())
        print(f"- {label} {cell[0] / V_DOM:.2f}/{cell[1]:g}: collapsed {collapsed}/4; gain over never, greedy/sample (share): "
              + "; ".join(f"s{k} {s['greedy'][0] - never:+.0f}/{s['sample'][0] - never:+.0f} ({s['greedy'][1]:.3f})"
                          for k, s in sorted(by_seed.items())))

print("\n## (b) Greedy P(rotate) vs N (T = 0) at O = 0 and O = 1, follow 0.45 / 0.70 / 0.95\n")
NS = (0.0, 1.0, 2.0, 3.0)
for label in ("I", "II"):
    print(f"setting {label}: per cell, chosen network first (*), then the other seeds; entries P at N = {NS}")
    for cell in sorted(data[label]["eval"]):
        if (label, cell) in MISSING: continue
        chosen = next(iter(data[label]["eval"][cell]["ppo"].values()))[0]["chosen_run"]
        e1_like = 0
        lines = []
        for path in sorted(glob.glob(str(NIGHT / f"community_ppo_{cell_tag(cell)}_ent0b60sig{DET[label]}_lr*_seed*.npz"))):
            params, _ = ppo.load_networks(path)
            name = Path(path).stem
            o0 = [[p_rotate(params, 0, f, n) for n in NS] for f in (0.45, 0.70, 0.95)]
            o1 = [[p_rotate(params, 1, f, n) for n in NS] for f in (0.45, 0.70, 0.95)]
            e1_like += max(max(r) for r in o0) > 0.5
            if name == chosen:
                lines.insert(0, f"    * {name[-5:]} O=0: " + " | ".join("/".join(f"{p:.2f}" for p in r) for r in o0)
                             + "   O=1: " + " | ".join("/".join(f"{p:.2f}" for p in r) for r in o1))
        print(f"  {cell[0] / V_DOM:.2f}/{cell[1]:g}: seeds rotating at O=0 for some N, follow: {e1_like}/4")
        print("\n".join(lines))
