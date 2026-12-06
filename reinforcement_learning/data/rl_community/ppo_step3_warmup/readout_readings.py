# Readings of the critic warm-up readout (DECISIONS 2026-12-05 "Critic warm-up readout", fixed before the run).
# Run from the repo root:
#   PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/ppo_step3_warmup/readout_readings.py [dir]
#   G0 gates  : every job's first batch equals the saved update 0 (gate_first) and its policy did not move (gate_frozen);
#               critic EV over the last 10 warm-up updates >= (the lambda_GAE 0.8 E1-start runs' EV over their last
#               50 updates, same cell, mean of 4 seeds) - 0.05 in >= 14/16 jobs. Otherwise: no reading.
#   R1 (decides step 2): E1-N gap g = mean A(rotate) - mean A(stay) under lambda_GAE 0.8 with the warmed critic, payoff
#               units, 4 seeds pooled per cell, 95% CI by world bootstrap (20 training worlds, 2000 draws).
#               CI above 0 in >= 3 of 4 cells -> a calibrated critic pulls back toward E1: run step 2 (full warm-up train).
#               CI covering 0 in >= 3 of 4 cells -> no restoring force even when calibrated: skip step 2.
#               CI below 0 in >= 3 of 4 cells -> contradicts the deviation diagnostic: check the critic first.
#               Otherwise -> Le Minh decides.
#   R2 (supporting): the same gap under lambda_GAE 1.0 (return-to-go - V) next to the deviation diagnostic's own gain
#               per pre-emptive day (sign flipped: rotating vs skipping); the gap in batch-normalized units (what PPO
#               uses); the O0-low and O>=1 gaps; the one-update change of P(rotate) with the warmed critic vs the
#               cold-critic replay (O0 N2.2 / N3.0 / N3.5 / O1 N0: -0.045 / -0.023 / -0.019 / -0.019, N3.0 drops 16/16).
import re
import sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reinforcement_learning/data/rl_community/ppo_step3_warmup")
REF = Path("reinforcement_learning/data/rl_community/ppo_step3_e1")
DEV = REF / "diag_deviation" / "summary_deviation.md"
LAMS = (0.0, 0.025, 0.05, 0.1)
CLASSES = ("E1-N", "O0-low", "O>=1")
COLD = np.array([-0.045, -0.023, -0.019, -0.019])            # ppo_step3_gae/readings_update0_push.txt, lambda_GAE 0.8
BOOT = 2000
streams = np.random.SeedSequence(4242).spawn(len(LAMS))      # one bootstrap stream per cell


def dev_per_day(lam):
    """Own gain per pre-emptive day of SKIPPING, setting I 0.50 cell lam, from summary_deviation.md (column 8)."""
    for line in DEV.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] == f"I 0.50/{lam:g} e1_m1_n2.20":
            return float(cells[7])
    return np.nan


def gap(stats, worlds, cls, idx=None):
    """Pooled mean A(rotate) - mean A(stay) of class cls; stats (runs, 3, 4); idx = bootstrap run rows."""
    s = stats[:, cls] if idx is None else stats[idx, cls]
    tot = s.sum(0)
    return tot[0] / tot[1] - tot[2] / tot[3] if tot[1] > 0 and tot[3] > 0 else np.nan


def world_boot(stats, worlds, cls, rng):
    """95% CI of gap by resampling the 20 training worlds (all runs of a drawn world come along)."""
    ids = np.unique(worlds)
    rows = {w: np.nonzero(worlds == w)[0] for w in ids}
    draws = []
    for _ in range(BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        draws.append(gap(stats, worlds, cls, np.concatenate([rows[w] for w in pick])))
    return np.nanpercentile(draws, [2.5, 97.5])


def fmt(g, ci):
    return f"{g:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


jobs = {}
for f in sorted(D.glob("readout_v04750_lam*_eps010_seed*.npz")):
    m = re.search(r"lam(\d{4})_eps010_seed(\d)", f.name)
    jobs[(int(m.group(1)) / 1000, int(m.group(2)))] = np.load(f)
print(f"## Jobs found: {len(jobs)}/16 in {D}\n")

print("## G0 gates\n")
ev_ok = 0
for lam in LAMS:
    ref_ev = np.mean([np.genfromtxt(REF / f"community_ppo_v04750_lam{round(lam * 1000):04d}_eps010_ent0b60sige1_lr0.003_seed{s}_curve.csv",
                                    delimiter=",", names=True)["explained_variance"][-50:].mean() for s in range(4)])
    for s in range(4):
        z = jobs.get((lam, s))
        if z is None:
            continue
        last = z["warmup_ev"][-10:].mean()
        ok = last >= ref_ev - 0.05
        ev_ok += ok
        print(f"lam{lam:<5g} seed{s}: first batch = saved update 0 {bool(z['gate_first'])} | policy frozen {bool(z['gate_frozen'])} | "
              f"EV first 10 / last 10 {z['warmup_ev'][:10].mean():.3f} / {last:.3f} (ref {ref_ev:.3f} - 0.05) {'OK' if ok else 'LOW'}")
gates = (len(jobs) == 16 and all(bool(z["gate_first"]) and bool(z["gate_frozen"]) for z in jobs.values()) and ev_ok >= 14)
print(f"\nG0: {'PASS' if gates else 'FAIL / incomplete'} (EV ok in {ev_ok}/{len(jobs)} jobs)\n")

print("## Gaps A(rotate) - A(stay), 4 seeds pooled, 95% CI by world bootstrap\n")
print("| lam | E1-N decisions rot / stay | R1: E1-N gap, lam_GAE 0.8 (payoff) | E1-N gap, lam_GAE 1.0 (payoff) | "
      "deviation: rotate vs skip, per pre-emptive day | E1-N gap, normalized (SD units) | O0-low gap, lam_GAE 0.8 | O>=1 gap, lam_GAE 0.8 |")
print("|---|---|---|---|---|---|---|---|")
r1 = []
for i, lam in enumerate(LAMS):
    zs = [jobs[(lam, s)] for s in range(4) if (lam, s) in jobs]
    if not zs:
        continue
    rng = np.random.default_rng(streams[i])
    worlds = np.concatenate([z["run_world"] for z in zs])
    st = {v: np.concatenate([z[f"stats_{v}"] for z in zs]) for v in ("g08raw", "g08norm", "g10raw")}
    n = st["g08raw"][:, 0].sum(0)
    res = {}
    for v, c in (("g08raw", 0), ("g10raw", 0), ("g08norm", 0), ("g08raw", 1), ("g08raw", 2)):
        res[(v, c)] = (gap(st[v], worlds, c), world_boot(st[v], worlds, c, rng))
    g, ci = res[("g08raw", 0)]
    r1.append("above" if ci[0] > 0 else "below" if ci[1] < 0 else "covers")
    print(f"| {lam:g} | {int(n[1])} / {int(n[3])} | {fmt(g, ci)} | {fmt(*res[('g10raw', 0)])} | {-dev_per_day(lam):+.2f} | "
          f"{fmt(*res[('g08norm', 0)])} | {fmt(*res[('g08raw', 1)])} | {fmt(*res[('g08raw', 2)])} |")

print("\n## One PPO step with the warmed critic (mean of the jobs per cell); cold critic (update-0 replay): "
      "-0.045 / -0.023 / -0.019 / -0.019, N3.0 drops in 16/16\n")
all_d = []
for lam in LAMS:
    zs = [jobs[(lam, s)] for s in range(4) if (lam, s) in jobs]
    if not zs:
        continue
    d = np.array([z["probe_after"] - z["probe_before"] for z in zs])
    all_d.append(d)
    pushes = np.array([z["push"] for z in zs]).mean(0)
    print(f"lam{lam:<5g}: dP(O0 N2.2 / N3.0 / N3.5 / O1 N0) " + " ".join(f"{x:+.4f}" for x in d.mean(0)) +
          f" | N3.0 drops in {int((d[:, 1] < 0).sum())}/{len(zs)} | push E1-N / O0-low / O>=1 " +
          " ".join(f"{x:+.4f}" for x in pushes) + f" | kl {np.mean([float(z['one_update_kl']) for z in zs]):.5f}")
if all_d:
    d = np.concatenate(all_d)
    print(f"all jobs: dP " + " ".join(f"{x:+.4f}" for x in d.mean(0)) + f"; N3.0 drops in {int((d[:, 1] < 0).sum())}/{len(d)}")

print("\n## R1 verdict\n")
if not gates:
    print("No reading: G0 did not pass (or jobs missing).")
else:
    above, covers, below = r1.count("above"), r1.count("covers"), r1.count("below")
    verdict = ("a calibrated critic pulls back toward E1 -> run step 2 (full warm-up train)" if above >= 3 else
               "no restoring force even when calibrated -> skip step 2" if covers >= 3 else
               "contradicts the deviation diagnostic -> check the critic first" if below >= 3 else
               "mixed -> Le Minh decides")
    print(f"E1-N gap CI above 0 / covers 0 / below 0 in {above} / {covers} / {below} of 4 cells -> {verdict}")
