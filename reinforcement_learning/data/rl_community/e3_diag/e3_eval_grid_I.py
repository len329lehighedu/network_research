"""POST-HOC for SETTING I (not fixed before; 2026-12-05 17:35 after reading e3_eval_readings_I.py): every E3 rule on EVAL, no selection.

Per setting I cell: each E3 rule minus m1 (eval run means), the count of E3 rules above m1 and above the old best
(validation pick), the PPO-like rule E3 (0.5, 1) minus m1 with its world CI, and the rotating shares on eval of
the E3 pick, PPO I and m1. Also E3 pick - m1 on validation vs eval (did it move like PPO or like m2?).
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_diag/e3_eval_grid_I.py
"""
import runpy
from pathlib import Path

ns = runpy.run_path(str(Path(__file__).resolve().parent / "e3_eval_readings_I.py"), run_name="e3_eval_grid_I")
val, ev, picks, d8, E3 = ns["val"], ns["ev"], ns["picks"], ns["d8"], ns["E3_RULES"]
run_mean, paired, fmt, V_DOM = ns["run_mean"], ns["paired"], ns["fmt"], ns["V_DOM"]
print("\n\n######## POST-HOC grid on eval ########")
for cell, (old, e3, new) in picks.items():
    e = ev[cell]
    m1 = run_mean(e, "rule_cases_m1")
    s = {p: run_mean(e, p) for p in E3}
    print(f"\n{cell[0] / V_DOM:.2f}/{cell[1]:g}: E3 > m1 {sum(x > m1 for x in s.values())}/15, > old best "
          f"({old.removeprefix('rule_')}) {sum(x > run_mean(e, old) for x in s.values())}/15 | E3 (0.5, 1) - m1 "
          f"{fmt(*paired(e, 'rule_e3_m0.5_c1.00', 'rule_cases_m1'))} | E3 pick - m1 val {run_mean(val[cell], e3) - run_mean(val[cell], 'rule_cases_m1'):+.0f}"
          f" -> eval {s[e3] - m1:+.0f} | rot eval E3 / PPO / m1 {run_mean(e, e3, 'rotating_share'):.3f} / "
          f"{run_mean(e, 'ppo', 'rotating_share'):.3f} / {run_mean(e, 'rule_cases_m1', 'rotating_share'):.3f}")
    print("   (c = 0.5 .. 1.5)")
    for m in (0.5, 1, 1.5):
        print(f"   m {m:<4g}" + "".join(f"{s[f'rule_e3_m{m:g}_c{c:.2f}'] - m1:+8.0f}" for c in (0.5, 0.75, 1, 1.25, 1.5)))
