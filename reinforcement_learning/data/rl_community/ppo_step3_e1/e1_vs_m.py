# Scratch: one more eval column for the E1 start check: pick - rule cases_m (the m of the start rule, i.e. what E1
# minus its pre-emptive part is). Also E1 rule - cases_m on eval (the gap a drift back would give up), world-paired.
import csv
from collections import defaultdict
from pathlib import Path
from reinforcement_learning.summarize_community_rules import load, run_mean, paired, fmt, V_DOM, SIGNAL_SETTINGS

out = Path("reinforcement_learning/data/rl_community")
e1_dir, neutral_dir = out / "ppo_step3_e1", out / "ppo_step3_sig"
CELLS = [("I", 0.0475, 0.0, "e1_m1_n2.20"), ("I", 0.0475, 0.025, "e1_m1_n2.20"), ("I", 0.0475, 0.05, "e1_m1_n2.20"),
         ("I", 0.0475, 0.1, "e1_m1_n2.20"), ("I", 0.07125, 0.1, "e1_m2_n2.64"), ("II", 0.0475, 0.025, "e1_m1_n1.56"),
         ("II", 0.0475, 0.1, "e1_m1_n1.56")]


def read_eval(path):
    rows = defaultdict(list)
    for r in csv.DictReader(open(path)):
        rows[int(r["world"])].append(r)
    return rows


data = {label: load(out, 120, suffix) for label, (suffix, key) in SIGNAL_SETTINGS.items()}
print("| set | v/v_dom | lam | E1 - cases_m | pick - cases_m | neutral - cases_m |")
print("|---|---|---|---|---|---|")
for label, v, lam, rule in CELLS:
    det = "" if label == "I" else "_p050_lag2"
    tag = f"v{round(v * 1e5):05d}_lam{round(lam * 1000):04d}_eps010"
    ev = dict(data[label]["eval"][(v, lam, 0.01)])
    ev["e1ppo"] = read_eval(e1_dir / f"community_ppo_eval_{tag}_ent0b60sige1{det}_d120.csv")
    ev["neutral"] = read_eval(neutral_dir / f"community_ppo_eval_{tag}_ent0b60sig{det}_d120.csv")
    m = "rule_cases_m" + rule[4]
    print(f"| {label} | {v / V_DOM:.2f} | {lam:g} | {fmt(*paired(ev, 'rule_' + rule, m))} | "
          f"{fmt(*paired(ev, 'e1ppo', m))} | {fmt(*paired(ev, 'neutral', m))} |")
