# Gate (fixed before the batch): the frozen code with entropy 0 must reproduce the first 2 update rows of the saved
# Round 12 curves exactly (own reward = ppo_step3_e1, group reward = ppo_step3_group); with entropy 0.003 the
# update-0 row (played before any update) must equal entropy 0's, the bonus must be recorded, and update 1 must differ.
# Run from the repo root: python3 reinforcement_learning/data/rl_community/ppo_r13_step1/gate_smoke_check.py
import csv, glob
R = "reinforcement_learning/data/rl_community"
S = f"{R}/ppo_r13_step1/gate_smoke"


def rows(path, n=2):
    with open(path) as fh:
        return [line.rstrip("\n") for line in fh][: n + 1]   # header + n update rows


def curve(d):
    (path,) = glob.glob(f"{S}/{d}/*_curve.csv")
    return path


ok = True
for d, saved in [("own0_l0", f"{R}/ppo_step3_e1/community_ppo_v04750_lam0000_eps010_ent0b60sige1_lr0.003_seed0_curve.csv"),
                 ("own0_l1", f"{R}/ppo_step3_e1/community_ppo_v04750_lam0100_eps010_ent0b60sige1_lr0.003_seed1_curve.csv"),
                 ("grp0_l0", f"{R}/ppo_step3_group/community_ppo_v04750_lam0000_eps010_ent0b60sige1grp_lr0.003_seed0_curve.csv"),
                 ("grp0_l1", f"{R}/ppo_step3_group/community_ppo_v04750_lam0100_eps010_ent0b60sige1grp_lr0.003_seed1_curve.csv")]:
    same = rows(curve(d)) == rows(saved)
    ok &= same
    print(f"{d}: rows 0-1 identical to saved {saved.split('/')[-2]}: {same}")
for d0, d3 in [("own0_l0", "own3_l0"), ("grp0_l0", "grp3_l0")]:
    a = list(csv.DictReader(open(curve(d0))))
    b = list(csv.DictReader(open(curve(d3))))
    play_same = all(a[0][k] == b[0][k] for k in ("mean_payoff", "rotating_share"))
    bonus = float(b[0]["entropy_coef_used"]) == 0.003 and float(a[0]["entropy_coef_used"]) == 0.0
    upd_differs = a[1]["mean_payoff"] != b[1]["mean_payoff"] or a[1]["entropy"] != b[1]["entropy"]
    ok &= play_same and bonus and upd_differs
    print(f"{d3}: update-0 play = entropy 0's {play_same} | bonus recorded 0.003 {bonus} | update 1 differs {upd_differs} "
          f"(entropy {a[1]['entropy'][:7]} vs {b[1]['entropy'][:7]})")
print("GATE PASS" if ok else "GATE FAIL")
