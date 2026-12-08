"""Main-session re-check of step 1 from raw files, own code: keep counts from the saved greedy maps (N <= 3.5),
eval pick - E1 rule and pick - m1, world-paired bootstrap."""
import glob
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
D = R + 'ppo_r13_step1/'
LAMS = ['0000', '0025', '0050', '0100']
rng = np.random.default_rng(7)
def boot(d, B=10000):
    w = d.values; m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
for tag, name in [('ent003b60sige1', 'own'), ('ent003b60sige1grp', 'group')]:
    keep = 0; where = []
    for lam in LAMS:
        for s in range(4):
            z = np.load(f'{D}community_ppo_v04750_lam{lam}_eps010_{tag}_lr0.003_seed{s}.npz')
            ns = z['map_neighbor']; assert str(z['reward']) == name and float(z['entropy_coef']) == 0.003
            row = z['greedy_map_by_neighbor'][ns <= 3.5 + 1e-9, 0, :]
            k = bool(row.any()); keep += k
            if k: where.append(min(ns[ns <= 3.5 + 1e-9][row.any(1)]))
    print(f'{name}: keep {keep}/16, lowest N where kept: {sorted(where)}  (map_neighbor {list(ns)})')
for lam in LAMS:
    rules = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff'])
                       for f in sorted(glob.glob(f'{R}community_rules_eval_v04750_lam{lam}_eps010_w*_d120_signal.csv'))])
    rules = rules.pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
    out = []
    for tag in ['ent003b60sige1', 'ent003b60sige1grp']:
        p = pd.read_csv(f'{D}community_ppo_eval_v04750_lam{lam}_eps010_{tag}_d120.csv').set_index(['world', 'run'])['group_payoff']
        assert len(p) == 1000 and p.index.isin(rules.index).all()
        for ref in ['rule_e1_m1_n2.20', 'rule_cases_m1']:
            m, lo, hi = boot((p - rules.loc[p.index, ref]).groupby('world').mean())
            out.append(f'{tag[-3:] if tag.endswith("grp") else "own"} - {ref[5:]} {m:+4.0f} [{lo:+4.0f}, {hi:+4.0f}]')
    print(f'lam{lam}: ' + ' | '.join(out))
