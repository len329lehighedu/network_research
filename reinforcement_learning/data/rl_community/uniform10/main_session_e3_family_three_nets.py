"""Main-session diagnostic, after the explore 1 reading (NOT part of any fixed reading; saved data only).
Every E3 rule minus m1 at 0.75 v_dom on the three networks, as the mean of the 4 lambda cells.
Eval: mean with a world bootstrap CI (each world's difference averaged over the 4 cells first; * CI above 0, - below).
Validation: mean only. Question: does E3 fail on 10 x 20 because no E3 rule is good, or because the validation pick
cannot find the good one?"""
import glob
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
LAMS = ['0000', '0025', '0050', '0100']
rng = np.random.default_rng(97)
def files(net, split, lam, setting):
    if net == '8x25':
        if setting == 'I':
            return sorted(glob.glob(f'{R}e3_diag/e3_{split}_v07125_lam{lam}_eps010_w*_d120_setI.csv'))
        if split == 'validation':
            return sorted(glob.glob(f'{R}e3_diag/e3_validation_v07125_lam{lam}_eps010_w*_d120_p050_lag2.csv'))
        return sorted(glob.glob(f'{R}community_rules_eval_v07125_lam{lam}_eps010_w*_d120_p050_lag2_e3.csv'))
    suf = '_p050_lag2' if setting == 'II' else ''
    return sorted(glob.glob(f'{R}{net}/community_rules_{net}_{split}_v07125_lam{lam}_eps010_w*_d120{suf}_e3.csv'))
out = {}
for net in ['8x25', 'ring10', 'uniform10']:
    for setting in ['I', 'II']:
        for split in ['validation', 'eval']:
            per_world = []
            for lam in LAMS:
                fs = files(net, split, lam, setting); assert len(fs) == 20, (net, setting, split, lam, len(fs))
                t = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs]) \
                      .pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
                e3 = [c for c in t.columns if c.startswith('rule_e3_')]; assert len(e3) == 15
                per_world.append(t[e3].sub(t['rule_cases_m1'], axis=0).groupby('world').mean())
            w = sum(per_world) / len(LAMS)  # world x rule, mean over the 4 cells
            for rule in w.columns:
                x = w[rule].values
                if split == 'eval':
                    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
                    mark = '*' if lo > 0 else ('-' if hi < 0 else ' ')
                    out[(setting, split, rule[8:], net)] = f'{x.mean():+5.0f} [{lo:+5.0f}, {hi:+5.0f}]{mark}'
                else:
                    out[(setting, split, rule[8:], net)] = f'{x.mean():+5.0f}'
rules = sorted({k[2] for k in out}, key=lambda r: (float(r.split('_')[0][1:]), float(r.split('_')[1][1:])))
for setting in ['I', 'II']:
    for split in ['eval', 'validation']:
        print(f'\n## Setting {setting}, {split}: E3 rule - m1 at 0.75 v_dom, mean of the 4 lambda cells')
        print('| rule | 8x25 | ring | uniform10 |\n|---|---|---|---|')
        for r in rules:
            print(f'| {r} | ' + ' | '.join(out[(setting, split, r, n)] for n in ['8x25', 'ring10', 'uniform10']) + ' |')
