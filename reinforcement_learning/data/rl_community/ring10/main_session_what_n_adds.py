"""Saved data only. Per network and cell: gain of the best m rule over pure Nash, and what the neighbor signal adds:
best E1 - best m and E3 pick - best m (validation picks, eval world-paired bootstrap)."""
import glob
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
rng = np.random.default_rng(5)
def boot(d, B=10000):
    w = d.groupby('world').mean().values; m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5]); tag = '*' if lo > 0 else ('-' if hi < 0 else ' ')
    return f'{w.mean():+5.0f} [{lo:+5.0f},{hi:+5.0f}]{tag}'
def load(net, split, v, lam, s):
    suf = '_p050_lag2' if s == 'II' else ''
    if net == 'ring':
        pats = [f'{R}ring10/community_rules_ring10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_{k}.csv' for k in ('signal', 'e3')]
    else:
        pats = [f'{R}community_rules_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv']
        pats.append(f'{R}community_rules_{split}_v{v}_lam{lam}_eps010_w*_d120_p050_lag2_e3.csv' if s == 'II'
                    else f'{R}e3_diag/e3_{"eval" if split == "eval" else "val"}_v{v}_lam{lam}_eps010_w*_d120_setI.csv')
    fs = [f for p in pats for f in sorted(glob.glob(p))]
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    df['policy'] = df['policy'].str.replace('^rule_', '', regex=True)
    return df.drop_duplicates(['world', 'run', 'policy']).pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
print('| net | set | v | lam | best m (gain over NE) | best E1 - best m | E3 pick - best m |')
for net in ['8x25', 'ring']:
    for s in ['I', 'II']:
        for v in ['04750', '07125']:
            for lam in ['0000', '0025', '0050', '0100']:
                val, ev = load(net, 'validation', v, lam, s), load(net, 'eval', v, lam, s)
                vm = val.mean()
                fam = lambda pre: vm[[c for c in vm.index if c.startswith(pre)]].idxmax()
                m, e1 = fam('cases_m'), fam('e1_')
                e3s = [c for c in vm.index if c.startswith('e3_')]
                e3 = vm[e3s].idxmax() if len(e3s) == 15 else None
                gain = (ev[m] - ev['never']).mean()
                row = f'| {net} | {s} | {int(v)/9500:.2f} | {int(lam)/1000:g} | {m} ({gain:+.0f}) | {e1}: {boot(ev[e1] - ev[m])} | '
                row += f'{e3}: {boot(ev[e3] - ev[m])} |' if e3 else 'n/a |'
                print(row)
