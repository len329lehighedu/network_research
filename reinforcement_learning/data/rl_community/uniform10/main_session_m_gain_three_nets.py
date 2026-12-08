"""Main-session check (saved data only): the best m rule (picked on validation) minus pure Nash (rule_never) on eval,
world-paired bootstrap, on the ring and uniform10, all 16 cells. Prints mean [95% CI], worlds ahead / 20."""
import glob, re
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
rng = np.random.default_rng(11)
M = re.compile(r'^rule_cases_m\d+$')
def load(net, split, v, lam, setting):
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{R}{net}/community_rules_{net}_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv'))
    assert len(fs) == 20
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    return df.pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
for net in ['ring10', 'uniform10']:
    for setting in ['I', 'II']:
        for v in ['04750', '07125']:
            out = []
            for lam in ['0000', '0025', '0050', '0100']:
                val, ev = load(net, 'validation', v, lam, setting), load(net, 'eval', v, lam, setting)
                bm = val[[c for c in val.columns if M.match(c)]].mean().idxmax()
                w = (ev[bm] - ev['rule_never']).groupby('world').mean().values
                b = w[rng.integers(0, 20, (10000, 20))].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
                out.append(f'{bm[11:]} {w.mean():+.0f} [{lo:+.0f}, {hi:+.0f}], {(w > 0).sum()}/20')
            print(f'{net:9s} {setting:2s} v{v}: ' + ' | '.join(out))
