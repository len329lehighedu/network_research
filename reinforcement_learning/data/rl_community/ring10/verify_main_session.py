"""Main-session re-check of step 2e (ring) from the raw CSVs, own code.
Pick per family on validation run means; judge E3 pick - old best on eval, world-paired bootstrap."""
import glob, re, sys
import numpy as np, pandas as pd
D = 'reinforcement_learning/data/rl_community/ring10/'
OLD = re.compile(r'^rule_(always|never|first_T\d+|cases_m\d+|e1_.*|e2_.*)$')
E3 = re.compile(r'^rule_e3_')
def load(split, v, lam, setting):
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{D}community_rules_ring10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv')) + \
         sorted(glob.glob(f'{D}community_rules_ring10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_e3.csv'))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    df = df.drop_duplicates(['world', 'run', 'policy'])  # never / m1 / m2 appear in both files
    return df.pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
rng = np.random.default_rng(1234)
def boot(diff_by_world, B=10000):
    w = diff_by_world.values
    idx = rng.integers(0, len(w), (B, len(w)))
    m = w[idx].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
counts = {}
for setting in ['I', 'II']:
    for v in ['04750', '07125']:
        for lam in ['0000', '0025', '0050', '0100']:
            val, ev = load('validation', v, lam, setting), load('eval', v, lam, setting)
            assert val.groupby('world').size().eq(25).all() and len(val.index.get_level_values(0).unique()) == 20
            assert ev.groupby('world').size().eq(50).all() and len(ev.index.get_level_values(0).unique()) == 20
            old = [p for p in val.columns if OLD.match(p)]; e3 = [p for p in val.columns if E3.match(p)]
            assert len(e3) == 15
            vm = val.mean()
            ob = vm[old].idxmax(); ep = vm[e3].idxmax()
            d = (ev[ep] - ev[ob]).groupby('world').mean()
            m, lo, hi = boot(d)
            dm1 = (ev[ep] - ev['rule_cases_m1']).groupby('world').mean()
            m1m, m1lo, m1hi = boot(dm1)
            side = 'above' if lo > 0 else ('below' if hi < 0 else 'covers')
            counts.setdefault((setting, v), []).append(side)
            print(f'{setting:2s} v{v} lam{lam}: old {ob:22s} E3 {ep:20s} E3-old {m:+5.0f} [{lo:+5.0f}, {hi:+5.0f}] {side:6s} | E3-m1 {m1m:+5.0f} [{m1lo:+5.0f}, {m1hi:+5.0f}]')
for k, s in counts.items():
    print(k, 'above/covers/below =', s.count('above'), s.count('covers'), s.count('below'))
