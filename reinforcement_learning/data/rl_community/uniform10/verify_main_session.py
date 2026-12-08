"""Main-session re-check of explore 1 (uniform10) from the raw CSVs, own code (adapted from ring10/verify_main_session.py).
Pick per family on validation run means; judge on eval with a world-paired bootstrap:
  MAIN  E3 pick - old best (8 cells x 2 settings), counts above / covers / below 0;
  S1    best E1 - best m at 0.50 v_dom (family picks on validation);
  S2    E3 pick - m1 infected person-days at 0.75 v_dom (eval run means)."""
import glob, re
import numpy as np, pandas as pd
D = 'reinforcement_learning/data/rl_community/uniform10/'
OLD = re.compile(r'^rule_(always|never|first_T\d+|cases_m\d+|e1_.*|e2_.*)$')
E3 = re.compile(r'^rule_e3_'); E1 = re.compile(r'^rule_e1_'); M = re.compile(r'^rule_cases_m\d+$')
def load(split, v, lam, setting, col):
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{D}community_rules_uniform10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv')) + \
         sorted(glob.glob(f'{D}community_rules_uniform10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_e3.csv'))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'network', col]) for f in fs])
    assert (df['network'] == 'uniform10').all()
    df = df.drop_duplicates(['world', 'run', 'policy'])  # never / m1 / m2 appear in both files
    return df.pivot_table(index=['world', 'run'], columns='policy', values=col)
rng = np.random.default_rng(4321)
def boot(d, B=10000):
    w = d.values; m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def side(lo, hi): return 'above' if lo > 0 else ('below' if hi < 0 else 'covers')
main, s1 = {}, {}
for setting in ['I', 'II']:
    for v in ['04750', '07125']:
        for lam in ['0000', '0025', '0050', '0100']:
            val, ev = load('validation', v, lam, setting, 'group_payoff'), load('eval', v, lam, setting, 'group_payoff')
            assert val.groupby('world').size().eq(25).all() and val.index.get_level_values(0).nunique() == 20
            assert ev.groupby('world').size().eq(50).all() and ev.index.get_level_values(0).nunique() == 20
            old = [p for p in val.columns if OLD.match(p)]; e3 = [p for p in val.columns if E3.match(p)]
            assert len(e3) == 15
            vm = val.mean(); ob = vm[old].idxmax(); ep = vm[e3].idxmax()
            m, lo, hi = boot((ev[ep] - ev[ob]).groupby('world').mean()); s = side(lo, hi)
            main.setdefault((setting, v), []).append(s)
            line = f'{setting:2s} v{v} lam{lam}: old {ob:20s} E3 {ep:18s} E3-old {m:+5.0f} [{lo:+5.0f}, {hi:+5.0f}] {s:6s}'
            if v == '04750':
                be1 = vm[[p for p in old if E1.match(p)]].idxmax(); bm = vm[[p for p in old if M.match(p)]].idxmax()
                m2, lo2, hi2 = boot((ev[be1] - ev[bm]).groupby('world').mean()); s1.setdefault(setting, []).append(side(lo2, hi2))
                line += f' | S1 {be1[5:]} - {bm[5:]} {m2:+5.0f} [{lo2:+5.0f}, {hi2:+5.0f}]'
            else:
                inf = load('eval', v, lam, setting, 'infected_person_days').mean()
                line += f' | S2 infected p-d E3 - m1 {inf[ep] - inf["rule_cases_m1"]:+6.1f}'
            print(line)
for k, s in main.items(): print('MAIN', k, 'above/covers/below =', s.count('above'), s.count('covers'), s.count('below'))
for k, s in s1.items(): print('S1 (0.50)', k, 'above/covers/below =', s.count('above'), s.count('covers'), s.count('below'))
