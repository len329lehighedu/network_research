"""Main-session re-check of Q2 / D-b (step 4's toggle on 8x25, ring10, uniform10) from the raw files, own code.

Does not import readings_net.py, e3_wait.py or network_communities.py: pandas + numpy only.
Checks, per network and cell (0.75 v_dom; settings I, II x lambda 0.1, 0):
  1. effects rows = states rows (world, run, day, community); every state has O in {1, 2} and day <= 106;
  2. e3_rotates = 1 iff O >= m + c * N (the base E3 rule, as the base run decided it);
  3. on the 10x20 networks, (m, c) = the validation pick over the 15 E3 rules, from the saved rule rows;
  4. N terciles recomputed (numpy quantiles 1/3, 2/3; ties to the lower bin) = n_cut_points.csv;
  5. R1 (low - high, world-paired), R2 (high N), matched N (N above the 8x25 cell's q2) and 10x20 - 8x25 at high N
     for k's 14-day saving (= - effect_k_infected_14), world bootstrap with this script's own seed;
     the means are compared with readings_e3_why_net.txt (must be equal to 2 decimals), the intervals are printed.
Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_net/verify_main_session.py \
        > reinforcement_learning/data/rl_community/e3_why_net/verify_main_session.txt
"""
import glob, re
import numpy as np, pandas as pd

RL = 'reinforcement_learning/data/rl_community/'
FOLDERS = {'8x25': RL + 'e3_why_v2/', 'ring10': RL + 'e3_why_net/ring10/', 'uniform10': RL + 'e3_why_net/uniform10/'}
CELLS = [('I', 0.1, '0100'), ('I', 0.0, '0000'), ('II', 0.1, '0100'), ('II', 0.0, '0000')]
KEYS = ['world', 'run', 'day', 'community']
rng = np.random.default_rng(80808)


def boot(per_world, B=10000):
    w = np.asarray(per_world, float)
    m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(x):
    return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'


def load(net, setting, lam_tag):
    cell = f'v07125_lam{lam_tag}_set{setting}'
    eff = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{FOLDERS[net]}effects_{cell}_w*.csv'))], ignore_index=True)
    st = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{FOLDERS[net]}states_{cell}_w*.csv'))], ignore_index=True)
    assert eff['world'].nunique() == 20 and st['world'].nunique() == 20
    same = eff[KEYS].reset_index(drop=True).equals(st[KEYS].reset_index(drop=True))
    cuts = pd.read_csv(f'{FOLDERS[net]}n_cut_points.csv').set_index('cell').loc[cell]
    return cell, eff, same, (float(cuts['q1']), float(cuts['q2']))


def e3_validation_pick(net, setting, lam_tag):
    """The best of the 15 E3 rules on validation run means (group payoff), from the saved rule rows."""
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{RL}{net}/community_rules_{net}_validation_v07125_lam{lam_tag}_eps010_w*_d120{suf}_e3.csv'))
    assert len(fs) == 20, (net, setting, lam_tag, len(fs))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    means = df[df['policy'].str.startswith('rule_e3_')].groupby('policy')['group_payoff'].mean()
    assert len(means) == 15
    m, c = re.match(r'rule_e3_m([\d.]+)_c([\d.]+)', means.idxmax()).groups()
    return float(m), float(c)


# Means printed by the fixed readings, to compare with
readings = open(RL + 'e3_why_net/readings_e3_why_net.txt').read()
saved = {}
for block in readings.split('=== setting ')[1:5]:
    setting, lam = re.match(r'(I+), lambda ([\d.]+)', block).groups()
    for part in block.split('  -- ')[1:]:
        net = part.split(':')[0]
        if net not in FOLDERS:
            continue
        saved[(net, setting, float(lam))] = dict(
            r1=float(re.search(r'R1 low - high, k 14-day saving: ([+-][\d.]+)', part).group(1)),
            r2=float(re.search(r'R2 high N, k 14-day saving: +([+-][\d.]+)', part).group(1)),
            matched=float(re.search(r'k 14-day saving ([+-][\d.]+) \[', part.split('matched N')[1]).group(1)))
    for net in ('ring10', 'uniform10'):
        d = re.search(net + r' - 8x25, high N, k infected person-days saved, 14 days +([+-][\d.]+)', block)
        saved[(net, setting, float(lam))]['diff'] = float(d.group(1))

n_bad, max_ci = 0, 0.0
for setting, lam, lam_tag in CELLS:
    print(f'=== setting {setting}, lambda {lam:g}, 0.75 v_dom')
    data = {net: load(net, setting, lam_tag) for net in FOLDERS}
    q2_8x25 = None
    high_world = {}
    for net, (cell, eff, same, (q1s, q2s)) in data.items():
        m, c = float(eff['m'].iloc[0]), float(eff['c'].iloc[0])
        ok_o = eff['own'].isin([1, 2]).all() and (eff['day'] <= 106).all()
        rule = (eff['own'] >= m + c * eff['neighbor'] - 1e-9).astype(int)
        ok_rule = (rule == eff['e3_rotates']).all() and eff['m'].nunique() == 1 and eff['c'].nunique() == 1
        pick = e3_validation_pick(net, setting, lam_tag) if net != '8x25' else None
        ok_pick = pick is None or pick == (m, c)
        n = eff['neighbor'].to_numpy()
        q1, q2 = np.quantile(n, [1 / 3, 2 / 3])
        ok_cut = abs(q1 - q1s) < 1e-9 and abs(q2 - q2s) < 1e-9
        if net == '8x25':
            q2_8x25 = q2
        b = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
        eff = eff.assign(save=-eff['effect_k_infected_14'], bin=b)
        wm = eff.groupby(['bin', 'world'])['save'].mean().unstack(0)  # world x bin
        assert wm.notna().all().all()
        r1 = boot(wm[0] - wm[2]); r2 = boot(wm[2])
        above = eff[eff['neighbor'] > q2_8x25]
        mt = boot(above.groupby('world')['save'].mean())
        high_world[net] = wm[2]
        sv = saved[(net, setting, lam)]
        ok_means = all(abs(round(x, 2) - sv[k]) < 1e-9 for x, k in [(r1[0], 'r1'), (r2[0], 'r2'), (mt[0], 'matched')])
        print(f'  {net:9s} E3 ({m:g}, {c:g}) {len(eff)} states | rows=states {same} | O in 1-2, day<=106 {ok_o} | '
              f'e3_rotates = rule {ok_rule} | E3 = validation pick {"n/a" if pick is None else ok_pick} | '
              f'cut points {q1:.2f}/{q2:.2f} equal {ok_cut}')
        print(f'            R1 low - high {fmt(r1)} | R2 high N {fmt(r2)} | matched N ({len(above)} states) {fmt(mt)} | '
              f'means = readings {ok_means}')
        n_bad += not all([same, ok_o, ok_rule, ok_pick, ok_cut, ok_means])
    for net in ('ring10', 'uniform10'):
        d = boot(high_world[net] - high_world['8x25'])
        ok = abs(round(d[0], 2) - saved[(net, setting, lam)]['diff']) < 1e-9
        n_bad += not ok
        print(f'  {net} - 8x25 at high N, k 14-day saving {fmt(d)} | mean = readings {ok}')
print(f'\nChecks failed: {n_bad} (expect 0)')
