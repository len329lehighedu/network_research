"""Main-session check of step 2f's comparator (2026-12-08, saved data only).

Why: step 2f's fixed reading compares PPO with the ring's best rule picked on validation over ALL rules, E3
included. Round 12's PPO test on 8x25 compared with the best rule WITHOUT E3 (E3 did not exist yet). So the
report's '0 of 8 on the ring vs 3 of 8 on 8x25' mixes two comparators. This script puts both networks on both.

(A) Ring, 0.75 v_dom: the E3 pick against the best earlier rule (no E3), on validation and on eval.
    Shows why the validation-picked best rule is E3 in all 8 cells although E3 fails on eval.
(B) Ring, 0.75 v_dom: PPO against the best rule without E3 and with E3, and against m1, eval, world bootstrap.
    'beats' = CI above 0 AND PPO - m1 mean above 0 (DECISIONS 'Step 2f reading amendment').
(C) 8x25, 0.75 v_dom, from Report 12's published tables (not recomputed here):
    without E3 = Report 12 3b (PPO - best rule); with E3 = minus Report 12 3c 'E3 - PPO', since the best rule of
    all families is E3 in all 8 cells at 0.75 (Report 12 3e).
"""
import glob, re
import numpy as np, pandas as pd

R = 'reinforcement_learning/data/rl_community/'
OLD = re.compile(r'^rule_(always|never|first_T\d+|cases_m\d+|e1_.*|e2_.*)$')
E3 = re.compile(r'^rule_e3_')
rng = np.random.default_rng(97531)
LAMS = ['0000', '0025', '0050', '0100']


def boot(d, B=10000):
    """Mean and 95% interval of a per-world difference, resampling worlds."""
    w = d.values
    m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def rules(split, lam, setting):
    """Ring rule payoffs at 0.75 v_dom, one row per (world, run), one column per rule."""
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{R}ring10/community_rules_ring10_{split}_v07125_lam{lam}_eps010_w*_d120{suf}_signal.csv')) + \
         sorted(glob.glob(f'{R}ring10/community_rules_ring10_{split}_v07125_lam{lam}_eps010_w*_d120{suf}_e3.csv'))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    # never / m1 / m2 appear in both files with equal rows (pairing), keep one
    df = df.drop_duplicates(['world', 'run', 'policy'])
    return df.pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')


def ppo(lam, setting):
    suf = '_p050_lag2' if setting == 'II' else ''
    p = pd.read_csv(f'{R}ppo_ring10/community_ppo_eval_v07125_lam{lam}_eps010_ent0b60sig_ring10{suf}_d120.csv')
    assert (p['network'] == 'ring10').all() and len(p) == 1000
    return p.set_index(['world', 'run'])['group_payoff']


print('## (A) Ring, 0.75 v_dom: E3 pick - best earlier rule (no E3), run means on validation and on eval')
print('| setting | lam | best earlier rule | E3 pick | validation | eval |')
print('|---|---|---|---|---|---|')
for setting in ['I', 'II']:
    for lam in LAMS:
        val, ev = rules('validation', lam, setting), rules('eval', lam, setting)
        old = [c for c in val.columns if OLD.match(c)]
        e3 = [c for c in val.columns if E3.match(c)]
        assert len(e3) == 15
        vm, em = val.mean(), ev.mean()
        ob, ep = vm[old].idxmax(), vm[e3].idxmax()
        print(f'| {setting} | {int(lam) / 1000:g} | {ob[5:]} | {ep[5:]} | {vm[ep] - vm[ob]:+.0f} | {em[ep] - em[ob]:+.0f} |')

print()
print('## (B) Ring, 0.75 v_dom: PPO pick - best rule, eval, world-paired (mean [95% CI])')
print('| setting | lam | best rule without E3 | PPO - it | best rule with E3 | PPO - it | PPO - m1 |')
print('|---|---|---|---|---|---|---|')
count = {'without E3': [0, 0], 'with E3': [0, 0]}  # [CI above 0, beats]
for setting in ['I', 'II']:
    for lam in LAMS:
        p = ppo(lam, setting)
        val, ev = rules('validation', lam, setting), rules('eval', lam, setting)
        assert set(p.index) == set(ev.index)
        ev = ev.loc[p.index]
        old = [c for c in val.columns if OLD.match(c)]
        b_old, b_all = val[old].mean().idxmax(), val.mean().idxmax()
        m1 = boot((p - ev['rule_cases_m1']).groupby('world').mean())
        cells = []
        for key, b in [('without E3', b_old), ('with E3', b_all)]:
            m, lo, hi = boot((p - ev[b]).groupby('world').mean())
            count[key][0] += lo > 0
            count[key][1] += (lo > 0) and (m1[0] > 0)
            cells.append(f'{b[5:]} | {m:+.0f} [{lo:+.0f}, {hi:+.0f}]')
        print(f'| {setting} | {int(lam) / 1000:g} | {cells[0]} | {cells[1]} | {m1[0]:+.0f} [{m1[1]:+.0f}, {m1[2]:+.0f}] |')
for key, (a, b) in count.items():
    print(f'Ring, best rule {key}: CI above 0 in {a} of 8 cells; beats (and PPO - m1 mean > 0) in {b} of 8')

print()
print('## (C) 8x25, 0.75 v_dom, Report 12 published values (PPO - best rule; with E3 = minus 3c E3 - PPO)')
r12_without = {  # Report 12 3b, PPO - best rule (no E3), mean [lo, hi]
    ('I', 0): (-22, -238, 207), ('I', .025): (27, -218, 277), ('I', .05): (-48, -243, 144), ('I', .1): (-288, -471, -95),
    ('II', 0): (60, -217, 346), ('II', .025): (443, 195, 703), ('II', .05): (390, 191, 580), ('II', .1): (191, 59, 334)}
r12_e3_minus_ppo = {  # Report 12 3c, E3 - PPO, mean [lo, hi]
    ('I', 0): (399, 100, 702), ('I', .025): (317, 80, 535), ('I', .05): (444, 264, 636), ('I', .1): (319, 143, 467),
    ('II', 0): (237, 52, 411), ('II', .025): (-54, -251, 128), ('II', .05): (-91, -271, 112), ('II', .1): (-14, -195, 154)}
a_wo = sum(lo > 0 for _, lo, _ in r12_without.values())
a_w = sum(-hi > 0 for _, _, hi in r12_e3_minus_ppo.values())  # PPO - E3 interval = [-hi, -lo]
print(f'8x25, best rule without E3: CI above 0 in {a_wo} of 8 cells (Round 12: setting II lambda 0.025 / 0.05 / 0.1)')
print(f'8x25, best rule with E3 (= E3 in all 8 cells): CI above 0 in {a_w} of 8 cells')
