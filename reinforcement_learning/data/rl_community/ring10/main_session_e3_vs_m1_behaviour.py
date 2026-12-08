"""Cheap check (saved data only): at 0.75 v_dom, how does the E3 pick differ from m1 on eval, ring vs 8x25?
Rotating share, infected person-days, attendance, final follow rate; run means (E3 - m1)."""
import glob
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
COLS = ['world', 'run', 'policy', 'group_payoff', 'rotating_share', 'infected_person_days', 'attendance_person_days', 'final_mean_willingness']
PICKS = {  # validation picks (diagnostics_ring10.txt, re-checked for the ring above)
    ('ring', 'I'): ['e3_m0.5_c1.25', 'e3_m0.5_c1.25', 'e3_m0.5_c1.25', 'e3_m0.5_c1.50'],
    ('ring', 'II'): ['e3_m0.5_c1.00', 'e3_m0.5_c1.50', 'e3_m0.5_c1.50', 'e3_m0.5_c1.00'],
    ('8x25', 'I'): ['e3_m0.5_c0.75', 'e3_m0.5_c0.50', 'e3_m0.5_c1.50', 'e3_m0.5_c1.25'],
    ('8x25', 'II'): ['e3_m0.5_c0.75', 'e3_m0.5_c0.75', 'e3_m0.5_c0.50', 'e3_m1_c0.50']}
def files(net, s, lam):
    if net == 'ring':
        suf = '_p050_lag2' if s == 'II' else ''
        return glob.glob(f'{R}ring10/community_rules_ring10_eval_v07125_lam{lam}_eps010_w*_d120{suf}_e3.csv')
    if s == 'II':
        return glob.glob(f'{R}community_rules_eval_v07125_lam{lam}_eps010_w*_d120_p050_lag2_e3.csv')
    return glob.glob(f'{R}e3_diag/e3_eval_v07125_lam{lam}_eps010_w*_d120_setI.csv')
print('| net | setting | lam | E3 pick | E3 - m1 payoff | rot share m1 -> E3 | infected p-d m1 -> E3 | attendance diff | follow rate m1 -> E3 |')
for (net, s), picks in PICKS.items():
    for lam, pick in zip(['0000', '0025', '0050', '0100'], picks):
        fs = sorted(files(net, s, lam)); assert len(fs) == 20, (net, s, lam, len(fs))
        df = pd.concat([pd.read_csv(f, usecols=lambda c: c in COLS) for f in fs])
        df['policy'] = df['policy'].str.replace('^rule_', '', regex=True)
        a, b = df[df.policy == 'cases_m1'].set_index(['world', 'run']), df[df.policy == pick].set_index(['world', 'run'])
        assert len(a) == len(b) == 1000
        print(f'| {net} | {s} | {int(lam)/1000:g} | {pick} | {(b.group_payoff - a.group_payoff).mean():+.0f} | '
              f'{a.rotating_share.mean():.3f} -> {b.rotating_share.mean():.3f} | {a.infected_person_days.mean():.0f} -> {b.infected_person_days.mean():.0f} | '
              f'{(b.attendance_person_days - a.attendance_person_days).mean():+.0f} | {a.final_mean_willingness.mean():.3f} -> {b.final_mean_willingness.mean():.3f} |')
