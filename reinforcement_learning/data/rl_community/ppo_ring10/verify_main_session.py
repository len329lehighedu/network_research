"""Main-session re-check of step 2f (PPO on the ring) from the raw CSVs, own code.
Best rule = validation pick over ALL ring rules (old families + the 15 E3 rules); PPO = the cell's eval file
(network picked on validation by the chain). On eval, world-paired bootstrap: PPO - best rule and PPO - m1.
'beats' (DECISIONS 'Step 2f reading amendment') = PPO - best CI above 0 AND PPO - m1 mean above 0."""
import glob
import numpy as np, pandas as pd
R = 'reinforcement_learning/data/rl_community/'
rng = np.random.default_rng(2468)
def boot(d, B=10000):
    w = d.values; m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    return w.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def rules(split, v, lam, setting):
    suf = '_p050_lag2' if setting == 'II' else ''
    fs = sorted(glob.glob(f'{R}ring10/community_rules_ring10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv')) + \
         sorted(glob.glob(f'{R}ring10/community_rules_ring10_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_e3.csv'))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    return df.drop_duplicates(['world', 'run', 'policy']).pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')
beats = {}
for setting in ['I', 'II']:
    for v in ['04750', '07125']:
        for lam in ['0000', '0025', '0050', '0100']:
            suf = '_p050_lag2' if setting == 'II' else ''
            p = pd.read_csv(f'{R}ppo_ring10/community_ppo_eval_v{v}_lam{lam}_eps010_ent0b60sig_ring10{suf}_d120.csv')
            assert (p['network'] == 'ring10').all() and len(p) == 1000 and p['chosen_run'].nunique() == 1
            p = p.set_index(['world', 'run'])['group_payoff']
            val, ev = rules('validation', v, lam, setting), rules('eval', v, lam, setting)
            assert p.index.equals(ev.index) or set(p.index) == set(ev.index)
            best = val.mean().idxmax()
            m, lo, hi = boot((p - ev.loc[p.index, best]).groupby('world').mean())
            m1, lo1, hi1 = boot((p - ev.loc[p.index, 'rule_cases_m1']).groupby('world').mean())
            b = lo > 0 and m1 > 0
            if v == '07125': beats.setdefault(setting, []).append(b)
            print(f'{setting:2s} v{v} lam{lam}: best {best:20s} PPO-best {m:+5.0f} [{lo:+5.0f}, {hi:+5.0f}] | PPO-m1 {m1:+5.0f} [{lo1:+5.0f}, {hi1:+5.0f}] beats={b}')
for k, s in beats.items(): print(f'setting {k}, 0.75 v_dom: beats in {sum(s)} of {len(s)} cells')
