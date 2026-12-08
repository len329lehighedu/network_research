"""Main-session re-check of step 4 standard method (e3_why_v2) from the effects CSVs, own code.
Terciles of N recomputed from the states; saved = -(rotate - wait); world-paired bootstrap of low - high."""
import glob
import numpy as np, pandas as pd
D = 'reinforcement_learning/data/rl_community/e3_why_v2/'
rng = np.random.default_rng(99)
def boot(x, B=10000):
    x = np.asarray(x); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return f'{x.mean():+.2f} [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]'
cuts = pd.read_csv(D + 'n_cut_points.csv').set_index('cell')
for cell in ['v07125_lam0100_setI', 'v07125_lam0000_setI', 'v07125_lam0100_setII', 'v07125_lam0000_setII']:
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{D}effects_{cell}_w*.csv'))])
    q1, q2 = np.quantile(df['neighbor'], [1 / 3, 2 / 3])
    df['bin'] = np.where(df['neighbor'] <= q1, 'low', np.where(df['neighbor'] <= q2, 'mid', 'high'))
    df['saved14'] = -df['effect_k_infected_14']; df['dayd'] = -df['effect_k_newinf_dayd']; df['lost'] = -df['effect_k_contacts_14']
    w = df.groupby(['world', 'bin'])[['saved14', 'dayd', 'lost']].mean().unstack('bin')
    print(f"{cell}: {len(df)} states, q1/q2 {q1:.2f}/{q2:.2f} (file {cuts.loc[cell, 'q1']}/{cuts.loc[cell, 'q2']}), "
          f"bins {df['bin'].value_counts()[['low', 'mid', 'high']].tolist()}")
    print(f"   saved14 low {boot(w['saved14']['low'])} high {boot(w['saved14']['high'])} low-high {boot(w['saved14']['low'] - w['saved14']['high'])}")
    print(f"   dayd low-high {boot(w['dayd']['low'] - w['dayd']['high'])} | contacts lost low {w['lost']['low'].mean():.1f} high {w['lost']['high'].mean():.1f}")
