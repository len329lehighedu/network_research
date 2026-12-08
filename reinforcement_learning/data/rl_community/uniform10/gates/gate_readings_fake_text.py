"""Scratch test of uniform10_readings.py's uniform10 text path: the ring CSVs relabelled as uniform10 (network column,
file names, E1 names mapped grid position to grid position). Expected output = the saved ring output with the same
E1 name mapping and the uniform10 text, derived by string edits below (not by running the script)."""
import csv, glob, os, shutil, sys
from pathlib import Path
ROOT = Path('/Users/ngoleminh/Documents/network_research')
OUT = Path(sys.argv[1])  # scratch rl_community/
RING = {'I': (0.80, 1.85, 2.65, 4.30), 'II': (0.50, 1.20, 1.70, 2.80)}
U10 = {'I': (1.10, 1.75, 2.15, 2.85), 'II': (0.60, 1.00, 1.20, 1.70)}
def e1map(s):
    return {f'rule_e1_m{m}_n{a:.2f}': f'rule_e1_m{m}_n{b:.2f}' for m in (1, 2, 3, 4) for a, b in zip(RING[s], U10[s])}
KEEP = ['policy', 'world', 'run', 'group_payoff', 'rotating_path', 'network', 'v', 'c', 'L_day',
        'active_edge_days', 'attendance_person_days', 'infected_person_days']
d = OUT / 'uniform10'; d.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / 'reinforcement_learning/data/rl_community/uniform10/uniform10_readings.py', d)
n = 0
for f in sorted(glob.glob(str(ROOT / 'reinforcement_learning/data/rl_community/ring10/community_rules_ring10_*.csv'))):
    s = 'II' if '_p050_lag2_' in f else 'I'; mp = e1map(s)
    rows = list(csv.DictReader(open(f)))
    assert all(k in rows[0] for k in KEEP), f
    with open(d / Path(f).name.replace('ring10', 'uniform10'), 'w', newline='') as h:
        w = csv.DictWriter(h, KEEP); w.writeheader()
        for r in rows:
            r = {k: r[k] for k in KEEP}; r['network'] = 'uniform10'; r['policy'] = mp.get(r['policy'], r['policy']); w.writerow(r)
    n += 1
print(n, 'files')
# expected output
txt = open(ROOT / 'reinforcement_learning/data/rl_community/ring10/readings_ring10.txt').read()
lines = txt.split('\n'); out = []; section = None
for line in lines:
    if line.startswith('## Setting I:'): section = 'I'
    if line.startswith('## Setting II:'): section = 'II'
    if line.startswith('## Decomposition'): section = 'D'
    if section in ('I', 'II'):
        for a, b in e1map(section).items(): line = line.replace(a.removeprefix('rule_') + ' ', b.removeprefix('rule_') + ' ')
    if section == 'D' and line.startswith('| I |'):
        for a, b in e1map('I').items(): line = line.replace(a.removeprefix('rule_') + ' ', b.removeprefix('rule_') + ' ')
    if section == 'D' and line.startswith('| II |'):
        for a, b in e1map('II').items(): line = line.replace(a.removeprefix('rule_') + ' ', b.removeprefix('rule_') + ' ')
    line = line.replace('(8 x 25, Round 12: 3 / 1 / 4).', '(8 x 25, Round 12: 3 / 1 / 4; ring, step 2e: 1 / 5 / 2).')
    line = line.replace('(8 x 25, Round 12: 4 / 3 / 1).', '(8 x 25, Round 12: 4 / 3 / 1; ring, step 2e: 0 / 7 / 1).')
    if line.startswith('Replication reading'):
        line = line.replace('on the ring (', 'on uniform10 (')
        out.append(line)
        out.append("Fixed interpretation (DECISIONS 'Explore 1 reading'): fails -> the number / size of communities "
                   "(thinner links per community pair) caused the ring fail; locality is not needed.")
        continue
    if line.startswith('E3 picks on the ring:'):
        line = line.replace('E3 picks on the ring:', 'E3 picks on uniform10:').replace(
            '(8 x 25: m 0.5 with c 0.5-1.5, once m 1 c 0.5).', '(8 x 25: m 0.5 with c 0.5-1.5, once m 1 c 0.5; ring: m 0.5 with c 0.5-1.5).')
    out.append(line)
open(OUT / 'expected_uniform10_text.txt', 'w').write('\n'.join(out))
