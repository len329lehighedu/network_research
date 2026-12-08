"""Round 13 explore 1: the three-network table (8 x 25 / ring / control uniform10), saved data only.

Sections. S1 and S2 extend two main-session checks of 2026-12-07 with the third network, appended LAST, so their
8 x 25 and ring rows are unchanged; the gate compares those rows with the saved outputs line for line.
  S1  what the neighbor signal adds over the best m rule (code of ring10/main_session_what_n_adds.py: validation
      family picks, eval world bootstrap, ONE rng with seed 5 shared across rows in loop order 8x25 -> ring ->
      uniform10, so a row's CI depends on its place in the loop: never reorder the networks).
  S2  how the E3 pick differs from m1 at 0.75 v_dom (code of ring10/main_session_e3_vs_m1_behaviour.py: eval run
      means). That script typed the picks; here they are made on validation (best run mean of the 15 E3 rules, grid
      order on ties, as in the readings) and checked equal to the typed picks on 8 x 25 and the ring.
  N   infected person-days under never (pure Nash), eval run means, setting I: are the epidemics the same size?
  T   the summary: the readings fixed in DECISIONS 'Explore 1 reading' on all three networks. Main reading (E3 pick -
      old best at 0.75 v_dom): 8 x 25 from the saved Round 12 readings (e3_diag/readings_e3_eval_I.txt and
      readings_e3_eval.txt), the ring and uniform10 from uniform10_readings.read_network (the 2e reading code, gated
      on the ring's saved output). S1: setting I at 0.50 v_dom, cells with the CI above 0 (like 8 x 25 if >= 3 of 4,
      like the ring if <= 1). S2: cells at 0.75 where the E3 pick has fewer infected person-days than m1 (dividend
      present if >= 6 of 8, absent if <= 3).

From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/three_networks.py \
        > reinforcement_learning/data/rl_community/uniform10/three_networks.txt
Gate (no uniform10 data needed; about 2 min): add --gate to run 8 x 25 and the ring only. Every run checks, for the
8 x 25 and ring rows, S1 and S2 = the saved main-session outputs line for line, computed picks = typed picks, never
sizes = the synthesis (615 on 8 x 25, 602 on the ring at 0.75, lambda 0), and the summary counts = the numbers in
DECISIONS 'Explore 1 reading' (8 x 25: 7 above / 0 below, 4 of 4, 8 of 8; ring: 1 / 0, 1 of 4, 3 of 8).
"""
import argparse
import contextlib
import glob
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uniform10_readings as U  # noqa: E402  (the gated 2e reading code; needs the repo root on PYTHONPATH)

R = 'reinforcement_learning/data/rl_community/'
FOLDER = {'ring': 'ring10', 'uniform10': 'uniform10'}  # networks whose files carry a tag and sit in their own folder
NETS = ['8x25', 'ring', 'uniform10']  # loop order of S1: fixes the bootstrap draws of every row
LAMS = ['0000', '0025', '0050', '0100']
RING10 = R + 'ring10/'


# ---------------------------------------------------------------- S1 (main_session_what_n_adds.py, third network added)
rng = np.random.default_rng(5)


def boot_ci(d, B=10000):
    """World bootstrap of a run-level difference: (mean, low, high). Same draws as the main-session `boot`."""
    w = d.groupby('world').mean().values
    m = w[rng.integers(0, len(w), (B, len(w)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return w.mean(), lo, hi


def fmt_boot(mean, lo, hi):
    tag = '*' if lo > 0 else ('-' if hi < 0 else ' ')
    return f'{mean:+5.0f} [{lo:+5.0f},{hi:+5.0f}]{tag}'


def load_s1(net, split, v, lam, s):
    """(world, run) x policy table of group_payoff. The 8 x 25 branch is the main-session code as it was: its E3
    validation rows sit in e3_diag/e3_validation_* (not matched by 'e3_val_'), so the 8 x 25 E3 column is n/a, as
    saved (the 8 x 25 E3 reading comes from the Round 12 readings in section T)."""
    suf = '_p050_lag2' if s == 'II' else ''
    if net in FOLDER:
        tag = FOLDER[net]
        pats = [f'{R}{tag}/community_rules_{tag}_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_{k}.csv' for k in ('signal', 'e3')]
    else:
        pats = [f'{R}community_rules_{split}_v{v}_lam{lam}_eps010_w*_d120{suf}_signal.csv']
        pats.append(f'{R}community_rules_{split}_v{v}_lam{lam}_eps010_w*_d120_p050_lag2_e3.csv' if s == 'II'
                    else f'{R}e3_diag/e3_{"eval" if split == "eval" else "val"}_v{v}_lam{lam}_eps010_w*_d120_setI.csv')
    fs = [f for p in pats for f in sorted(glob.glob(p))]
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    df['policy'] = df['policy'].str.replace('^rule_', '', regex=True)
    return df.drop_duplicates(['world', 'run', 'policy']).pivot_table(index=['world', 'run'], columns='policy', values='group_payoff')


def s1(nets):
    lines = ['| net | set | v | lam | best m (gain over NE) | best E1 - best m | E3 pick - best m |']
    rows = []
    for net in nets:
        for s in ['I', 'II']:
            for v in ['04750', '07125']:
                for lam in LAMS:
                    val, ev = load_s1(net, 'validation', v, lam, s), load_s1(net, 'eval', v, lam, s)
                    vm = val.mean()
                    fam = lambda pre: vm[[c for c in vm.index if c.startswith(pre)]].idxmax()  # noqa: E731
                    m, e1 = fam('cases_m'), fam('e1_')
                    e3s = [c for c in vm.index if c.startswith('e3_')]
                    e3 = vm[e3s].idxmax() if len(e3s) == 15 else None
                    gain = (ev[m] - ev['never']).mean()
                    e1_ci = boot_ci(ev[e1] - ev[m])  # drawn before the E3 CI, as in the main-session f-string
                    line = f'| {net} | {s} | {int(v)/9500:.2f} | {int(lam)/1000:g} | {m} ({gain:+.0f}) | {e1}: {fmt_boot(*e1_ci)} | '
                    line += f'{e3}: {fmt_boot(*boot_ci(ev[e3] - ev[m]))} |' if e3 else 'n/a |'
                    lines.append(line)
                    rows.append({'net': net, 's': s, 'v': v, 'lam': lam, 'm': m, 'gain': gain, 'e1': e1, 'e1_ci': e1_ci})
    return lines, rows


# ---------------------------------------------------------- S2 (main_session_e3_vs_m1_behaviour.py, picks on validation)
COLS = ['world', 'run', 'policy', 'group_payoff', 'rotating_share', 'infected_person_days', 'attendance_person_days',
        'final_mean_willingness']
TYPED_PICKS = {  # the main-session script's typed picks (8 x 25 and ring); recomputed below and must be equal
    ('ring', 'I'): ['e3_m0.5_c1.25', 'e3_m0.5_c1.25', 'e3_m0.5_c1.25', 'e3_m0.5_c1.50'],
    ('ring', 'II'): ['e3_m0.5_c1.00', 'e3_m0.5_c1.50', 'e3_m0.5_c1.50', 'e3_m0.5_c1.00'],
    ('8x25', 'I'): ['e3_m0.5_c0.75', 'e3_m0.5_c0.50', 'e3_m0.5_c1.50', 'e3_m0.5_c1.25'],
    ('8x25', 'II'): ['e3_m0.5_c0.75', 'e3_m0.5_c0.75', 'e3_m0.5_c0.50', 'e3_m1_c0.50']}
S2_ORDER = [('ring', 'I'), ('ring', 'II'), ('8x25', 'I'), ('8x25', 'II'), ('uniform10', 'I'), ('uniform10', 'II')]


def e3_files(net, s, lam, split):
    """The files holding m1 and the 15 E3 rules at 0.75 v_dom (eval files as in the main-session script)."""
    if net in FOLDER:
        tag, suf = FOLDER[net], '_p050_lag2' if s == 'II' else ''
        return glob.glob(f'{R}{tag}/community_rules_{tag}_{split}_v07125_lam{lam}_eps010_w*_d120{suf}_e3.csv')
    if split == 'eval':
        if s == 'II':
            return glob.glob(f'{R}community_rules_eval_v07125_lam{lam}_eps010_w*_d120_p050_lag2_e3.csv')
        return glob.glob(f'{R}e3_diag/e3_eval_v07125_lam{lam}_eps010_w*_d120_setI.csv')
    return glob.glob(f'{R}e3_diag/e3_validation_v07125_lam{lam}_eps010_w*_d120{"_p050_lag2" if s == "II" else "_setI"}.csv')


def validation_pick(net, s, lam):
    """Best validation run mean of the 15 E3 rules; ties keep the first in grid order (pick_best of the readings)."""
    fs = sorted(e3_files(net, s, lam, 'validation'))
    assert len(fs) == 20, (net, s, lam, len(fs))
    df = pd.concat([pd.read_csv(f, usecols=['world', 'run', 'policy', 'group_payoff']) for f in fs])
    df = df[df.policy.isin(U.E3_RULES)]
    sizes = df.groupby('policy').size()
    assert len(sizes) == 15 and (sizes == 20 * 25).all(), (net, s, lam)
    means = df.groupby('policy').group_payoff.mean()
    return max(U.E3_RULES, key=lambda p: means[p]).removeprefix('rule_')


def s2(nets):
    lines = ['| net | setting | lam | E3 pick | E3 - m1 payoff | rot share m1 -> E3 | infected p-d m1 -> E3 | '
             'attendance diff | follow rate m1 -> E3 |']
    rows, picks_differ = [], []
    for net, s in [k for k in S2_ORDER if k[0] in nets]:
        for i, lam in enumerate(LAMS):
            pick = validation_pick(net, s, lam)
            if (net, s) in TYPED_PICKS and TYPED_PICKS[(net, s)][i] != pick:
                picks_differ.append((net, s, lam, pick, TYPED_PICKS[(net, s)][i]))
            fs = sorted(e3_files(net, s, lam, 'eval'))
            assert len(fs) == 20, (net, s, lam, len(fs))
            df = pd.concat([pd.read_csv(f, usecols=lambda c: c in COLS) for f in fs])
            df['policy'] = df['policy'].str.replace('^rule_', '', regex=True)
            a, b = df[df.policy == 'cases_m1'].set_index(['world', 'run']), df[df.policy == pick].set_index(['world', 'run'])
            assert len(a) == len(b) == 1000
            lines.append(f'| {net} | {s} | {int(lam)/1000:g} | {pick} | {(b.group_payoff - a.group_payoff).mean():+.0f} | '
                         f'{a.rotating_share.mean():.3f} -> {b.rotating_share.mean():.3f} | {a.infected_person_days.mean():.0f} -> '
                         f'{b.infected_person_days.mean():.0f} | {(b.attendance_person_days - a.attendance_person_days).mean():+.0f} | '
                         f'{a.final_mean_willingness.mean():.3f} -> {b.final_mean_willingness.mean():.3f} |')
            rows.append({'net': net, 's': s, 'lam': lam, 'pick': pick,
                         'd_payoff': (b.group_payoff - a.group_payoff).mean(),
                         'd_infected': b.infected_person_days.mean() - a.infected_person_days.mean()})
    return lines, rows, picks_differ


# ------------------------------------------------------------------------------------------- N (epidemic size under never)
def never_infected(net, v, lam):
    """Eval run mean of infected person-days under rule_never, setting I files."""
    if net in FOLDER:
        tag = FOLDER[net]
        fs = glob.glob(f'{R}{tag}/community_rules_{tag}_eval_v{v}_lam{lam}_eps010_w*_d120_signal.csv')
    else:
        fs = glob.glob(f'{R}community_rules_eval_v{v}_lam{lam}_eps010_w*_d120_signal.csv')
    assert len(fs) == 20, (net, v, lam, len(fs))
    df = pd.concat([pd.read_csv(f, usecols=['policy', 'infected_person_days']) for f in fs])
    x = df[df.policy == 'rule_never'].infected_person_days
    assert len(x) == 20 * 50
    return x.mean()


# ------------------------------------------------------------------------------------------------- T (summary readings)
def saved_8x25_main():
    """The 8 x 25 E3 reading from the saved Round 12 readings: ({setting: [(lam, text, side)] at 0.75 v_dom},
    old-best families at 0.75, E3 picks in all 16 cells)."""
    out, families, picks = {}, set(), set()
    for s, name in (('I', 'readings_e3_eval_I.txt'), ('II', 'readings_e3_eval.txt')):
        header, rows, n_cells = None, [], 0
        for line in open(f'{R}e3_diag/{name}', encoding='utf-8'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if header is None and 'E3 - old' in cells:
                header = cells
            elif header is not None and len(cells) == len(header) and cells[0] in ('0.50', '0.75'):
                n_cells += 1
                picks.add(cells[header.index('E3 pick')])
                if cells[0] == '0.75':
                    text = cells[header.index('E3 - old')]
                    lo, hi = (float(x) for x in text.split('[')[1].split(']')[0].split(','))
                    rows.append((cells[1], text.split(',')[0] + ',' + text.split(',')[1],
                                 'above' if lo > 0 else 'below' if hi < 0 else 'covers'))
                    families.add(U.family('rule_' + cells[header.index('old best')]))
            elif header is not None and rows and not line.startswith('|'):
                break
        assert len(rows) == 4 and n_cells == 8, (s, rows, n_cells)
        out[s] = rows
    return out, sorted(families), sorted(picks)


def network_main(tag):
    """E3 pick - old best at 0.75 v_dom from the gated readings code: ({setting: [(lam, text, side)]}, verdict,
    old-best families, E3 picks, gate lines)."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            results = U.read_network(tag)
    except SystemExit:
        print(buffer.getvalue())  # the gate lines say what is missing
        raise
    out, families, picks = {}, set(), set()
    for s, rs in results.items():
        high = [r for r in rs if abs(r['cell'][0] - 0.07125) < 1e-12]
        out[s] = [(f"{r['cell'][1]:g}", U.fmt(*r['e3_old'][:2]), U.side(r)) for r in high]
        families |= {U.family(r['old']) for r in high}
        picks |= {U.short(r['e3']) for r in rs}
    verdict = U.replication(results)[0]
    return out, verdict, sorted(families), sorted(picks), buffer.getvalue().strip().split('\n')


def star(text, side):
    return text + ('*' if side == 'above' else '-' if side == 'below' else '')


def summary(nets, s1_rows, s2_rows, never):
    saved, families, picks = saved_8x25_main()
    main = {'8x25': (saved, None, families, picks, [])}
    for net in nets:
        if net in FOLDER:
            main[net] = network_main(FOLDER[net])
    numbers = {}
    for net in nets:
        sides = [side for s in ('I', 'II') for _, _, side in main[net][0][s]]
        above, covers, below = sides.count('above'), sides.count('covers'), sides.count('below')
        verdict = main[net][1] or ('holds' if above >= 5 and below == 0 else 'fails' if above <= 2 else 'partial')
        e1_low = {s: [r for r in s1_rows if r['net'] == net and r['s'] == s and r['v'] == '04750'] for s in ('I', 'II')}
        s1_above = {s: sum(r['e1_ci'][1] > 0 for r in e1_low[s]) for s in ('I', 'II')}
        dividend = [r for r in s2_rows if r['net'] == net]
        fewer = sum(r['d_infected'] < 0 for r in dividend)
        numbers[net] = {'above': above, 'covers': covers, 'below': below, 'verdict': verdict, 's1_I': int(s1_above['I']),
                        's1_II': int(s1_above['II']), 'fewer': int(fewer), 'n_s2': len(dividend)}
    label_s1 = lambda k: 'like 8 x 25' if k >= 3 else 'like the ring' if k <= 1 else 'between'  # noqa: E731
    label_s2 = lambda k: 'present' if k >= 6 else 'absent' if k <= 3 else 'between'  # noqa: E731
    lines = [f"Readings gate ({net}): " + ' / '.join(main[net][4]) for net in nets if main[net][4]]
    lines += ['', '| quantity | ' + ' | '.join(nets) + ' |', '|---|' + '---|' * len(nets)]

    def row(name, fn):
        lines.append(f'| {name} | ' + ' | '.join(fn(net) for net in nets) + ' |')
    for s in ('I', 'II'):
        row(f'E3 pick - old best, 0.75 v_dom, setting {s} (lambda 0 / .025 / .05 / .1)',
            lambda net, s=s: ' / '.join(star(t.split(' [')[0], side) for _, t, side in main[net][0][s]))
    row('cells with CI above / covering / below 0 (8 at 0.75)',
        lambda net: f"{numbers[net]['above']} / {numbers[net]['covers']} / {numbers[net]['below']}")
    row('MAIN verdict (holds: >= 5 above, none below; fails: <= 2 above)', lambda net: numbers[net]['verdict'].upper())
    row('old best family at 0.75', lambda net: ', '.join(main[net][2]))
    row('E3 picks (all 16 cells)', lambda net: ', '.join(main[net][3]))
    row('S1 best E1 - best m, 0.50, setting I (lambda 0 / .025 / .05 / .1)',
        lambda net: ' / '.join(fmt_boot(*r['e1_ci']).split(' [')[0].strip() + ('*' if r['e1_ci'][1] > 0 else '-' if r['e1_ci'][2] < 0 else '')
                               for r in s1_rows if r['net'] == net and r['s'] == 'I' and r['v'] == '04750'))
    row('S1 cells with CI above 0, setting I (of 4) -> reading',
        lambda net: f"{numbers[net]['s1_I']} -> {label_s1(numbers[net]['s1_I'])}")
    row('S1 cells with CI above 0, setting II (of 4; reported)', lambda net: str(numbers[net]['s1_II']))
    for s in ('I', 'II'):
        row(f'S2 E3 pick - m1 infected person-days, 0.75, setting {s}',
            lambda net, s=s: ' / '.join(f"{r['d_infected']:+.1f}" for r in s2_rows if r['net'] == net and r['s'] == s))
    row('S2 cells with fewer infections under the E3 pick (of 8) -> dividend',
        lambda net: f"{numbers[net]['fewer']} of {numbers[net]['n_s2']} -> {label_s2(numbers[net]['fewer'])}")
    for s in ('I', 'II'):
        row(f'S2 E3 pick - m1 payoff, 0.75, setting {s}',
            lambda net, s=s: ' / '.join(f"{r['d_payoff']:+.0f}" for r in s2_rows if r['net'] == net and r['s'] == s))
    row('best m gain over pure Nash, 0.75, setting I (lambda 0 / .025 / .05 / .1)',
        lambda net: ' / '.join(f"{r['gain']:+.0f}" for r in s1_rows if r['net'] == net and r['s'] == 'I' and r['v'] == '07125'))
    row('infected person-days under never, 0.75, lambda 0', lambda net: f"{never[(net, '07125', '0000')]:.0f}")
    return lines, numbers


# ---------------------------------------------------------------------------------------------------------------- main
def compare(name, got, path):
    want = open(path, encoding='utf-8').read().rstrip('\n').split('\n')
    n = min(len(got), len(want))
    same = got[:len(want)] == want
    first = next((i for i in range(n) if got[i] != want[i]), None)
    print(f"gate {name}: {'PASS' if same else 'FAIL'} ({len(want)} saved lines; "
          f"{'all equal' if same else f'first difference at line {first + 1 if first is not None else n + 1}'})")
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--gate', action='store_true', help='8 x 25 and the ring only (no uniform10 data needed)')
    nets = NETS[:2] if parser.parse_args().gate else NETS

    s1_lines, s1_rows = s1(nets)
    s2_lines, s2_rows, picks_differ = s2(nets)
    never = {(net, v, lam): never_infected(net, v, lam) for net in nets for v in ('04750', '07125') for lam in LAMS}
    t_lines, numbers = summary(nets, s1_rows, s2_rows, never)

    print('# Three networks: 8 x 25 / ring / control uniform10 (Round 13 explore 1; saved data only)\n')
    print('## Gates (8 x 25 and ring rows against saved outputs and DECISIONS)\n')
    ok = compare('S1 = ring10/main_session_what_n_adds.txt (first lines)', s1_lines, RING10 + 'main_session_what_n_adds.txt')
    ok &= compare('S2 = ring10/main_session_e3_vs_m1_behaviour.txt (first lines)', s2_lines,
                  RING10 + 'main_session_e3_vs_m1_behaviour.txt')
    print(f"gate S2 picks: {'PASS' if not picks_differ else 'FAIL'} (validation picks = typed picks on 8 x 25 and ring; "
          f"differ: {picks_differ or 'none'})")
    ok &= not picks_differ
    sizes = (round(never[('8x25', '07125', '0000')]), round(never[('ring', '07125', '0000')]))
    print(f"gate N: {'PASS' if sizes == (615, 602) else 'FAIL'} (never infected person-days at 0.75, lambda 0: "
          f"8 x 25 {sizes[0]}, ring {sizes[1]}; synthesis 615, 602)")
    ok &= sizes == (615, 602)
    want = {'8x25': (7, 0, 4, 8), 'ring': (1, 0, 1, 3)}  # DECISIONS 'Explore 1 reading': main above / below, S1 I, S2
    got = {net: (numbers[net]['above'], numbers[net]['below'], numbers[net]['s1_I'], numbers[net]['fewer']) for net in want}
    print(f"gate T: {'PASS' if got == want else 'FAIL'} (main above / below at 0.75, S1 setting I above, S2 fewer "
          f"infections: got {got}, DECISIONS {want})")
    ok &= got == want
    print(f"\nGATES {'ALL PASS' if ok else 'FAILED: do not read the uniform10 rows'}")

    print('\n## T. Summary: the readings of DECISIONS \'Explore 1 reading\' on three networks\n')
    print('\n'.join(t_lines))
    print('\n## S1. What the neighbor signal adds over the best m rule (validation picks, eval world bootstrap, '
          '* CI above 0, - below)\n')
    print('\n'.join(s1_lines))
    print('\n## S2. E3 pick (validation) vs m1 at 0.75 v_dom, eval run means\n')
    print('\n'.join(s2_lines))
    print('\n## N. Infected person-days under never (pure Nash), eval run means, setting I (lambda 0 / .025 / .05 / .1)\n')
    print('| net | 0.50 v_dom | 0.75 v_dom |')
    print('|---|---|---|')
    for net in nets:
        print(f'| {net} | ' + ' | '.join(' / '.join(f'{never[(net, v, lam)]:.0f}' for lam in LAMS) for v in ('04750', '07125')) + ' |')


if __name__ == '__main__':
    main()
