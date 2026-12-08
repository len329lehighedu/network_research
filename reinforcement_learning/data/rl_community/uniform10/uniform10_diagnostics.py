"""Round 13 explore 1 diagnostics on uniform10 (run AFTER the fixed reading; NOT part of it, labelled as such).

The step 2e diagnostics (`ring10/ring10_diagnostics.py`) with the same code, for the ring and uniform10:
D1/D2 per setting and cell: validation vs eval margins of the E3 pick over the old best and over m1 (selection
check); on eval, how many of the 15 E3 rules beat m1 / the old best (paired CI above 0, and mean only), and the
eval-best E3 rule minus the old best ("oracle": NOT a valid selection, only an upper bound).
D3 epidemic scale on eval: rule_never and m1 infected person-days, m1 payoff and rotating share.
D4 at 0.75 v_dom: the E3 family average minus m1 (no selection) on validation and eval, the pick minus m1, the
world SD of pick - m1, eval worlds min / max, and rule_never infected person-days on validation / eval worlds.
Gate: the 40 ring rows equal the ring rows of `ring10/diagnostics_ring10.txt` (the 8 x 25 rows are there, not
repeated here). The script stops before printing anything if a ring row differs.
From the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/uniform10/uniform10_diagnostics.py \
        > reinforcement_learning/data/rl_community/uniform10/diagnostics_uniform10.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uniform10_readings as U  # noqa: E402
from reinforcement_learning.summarize_community_rules import paired, run_mean, world_means  # noqa: E402

E3 = U.E3_RULES
NETS = (("ring", "ring10"), ("uniform10", "uniform10"))  # (label in the tables, network tag)
SAVED = U.DATA / "ring10" / "diagnostics_ring10.txt"


def network_data(network):
    """{setting: (validation, eval, old rules)} for one network, loaded as in the readings."""
    out = {}
    for label, (infix, key) in U.SETTINGS.items():
        data = U.load(network, U.DATA / network, f"{infix}_signal")
        U.merge_e3(data, U.load(network, U.DATA / network, f"{infix}_e3"))
        out[label] = (data["validation"], data["eval"], U.ALL_RULES + U.e1_names(network, key) + U.E2_RULES)
    return out


stores = {net: network_data(tag) for net, tag in NETS}
lines = []  # (section, net, text)

# D1 / D2
for label in ("I", "II"):
    for net, _ in NETS:
        val, ev, old_rules = stores[net][label]
        res = U.read_setting(val, ev, old_rules, E3)
        lines.append(("head", net, f"\n### Setting {label}, {net}"))
        lines.append(("head", net, "| v/vdom | lam | E3 pick | old best | val E3-old | eval E3-old | val E3-m1 | eval E3-m1 | E3 rules > m1 on eval (CI) | E3 rules > old (CI) | E3 rules mean > old | eval-best E3 - old (oracle) |"))
        lines.append(("head", net, "|---|---|---|---|---|---|---|---|---|---|---|---|"))
        for r in res:
            cell = r["cell"]
            v, e = val[cell], ev[cell]
            vm = {p: run_mean(v, p) for p in E3 + [r["old"], "rule_cases_m1"]}
            em = {p: run_mean(e, p) for p in E3 + [r["old"], "rule_cases_m1"]}
            above_m1 = sum(paired(e, p, "rule_cases_m1")[1][0] > 0 for p in E3)
            above_old = sum(paired(e, p, r["old"])[1][0] > 0 for p in E3)
            mean_old = sum(em[p] > em[r["old"]] for p in E3)
            best = max(E3, key=lambda p: em[p])
            lines.append(("row", net,
                          f"| {cell[0] / U.V_DOM:.2f} | {cell[1]:g} | {U.short(r['e3'])} | {U.short(r['old'])} "
                          f"| {vm[r['e3']] - vm[r['old']]:+.0f} | {r['e3_old'][0]:+.0f} | {vm[r['e3']] - vm['rule_cases_m1']:+.0f} "
                          f"| {r['e3_m1'][0]:+.0f} | {above_m1}/15 | {above_old}/15 | {mean_old}/15 "
                          f"| {U.short(best)} {U.fmt(*paired(e, best, r['old']))} |"))

# D3
lines.append(("head", None, "\n### D3 epidemic scale on eval (run means; group units)"))
lines.append(("head", None, "| setting | v/vdom | lam | net | never inf. person-days | m1 inf. person-days | m1 payoff | m1 rotating share | never payoff |"))
lines.append(("head", None, "|---|---|---|---|---|---|---|---|---|"))
for label in ("I", "II"):
    for cell in sorted(stores["ring"][label][1]):
        for net, _ in NETS:
            e = stores[net][label][1][cell]
            lines.append(("row", net,
                          f"| {label} | {cell[0] / U.V_DOM:.2f} | {cell[1]:g} | {net} | {run_mean(e, 'rule_never', 'infected_person_days'):.0f} "
                          f"| {run_mean(e, 'rule_cases_m1', 'infected_person_days'):.0f} | {run_mean(e, 'rule_cases_m1'):.0f} "
                          f"| {run_mean(e, 'rule_cases_m1', 'rotating_share'):.3f} | {run_mean(e, 'rule_never'):.0f} |"))

# D4
lines.append(("head", None, "\n### D4 family vs pick at 0.75 v_dom (E3 minus m1, run means)"))
lines.append(("head", None, "| setting | net | lam | family E3-m1 val | family E3-m1 eval | pick E3-m1 val | pick E3-m1 eval | world SD of pick-m1 val / eval | eval worlds min / max | never inf val / eval |"))
lines.append(("head", None, "|---|---|---|---|---|---|---|---|---|---|"))
for label in ("I", "II"):
    for net, _ in NETS:
        val, ev, old_rules = stores[net][label]
        res = {r["cell"]: r for r in U.read_setting(val, ev, old_rules, E3)}
        for cell in sorted(ev):
            if cell[0] < 0.07:  # 0.75 v_dom cells only
                continue
            pick = res[cell]["e3"]
            fam = lambda d: np.mean([run_mean(d[cell], p) for p in E3]) - run_mean(d[cell], "rule_cases_m1")
            wv = world_means(val[cell], pick) - world_means(val[cell], "rule_cases_m1")
            we = world_means(ev[cell], pick) - world_means(ev[cell], "rule_cases_m1")
            lines.append(("row", net,
                          f"| {label} | {net} | {cell[1]:g} | {fam(val):+.0f} | {fam(ev):+.0f} | {wv.mean():+.0f} | {we.mean():+.0f} "
                          f"| {wv.std(ddof=1):.0f} / {we.std(ddof=1):.0f} | {we.min():+.0f} / {we.max():+.0f} "
                          f"| {run_mean(val[cell], 'rule_never', 'infected_person_days'):.0f} / {run_mean(ev[cell], 'rule_never', 'infected_person_days'):.0f} |"))

# Gate: the ring rows (D1/D2 tables 'Setting I, ring' / 'Setting II, ring', and the D3 / D4 rows of net 'ring') must
# equal the saved step 2e rows, in the same order.
saved, section, saved_ring = SAVED.read_text(encoding="utf-8").splitlines(), None, []
for s in saved:
    if s.startswith("### "):
        section = s
    elif s.startswith("| 0.") and section in ("### Setting I, ring", "### Setting II, ring"):
        saved_ring.append(s)
    elif s.startswith(("| I |", "| II |")) and "| ring |" in s:
        saved_ring.append(s)
ring_rows = [text for kind, net, text in lines if kind == "row" and net == "ring"]
if len(saved_ring) != 40 or ring_rows != saved_ring:
    bad = sum(a != b for a, b in zip(ring_rows, saved_ring))
    sys.exit(f"gate FAILED: {len(ring_rows)} ring rows here, {len(saved_ring)} saved (expect 40), {bad} differ")
print(f"Gate: the 40 ring rows (16 D1/D2, 16 D3, 8 D4) equal the rows of {SAVED.relative_to(U.DATA)}, same order: PASS")
print("NOT part of the reading (DECISIONS 'Explore 1 reading'); run after it, as the step 2e diagnostics.")
for kind, net, text in lines:
    print(text)
