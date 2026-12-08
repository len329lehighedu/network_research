#!/bin/sh
# Explore 1 gates, part C (runner rows). Run from the repo root:
#   sh /private/tmp/claude-501/s/567864067804/scratchpad/gate_u10_rows.sh
# Writes only into the scratchpad (every job has --output-dir there). At most 4 jobs at once (daytime).
S=/private/tmp/claude-501/s/567864067804/scratchpad
OUTD=$S/gate_rows
rm -rf $OUTD && mkdir -p $OUTD
R="env PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/run_community_rules.py --flip-prob 0.01 --runs 2 --output-dir $OUTD"
II="--detect-prob 0.5 --detect-delay 2"
# C1: 8 x 25 = saved Round 11-12 rows (the four file kinds of gate_2c + e3_diag setting I).
$R --split validation --v 0.0475 --intro-rate 0.05 --world 0 > $OUTD/c1a.log 2>&1 &
$R --split validation --v 0.0475 --intro-rate 0.05 --world 0 --signal-rules > $OUTD/c1b.log 2>&1 &
$R --split validation --v 0.0475 --intro-rate 0.05 --world 0 --signal-rules $II > $OUTD/c1c.log 2>&1 &
$R --split eval --v 0.07125 --intro-rate 0.1 --world 0 --e3-rules $II > $OUTD/c1d.log 2>&1 &
wait
$R --split eval --v 0.0475 --intro-rate 0 --world 0 --e3-rules > $OUTD/c1e.log 2>&1 &
# C2: ring10 = saved step 2e rows (both splits, both settings, signal and E3 files; other cells and worlds).
$R --split validation --v 0.07125 --intro-rate 0.025 --world 3 --network ring10 --signal-rules > $OUTD/c2a.log 2>&1 &
$R --split eval --v 0.0475 --intro-rate 0.1 --world 7 --network ring10 --signal-rules $II > $OUTD/c2b.log 2>&1 &
$R --split eval --v 0.07125 --intro-rate 0.05 --world 12 --network ring10 --e3-rules > $OUTD/c2c.log 2>&1 &
wait
$R --split validation --v 0.07125 --intro-rate 0 --world 19 --network ring10 --e3-rules $II > $OUTD/c2d.log 2>&1 &
# C3: uniform10 files (no n_star grid yet, so plain step 2 rules and E3 in both settings).
$R --split validation --v 0.07125 --intro-rate 0.1 --world 0 --network uniform10 > $OUTD/c3a.log 2>&1 &
$R --split validation --v 0.07125 --intro-rate 0.1 --world 0 --network uniform10 --e3-rules > $OUTD/c3b.log 2>&1 &
$R --split validation --v 0.07125 --intro-rate 0.1 --world 0 --network uniform10 --e3-rules $II > $OUTD/c3c.log 2>&1 &
wait
# C4: guard: E1 on uniform10 before its n_star grid stops with an error and writes no file.
$R --split validation --v 0.07125 --intro-rate 0.1 --world 1 --network uniform10 --signal-rules > $OUTD/c4a.log 2>&1
env PYTHONPATH=.:game:network_sis .venv/bin/python $S/gate_u10_rows_check.py $OUTD
