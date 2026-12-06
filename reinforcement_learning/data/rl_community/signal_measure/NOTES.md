# signal_measure — what the planner's case signal shows (Report 12 step 2)

2026-12-05, Claude. `reinforcement_learning/measure_case_signal.py` (moved from the scratch `d8/measure_signal.py` of
2026-12-02 that produced the D7 / D8 numbers): m1 on validation worlds 0-19 x 2 runs, 8 cells x settings I / II;
arrays O, N, T, TRUE, FUT (largest true count over the next 3 mornings) per community-day. Run 2026-12-05 about
18:45, 1 min 43 s, log `log_measure.txt`.
Check: all 16 files equal the scratch arrays (O, T, TRUE, FUT exactly; N within 1e-8, the scratch run predates the
9-decimal rounding of neighbor_cases): 0 of 80 arrays differ.
Readings: `readings_step2.txt` from `summarize_round12.py step2` (signal table + what detection costs the m rule).
