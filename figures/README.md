# Figures

Every figure of the project, sorted by the round it was made for, plus the rules every new figure follows. Each folder has a `README.md` with its images and their captions. Scripts are in `figures_code/`; run them from the repository root with `PYTHONPATH=.:game:network_sis`.

## Rules for every figure (paper and email)

From the professor (communication log):
1. **Only axis labels, tick labels, legends and panel letters inside a figure.** Titles, setting names, cell / seed / pick details, notes and annotations go into the caption.
   - History: asked in Round 8, when the five main figures were planned; thanked for in Round 10; asked again in Round 13, after the Round 12 figures put the setting name and a line of details above each panel.
   - In code: no `set_title`, `suptitle`, `fig.text` or `annotate`, and `ax.text` only for the panel letter.
   - A grouping that needs words (for example v over each half of a panel) becomes a tick axis (`ax.secondary_xaxis`) with an axis label.
   - A schematic panel (Figure 1c) keeps its box labels.
2. **One setup throughout.** Every figure uses the same β, horizon and v scale (v / v_dom), or the caption says why not. In Round 10, Figure 2 had to be redone at β = 0.04, 14 days and v / v_dom.
3. **World-level intervals.**
   - Average the runs within each world first, then resample worlds.
   - A difference between two policies uses world-paired intervals.
   - The caption names the interval.
   - Source: the professor's reply to the first results, and Rounds 9 and 11.
4. **Show the comparison that matters.** A policy that is nearly identical to another is drawn small or left out, and the caption says so (Round 10, Figure 5).

Le Minh's choices and repo practice:

5. **One panel per row.** Multi-panel figures are stacked vertically so each panel prints large. Le Minh chose this in Rounds 10–11, and the professor replied that "the figures are much better". Figure 1 stays 2 × 2.
6. **Same color and marker for a policy in every figure.** Use `COLORS` in `figures_code/common.py` and the family styles in `fig_round12_summary.py`. A new palette must pass the dataviz validator.
7. **Saved data only.**
   - A script never reruns a simulation.
   - It checks the rows before plotting: complete worlds and runs, paired rows.
   - It prints the plotted numbers to a log next to the PNG: `... | tee figures/roundNN/<name>_log.txt`.
   - It saves with `save(fig, "roundNN/<name>")`.
8. **Write the caption with the figure**, in the folder's `README.md` and in the report. It says:
   - what each panel is: setting, v, λ, network or pick;
   - what each line, shade and marker means;
   - the interval type;
   - the data.
9. **Before sending:** grep the script for the calls listed in rule 1, then open the PNG and look for stray text.
10. **Never overwrite a figure that was sent.** A redrawn figure goes into the folder of the round that sends it: Round 12's figures as sent stay in `round12/`, and their Round 13 redraw is in `round13/`.

## Folders

| Folder | What is in it | Report |
|---|---|---|
| [`outline/`](outline/README.md) | The paper's Figures 1–6, in the professor's numbering (1–5 planned in Round 8, 6 added in Round 10), current versions | Reports 8–10 |
| [`round07/`](round07/README.md) | Report 7's figures, made before the paper's numbering (their numbers are Report 7's own); dominance threshold, CE vs rotation, RL vs CE, 200-person RL | Reports 7, 8 |
| [`round10/`](round10/README.md) | Rotation vs pure Nash over 42 days; the p-rule grid | Report 10 |
| [`round11/`](round11/README.md) | Policies over 120 days with waves; the community RL policy map | Report 11 |
| [`round12/`](round12/README.md) | As sent: gain over pure Nash, minus the best m rule, PPO policy map with N (in-figure text, redrawn in `round13/`) | Report 12 |
| [`round13/`](round13/README.md) | The Round 12 figures redrawn without in-figure text; the discovery figure (step 3); why E3 waits will be added here | Report 13 |

Rounds 8 and 9 have no folder: their figures are the paper's Figures 1–5 in `outline/`, and Report 8 reuses Round 7's Figure 2b.

Older figures stay where their simulation scripts write them:
- `graphs/`: the Round 1 Figures 1–4 (Report 1) and the seven-schedule figure (Report 2), from `network_sis/sis_experiment.py`.
- `network_sis/data/sis_beta_sweep_20w50r.png`: the Report 2 β sweep.
- `network_sis/obedience_v_curves.png`: Report 5, from `network_sis/plot_obedience_v_curves.py`.

## Moved on 2026-12-07

Each figure moved into the folder of its round. Its log moved with it.

| Old path | New path |
|---|---|
| `figures/sub_fig/fig1_dominance_threshold.png`, `fig2a_*`, `fig2b_*`, `fig3_rl_vs_ce.png`, `fig4a_*`, `fig4b_*` | `figures/round07/` |
| `figures/sub_fig/fig_long_horizon_v3.png`, `fig_switch_grid_v3.png` | `figures/round10/` |
| `figures/sub_fig/fig_community_rl_*.png`, `figures/fig_community_rl_*_log.txt` | `figures/round11/` |
| `figures/sub_fig/fig_round12_*.png`, `figures/fig_round12_*_log.txt` | `figures/round12/` |

The links in the reports, `STATE.md`, `CODE_MAP.md`, `README.md` and the scripts' save paths were updated. The handoffs in `archive/` still name the old paths.
