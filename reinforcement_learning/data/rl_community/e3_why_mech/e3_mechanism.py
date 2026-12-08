"""Step 4 follow-up (Round 13, 2026-12-07, Le Minh asked): why does one rotation day at HIGH neighbor pressure
RAISE later infections? Diagnostic, scratch-style runner in its own data folder; no repo module is edited.

Step 4 (`rl_community/e3_why/`) found, at high N, (rotate - wait) infected person-days to day 120 of
k: -1.3 to -6.2 and of the other communities: -3 to -28 (CI below 0 in 3 of 4 cells), while k's
14-day saving is about 0. A single day can reach later days through four channels:
  (a) the day itself: who meets whom on day d (exact, no noise: the expected new infections on day d);
  (b) the RULE: E3 reads the new case counts and rotates differently afterwards (rule feedback);
  (c) BEHAVIOR: imitation copies higher payoffs, so the day's payoffs move Followers / self-deciders,
      and self-deciders react to yesterday's actions;
  (d) the shared pure-Nash stream: when the set of rotating communities changes, the fair coins and the
      repair order of every later day are new draws (noise with mean zero, given the state).
Two designs at every sampled state of the step 4 batch (same cells, worlds, runs, states):
  fb ('feedback') : the other arm lets E3 react after day d, exactly as step 4 (gate G1: equals step 4);
  fx ('fixed')    : the other arm REPLAYS the base run's decisions on every other (day, community), so
                    channel (b) is shut; (a), (c), (d) stay.
Per arm: infected person-days of k and of the others by window (d+1..d+14, d+15..d+42, d+43..120) and by
week (weeks 1-8 after d), later rotation days, Follower-days, attendance person-days, group payoff; per
state: the exact expected new infections on day d of k and of the others (channel (a), the same in both
designs since day d is played the same way).
Effects are (arm where k rotates on day d) - (arm where it waits), as in step 4.

Reading fixed in DECISIONS ('Step 4 mechanism diagnostic') before the run.
Run from the repository root:
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/data/rl_community/e3_why_mech/e3_mechanism.py \
        --setting II --lam 0.1 --world 0 [--runs 25] [--out-dir DIR]
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from reinforcement_learning.community_rl import community_policy_trajectory
from reinforcement_learning.e3_wait import (CELLS, DAYS, FLIP_PROB, OUT_DIR as STEP4_DIR, RUNS, V_STEP4,
                                            adjacency_matrix, cell_name, play, sample_states)
from reinforcement_learning.run_community_rules import BETA

OUT_DIR = Path("reinforcement_learning/data/rl_community/e3_why_mech")
WINDOWS = (("w1", 1, 14), ("w2", 15, 42), ("w3", 43, DAYS))        # state rows d + a .. d + b (cut at DAYS)
WEEKS = 8


class Replay:
    """Plays a fixed decision matrix (days, communities), except one forced (day, community) decision.

    Mirrors ToggleOne's interface (needs_signal = True, so the run receives N and T as for E3; the planner's
    signal is still observed every morning, so every stream is used as in the E3 runs) but never reads the
    signal: after day d nothing reacts to the new path through the rule.
    """
    needs_signal, needs_exposure = True, False

    def __init__(self, decisions, force):
        self.fixed = np.array(decisions, dtype=bool)
        self.force = force
        self.decisions = []

    def __call__(self, day, community_counts, community_follow, exposure=None, neighbor=None, trend=None):
        rotate = self.fixed[day].copy()
        force_day, k, action = self.force
        if day == force_day:
            rotate[k] = action
        self.decisions.append(rotate.copy())
        return rotate


def replay(world, seed, lam, detect_prob, detect_delay, decisions, force):
    policy = Replay(decisions, force)
    trajectory = community_policy_trajectory(world, DAYS, seed, V_STEP4, lam, FLIP_PROB, policy,
                                             detect_prob, detect_delay)
    return trajectory, np.array(policy.decisions)


def day_hazard(adjacency, infected, actions, members):
    """Expected new infections on one day among k's members and among the others (sis_step's formula).

    A susceptible person who attends is infected with probability 1 - (1 - beta)^(infected attending
    neighbors); people at home cannot be infected. Exact given the morning state and the day's actions.
    """
    present = np.array([a == "A" for a in actions])
    infectious = (np.asarray(infected, dtype=bool) & present).astype(float)
    pressure = adjacency @ infectious
    risk = np.where(present & ~np.asarray(infected, dtype=bool), 1 - (1 - BETA) ** pressure, 0.0)
    return float(risk[members].sum()), float(risk[~members].sum())


def arm_summary(trajectory, decisions, members, k, day):
    states, payoffs, _recs, acts, strategies = trajectory
    decisions = np.asarray(decisions, dtype=bool)
    out = {}
    for name, a, b in WINDOWS:
        rows = slice(day + a, min(day + b, DAYS) + 1)
        out[f"k_inf_{name}"] = float(states[rows][:, members].sum())
        out[f"o_inf_{name}"] = float(states[rows][:, ~members].sum())
    for week in range(1, WEEKS + 1):
        last = day + 7 * week
        rows = slice(day + 7 * (week - 1) + 1, last + 1)
        complete = last <= DAYS
        out[f"k_wk{week}"] = float(states[rows][:, members].sum()) if complete else np.nan
        out[f"o_wk{week}"] = float(states[rows][:, ~members].sum()) if complete else np.nan
    later = decisions[day + 1:]
    out["k_rot_later"] = float(later[:, k].sum())
    out["o_rot_later"] = float(later.sum() - later[:, k].sum())
    out["k_fol_days"] = float(strategies[day + 1:][:, members].sum())
    out["o_fol_days"] = float(strategies[day + 1:][:, ~members].sum())
    out["k_fol_end"] = float(strategies[-1][members].sum())
    attend = np.array([[a == "A" for a in acts[t]] for t in range(day + 1, DAYS)])
    out["k_att_later"] = float(attend[:, members].sum()) if attend.size else 0.0
    out["o_att_later"] = float(attend[:, ~members].sum()) if attend.size else 0.0
    out["group"] = float(payoffs[day:].sum())
    return out


def run_job(setting, lam, world, runs=RUNS, out_dir=OUT_DIR):
    from reinforcement_learning.run_community_rules import world_and_seeds

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell = cell_name(setting, lam)
    path = out_dir / f"mech_{cell}_w{world:02d}.csv"
    if path.exists():
        print(f"{path.name} exists; skipping.")
        return
    detect_prob, detect_delay, m, c = CELLS[(setting, lam)]
    world_data, seeds = world_and_seeds("validation", world, runs)
    communities = np.asarray(world_data[1])
    adjacency = adjacency_matrix(world_data[0])
    step4 = list(csv.DictReader(open(STEP4_DIR / f"effects_{cell}_w{world:02d}.csv")))
    rows, g2_done = [], False
    for run, seed in enumerate(seeds):
        base_trajectory, base = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay)
        base_decisions = np.array(base.decisions)
        if not g2_done:
            # G2: replaying the base decisions with the base's own action at one entry gives the base run.
            again, _ = replay(world_data, seed, lam, detect_prob, detect_delay, base_decisions,
                              (0, 0, bool(base_decisions[0, 0])))
            if not all(np.array_equal(a, b) for a, b in zip(again[:2], base_trajectory[:2])):
                raise SystemExit(f"G2 FAIL {path.name}: the replay of the base decisions differs from the base run")
            g2_done = True
        for day, k, own, neighbor, e3_rotates in sample_states(base.own, base.neighbor, base.decisions, seed):
            members = communities == k
            other_action = not e3_rotates
            fb_trajectory, fb_policy = play(world_data, seed, V_STEP4, lam, m, c, detect_prob, detect_delay,
                                            force=(day, k, other_action))
            fx_trajectory, fx_decisions = replay(world_data, seed, lam, detect_prob, detect_delay, base_decisions,
                                                 (day, k, other_action))
            base_sum = arm_summary(base_trajectory, base_decisions, members, k, day)
            fb_sum = arm_summary(fb_trajectory, fb_policy.decisions, members, k, day)
            fx_sum = arm_summary(fx_trajectory, fx_decisions, members, k, day)
            sign = 1.0 if e3_rotates else -1.0          # base - forced is rotate - wait where E3 rotates
            row = dict(setting=setting, intro_rate=lam, world=world, run=run, day=day, community=k, own=own,
                       neighbor=neighbor, e3_rotates=int(e3_rotates))
            # Channel (a): day d itself, exact. Both arms share the morning state of day d (step 4, C3).
            hz_base = day_hazard(adjacency, base_trajectory[0][day], base_trajectory[3][day], members)
            hz_forced = day_hazard(adjacency, fb_trajectory[0][day], fb_trajectory[3][day], members)
            row["dayd_k_newinf"] = sign * (hz_base[0] - hz_forced[0])
            row["dayd_o_newinf"] = sign * (hz_base[1] - hz_forced[1])
            for name in base_sum:
                row[f"fb_{name}"] = sign * (base_sum[name] - fb_sum[name])
                row[f"fx_{name}"] = sign * (base_sum[name] - fx_sum[name])
            # G1: the feedback design is step 4's design: its effects equal the step 4 file, row for row.
            ref = step4[len(rows)]
            same = ([int(ref["day"]), int(ref["community"])] == [day, k]
                    and abs(row["fb_k_inf_w1"] - float(ref["effect_k_infected_14"])) < 1e-9
                    and abs(row["fb_k_inf_w1"] + row["fb_k_inf_w2"] + row["fb_k_inf_w3"]
                            - float(ref["effect_k_infected_end"])) < 1e-9
                    and abs(row["fb_o_inf_w1"] + row["fb_o_inf_w2"] + row["fb_o_inf_w3"]
                            - float(ref["effect_others_infected_end"])) < 1e-9
                    and abs(row["fb_group"] - float(ref["effect_group_payoff_rest"])) < 1e-6)
            if not same:
                raise SystemExit(f"G1 FAIL {path.name} run {run} state {(day, k)}: feedback design != step 4 row")
            # G3: the fixed design changes exactly one decision.
            changed = np.argwhere(fx_decisions != base_decisions).tolist()
            if changed != [[day, k]]:
                raise SystemExit(f"G3 FAIL {path.name} run {run}: fixed design changed {changed}")
            rows.append(row)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"{path.name}: {runs} runs, {len(rows)} states, G1 (= step 4) G2 (replay = base) G3 (one change) PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4 mechanism diagnostic, one cell x one validation world.")
    parser.add_argument("--setting", choices=["I", "II"], required=True)
    parser.add_argument("--lam", type=float, choices=[0.0, 0.1], required=True)
    parser.add_argument("--world", type=int, choices=range(20), required=True)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    run_job(args.setting, args.lam, args.world, args.runs, args.out_dir)
