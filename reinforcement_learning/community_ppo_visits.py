"""Round 12, step 4 (b): which (own cases O, neighbor pressure N) states the chosen step 3 PPO meets on the eval runs.

The policy map of figure 4b shows the network's P(rotate) over (N, O). A state the
network almost never meets is barely trained, so its decision says little; the
figure hatches such states, as Round 11's map did (community_rl_visits.py). This
script replays the cell's CHOSEN network (the eval file's chosen_run / chosen_mode)
on the same 20 eval worlds x 50 runs with the same seeds and streams as
community_ppo.evaluate, and counts, for every community-day, the signal the
planner saw: O (own count; detected and lagged in setting II) and N = k / 25
(neighbor pressure, a multiple of 1/25, D5).

Check: every replayed run must reproduce the saved eval row's rotating_path
(communities rotating per day) exactly; any mismatch stops the script, so the
counts belong to the evaluated play and to nothing else.

Output, one file per cell and setting, in the step 3 folder (skipped if it exists):
    ppo_step3_sig/community_ppo_visits_<cell>_ent0b60sig[_p050_lag2]_d120.csv
columns own, neighbor_k (N = neighbor_k / 25), visits, rotations, runs, chosen_run, chosen_mode.
From the repository root (about 4 min per job):
    PYTHONPATH=.:game:network_sis .venv/bin/python reinforcement_learning/community_ppo_visits.py \
        --v 0.07125 --intro-rate 0.1 --setting II

Report 12, step 1 (--setting C): the same replay for the chosen step 1 network
(setting C, folder ppo_step1_b60, tag ent0b60). That network reads only its own
count and follow rate, so only O is counted (columns own, visits, rotations,
runs, chosen_run, chosen_mode). D3 asks for the share of community-days on
which PPO decides like the best rule; with these counts that share is
sum over O of (rotations if O >= m else visits - rotations) / all visits.
Output: ppo_step1_b60/community_ppo_visits_<cell>_ent0b60_d120.csv.
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np

from reinforcement_learning.community_ppo import NeuralRotationPolicy, load_networks
from reinforcement_learning.community_rl import DAYS, cell_tag, community_policy_trajectory
from reinforcement_learning.run_community_rules import N_WORLDS, world_and_seeds

STEP1 = Path("reinforcement_learning/data/rl_community/ppo_step1_b60")
STEP3 = Path("reinforcement_learning/data/rl_community/ppo_step3_sig")
# setting: (detect_prob, detect_delay, tag, folder, policy inputs). C = the step 1 learner (2 inputs: O, follow).
SETTINGS = {"I": (1.0, 0, "ent0b60sig", STEP3, 4), "II": (0.5, 2, "ent0b60sig_p050_lag2", STEP3, 4),
            "C": (1.0, 0, "ent0b60", STEP1, 2)}
COMMUNITY_SIZE = 25


class RecordingPolicy(NeuralRotationPolicy):
    """The PPO policy, unchanged, that also keeps the state key it was shown each day: (O, k) or, step 1, (O,)."""

    def __init__(self, params, rng=None, signal=True):
        super().__init__(params, rng=rng, signal=signal)
        self.seen = []

    def __call__(self, day, community_counts, community_follow, neighbor=None, trend=None, true_total=None):
        # Read before deciding; the parent call draws from rng exactly as in evaluate.
        own = np.asarray(community_counts, dtype=int)
        if neighbor is None:          # step 1 network: no N is passed (and none is read)
            self.seen.append([(int(o),) for o in own])
        else:
            k = np.rint(np.asarray(neighbor, dtype=float) * COMMUNITY_SIZE).astype(int)
            self.seen.append([(int(o), int(kk)) for o, kk in zip(own, k)])
        return super().__call__(day, community_counts, community_follow, neighbor=neighbor, trend=trend,
                                true_total=true_total)


def main():
    parser = argparse.ArgumentParser(description="(O, N) visits of the chosen step 3 PPO on the eval runs.")
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--intro-rate", type=float, required=True)
    parser.add_argument("--flip-prob", type=float, default=0.01)
    parser.add_argument("--setting", choices=tuple(SETTINGS), required=True)
    args = parser.parse_args()
    detect_prob, detect_delay, tag, folder, n_inputs = SETTINGS[args.setting]
    cell = cell_tag(args.v, args.intro_rate, args.flip_prob)
    output = folder / f"community_ppo_visits_{cell}_{tag}_d{DAYS}.csv"
    if output.exists():
        print(f"{output} exists; skipping (saved data is never overwritten).")
        return
    saved = list(csv.DictReader(open(folder / f"community_ppo_eval_{cell}_{tag}_d{DAYS}.csv")))
    chosen = {(r["chosen_run"], r["chosen_mode"]) for r in saved}
    assert len(chosen) == 1, chosen
    chosen_run, chosen_mode = chosen.pop()
    by_run = {(int(r["world"]), int(r["run"])): r["rotating_path"] for r in saved}
    params, _critic = load_networks(folder / f"{chosen_run}.npz")
    assert params["W1"].shape[0] == n_inputs, f"not a setting {args.setting} network ({n_inputs} inputs)"
    signal = n_inputs == 4

    started = time.time()
    visits, rotations, runs = Counter(), Counter(), 0
    for w in range(N_WORLDS):
        world, seeds = world_and_seeds("eval", w)
        for run, seed in enumerate(seeds):
            rng = np.random.default_rng([seed, 1]) if chosen_mode == "sample" else None
            policy = RecordingPolicy(params, rng=rng, signal=signal)
            community_policy_trajectory(world, DAYS, seed, args.v, args.intro_rate, args.flip_prob, policy,
                                        detect_prob, detect_delay)
            decisions = np.array(policy.decisions)
            path = ";".join(str(int(x)) for x in decisions.sum(axis=1))
            if path != by_run[w, run]:
                raise SystemExit(f"world {w} run {run}: replayed rotating_path differs from the saved eval row")
            for keys, rotate in zip(policy.seen, decisions):
                for key, r in zip(keys, rotate):
                    visits[key] += 1
                    rotations[key] += int(r)
            runs += 1
    assert runs == len(saved), (runs, len(saved))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((["own", "neighbor_k"] if signal else ["own"])
                        + ["visits", "rotations", "runs", "chosen_run", "chosen_mode"])
        for key in sorted(visits):
            writer.writerow([*key, visits[key], rotations[key], runs, chosen_run, chosen_mode])
    total = sum(visits.values())
    print(f"[{output.name}] {runs} runs replayed = saved eval rows (rotating_path), {total} community-days, "
          f"rotating share {sum(rotations.values()) / total:.4f}, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
