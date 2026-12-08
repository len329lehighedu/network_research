"""Explore 1 gates, part A (worlds and graphs). Run from the repo root:
    PYTHONPATH=.:game:network_sis .venv/bin/python <this file>
Expected values come from the FROZEN ring10 code (the code that made the saved ring10 and gate_2c data) or are worked
out by hand in the comments; never from the function under test.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

import network_communities as repo_nc
from network_communities import (build_community_world, make_ring_community_network, make_uniform_community_network,
                                 ring_edge_probabilities, NETWORKS)

FROZEN = Path("reinforcement_learning/data/rl_community/ring10/frozen/network_communities.py")
spec = importlib.util.spec_from_file_location("frozen_network_communities", FROZEN)
frozen_nc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen_nc)
assert Path(frozen_nc.__file__).resolve() != Path(repo_nc.__file__).resolve()

ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def world_key(world):
    """Everything a world holds, as comparable plain data."""
    graph, ids, initial, groups, controls, sim = world
    return (sorted(graph.edges()), np.asarray(ids).tolist(), np.asarray(initial).tolist(),
            {k: np.asarray(v).tolist() for k, v in groups.items()},
            {k: sorted(g.edges()) for k, g in controls.items()},
            sim.entropy, sim.spawn_key, int(sim.generate_state(1)[0]))


def sequences():
    """The 20 validation and 20 eval world SeedSequences of run_community_rules.world_and_seeds (fresh objects)."""
    for w in range(20):
        yield f"val w{w}", (lambda w=w: np.random.SeedSequence([1010, w]))
        yield f"eval w{w}", (lambda w=w: np.random.SeedSequence(2026).spawn(20)[w])


# A1/A2: default and ring10 worlds built by the edited repo module = the frozen module, all 40 worlds.
for network in ("default", "ring10"):
    differ = [name for name, seq in sequences()
              if world_key(build_community_world(seq(), network=network))
              != world_key(frozen_nc.build_community_world(seq(), network=network))]
    check(f"A {network}: 40 worlds = frozen code", not differ, f"differ: {differ[:3]}")

# A3: the NETWORKS table: the two old entries are the same functions as before (by source), plus uniform10.
check("A3 NETWORKS keys", sorted(NETWORKS) == ["default", "ring10", "uniform10"], str(sorted(NETWORKS)))

# B1: probabilities with decay 1. Hand: inside 6 / 19; outside 2 / (20 * 9) = 1/90 for every distance d = 1..5,
#     exactly equal (1.0 ** k = 1).
p = ring_edge_probabilities(10, 20, 6.0, 2.0, 1.0)
check("B1 decay 1 probabilities", np.isclose(p[0], 6 / 19) and np.allclose(p[1:], 1 / 90) and len(set(p[1:])) == 1,
      np.round(p, 7))

# B2: uniform10 graph of seed s = the ring generator with decay=1.0 called directly (the wrapper adds nothing).
same = all(sorted(make_uniform_community_network(s)[0].edges())
           == sorted(make_ring_community_network(s, decay=1.0)[0].edges()) for s in range(5))
check("B2 wrapper = ring generator with decay 1", same)

# B3: designed edge counts, 200 graphs (seeds 0-199). Hand, per graph: inside 10 x 190 x 6/19 = 600 (60 per
#     community); outside 45 pairs x 400 / 90 = 200 (4.444 per pair, at EVERY ring distance). Standard errors:
#     per pair count ~ Binomial(400, 1/90): sd 2.095; mean over 200 graphs x 10 pairs (d = 1..4) -> se 0.047,
#     x 5 pairs (d = 5) -> 0.066; tolerance 4 se. Inside per community: sd sqrt(190 p (1 - p)) = 6.41, over
#     200 x 10 -> se 0.14. Total outside: sd sqrt(18000 p) = 14.1 over 200 -> se 1.0.
K, S = 10, 20
pair_counts = np.zeros((200, K, K))
inside_counts = np.zeros((200, K))
for s in range(200):
    g, ids = make_uniform_community_network(s)
    e = np.array(g.edges())
    a, b = ids[e[:, 0]], ids[e[:, 1]]
    np.add.at(pair_counts[s], (np.minimum(a, b), np.maximum(a, b)), 1)
    inside_counts[s] = np.diag(pair_counts[s])
upper = np.triu_indices(K, 1)
per_pair = pair_counts[:, upper[0], upper[1]]           # (200, 45)
dist = np.minimum(upper[1] - upper[0], K - (upper[1] - upper[0]))
check("B3a inside edges per community ~60", abs(inside_counts.mean() - 60) < 0.6, f"mean {inside_counts.mean():.2f}")
check("B3b outside edges per graph ~200", abs(per_pair.sum(1).mean() - 200) < 4, f"mean {per_pair.sum(1).mean():.1f}")
for d in range(1, 6):
    m = per_pair[:, dist == d].mean()
    tol = 4 * 2.095 / np.sqrt(200 * (dist == d).sum())
    check(f"B3c pairs at ring distance {d} ~4.44", abs(m - 400 / 90) < tol, f"mean {m:.3f} (tol {tol:.3f})")
# Equal pair probabilities: the 45 pair means (200 graphs each) should scatter like binomial noise around 4.444:
# chi2 = sum (mean - 4.444)^2 / (var / 200) over 45 pairs ~ chi2(45) (mean 45, 99.9% point about 80.1).
var = 400 * (1 / 90) * (1 - 1 / 90)
chi2 = (((per_pair.mean(0) - 400 / 90) ** 2) / (var / 200)).sum()
check("B3d 45 pair means consistent with one probability", chi2 < 80.1, f"chi2 {chi2:.1f} on 45 df")
# Contrast with the ring (hand, D13-3): adjacent pairs 14.07, opposite 0.11. One seed is enough to see the split.
ring_g, ring_ids = make_ring_community_network(0)
re_ = np.array(ring_g.edges())
ra, rb = ring_ids[re_[:, 0]], ring_ids[re_[:, 1]]
rd = np.minimum(abs(ra - rb), K - abs(ra - rb))
check("B3e ring (for contrast) adjacent >> opposite", (rd == 1).sum() / 10 > 8 and (rd == 5).sum() / 5 < 1,
      f"adjacent {(rd == 1).sum() / 10:.1f}, opposite {(rd == 5).sum() / 5:.1f} per pair")

# B4: coupling with the ring, 40 seeds. Same uniform draw per pair: inside edges identical; at distance 1
#     (ring p 0.0352 > 1/90) uniform edges are a subset of ring edges; at distance >= 3 (ring p <= 0.00317 < 1/90)
#     ring edges are a subset of uniform edges; distance 2 (0.01056 < 0.01111) ring is a subset of uniform.
bad = []
for s in range(40):
    gu, ids = make_uniform_community_network(s)
    gr, _ = make_ring_community_network(s)
    def by_d(g):
        out = {d: set() for d in range(6)}
        for u, v in g.edges():
            u, v = min(u, v), max(u, v)
            gap = abs(ids[u] - ids[v])
            out[min(gap, K - gap)].add((u, v))
        return out
    U, R = by_d(gu), by_d(gr)
    if U[0] != R[0] or not U[1] <= R[1] or not all(R[d] <= U[d] for d in (2, 3, 4, 5)):
        bad.append(s)
check("B4 coupling: inside edges = ring's; nesting by distance", not bad, f"bad seeds {bad[:5]}")

# B5: uniform10 worlds share with the ring10 world of the same SeedSequence: initial infected, the three splits,
#     the epidemic sequence; graphs differ (outside edges). All 40 worlds.
bad = []
for name, seq in sequences():
    u = build_community_world(seq(), network="uniform10")
    r = frozen_nc.build_community_world(seq(), network="ring10")
    if not (np.array_equal(u[1], r[1]) and np.array_equal(u[2], r[2])
            and all(np.array_equal(u[3][k], r[3][k]) for k in r[3])
            and u[5].spawn_key == r[5].spawn_key and int(u[5].generate_state(1)[0]) == int(r[5].generate_state(1)[0])
            and sorted(u[0].edges()) != sorted(r[0].edges())):
        bad.append(name)
check("B5 uniform10 world = ring10 world except outside edges / controls", not bad, f"bad {bad[:3]}")
# Community sizes: 10 x 20.
g, ids = make_uniform_community_network(3)
check("B6 10 communities of 20", np.bincount(ids).tolist() == [20] * 10 and g.number_of_nodes() == 200)

print("ALL PASS" if ok_all else "SOME FAIL")
