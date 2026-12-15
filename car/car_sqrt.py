"""Furones on graphs with a feedback vertex set of floor(sqrt(n)) vertices.

Two kinds of graphs, with ``n`` vertices and a feedback vertex set ``X`` of exactly
``s = floor(sqrt(n))`` vertices:

* planted: the almost-tree families of ``almost_tree_graphs.py`` with ``n`` in {64, 144, 256, 400}
  and ``|X| = s``; the optimum is computed by an integer program.
* padded: a random graph ``H`` on ``m`` vertices plus a star with ``n - m - 1`` leaves, with
  ``n = m * m`` and ``X = V(H)``, the graphs of the hardness proof; ``gamma(G) = gamma(H) + 1``.

The script runs strategy c0 alone and Furones, both with the modulator ``X``, and checks:

* every output is a dominating set and ``|X| <= floor(sqrt(n))``;
* ``|c0| <= gamma + |X|`` and ``|Furones| <= |c0|``;
* ``|Furones| <= floor(sqrt(n)) * gamma`` when ``gamma >= 2``;
* on the padded graphs ``|c0| = m + 1``.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage: ``python car/car_sqrt.py [--quick]``.
"""
import argparse
import collections
import math
import random
import sys
import time

import networkx as nx

from almost_tree_graphs import (FAMILIES, __version__, almost_tree, check_version, optimum, run_c0,
                                run_furones, write_csv)


def padded(m, p, seed):
    """``H`` = G(m, p) plus a star with ``m * m - m - 1`` leaves; returns ``(G, X, H)``."""
    rng = random.Random(f"padded-{m}-{p}-{seed}")
    H = nx.gnp_random_graph(m, p, seed=rng.randrange(2 ** 31))
    G = nx.Graph()
    G.add_nodes_from(range(m))
    G.add_edges_from(H.edges())
    centre = m
    for leaf in range(m + 1, m * m):
        G.add_edge(centre, leaf)
    return G, list(range(m)), H


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 144, 256, 400])
    parser.add_argument("--ms", type=int, nargs="+", default=[4, 6, 8, 10, 12, 16, 20, 24, 30])
    parser.add_argument("--p", type=float, default=0.3, help="edge probability of H")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--time-limit", type=float, default=30.0, help="seconds per integer program")
    parser.add_argument("--csv", default="car_sqrt.csv")
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.ms, args.seeds = [64, 144], [4, 8, 12], 1

    check_version()
    print(f"furones {__version__}: feedback vertex set of floor(sqrt(n)) vertices", flush=True)
    jobs = [("planted", family, n) for family in FAMILIES for n in args.sizes]
    jobs += [("padded", "padded", m) for m in args.ms]
    total = len(jobs) * args.seeds
    done, started = 0, time.perf_counter()
    rows, failures = [], []
    for kind, family, size in jobs:
        for seed in range(args.seeds):
            done += 1
            print(f"[{done}/{total}] {kind} {family} {size} seed={seed}: "
                  f"{time.perf_counter() - started:.0f}s elapsed", flush=True)
            if kind == "planted":
                n = size
                G, X = almost_tree(family, n, math.isqrt(n), seed)
                gamma = optimum(G, args.time_limit)
                m_h = None
            else:
                m_h = size
                G, X, H = padded(m_h, args.p, seed)
                h_opt = optimum(H, args.time_limit)
                gamma = None if h_opt is None else h_opt + 1
            n = G.number_of_nodes()
            s = math.isqrt(n)
            c0_set, c0_info = run_c0(G, X)
            fur_set, fur_info = run_furones(G, X)
            print(f"    n={n} |X|={len(X)} gamma={gamma} c0={len(c0_set)} furones={len(fur_set)}",
                  flush=True)
            label = f"{kind} {family} {size} seed={seed}"
            for name, found in (("c0", c0_set), ("furones", fur_set)):
                if not nx.is_dominating_set(G, found):
                    failures.append(f"{label}: {name} is not a dominating set")
            if len(X) > s:
                failures.append(f"{label}: |X| = {len(X)} > floor(sqrt(n)) = {s}")
            if len(fur_set) > len(c0_set):
                failures.append(f"{label}: furones larger than c0")
            if gamma is not None:
                if len(c0_set) > gamma + len(X):
                    failures.append(f"{label}: c0 {len(c0_set)} > {gamma} + |X| = {len(X)}")
                if gamma >= 2 and len(fur_set) > s * gamma:
                    failures.append(f"{label}: furones {len(fur_set)} > {s} * {gamma}")
            if kind == "padded" and len(c0_set) != m_h + 1:
                failures.append(f"{label}: c0 {len(c0_set)} != m + 1 = {m_h + 1}")
            rows.append({
                "kind": kind, "family": family, "n": n, "m": G.number_of_edges(),
                "sqrt_n": s, "planted_X": len(X), "seed": seed,
                "gamma_H": None if kind == "planted" or gamma is None else gamma - 1,
                "gamma": gamma, "c0_size": len(c0_set), "c0_choice": c0_info["choice"],
                "furones_size": len(fur_set), "furones_seconds": round(fur_info["seconds"], 6),
            })
    write_csv(args.csv, rows)

    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["kind"], row["family"], row["n"] if row["kind"] == "planted" else row["sqrt_n"])
               ].append(row)
    print()
    print(f"{'kind':8} {'family':7} {'n|m':>5} {'graphs':>6} {'c0 opt':>8} {'furones opt':>11} "
          f"{'max c0 gap':>10} {'max gap':>8}")
    for (kind, family, size), group in sorted(groups.items()):
        solved = [r for r in group if r["gamma"] is not None]
        c0_opt = sum(1 for r in solved if r["c0_size"] == r["gamma"])
        fu_opt = sum(1 for r in solved if r["furones_size"] == r["gamma"])
        print(f"{kind:8} {family:7} {size:>5} {len(group):>6} {c0_opt:>3}/{len(solved):<4} "
              f"{fu_opt:>6}/{len(solved):<4} "
              f"{max((r['c0_size'] - r['gamma'] for r in solved), default='')!s:>10} "
              f"{max((r['furones_size'] - r['gamma'] for r in solved), default='')!s:>8}")
    print(f"{len(rows)} graphs, results in {args.csv}")
    if failures:
        print(f"{len(failures)} checks failed:")
        for line in failures[:50]:
            print("  " + line)
        sys.exit(1)
    print("every check holds")


if __name__ == "__main__":
    main()
