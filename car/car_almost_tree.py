"""Furones on almost-tree graphs: dominating sets of random almost-tree graphs against the optimum.

For every graph (a random tree plus a few vertices or edges, with a planted feedback vertex set X
of any size) the script runs strategy c0 alone with the planted modulator, the uniform Furones
entry point with the planted modulator (which includes the guided run of c0 on the sets of the
other strategies), and Furones with the modulator it computes itself. It solves the minimum
dominating set by an integer program when the graph is small enough and checks:

* every output is a dominating set;
* c0 has at most gamma(G) + |X| vertices, and exactly gamma(G) when X is empty;
* the Furones output has at most as many vertices as c0 and as the guided run of c0.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.0. Usage:
``python car/car_almost_tree.py [--quick]``.
"""
import argparse
import collections
import sys
import time

from almost_tree_graphs import (FAMILIES, __version__, almost_tree, check_version, optimum, run_c0,
                                run_furones, write_csv)

import networkx as nx


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 1000, 5000])
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--seeds", type=int, default=3, help="graphs per configuration")
    parser.add_argument("--ilp-max-n", type=int, default=1300,
                        help="largest graph on which the integer program is solved")
    parser.add_argument("--time-limit", type=float, default=60.0, help="seconds per integer program")
    parser.add_argument("--csv", default="car_almost_tree.csv")
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.ks, args.seeds = [100, 300], [0, 2, 8, 32], 1

    check_version()
    print(f"furones {__version__}: almost-tree graphs", flush=True)
    total = sum(1 for _ in FAMILIES for n in args.sizes for k in args.ks if k < n) * args.seeds
    done, started = 0, time.perf_counter()
    rows, failures = [], []
    for family in FAMILIES:
        for n in args.sizes:
            for k in args.ks:
                if k >= n:
                    continue
                for seed in range(args.seeds):
                    done += 1
                    print(f"[{done}/{total}] {family} n={n} k={k} seed={seed}: "
                          f"{time.perf_counter() - started:.0f}s elapsed", flush=True)
                    G, X = almost_tree(family, n, k, seed)
                    gamma = optimum(G, args.time_limit) if n <= args.ilp_max_n else None
                    c0_set, c0_info = run_c0(G, X)
                    planted_set, planted_info = run_furones(G, X)
                    own_set, own_info = run_furones(G, None)
                    print(f"    gamma={gamma} c0={len(c0_set)} furones={len(planted_set)} "
                          f"own={len(own_set)}", flush=True)
                    guided = planted_info.get("c0_guided", {})
                    label = f"{family} n={n} k={k} seed={seed}"
                    for name, found in (("c0", c0_set), ("furones", planted_set),
                                        ("furones-own-modulator", own_set)):
                        if not nx.is_dominating_set(G, found):
                            failures.append(f"{label}: {name} is not a dominating set")
                    if gamma is not None:
                        if len(c0_set) > gamma + len(X):
                            failures.append(f"{label}: c0 {len(c0_set)} > {gamma} + |X| = {len(X)}")
                        if not X and len(c0_set) != gamma:
                            failures.append(f"{label}: c0 on a forest {len(c0_set)} != {gamma}")
                    if len(planted_set) > len(c0_set):
                        failures.append(f"{label}: furones larger than c0")
                    if guided and len(planted_set) > guided["size"]:
                        failures.append(f"{label}: furones larger than guided c0")
                    rows.append({
                        "family": family, "n": G.number_of_nodes(), "m": G.number_of_edges(),
                        "k": k, "planted_X": len(X), "seed": seed, "gamma": gamma,
                        "c0_size": len(c0_set), "c0_choice": c0_info["choice"],
                        "c0_seconds": round(c0_info["seconds"], 6),
                        "c0_guided_size": guided.get("size"),
                        "c0_guided_choice": guided.get("choice"),
                        "c0_guided_trials": guided.get("trials"),
                        "furones_size": len(planted_set),
                        "furones_seconds": round(planted_info["seconds"], 6),
                        "own_X": own_info.get("c0", {}).get("modulator_size"),
                        "own_size": len(own_set),
                        "own_seconds": round(own_info["seconds"], 6),
                    })
    write_csv(args.csv, rows)
    print("", flush=True)

    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["family"], row["k"])].append(row)
    print(f"{'family':7} {'k':>3} {'graphs':>6} {'c0 opt':>8} {'guided opt':>10} "
          f"{'furones opt':>11} {'max c0 gap':>10} {'max gap':>8} {'mean s':>8}")
    for (family, k), group in sorted(groups.items()):
        solved = [r for r in group if r["gamma"] is not None]

        def optimal(key):
            return sum(1 for r in solved if r[key] is not None and r[key] == r["gamma"])

        print(f"{family:7} {k:>3} {len(group):>6} {optimal('c0_size'):>3}/{len(solved):<4} "
              f"{optimal('c0_guided_size'):>5}/{len(solved):<4} "
              f"{optimal('furones_size'):>6}/{len(solved):<4} "
              f"{max((r['c0_size'] - r['gamma'] for r in solved), default='')!s:>10} "
              f"{max((r['furones_size'] - r['gamma'] for r in solved), default='')!s:>8} "
              f"{sum(r['furones_seconds'] for r in group) / len(group):>8.3f}")
    print(f"{len(rows)} graphs, results in {args.csv}")
    if failures:
        print(f"{len(failures)} checks failed:")
        for line in failures[:50]:
            print("  " + line)
        sys.exit(1)
    print("every check holds")


if __name__ == "__main__":
    main()
