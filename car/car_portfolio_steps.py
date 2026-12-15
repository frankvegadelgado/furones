"""Steps of every strategy of the Furones portfolio on almost-tree graphs.

The portfolio runs on a metered copy of the graph (``count_steps=True``, ``furones/steps.py``): the
steps of a strategy are the adjacency accesses it makes through ``G[v]``, ``G.adj[v]``,
``G.neighbors(v)`` and ``iter(G)``. For every family, size and modulator size the script reports,
for each strategy, the steps and the steps divided by ``n + m`` of the quotient graph, and the
total. A strategy is linear when that quotient stays bounded as the graph doubles; the script
prints the largest quotient of each strategy over the sizes, and the factor between consecutive
sizes of the total. Nothing is asserted: the proved statements about these counts are in
``Vega/Portfolio.lean`` and take a linear bound for each strategy as a hypothesis.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage:
``python car/car_portfolio_steps.py [--quick]``.
"""
import argparse
import collections
import time

from almost_tree_graphs import FAMILIES, __version__, almost_tree, check_version, write_csv

from furones.algorithm import find_dominating_set


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 4, 16, 64])
    parser.add_argument("--seeds", type=int, default=2, help="graphs per configuration")
    parser.add_argument("--csv", default="car_portfolio_steps.csv")
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.ks, args.seeds = [200, 400], [0, 8], 1

    check_version()
    print(f"furones {__version__}: steps of the strategies of the portfolio")
    configs = [(f, k, n) for f in FAMILIES for k in args.ks for n in args.sizes if k < n]
    start = time.perf_counter()
    done = 0
    rows = []
    worst = collections.defaultdict(float)
    totals = collections.defaultdict(list)
    for family in FAMILIES:
        for k in args.ks:
            for n in args.sizes:
                if k >= n:
                    continue
                last = 0.0
                for seed in range(args.seeds):
                    G, X = almost_tree(family, n, k, seed)
                    info = {}
                    find_dominating_set(G, modulator=list(X), info=info, count_steps=True)
                    record = info["steps"]
                    size = record["vertices"] + record["edges"]
                    for name, used in record["by_strategy"].items():
                        ratio = used / size
                        worst[name] = max(worst[name], ratio)
                        rows.append({"family": family, "k": k, "n": G.number_of_nodes(),
                                     "m": G.number_of_edges(), "seed": seed, "strategy": name,
                                     "quotient_size": size, "steps": used,
                                     "steps_per_size": round(ratio, 4)})
                    totals[(family, k)].append((size, record["total"]))
                    last = record["total"] / size
                done += 1
                print(f"[{done}/{len(configs)}] {family:7} k={k:<3} n={n:<6} "
                      f"total steps/(n+m) = {last:6.2f} ({time.perf_counter() - start:.1f} s)",
                      flush=True)
    write_csv(args.csv, rows)
    print("largest steps / (n + m) of each strategy:")
    for name, ratio in sorted(worst.items(), key=lambda item: -item[1]):
        print(f"  {name:28s} {ratio:8.2f}")
    print("total steps / (n + m) by size, per family and modulator size:")
    for key, points in sorted(totals.items()):
        print("  ", key, [round(t / s, 2) for s, t in sorted(points)])
    print(f"{len(rows)} rows written to {args.csv}")


if __name__ == "__main__":
    main()
