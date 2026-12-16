"""Steps of every strategy of the Furones portfolio on almost-tree graphs.

The portfolio runs on a metered copy of the graph (``count_steps=True``, ``furones/steps.py``): the
steps of a strategy are the adjacency accesses it makes through ``G[v]``, ``G.adj[v]``,
``G.neighbors(v)`` and ``iter(G)``. For every family, size and modulator size the script reports,
for each strategy, the steps and the steps divided by ``n + m`` of the quotient graph, and the
total. A strategy is linear when that quotient stays bounded as the graph doubles; the script
prints the largest quotient of each strategy over the sizes, and the factor between consecutive
sizes of the total. It also compares the steps of every strategy with the bound proved in
``Vega/Metered*.lean``, ``Vega/StrategyOps.lean`` and ``Vega/SwapSteps.lean`` (``PROGRAM_BOUNDS`` and
``LEAN_BOUNDS``) and
reports every graph where a strategy exceeds it.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage:
``python car/car_portfolio_steps.py [--quick]``.
"""
import argparse
import collections
import time

from almost_tree_graphs import FAMILIES, __version__, almost_tree, check_version, write_csv

from furones.algorithm import find_dominating_set


#: The bound of each strategy proved in Lean, as ``(a, b, c)`` for ``a n + b m + c`` steps, plus the
#: validation of the candidate (``recordOps``, 7 passes of ``n + 2m``). The strategies written as
#: metered programs (``Vega/Metered*.lean``) have the bounds of their program; ``baker_tscc`` and
#: ``auxiliary_fixed_layers`` keep the list of operations of ``Vega/StrategyOps.lean``.
PROGRAM_BOUNDS = {
    "reverse_delete_input": (9, 8, 0), "reverse_delete_reverse": (9, 8, 0),
    "reverse_delete_high": (9, 8, 0), "reverse_delete_low": (9, 8, 0),
    "closed_degree": (10, 12, 0), "max_coverage": (18, 18, 3),
    "low_degree_witness": (14, 14, 0), "medium_degree_witness": (17, 14, 0),
    "owner_late": (18, 14, 0), "owner_early": (18, 14, 0), "spanning_forest_dp": (27, 14, 0),
    "bipartite_double_cover": (7, 2, 0), "four_seeds": (112, 136, 20),
}
RECORD_PASSES = 7
#: Passes of the list of operations of the strategies that are not yet programs, plus the 7 of
#: ``recordOps``; the bound of the strategy is ``passes * (n + 2m)``.
LEAN_BOUNDS = {"baker_tscc": 26}


def lean_bound(name, n, m, candidates=0):
    """The bound proved in Lean for a strategy, or None when it is not one of the listed ones."""
    record = RECORD_PASSES * (n + 2 * m)
    if name in PROGRAM_BOUNDS:
        a, b, c = PROGRAM_BOUNDS[name]
        return a * n + b * m + c + record
    if name in LEAN_BOUNDS:
        return LEAN_BOUNDS[name] * (n + 2 * m)
    if name == "union_reprune":
        # (s + 16) n + 18 m + 3 for s candidates
        return (candidates + 16) * n + 18 * m + 3 + record
    if name == "auxiliary_fixed_layers":
        return 16 * (n + 2 * m) + 312 * m
    if name.startswith("bounded_swap"):
        return 310 * (n + m) + 7 * (n + 2 * m)
    return None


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
    violations = []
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
                        bound = lean_bound(name, record["vertices"], record["edges"], len(info["candidate_sizes"]))
                        if bound is not None and used > bound:
                            violations.append((family, k, G.number_of_nodes(), seed, name, used, bound))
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
    if violations:
        print(f"{len(violations)} strategy runs exceed the bound proved in Lean:")
        for family, k, n, seed, name, used, bound in violations[:20]:
            print(f"  {family} k={k} n={n} seed={seed} {name}: {used} > {bound}")
    else:
        print("every strategy stays within the bound proved in Lean on every graph")
    print("largest steps / (n + m) of each strategy:")
    for name, ratio in sorted(worst.items(), key=lambda item: -item[1]):
        print(f"  {name:28s} {ratio:8.2f}")
    print("total steps / (n + m) by size, per family and modulator size:")
    for key, points in sorted(totals.items()):
        print("  ", key, [round(t / s, 2) for s, t in sorted(points)])
    print(f"{len(rows)} rows written to {args.csv}")


if __name__ == "__main__":
    main()
