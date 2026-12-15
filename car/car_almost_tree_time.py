"""Running time of strategy c0 of Furones on almost-tree graphs.

For each family and size of the modulator (up to 64 vertices), c0 runs on graphs of doubling size
with the planted modulator. The script reports the time, the time per vertex and edge, and the ratio
of consecutive times (2 for a linear running time). No optimum is computed.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage:
``python car/car_almost_tree_time.py [--quick]``.
"""
import argparse
import time
import collections

from almost_tree_graphs import (FAMILIES, __version__, almost_tree, check_version, run_c0,
                                write_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[2000, 4000, 8000, 16000, 32000, 64000])
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 4, 16, 64])
    parser.add_argument("--seeds", type=int, default=3, help="graphs per configuration")
    parser.add_argument("--csv", default="car_almost_tree_time.csv")
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.ks, args.seeds = [500, 1000, 2000], [0, 8], 1

    check_version()
    print(f"furones {__version__}: running time of c0")
    rows = []
    total = sum(1 for _ in FAMILIES for k in args.ks for n in args.sizes if k < n)
    start, done = time.perf_counter(), 0
    for family in FAMILIES:
        for k in args.ks:
            for n in args.sizes:
                if k >= n:
                    continue
                mean_seconds = 0.0
                for seed in range(args.seeds):
                    G, X = almost_tree(family, n, k, seed)
                    _, info = run_c0(G, X)
                    size = G.number_of_nodes() + G.number_of_edges()
                    rows.append({
                        "family": family, "k": k, "n": G.number_of_nodes(),
                        "m": G.number_of_edges(), "seed": seed, "planted_X": len(X),
                        "trials": info["trials"], "exact": info["exact"],
                        "seconds": round(info["seconds"], 6),
                        "microseconds_per_n_plus_m": round(1e6 * info["seconds"] / size, 4),
                    })
                    mean_seconds += info["seconds"] / args.seeds
                done += 1
                print(f"[{done}/{total}] {family:7} k={k:<3} n={n:<6} "
                      f"c0 {mean_seconds:.4f} s ({time.perf_counter() - start:.1f} s)", flush=True)
    write_csv(args.csv, rows)

    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["family"], row["k"], row["n"])].append(row)
    print(f"{'family':7} {'k':>4} {'n':>7} {'mean s':>9} {'us/(n+m)':>9} {'x prev':>7} {'trials':>6}")
    previous = {}
    for (family, k, n), group in sorted(groups.items()):
        mean = sum(r["seconds"] for r in group) / len(group)
        per = sum(r["microseconds_per_n_plus_m"] for r in group) / len(group)
        ratio = mean / previous[(family, k)] if previous.get((family, k)) else float("nan")
        previous[(family, k)] = mean
        print(f"{family:7} {k:>4} {n:>7} {mean:>9.4f} {per:>9.3f} {ratio:>7.2f} "
              f"{group[0]['trials']:>6}")
    print(f"{len(rows)} runs, results in {args.csv}")


if __name__ == "__main__":
    main()
