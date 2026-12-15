"""Running time of strategy c0 when the feedback vertex set has floor(sqrt(n)) vertices.

For each family, c0 runs with the planted modulator of ``floor(sqrt(n))`` vertices on graphs whose
size is multiplied by 4 (so the modulator doubles). The script reports the time, the time per
vertex and edge, and the ratio of consecutive times (4 for a linear running time). No optimum is
computed. The family ``dense`` has about ``n * sqrt(n) / 4`` edges and stops at ``--dense-max-n``.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage:
``python car/car_sqrt_time.py [--quick]``.
"""
import argparse
import collections
import math
import time

from almost_tree_graphs import FAMILIES, __version__, almost_tree, check_version, run_c0, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 16384, 65536, 262144])
    parser.add_argument("--dense-max-n", type=int, default=16384)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--csv", default="car_sqrt_time.csv")
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.seeds, args.dense_max_n = [1024, 4096, 16384], 1, 4096

    check_version()
    print(f"furones {__version__}: running time of c0 with floor(sqrt(n)) modulator vertices",
          flush=True)
    jobs = [(family, n) for family in FAMILIES for n in args.sizes
            if family != "dense" or n <= args.dense_max_n]
    total = len(jobs) * args.seeds
    done, started = 0, time.perf_counter()
    rows = []
    for family, n in jobs:
        for seed in range(args.seeds):
            done += 1
            G, X = almost_tree(family, n, math.isqrt(n), seed)
            _, info = run_c0(G, X)
            size = G.number_of_nodes() + G.number_of_edges()
            print(f"[{done}/{total}] {family} n={n} |X|={len(X)} seed={seed}: "
                  f"{info['seconds']:.3f}s, {time.perf_counter() - started:.0f}s elapsed",
                  flush=True)
            rows.append({
                "family": family, "n": G.number_of_nodes(), "m": G.number_of_edges(),
                "sqrt_n": math.isqrt(n), "seed": seed, "planted_X": len(X),
                "trials": info["trials"], "exact": info["exact"],
                "seconds": round(info["seconds"], 6),
                "microseconds_per_n_plus_m": round(1e6 * info["seconds"] / size, 4),
            })
    write_csv(args.csv, rows)

    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["family"], row["n"])].append(row)
    print()
    print(f"{'family':7} {'n':>7} {'|X|':>5} {'mean s':>9} {'us/(n+m)':>9} {'x prev':>7} {'trials':>6}")
    previous = {}
    for (family, n), group in sorted(groups.items()):
        mean = sum(r["seconds"] for r in group) / len(group)
        per = sum(r["microseconds_per_n_plus_m"] for r in group) / len(group)
        ratio = mean / previous[family] if previous.get(family) else float("nan")
        previous[family] = mean
        print(f"{family:7} {n:>7} {group[0]['planted_X']:>5} {mean:>9.4f} {per:>9.3f} {ratio:>7.2f} "
              f"{group[0]['trials']:>6}")
    print(f"{len(rows)} runs, results in {args.csv}")


if __name__ == "__main__":
    main()
