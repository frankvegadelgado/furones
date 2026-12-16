"""Steps and refined bound of strategy c0 of Furones on almost-tree graphs.

For every family, size and modulator size the script runs c0 with the planted modulator, alone and
with seeds (the whole vertex set and the greedy dominating set of networkx, which are the dominating
sets of other strategies in the guided run), and checks, without computing any optimum:

* the steps counted by the implementation (vertices visited and adjacency entries read) do not
  exceed ``trials * (4 n + 8 m)``, the bound proved in ``Vega/PySteps.lean`` (``pyChoiceSteps_le``,
  ``pyChoiceSteps_total``), and ``trials <= seeds + 4``;
* every output is a dominating set with at most ``|C| + |X|`` vertices, and at most
  ``|C| + |exposed(C & X)|`` vertices for every seed ``C`` (``Vega/Refined.lean``,
  ``c0_guidedFamily_exposed``), which is never larger than ``|C| + |X - C|``.

The script only reads the code of this repository (the folder ``furones``); the package need not be
installed, and it stops unless that code is version 0.4.1. Usage:
``python car/car_steps.py [--quick]``.
"""
import argparse
import os
import time

from almost_tree_graphs import FAMILIES, __version__, almost_tree, check_version, write_csv

import networkx as nx

from furones.almost_tree import c0_dominating_set, exposed_vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a small configuration")
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 1000, 5000])
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--seeds", type=int, default=3, help="graphs per configuration")
    parser.add_argument("--csv", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_steps.csv"))
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.ks, args.seeds = [100, 300], [0, 2, 8, 32], 1

    check_version()
    print(f"furones {__version__}: steps and refined bound of c0")
    rows = []
    failures = 0
    configs = [(f, k, n) for f in FAMILIES for k in args.ks for n in args.sizes if k < n]
    start = time.perf_counter()
    done = 0
    for family in FAMILIES:
        for k in args.ks:
            for n in args.sizes:
                if k >= n:
                    continue
                before = failures
                for seed in range(args.seeds):
                    G, X = almost_tree(family, n, k, seed)
                    X = list(X)
                    guided_seeds = [set(G), set(nx.dominating_set(G))]
                    for label, seeds in (("plain", None), ("guided", guided_seeds)):
                        info = {}
                        T = c0_dominating_set(G, modulator=X, info=info, seeds=seeds)
                        bounds = []
                        for C in seeds or []:
                            exp = exposed_vertices(G, X, C & set(X))
                            bounds.append((len(C) + len(exp), len(C) + len(set(X) - C)))
                        steps_ok = info["steps"] <= info["step_bound"]
                        trials_ok = info["trials"] <= len(seeds or []) + 4
                        dom_ok = nx.is_dominating_set(G, T)
                        add_ok = all(len(T) <= len(C) + len(X) for C in (seeds or []))
                        exposed_ok = all(len(T) <= a <= b for a, b in bounds)
                        ok = steps_ok and trials_ok and dom_ok and add_ok and exposed_ok
                        failures += not ok
                        rows.append({
                            "family": family, "k": k, "n": G.number_of_nodes(),
                            "m": G.number_of_edges(), "seed": seed, "run": label,
                            "trials": info["trials"], "steps": info["steps"],
                            "step_bound": info["step_bound"], "size": len(T),
                            "steps_ok": steps_ok, "trials_ok": trials_ok, "dominating": dom_ok,
                            "additive_ok": add_ok, "exposed_ok": exposed_ok})
                done += 1
                print(f"[{done}/{len(configs)}] {family:7} k={k:<3} n={n:<6} "
                      f"{'ok' if failures == before else 'FAILED'} "
                      f"({time.perf_counter() - start:.1f} s)", flush=True)
    write_csv(args.csv, rows)
    print(f"{len(rows)} runs, {failures} failures; written to {args.csv}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
