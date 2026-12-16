#!/usr/bin/env python3
# Created on 07/10/2026
# Author: Frank Vega
"""
CAR strategy-winner report for Furones (Minimum Dominating Set).

Runs every candidate strategy of ``furones.polynomial.find_dominating_set`` (the pipeline behind
``furones.algorithm.find_dominating_set``) separately on each instance, on the quotient by true
twins that the pipeline uses, prunes each candidate exactly as the pipeline does, checks that it
dominates the graph, and records which strategy (or strategies, on ties) produced the smallest
set.  The guided run of ``c0``, the union re-prune and the two bounded swap searches of the
pipeline are computed from the pruned candidates of the instance, in the order of the pipeline,
and compete in the same table.  The full Furones answer and, when requested, the exact optimum
are reported alongside; the answer of Furones is the smallest valid candidate, so it equals the
best strategy size.

Instances come from built-in generator families and/or a directory of DIMACS
files (the same format ``iris``/``furones`` read).

Outputs (in --out, default: this folder):
    strategy_winners_by_instance.csv   one row per instance
    strategy_winners_summary.csv       one row per strategy
and a summary table on the console.

Examples:
    python car/run_strategy_winners.py
    python car/run_strategy_winners.py --sizes 30 60 120 --seeds 10 --exact milp
    python car/run_strategy_winners.py --input-dir benchmarks --families none
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from furones import algorithm as A  # noqa: E402
from furones import improve as refiners  # noqa: E402
from furones.almost_tree import c0_dominating_set, resolve_modulator  # noqa: E402
from furones.weighted_search import weighted_swap_search  # noqa: E402
from furones.weighted_twins import compress  # noqa: E402


# ---------------------------------------------------------------------------
# Strategies (the same candidates the Furones portfolio compares)
# ---------------------------------------------------------------------------


def _generators(q: nx.Graph) -> List[Tuple[str, Callable[[], Set[Any]]]]:
    """The strategies of furones.polynomial after c0 and reverse_delete_input, as calls on q."""
    out: List[Tuple[str, Callable[[], Set[Any]]]] = [
        ("max_coverage", lambda: A.greedy_max_coverage_dominating_set(q)),
        ("closed_degree", lambda: A.greedy_closed_degree_dominating_set(q)),
        ("low_degree_witness", lambda: A.low_degree_witness_dominating_set(q)),
        ("medium_degree_witness", lambda: A.medium_degree_witness_dominating_set(q)),
        ("owner_late", lambda: A.order_ownership_witness_dominating_set(q, "late")),
        ("owner_early", lambda: A.order_ownership_witness_dominating_set(q, "early")),
        ("reverse_delete_reverse", lambda: A.reverse_delete_dominating_set(q, "reverse_input")),
        ("reverse_delete_high", lambda: A.reverse_delete_dominating_set(q, "high_degree")),
        ("reverse_delete_low", lambda: A.reverse_delete_dominating_set(q, "low_degree")),
        ("spanning_forest_dp", lambda: A.spanning_tree_dominating_set(q)),
        ("baker_tscc", lambda: A.lifted_tscc_baker_dominating_set(q)),
        ("bipartite_double_cover", lambda: A.max_cut_bipartite(q)),
        ("four_seeds", lambda: A.seed_and_complete_dominating_set(q, seed_limit=4)),
    ]
    if len(q) <= 3000 and q.number_of_edges() <= 15000:
        out.append(("auxiliary_fixed_layers",
                    lambda: A.salvador_planar_bipartite_baker_candidate(q, eps=1.0)))
    return out


SWAP_SEEDS = (20261215, 20261216)
GENERATOR_NAMES = ["reverse_delete_input", "max_coverage", "closed_degree", "low_degree_witness",
                   "medium_degree_witness", "owner_late", "owner_early", "reverse_delete_reverse",
                   "reverse_delete_high", "reverse_delete_low", "spanning_forest_dp", "baker_tscc",
                   "bipartite_double_cover", "four_seeds", "auxiliary_fixed_layers"]
GUIDED_NAME = "c0_guided"
IMPROVEMENT_NAMES = ["union_reprune"] + [f"bounded_swap_{seed}" for seed in SWAP_SEEDS]
STRATEGY_NAMES = ["c0"] + GENERATOR_NAMES + [GUIDED_NAME] + IMPROVEMENT_NAMES


def _working_graph(graph: nx.Graph) -> Tuple[nx.Graph, Set[Any]]:
    """Same preprocessing as furones.polynomial: drop self-loops; isolated vertices stay."""
    W = nx.Graph(graph)
    W.remove_edges_from(list(nx.selfloop_edges(W)))
    return W, set()


def run_strategies(graph: nx.Graph) -> Dict[str, Dict[str, Any]]:
    """Return {strategy: {size, valid, seconds, error}} for one instance.

    The strategies run on the quotient of the graph by true twins, in the order of
    furones.polynomial; a strategy that does not run on the instance (auxiliary_fixed_layers on
    a large graph) has no entry.  Sizes include the isolated vertices.
    """
    W, isolates = _working_graph(graph)
    out: Dict[str, Dict[str, Any]] = {}
    if W.number_of_nodes():
        q = compress(W, kind="true")[0]
    else:
        q = W
    nodes = set(q)
    pool: List[Set[Any]] = []
    best: List[Set[Any]] = [set(nodes)]

    def record(name: str, produce: Callable[[], Set[Any]], t0: float) -> None:
        rec: Dict[str, Any] = {"size": None, "valid": False, "seconds": 0.0, "error": ""}
        try:
            if not nodes:
                D: Set[Any] = set()
                rec["valid"] = True
            else:
                raw = set(produce()) & nodes
                if nx.is_dominating_set(q, raw):
                    D = A.prune_redundant_vertices_dominating(q, raw)
                    rec["valid"] = nx.is_dominating_set(q, D)
                else:
                    D = raw
            rec["size"] = len(D) + len(isolates)
            if rec["valid"]:
                pool.append(D)
                if len(D) < len(best[0]):
                    best[0] = D
        except Exception as exc:  # a failing strategy must not stop the run
            rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rec["seconds"] = time.perf_counter() - t0
        out[name] = rec

    modulus = resolve_modulator(q, None) if nodes else None
    record("c0", lambda: c0_dominating_set(q, modulator=modulus), time.perf_counter())
    record("reverse_delete_input", lambda: A.reverse_delete_dominating_set(q, "input"), time.perf_counter())
    for name, build in _generators(q):
        record(name, build, time.perf_counter())
    record(GUIDED_NAME, lambda: c0_dominating_set(q, modulator=modulus, seeds=list(pool)), time.perf_counter())

    order = list(q)
    index = {v: i for i, v in enumerate(order)}
    adj = [[index[u] for u in q[v]] for v in order]
    indexed = [{index[v] for v in c} for c in pool]
    record("union_reprune",
           lambda: {order[i] for i in refiners.union_reprune(adj, indexed)} if indexed else set(),
           time.perf_counter())
    for seed in SWAP_SEEDS:
        def swap(seed: int = seed) -> Set[Any]:
            flags = [v in best[0] for v in order]
            chosen = weighted_swap_search(adj, flags, budget=8.0, seed=seed, floor=0, target=0)
            return {v for v, yes in zip(order, chosen) if yes}
        record(f"bounded_swap_{seed}", swap, time.perf_counter())
    return out


# ---------------------------------------------------------------------------
# Exact optimum (optional)
# ---------------------------------------------------------------------------


def exact_optimum(graph: nx.Graph, mode: str, brute_limit: int) -> Optional[int]:
    if mode == "none":
        return None
    n = graph.number_of_nodes()
    if mode == "brute" or (mode == "auto" and n <= brute_limit):
        if n > brute_limit:
            return None
        D = A.find_dominating_set_brute_force(graph)
        return None if D is None else len(D)
    # MILP via SciPy (a Furones dependency)
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except Exception:
        return None
    if n == 0:
        return 0
    idx = {v: i for i, v in enumerate(graph.nodes())}
    M = lil_matrix((n, n))
    for v in graph.nodes():
        i = idx[v]
        M[i, i] = 1
        for u in graph.neighbors(v):
            M[i, idx[u]] = 1
    res = milp(
        np.ones(n),
        constraints=LinearConstraint(M.tocsr(), 1, np.inf),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
    )
    return int(round(res.fun)) if res.success else None


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------


def _tree_plus(n: int, extra: int, rng: random.Random) -> nx.Graph:
    G = nx.random_labeled_tree(n, seed=rng.randrange(2**31))
    while G.number_of_edges() < n - 1 + extra:
        u, v = rng.sample(range(n), 2)
        G.add_edge(u, v)
    return G


def _caterpillar(n: int, rng: random.Random) -> nx.Graph:
    spine = max(2, n // 3)
    G = nx.path_graph(spine)
    for v in range(spine, n):
        G.add_edge(v, rng.randrange(spine))
    return G


def _planted(n: int, rng: random.Random) -> nx.Graph:
    """k hidden dominators plus noise edges."""
    k = max(1, n // 10)
    G = nx.empty_graph(n)
    for v in range(k, n):
        G.add_edge(v, rng.randrange(k))
    for _ in range(n):
        u, v = rng.sample(range(k, n), 2)
        G.add_edge(u, v)
    return G


FAMILIES: Dict[str, Callable[[int, random.Random], nx.Graph]] = {
    "tree": lambda n, r: nx.random_labeled_tree(n, seed=r.randrange(2**31)),
    "caterpillar": _caterpillar,
    "tree_plus_n8": lambda n, r: _tree_plus(n, max(1, n // 8), r),
    "gnp_avgdeg3": lambda n, r: nx.gnp_random_graph(n, 3 / max(1, n - 1), seed=r.randrange(2**31)),
    "gnp_avgdeg8": lambda n, r: nx.gnp_random_graph(n, 8 / max(1, n - 1), seed=r.randrange(2**31)),
    "gnp_dense": lambda n, r: nx.gnp_random_graph(n, 0.3, seed=r.randrange(2**31)),
    "grid": lambda n, r: nx.convert_node_labels_to_integers(
        nx.grid_2d_graph(max(2, int(n ** 0.5)), max(2, n // max(2, int(n ** 0.5))))
    ),
    "geometric": lambda n, r: nx.random_geometric_graph(n, (6 / n) ** 0.5, seed=r.randrange(2**31)),
    "barabasi_albert_2": lambda n, r: nx.barabasi_albert_graph(n, 2, seed=r.randrange(2**31)),
    "watts_strogatz_4": lambda n, r: nx.connected_watts_strogatz_graph(n, 4, 0.2, seed=r.randrange(2**31)),
    "random_regular_3": lambda n, r: nx.random_regular_graph(3, n + (n % 2), seed=r.randrange(2**31)),
    "planted_dominators": _planted,
}


def generated_instances(
    families: List[str], sizes: List[int], seeds: int, base_seed: int
) -> Iterable[Tuple[str, str, int, int, nx.Graph]]:
    for fam in families:
        for n in sizes:
            for s in range(seeds):
                rng = random.Random(f"{base_seed}-{fam}-{n}-{s}")
                G = FAMILIES[fam](n, rng)
                yield f"{fam}_n{n}_s{s}", fam, n, s, G


def file_instances(directory: str) -> Iterable[Tuple[str, str, int, int, nx.Graph]]:
    from furones import parser, utils

    for path in sorted(utils.get_file_names(directory)):
        full = path if os.path.isabs(path) else os.path.join(directory, path)
        try:
            G = parser.read(full)
        except Exception as exc:
            print(f"  skip {full}: {exc}", file=sys.stderr)
            continue
        yield utils.get_file_name(full), "file", G.number_of_nodes(), -1, G


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Which Furones strategy wins on each instance.")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES),
                    help=f"generator families, or 'none' (choices: {', '.join(FAMILIES)})")
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 60, 150])
    ap.add_argument("--seeds", type=int, default=5, help="instances per family and size")
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--input-dir", default=None, help="also run every DIMACS file in this directory")
    ap.add_argument("--exact", choices=["auto", "brute", "milp", "none"], default="auto",
                    help="exact optimum: auto = brute force up to --brute-limit nodes, MILP above")
    ap.add_argument("--brute-limit", type=int, default=20)
    ap.add_argument("--no-furones", action="store_true", help="skip the full find_dominating_set run")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    families = [] if args.families == ["none"] else args.families
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        ap.error(f"unknown families: {unknown}")

    instances: List[Iterable] = [generated_instances(families, args.sizes, args.seeds, args.base_seed)]
    if args.input_dir:
        instances.append(file_instances(args.input_dir))

    os.makedirs(args.out, exist_ok=True)
    by_inst_path = os.path.join(args.out, "strategy_winners_by_instance.csv")
    summary_path = os.path.join(args.out, "strategy_winners_summary.csv")

    wins = Counter()          # strategy reached the best size (ties count for all)
    unique_wins = Counter()   # strategy was the only one to reach the best size
    optimal_hits = Counter()  # strategy reached the exact optimum
    invalid = Counter()
    ratio_sum = defaultdict(float)
    ratio_cnt = Counter()
    time_sum = defaultdict(float)
    family_winners: Dict[str, Counter] = defaultdict(Counter)
    total = 0

    fields = (["instance", "family", "n", "m", "seed", "optimum", "furones_size",
               "best_strategy_size", "winners", "unique_winner"]
              + [f"{s}_size" for s in STRATEGY_NAMES])

    with open(by_inst_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for source in instances:
            for inst, fam, n, seed, G in source:
                total += 1
                res = run_strategies(G)
                sizes = {s: r["size"] for s, r in res.items() if r["valid"]}
                for s, r in res.items():
                    time_sum[s] += r["seconds"]
                    if not r["valid"]:
                        invalid[s] += 1
                best = min(sizes.values()) if sizes else None
                winners = [s for s in STRATEGY_NAMES if sizes.get(s) == best]
                for s in winners:
                    wins[s] += 1
                    family_winners[fam][s] += 1
                if len(winners) == 1:
                    unique_wins[winners[0]] += 1

                opt = exact_optimum(G, args.exact, args.brute_limit)
                ref = opt if opt is not None else best
                for s, k in sizes.items():
                    if opt is not None and k == opt:
                        optimal_hits[s] += 1
                    if ref:
                        ratio_sum[s] += k / ref
                        ratio_cnt[s] += 1

                fur = None
                if not args.no_furones:
                    try:
                        fur = len(A.find_dominating_set(G))
                    except Exception as exc:
                        fur = f"error: {type(exc).__name__}"

                row = {
                    "instance": inst, "family": fam, "n": G.number_of_nodes(),
                    "m": G.number_of_edges(), "seed": seed,
                    "optimum": "" if opt is None else opt,
                    "furones_size": "" if fur is None else fur,
                    "best_strategy_size": "" if best is None else best,
                    "winners": ";".join(winners),
                    "unique_winner": winners[0] if len(winners) == 1 else "",
                }
                for s in STRATEGY_NAMES:
                    row[f"{s}_size"] = sizes.get(s, "" if s not in res else ("invalid" if not res[s]["error"] else "error"))
                writer.writerow(row)
                fh.flush()

                tag = f"opt={opt} " if opt is not None else ""
                print(f"{inst:32s} n={G.number_of_nodes():<5d} {tag}best={best} "
                      f"furones={fur}  winners: {', '.join(winners)}")

    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy", "instances", "wins", "win_rate", "unique_wins",
                         "optimal_hits", "mean_ratio", "invalid", "total_seconds"])
        for s in STRATEGY_NAMES:
            writer.writerow([
                s, total, wins[s], f"{wins[s] / total:.4f}" if total else "",
                unique_wins[s], optimal_hits[s],
                f"{ratio_sum[s] / ratio_cnt[s]:.4f}" if ratio_cnt[s] else "",
                invalid[s], f"{time_sum[s]:.3f}",
            ])

    ratio_label = "ratio vs optimum" if args.exact != "none" else "ratio vs best"
    print(f"\n{total} instances.  wins = reached the smallest size (ties count for every tied strategy)")
    print(f"{'strategy':26s} {'wins':>6s} {'unique':>7s} {'optimal':>8s} {'mean ' + ratio_label:>22s} {'invalid':>8s} {'sec':>8s}")
    for s in sorted(STRATEGY_NAMES, key=lambda x: (-wins[x], -unique_wins[x])):
        mr = f"{ratio_sum[s] / ratio_cnt[s]:.4f}" if ratio_cnt[s] else "-"
        print(f"{s:26s} {wins[s]:6d} {unique_wins[s]:7d} {optimal_hits[s]:8d} {mr:>22s} {invalid[s]:8d} {time_sum[s]:8.2f}")

    print("\nTop strategy per family (by wins):")
    for fam, c in family_winners.items():
        top = c.most_common(3)
        print(f"  {fam:20s} " + ", ".join(f"{s} ({k})" for s, k in top))

    print(f"\nWrote {by_inst_path}\nWrote {summary_path}")


if __name__ == "__main__":
    main()
