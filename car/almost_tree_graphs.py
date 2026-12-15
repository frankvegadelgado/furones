"""Shared helpers for the almost-tree car experiments of Furones.

The experiment scripts of this folder import the code of the repository itself (the folder
``furones`` next to ``car``), so they work whether or not the package is installed.
"""
import csv
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

import furones as _furones  # noqa: E402
from furones import __version__  # noqa: E402
from furones.algorithm import find_dominating_set  # noqa: E402
from furones.almost_tree import c0_dominating_set  # noqa: E402

FAMILIES = ("hub", "edges", "dense")

EXPECTED_VERSION = "0.4.1"


def check_version():
    """Stop unless the code under test is the Furones ``0.4.1`` of this repository."""
    package = pathlib.Path(_furones.__file__).resolve()
    if __version__ != EXPECTED_VERSION:
        sys.exit(f"furones {__version__} found, version {EXPECTED_VERSION} required ({package})")
    if ROOT not in package.parents:
        sys.exit(f"furones imported from {package}, outside this repository ({ROOT})")
    return __version__


def random_tree(n, rng):
    """Random recursive tree on the vertices ``0..n-1``."""
    tree = nx.Graph()
    tree.add_nodes_from(range(n))
    for v in range(1, n):
        tree.add_edge(v, rng.randrange(v))
    return tree


def almost_tree(family, n, k, seed):
    """An almost-tree graph with ``n`` vertices and a planted feedback vertex set ``X``.

    ``hub``:   a random tree on ``n - k`` vertices plus ``k`` modulator vertices, each joined to
               six tree vertices and to every other modulator vertex with probability 1/2.
    ``edges``: a random tree on ``n`` vertices plus ``k`` random extra edges; ``X`` holds one
               endpoint of each extra edge.
    ``dense``: a random tree on ``n - k`` vertices plus ``k`` modulator vertices, each joined to a
               quarter of the tree vertices.
    Returns ``(G, X)``; ``G - X`` is a forest.
    """
    rng = random.Random(f"{family}-{n}-{k}-{seed}")
    if family == "edges":
        G = random_tree(n, rng)
        X = set()
        added = 0
        attempts = 0
        while added < k and attempts < 100 * (k + 1):
            attempts += 1
            u, v = rng.sample(range(n), 2)
            if G.has_edge(u, v):
                continue
            G.add_edge(u, v)
            X.add(rng.choice((u, v)))
            added += 1
        return G, sorted(X)
    base = n - k
    G = random_tree(base, rng)
    X = list(range(base, n))
    G.add_nodes_from(X)
    tree_vertices = list(range(base))
    for x in X:
        if family == "hub":
            targets = rng.sample(tree_vertices, min(6, base))
        elif family == "dense":
            targets = rng.sample(tree_vertices, max(1, base // 4))
        else:
            raise ValueError(f"unknown family {family}")
        G.add_edges_from((x, t) for t in targets)
    if family == "hub":
        for i, x in enumerate(X):
            for y in X[i + 1:]:
                if rng.random() < 0.5:
                    G.add_edge(x, y)
    return G, X


def optimum(G, time_limit=60.0):
    """The domination number of ``G`` by an integer program (SciPy HiGHS), or ``None`` when the
    time limit is hit."""
    import numpy as np
    import scipy.sparse as sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    nodes = list(G)
    n = len(nodes)
    if n == 0:
        return 0
    index = {v: i for i, v in enumerate(nodes)}
    rows, cols = [], []
    for v in nodes:
        i = index[v]
        rows.append(i)
        cols.append(i)
        for u in G[v]:
            rows.append(i)
            cols.append(index[u])
    matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    result = milp(c=np.ones(n),
                  constraints=LinearConstraint(matrix, lb=np.ones(n), ub=np.inf),
                  integrality=np.ones(n), bounds=Bounds(0, 1),
                  options={"time_limit": time_limit})
    if result.status == 0 and result.x is not None:
        return int(round(result.fun))
    return None


def run_c0(G, modulator):
    """``c0`` alone, on the graph itself: ``(set, info)``."""
    import time
    info = {}
    started = time.perf_counter()
    chosen = c0_dominating_set(G, modulator=modulator, info=info)
    info["seconds"] = time.perf_counter() - started
    return chosen, info


def run_furones(G, modulator):
    """The uniform Furones entry point: ``(set, info)``; ``info['c0']`` describes strategy c0."""
    import time
    info = {}
    started = time.perf_counter()
    chosen = find_dominating_set(G, modulator=modulator, info=info)
    info["seconds"] = time.perf_counter() - started
    return chosen, info


def write_csv(path, rows):
    if not rows:
        return
    rows = [{"furones_version": __version__, **row} for row in rows]
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
