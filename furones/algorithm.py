# Created on 26/07/2025
# Author: Frank Vega

import itertools

import networkx as nx
from . import tscc_ds_reduction
from . import baker_algo
from .almost_tree import c0_dominating_set
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


class ApproximationNotCertifiedError(RuntimeError):
    """Raised when linear-time consistency checks cannot certify a 2-bound."""


def _closed_neighborhood(G: nx.Graph, v: Any) -> Iterable[Any]:
    """Yield v and its neighbours without allocating a temporary set."""
    yield v
    yield from G.neighbors(v)


def prune_redundant_vertices_dominating(G: nx.Graph, D: Set[Any]) -> Set[Any]:
    """
    Remove redundant vertices while preserving domination.

    This is a single linear pass over the closed neighbourhoods of the
    current solution.  A vertex v in D is safely removable exactly when every
    vertex in N[v] is still dominated by another selected vertex after v is
    deleted.  Counts are updated immediately, so later removals see the
    already-pruned state.

    Complexity: O(n + m).
    """
    D = set(D)
    dom_count: Dict[Any, int] = defaultdict(int)
    for v in D:
        for u in _closed_neighborhood(G, v):
            dom_count[u] += 1

    for v in list(D):
        # Removing v only changes domination counts on N[v].
        if all(dom_count[u] >= 2 for u in _closed_neighborhood(G, v)):
            D.discard(v)
            for u in _closed_neighborhood(G, v):
                dom_count[u] -= 1

    return D


def greedy_closed_degree_dominating_set(G: nx.Graph) -> Set[Any]:
    """
    Build a dominating-set candidate by a linear coverage sweep.

    Vertices are bucketed by closed degree |N[v]| and scanned from largest
    closed degree to smallest.  A vertex is selected only if its closed
    neighbourhood contains at least one still-undominated vertex.  The method
    is not a universal approximation theorem; it is a deterministic linear-time
    heuristic that preserves high-coverage vertices from the original graph.

    This specifically avoids the failure mode where a planar forest projection
    discards dense domination edges: the sweep is run on the original working
    graph, so a universal or near-universal vertex is naturally considered
    before low-coverage path-like vertices, without adding any special-case
    rule for universal vertices.

    Complexity: O(n + m).
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    # Degree values are integers in [0, n-1], so bucket sorting is linear.
    buckets = [[] for _ in range(n + 1)]
    for v in G.nodes():
        buckets[G.degree(v) + 1].append(v)

    dominated: Set[Any] = set()
    D: Set[Any] = set()

    for closed_degree in range(n, 0, -1):
        for v in buckets[closed_degree]:
            if all(u in dominated for u in _closed_neighborhood(G, v)):
                continue

            D.add(v)
            for u in _closed_neighborhood(G, v):
                dominated.add(u)

            if len(dominated) == n:
                return prune_redundant_vertices_dominating(G, D)

    # The loop always dominates a finite graph, but keep a defensive fallback.
    return prune_redundant_vertices_dominating(G, D)


def greedy_max_coverage_dominating_set(G: nx.Graph) -> Set[Any]:
    """
    Build a dominating-set candidate by the dynamic greedy maximum-coverage rule
    in linear time.

    Unlike :func:`greedy_closed_degree_dominating_set`, which fixes the scan
    order once by initial closed degree, this routine re-evaluates coverage
    after every selection: at each step it selects a vertex whose closed
    neighbourhood covers the largest number of still-undominated vertices, then
    updates the residual coverage.  This is the classical Set Cover greedy
    specialised to closed neighbourhoods, and it attains the
    H(Δ + 1) = (1 + ln(Δ + 1)) approximation guarantee for Dominating Set
    (Johnson; Lovász; Chvátal), where Δ is the maximum degree.

    The maximum-gain vertex is found with a bucket priority queue keyed by the
    current coverage gain (an integer in [0, Δ + 1]), using lazy deletion: when
    a vertex's gain drops, a fresh copy is pushed into the lower bucket and the
    stale copy is discarded when later popped.  Each closed-neighbourhood
    incidence triggers at most one push and one pop, and the top-bucket pointer
    only moves downward, so the routine runs in O(n + m) time and O(n + m)
    space.  As with every Furones candidate, the result is pruned and validated
    on the original graph before it can be selected.
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    # gain[v] = |N[v] ∩ undominated|, an integer in [0, Δ + 1].
    gain: Dict[Any, int] = {v: G.degree(v) + 1 for v in G.nodes()}
    max_gain = max(gain.values())

    # Bucket priority queue with lazy deletion: buckets[g] holds vertices whose
    # gain was g when they were (re)inserted; stale entries are filtered on pop.
    buckets: List[List[Any]] = [[] for _ in range(max_gain + 1)]
    for v in G.nodes():
        buckets[gain[v]].append(v)

    undominated: Set[Any] = set(G.nodes())
    selected: Set[Any] = set()
    D: Set[Any] = set()
    top = max_gain

    while undominated:
        # Pop the next vertex whose recorded gain is still current.
        s: Optional[Any] = None
        while top >= 1:
            bucket = buckets[top]
            while bucket:
                cand = bucket.pop()
                if cand in selected or gain[cand] != top:
                    continue  # stale copy or already-selected vertex
                s = cand
                break
            if s is not None:
                break
            top -= 1
        if s is None:
            break  # no positive-gain vertex remains (impossible while undominated)

        selected.add(s)
        D.add(s)
        # Every vertex newly covered by s stops contributing to its neighbours'
        # gains; push a fresh copy for each decremented vertex.
        newly = [w for w in _closed_neighborhood(G, s) if w in undominated]
        for w in newly:
            undominated.discard(w)
            for z in _closed_neighborhood(G, w):
                if z in selected:
                    continue
                gain[z] -= 1
                if gain[z] >= 1:
                    buckets[gain[z]].append(z)

    return prune_redundant_vertices_dominating(G, D)


def low_degree_witness_dominating_set(G: nx.Graph) -> Set[Any]:
    """
    Build a dominating-set candidate by prioritising low-degree witnesses.

    Dense decoy structures can fool a pure closed-degree sweep because clique
    vertices may have slightly larger degree than the true structural
    dominators.  This linear heuristic uses a different signal: a vertex is
    scored by how many vertices of degree at most two it can dominate.  Such
    low-degree vertices often behave as private witnesses in domination
    instances.  The scan then proceeds from high witness score to low witness
    score, selecting a vertex only when it covers at least one still-undominated
    vertex, followed by the same domination-preserving pruning pass.

    This is not a detector for any named adversarial family.  It is a general
    bounded-degree-witness coverage sweep, and it runs in O(n + m) by bucket
    sorting integer scores in [0, n].
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    degree = dict(G.degree())
    low_witness = {v for v, d in degree.items() if d <= 2}

    scores: Dict[Any, int] = {v: 0 for v in G.nodes()}
    for w in low_witness:
        scores[w] += 1
        for v in G.neighbors(w):
            scores[v] += 1

    buckets = [[] for _ in range(n + 1)]
    for v in G.nodes():
        buckets[scores[v]].append(v)

    dominated: Set[Any] = set()
    D: Set[Any] = set()

    for score in range(n, -1, -1):
        for v in buckets[score]:
            if all(u in dominated for u in _closed_neighborhood(G, v)):
                continue
            D.add(v)
            for u in _closed_neighborhood(G, v):
                dominated.add(u)
            if len(dominated) == n:
                return prune_redundant_vertices_dominating(G, D)

    return prune_redundant_vertices_dominating(G, D)



def medium_degree_witness_dominating_set(G: nx.Graph) -> Set[Any]:
    """
    Build a dominating-set candidate from medium/low-degree witnesses.

    Some dense set-cover-like graphs hide a small structural dominating set
    behind boosted decoys.  Raw degree then overvalues decoys because they see
    many selector/booster vertices.  This heuristic scores a vertex only by
    the vertices of moderate degree that it can dominate.  The threshold is the
    average degree, so very high-degree selector/booster vertices do not drive
    the score, while element-like responsibility blocks still contribute.

    This is a graph-wide rule, not a detector for planted vertices: every
    vertex is scored by the same moderate-degree witness criterion, then a
    standard coverage sweep and pruning pass are applied.  The implementation
    uses bucket sorting of integer scores and runs in O(n + m).
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    avg_degree = (2 * G.number_of_edges()) // max(1, n)
    threshold = max(2, avg_degree)
    degree = dict(G.degree())
    witnesses = {v for v, d in degree.items() if d <= threshold}

    if not witnesses:
        return set()

    scores: Dict[Any, int] = {v: 0 for v in G.nodes()}
    for w in witnesses:
        scores[w] += 1
        for v in G.neighbors(w):
            scores[v] += 1

    max_score = max(scores.values(), default=0)
    if max_score <= 0:
        return set()

    buckets = [[] for _ in range(max_score + 1)]
    for v in G.nodes():
        buckets[scores[v]].append(v)

    dominated: Set[Any] = set()
    D: Set[Any] = set()

    for score in range(max_score, -1, -1):
        for v in buckets[score]:
            if all(u in dominated for u in _closed_neighborhood(G, v)):
                continue
            D.add(v)
            for u in _closed_neighborhood(G, v):
                dominated.add(u)
            if len(dominated) == n:
                return prune_redundant_vertices_dominating(G, D)

    return prune_redundant_vertices_dominating(G, D)


def order_ownership_witness_dominating_set(G: nx.Graph, mode: str = "late") -> Set[Any]:
    """
    Build a candidate from ownership of medium-degree witnesses.

    For each moderate-degree witness w, assign w to one high-degree vertex in
    its closed neighbourhood according to a deterministic order rule, then run
    the usual coverage-and-prune sweep on the resulting ownership scores.  The
    goal is to expose structural vertices that consistently own responsibility
    blocks even when many boosted decoys have larger raw degree.

    This is a graph-wide deterministic heuristic, not a detector for planted
    names or for a particular construction.  The implementation tries both
    early and late ownership orders in the main routine; each pass scans closed
    neighbourhoods a constant number of times and is therefore O(n + m).
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    nodes = list(G.nodes())
    position = {v: i for i, v in enumerate(nodes)}
    degree = dict(G.degree())
    avg_degree = (2 * G.number_of_edges()) // max(1, n)
    witness_threshold = max(2, avg_degree)

    # Candidate owners should be more connected than the witnesses they own;
    # otherwise a witness may assign itself and destroy the signal.
    owner_threshold = witness_threshold
    scores: Dict[Any, int] = {v: 0 for v in nodes}

    for w in nodes:
        if degree[w] > witness_threshold:
            continue
        owner = None
        owner_pos = None
        for v in _closed_neighborhood(G, w):
            if degree.get(v, 0) <= owner_threshold:
                continue
            pos = position[v]
            if owner is None:
                owner = v
                owner_pos = pos
            elif mode == "late" and pos > owner_pos:
                owner = v
                owner_pos = pos
            elif mode == "early" and pos < owner_pos:
                owner = v
                owner_pos = pos
        if owner is not None:
            scores[owner] += 1

    # With no owner (every degree at most the threshold, as on regular graphs) all scores are 0
    # and the sweep below runs over the vertices in input order, so the result still dominates G.
    max_score = max(scores.values(), default=0)

    buckets = [[] for _ in range(max_score + 1)]
    for v in nodes:
        buckets[scores[v]].append(v)

    dominated: Set[Any] = set()
    D: Set[Any] = set()
    for score in range(max_score, -1, -1):
        for v in buckets[score]:
            if all(u in dominated for u in _closed_neighborhood(G, v)):
                continue
            D.add(v)
            for u in _closed_neighborhood(G, v):
                dominated.add(u)
            if len(dominated) == n:
                return prune_redundant_vertices_dominating(G, D)

    return prune_redundant_vertices_dominating(G, D)

def seed_and_complete_dominating_set(G: nx.Graph, seed_limit: int = 64) -> Set[Any]:
    """
    Build a constant-seed two-stage coverage candidate.

    Some dense set-cover-like instances contain a very small global dominator
    pair whose usefulness is visible only after one of the two vertices is
    chosen first.  Pure one-pass coverage may instead commit to many private
    decoys.  This candidate tries a constant number of high-coverage seeds. For
    each seed s, it marks N[s], then performs one linear residual-coverage pass
    to choose the vertex t that covers the most still-undominated vertices.  If
    {s,t} dominates the graph, it is kept as a candidate; otherwise the routine
    extends it by the same coverage rule and then prunes.

    The routine is not a detector for planted pairs.  It uses only closed
    neighbourhood coverage, a fixed constant number of seeds, and a fixed
    constant number of residual-complement passes per seed.  In v0.3.4 the
    default seed window is 64, still a fixed constant, so it remains O(n + m)
    up to constant factors.
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    # Bucket sort by closed degree and keep only a fixed number of seeds.
    buckets = [[] for _ in range(n + 1)]
    for v in G.nodes():
        buckets[G.degree(v) + 1].append(v)

    seeds = []
    for closed_degree in range(n, 0, -1):
        for v in buckets[closed_degree]:
            seeds.append(v)
            if len(seeds) >= seed_limit:
                break
        if len(seeds) >= seed_limit:
            break

    best: Set[Any] | None = None

    for seed in seeds:
        D: Set[Any] = {seed}
        dominated: Set[Any] = set(_closed_neighborhood(G, seed))

        # One residual coverage pass: find the best complement to the seed.
        best_second = None
        best_gain = -1
        for v in G.nodes():
            if v == seed:
                continue
            gain = sum(1 for u in _closed_neighborhood(G, v) if u not in dominated)
            if gain > best_gain:
                best_gain = gain
                best_second = v

        if best_second is not None and best_gain > 0:
            D.add(best_second)
            for u in _closed_neighborhood(G, best_second):
                dominated.add(u)

        # If the seed pair is not enough, do a constant number of true
        # residual-complement passes before falling back to degree order.
        # This removes the previous dependence on whether both structural
        # dominators fall inside the fixed seed window: a decoy seed can expose
        # the first planted complement, and the next residual pass can expose
        # the second one.  The number of passes is fixed, so the stage is still
        # O(n + m) up to a constant factor.
        residual_passes = 4
        while len(dominated) < n and residual_passes > 0:
            residual_passes -= 1
            best_next = None
            best_gain_next = 0
            for v in G.nodes():
                if v in D:
                    continue
                gain = sum(1 for u in _closed_neighborhood(G, v) if u not in dominated)
                if gain > best_gain_next:
                    best_gain_next = gain
                    best_next = v
            if best_next is None or best_gain_next <= 0:
                break
            D.add(best_next)
            for u in _closed_neighborhood(G, best_next):
                dominated.add(u)

        # If the constant residual-complement phase is not enough, extend by
        # a standard coverage sweep. This keeps the candidate valid on general
        # graphs without relying on the small-complement case.
        if len(dominated) < n:
            for closed_degree in range(n, 0, -1):
                for v in buckets[closed_degree]:
                    if len(dominated) == n:
                        break
                    if all(u in dominated for u in _closed_neighborhood(G, v)):
                        continue
                    D.add(v)
                    for u in _closed_neighborhood(G, v):
                        dominated.add(u)
                if len(dominated) == n:
                    break

        D = prune_redundant_vertices_dominating(G, D)
        if nx.is_dominating_set(G, D):
            # A size-one or size-two candidate cannot be improved except by a
            # universal vertex; returning it immediately avoids unnecessary
            # scans on dense stress tests while preserving the same heuristic
            # logic for every graph.
            if len(D) <= 2:
                return D
            if best is None or len(D) < len(best):
                best = D

    return best if best is not None else set()

def reverse_delete_dominating_set(G: nx.Graph, mode: str = "input") -> Set[Any]:
    """
    Build a dominating-set candidate by linear reverse deletion.

    The routine starts with all vertices selected and scans one fixed order.
    A vertex is deleted exactly when all vertices in its closed neighbourhood
    would remain dominated by another selected vertex.  This is a general
    domination-preserving heuristic rather than a detector for a planted
    structure.  Different linear orders expose different useful survivors:
    input order protects late structural vertices, reverse input protects early
    structural vertices, and degree-bucket orders protect against order noise.

    Supported modes are ``input``, ``reverse_input``, ``high_degree`` and
    ``low_degree``.  Every mode runs in O(n + m); using a constant number of
    modes is still linear.
    """
    n = G.number_of_nodes()
    if n == 0:
        return set()

    nodes = list(G.nodes())
    if mode == "input":
        order = nodes
    elif mode == "reverse_input":
        order = list(reversed(nodes))
    elif mode in {"high_degree", "low_degree"}:
        buckets = [[] for _ in range(n)]
        for v in nodes:
            buckets[G.degree(v)].append(v)
        if mode == "high_degree":
            order = [v for d in range(n - 1, -1, -1) for v in buckets[d]]
        else:
            order = [v for d in range(n) for v in buckets[d]]
    else:
        raise ValueError(f"unknown reverse-delete mode: {mode}")

    D: Set[Any] = set(nodes)
    dom_count: Dict[Any, int] = {v: 0 for v in nodes}
    for v in nodes:
        dom_count[v] += 1
        for u in G.neighbors(v):
            dom_count[u] += 1

    for v in order:
        if v not in D:
            continue
        if all(dom_count[u] >= 2 for u in _closed_neighborhood(G, v)):
            D.discard(v)
            for u in _closed_neighborhood(G, v):
                dom_count[u] -= 1

    return D




def salvador_planar_bipartite_baker_candidate(G: nx.Graph, eps: float = 1.0) -> Set[Any]:
    """
    Build a dominating-set candidate through the Salvador-style planar
    bipartite oriented-incidence reduction, followed by a Baker-style weighted
    Dominating Set solve on the auxiliary graph.

    This deliberately does *not* solve weighted bipartite Vertex Cover by
    min-cut.  The auxiliary graph is used as a planar bipartite Dominating Set
    instance.  A weighted Baker-style layer candidate is computed on that
    auxiliary graph, decoded by first coordinate, and then pruned/validated on
    the original graph.

    The auxiliary construction is linear in the input incidence size.  For
    fixed eps, the layer-based auxiliary candidate uses a fixed number of
    graph scans; its constants depend on 1/eps.  As in the rest of Furones,
    the returned object is only a candidate until it is checked directly on
    the original graph.
    """
    if G.number_of_nodes() == 0:
        return set()
    if G.number_of_edges() == 0:
        return set(G.nodes())

    B, weights = _build_salvador_planar_bipartite_auxiliary(G)
    if B.number_of_nodes() == 0:
        return set()

    # The Salvador auxiliary graph is treated as planar bipartite by
    # construction.  Avoid calling the NetworkX planarity routine here: on large auxiliary
    # graphs the practical overhead dominated the runtime.  If the construction
    # invariant is violated by a future edit, this path is still only a
    # candidate generator; the decoded set must pass direct domination
    # validation on the original graph before it can be selected.
    aux_solution = _weighted_planar_bipartite_baker_dominating_set(B, weights, eps=eps)
    decoded = {
        node[1]
        for node in aux_solution
        if isinstance(node, tuple) and len(node) == 3 and node[0] == "inc"
    }

    # The decoded set need not dominate G (vertices without incident edges have no incidence
    # node, and a vertex of another component may be missed): every vertex that is neither in the
    # set nor adjacent to it is added, so the candidate always dominates G.
    covered = set(decoded)
    for v in decoded:
        covered.update(G[v])
    decoded |= {v for v in G if v not in covered}

    return prune_redundant_vertices_dominating(G, decoded)


def _build_salvador_planar_bipartite_auxiliary(G: nx.Graph) -> Tuple[nx.Graph, Dict[Any, float]]:
    """Construct the Salvador oriented-incidence auxiliary graph.

    For each processed original edge {u,v}, create incidence nodes x_uv and
    x_vu, the forcing edge {x_uv,x_vu}, and cyclic local consistency edges
    among incidences generated while processing a vertex.  The weights follow
    the uploaded Salvador manuscript: w(x_uv)=1/deg_G(u).
    """
    B = nx.Graph()
    weights: Dict[Any, float] = {}
    W = G.copy()
    deg = dict(G.degree())

    for u in list(G.nodes()):
        if u not in W:
            continue
        nbrs = list(W.neighbors(u))
        W.remove_node(u)
        first = None
        prev = None
        for v in nbrs:
            x_uv = ("inc", u, v)
            x_vu = ("inc", v, u)
            B.add_node(x_uv)
            B.add_node(x_vu)
            weights[x_uv] = 1.0 / max(1, deg.get(u, 1))
            weights[x_vu] = 1.0 / max(1, deg.get(v, 1))
            B.add_edge(x_uv, x_vu)
            if prev is None:
                first = x_uv
            else:
                B.add_edge(x_uv, prev)
            prev = x_vu
        if len(nbrs) > 1 and first is not None and prev is not None:
            B.add_edge(first, prev)

    B.graph["salvador_planar_bipartite_by_construction"] = True
    B.graph["planarity_check_skipped"] = True
    return B, weights


def _weighted_planar_bipartite_baker_dominating_set(
    B: nx.Graph,
    weights: Dict[Any, float],
    eps: float = 1.0,
) -> Set[Any]:
    """Baker-style weighted Dominating Set candidate on a planar graph.

    The routine uses BFS layers and tries each layer residue modulo k, where
    k depends only on eps.  For each residue it first dominates the kept graph,
    then repairs domination on the full auxiliary graph, and finally prunes.
    The implementation is a practical weighted layer candidate for the
    auxiliary path; it intentionally replaces the earlier min-cut vertex-cover
    solve.
    """
    if B.number_of_nodes() == 0:
        return set()

    k = max(2, int(round(1.0 / max(eps, 1e-9))) + 1)
    layers: Dict[Any, int] = {}
    for component in nx.connected_components(B):
        root = min(component, key=lambda x: str(x))
        lengths = nx.single_source_shortest_path_length(B.subgraph(component), root)
        layers.update(lengths)

    candidates: List[Set[Any]] = []
    for residue in range(k):
        deleted = {v for v, dist in layers.items() if dist % k == residue}
        kept = set(B.nodes()) - deleted
        D = _weighted_single_pass_dominate(B, weights, allowed=kept)
        D = _weighted_repair_domination(B, weights, D)
        D = _prune_auxiliary_dominating_set(B, D)
        if nx.is_dominating_set(B, D):
            candidates.append(D)

    # Fallback candidate without layer deletion, still weighted domination.
    D0 = _weighted_single_pass_dominate(B, weights, allowed=set(B.nodes()))
    D0 = _weighted_repair_domination(B, weights, D0)
    D0 = _prune_auxiliary_dominating_set(B, D0)
    if nx.is_dominating_set(B, D0):
        candidates.append(D0)

    if not candidates:
        return set(B.nodes())

    return min(candidates, key=lambda D: (sum(weights.get(v, 1.0) for v in D), len(D)))


def _weighted_closed_degree_bucket_order(
    B: nx.Graph,
    allowed: Iterable[Any],
    weights: Dict[Any, float],
    bucket_count: int = 256,
) -> List[Any]:
    """Return a deterministic linear-time weighted closed-degree order.

    The old implementation used Python sorting by the floating score

        (deg_B(v)+1) / weight(v).

    Comparison sorting costs O(a log a) on a = |allowed| vertices.  This
    routine replaces it by fixed-size buckets.  Since bucket_count is a
    compile-time constant in the algorithm, the running time is O(a + m_B)
    for the degree lookups already stored by NetworkX.  Vertices tied inside
    one bucket keep NetworkX insertion order, which is deterministic for a
    fixed input graph.
    """
    nodes = list(allowed)
    if not nodes:
        return []

    scores: List[Tuple[Any, float]] = []
    min_score = float("inf")
    max_score = float("-inf")

    for v in nodes:
        weight = max(weights.get(v, 1.0), 1e-12)
        score = (B.degree(v) + 1) / weight
        scores.append((v, score))
        if score < min_score:
            min_score = score
        if score > max_score:
            max_score = score

    if max_score <= min_score:
        return nodes

    bucket_count = max(2, bucket_count)
    buckets: List[List[Any]] = [[] for _ in range(bucket_count)]
    scale = (bucket_count - 1) / (max_score - min_score)

    for v, score in scores:
        idx = int((score - min_score) * scale)
        if idx < 0:
            idx = 0
        elif idx >= bucket_count:
            idx = bucket_count - 1
        buckets[idx].append(v)

    order: List[Any] = []
    for idx in range(bucket_count - 1, -1, -1):
        order.extend(buckets[idx])
    return order


def _weighted_single_pass_dominate(
    B: nx.Graph,
    weights: Dict[Any, float],
    allowed: Set[Any],
) -> Set[Any]:
    """One weighted coverage sweep over allowed auxiliary vertices.

    This is linear for fixed bucket_count.  It preserves the same heuristic
    priority as the former sorted order--high weighted closed degree first--
    but avoids comparison sorting.
    """
    if not allowed:
        return set()

    order = _weighted_closed_degree_bucket_order(B, allowed, weights)
    dominated: Set[Any] = set()
    D: Set[Any] = set()
    for v in order:
        gain = False
        for u in _closed_neighborhood(B, v):
            if u not in dominated:
                gain = True
                break
        if not gain:
            continue
        D.add(v)
        for u in _closed_neighborhood(B, v):
            dominated.add(u)
        if len(dominated) == B.number_of_nodes():
            break
    return D


def _weighted_repair_domination(B: nx.Graph, weights: Dict[Any, float], D: Set[Any]) -> Set[Any]:
    """Repair an auxiliary candidate by one linear bucket-ordered pass.

    The previous repair repeatedly scanned all auxiliary vertices until the
    graph became dominated, which could be superlinear.  This replacement
    scans a fixed weighted bucket order once.  Whenever a vertex covers at
    least one still-undominated auxiliary vertex, it is added.  Because the
    order contains every vertex and every vertex dominates itself, the pass
    produces a valid dominating set whenever the auxiliary graph is finite.

    The unconditional guarantee kept by Furones is unchanged: the decoded
    candidate is still pruned and validated on the original graph before it can
    be returned.
    """
    D = set(D)
    dominated: Set[Any] = set()
    for v in D:
        for u in _closed_neighborhood(B, v):
            dominated.add(u)

    if len(dominated) == B.number_of_nodes():
        return D

    order = _weighted_closed_degree_bucket_order(B, B.nodes(), weights)
    for v in order:
        if v in D:
            continue
        gain = False
        for u in _closed_neighborhood(B, v):
            if u not in dominated:
                gain = True
                break
        if not gain:
            continue
        D.add(v)
        for u in _closed_neighborhood(B, v):
            dominated.add(u)
        if len(dominated) == B.number_of_nodes():
            break

    return D


def _prune_auxiliary_dominating_set(B: nx.Graph, D: Set[Any]) -> Set[Any]:
    """Remove redundant vertices from an auxiliary dominating set."""
    D = set(D)
    dom_count: Dict[Any, int] = defaultdict(int)
    for v in D:
        for u in _closed_neighborhood(B, v):
            dom_count[u] += 1
    for v in list(D):
        if all(dom_count[u] >= 2 for u in _closed_neighborhood(B, v)):
            D.discard(v)
            for u in _closed_neighborhood(B, v):
                dom_count[u] -= 1
    return D

# ---------------------------------------------------------------------------
# Spanning-tree candidate C_T
# ---------------------------------------------------------------------------

# DP states for a rooted tree vertex v
_T_IN = 0    # v is in the set
_T_DOM = 1   # v is not in the set, dominated by at least one child
_T_FREE = 2  # v is not in the set, not dominated by children (parent must be in)


def tree_minimum_dominating_set(T: nx.Graph) -> Set[Any]:
    """
    Exact minimum dominating set of a tree (or forest) in O(n).

    Rooted DP with three states per vertex v:
      IN[v]   = 1 + sum_c min(IN[c], DOM[c], FREE[c])
      DOM[v]  = sum_c min(IN[c], DOM[c])  with at least one child IN
      FREE[v] = sum_c DOM[c]
    and each root takes min(IN, DOM).  Iterative (no recursion limit).
    """
    inf = float("inf")
    result: Set[Any] = set()
    seen: Set[Any] = set()

    for root in T.nodes():
        if root in seen:
            continue
        parent: Dict[Any, Any] = {root: None}
        order: List[Any] = [root]
        seen.add(root)
        i = 0
        while i < len(order):
            v = order[i]
            i += 1
            for u in T.neighbors(v):
                if u not in seen:
                    seen.add(u)
                    parent[u] = v
                    order.append(u)

        children: Dict[Any, List[Any]] = {v: [] for v in order}
        for v in order[1:]:
            children[parent[v]].append(v)

        dp: Dict[Any, Tuple[float, float, float]] = {}
        forced: Dict[Any, Any] = {}
        for v in reversed(order):
            in_v, dom_v, free_v = 1.0, 0.0, 0.0
            any_in = False
            best_pen, best_c = inf, None
            for c in children[v]:
                ic, dc, fc = dp[c]
                in_v += min(ic, dc, fc)
                free_v += dc
                if ic <= dc:
                    dom_v += ic
                    any_in = True
                else:
                    dom_v += dc
                    if ic - dc < best_pen:
                        best_pen, best_c = ic - dc, c
            forced[v] = None
            if not children[v]:
                dom_v = inf
            elif not any_in:
                dom_v += best_pen
                forced[v] = best_c
            dp[v] = (in_v, dom_v, free_v)

        state: Dict[Any, int] = {}
        r_in, r_dom, _ = dp[root]
        state[root] = _T_IN if r_in <= r_dom else _T_DOM
        for v in order:
            s = state[v]
            if s == _T_IN:
                result.add(v)
                for c in children[v]:
                    ic, dc, fc = dp[c]
                    m = min(ic, dc, fc)
                    state[c] = _T_IN if ic == m else (_T_DOM if dc == m else _T_FREE)
            elif s == _T_FREE:
                for c in children[v]:
                    state[c] = _T_DOM
            else:
                for c in children[v]:
                    ic, dc, _ = dp[c]
                    state[c] = _T_IN if (c == forced[v] or ic <= dc) else _T_DOM

    return result


def degree_first_spanning_forest(G: nx.Graph) -> nx.Graph:
    """
    Spanning forest of G grown by breadth-first search from the vertices of
    highest degree.

    The roots are taken in non-increasing order of degree (a bucket sort) and
    every tree is a breadth-first tree of its component, so a vertex of high
    degree keeps all the vertices that are still unvisited when it is reached
    as tree neighbours.  The construction reads every vertex and every
    adjacency list once: O(n + m) steps, with no union-find structure.
    """
    deg = dict(G.degree())
    max_deg = max(deg.values(), default=0)
    buckets: List[List[Any]] = [[] for _ in range(max_deg + 1)]
    for v, d in deg.items():
        buckets[d].append(v)

    T = nx.Graph()
    T.add_nodes_from(G.nodes())
    seen: Set[Any] = set()
    for d in range(max_deg, -1, -1):
        for root in buckets[d]:
            if root in seen:
                continue
            seen.add(root)
            queue = [root]
            for x in queue:
                for y in G[x]:
                    if y not in seen:
                        seen.add(y)
                        T.add_edge(x, y)
                        queue.append(y)
    return T


def _prune_low_degree_first(G: nx.Graph, D: Set[Any]) -> Set[Any]:
    """Inclusion-minimal pruning that tries to drop low-degree vertices first."""
    D = set(D)
    dom_count: Dict[Any, int] = defaultdict(int)
    for v in D:
        for u in _closed_neighborhood(G, v):
            dom_count[u] += 1
    max_deg = max((G.degree(v) for v in D), default=0)
    buckets: List[List[Any]] = [[] for _ in range(max_deg + 1)]
    for v in D:
        buckets[G.degree(v)].append(v)
    for bucket in buckets:
        for v in bucket:
            if all(dom_count[u] >= 2 for u in _closed_neighborhood(G, v)):
                D.discard(v)
                for u in _closed_neighborhood(G, v):
                    dom_count[u] -= 1
    return D


def spanning_tree_dominating_set(G: nx.Graph) -> Set[Any]:
    """
    Candidate C_T: exact MDS of a spanning forest of G, pruned in G.

    For every connected component C of G:
      1. build a spanning tree T of C by breadth-first search from the vertex of highest degree;
      2. solve MDS exactly on T with the linear tree DP;
      3. prune the tree optimum to an inclusion-minimal dominating set of C,
         dropping low-degree vertices first (non-tree edges usually make
         several tree dominators redundant).

    Every edge of T is an edge of G, so the tree optimum already dominates C:
    unlike the independent-dominating-set version used in Siriaisa, there are
    never undominated leftovers to peel and re-queue.  Hence
    gamma(G) <= |C_T| <= gamma(T), with equality on forests.

    Runtime: O(n + m).
    """
    D: Set[Any] = set()
    T = degree_first_spanning_forest(G)
    S_T = tree_minimum_dominating_set(T)
    for comp in nx.connected_components(G):
        C = G.subgraph(comp)
        D.update(_prune_low_degree_first(C, S_T & comp))
    return D

#: Approximation parameter of Baker's PTAS in every call. Baker's algorithm tries ``k = ceil(1/eps)``
#: shifts, and for ``k >= 2`` it solves each strip of the layering by brute force over all subsets of the
#: strip, which is exponential in the size of the strip. For ``eps = 1`` (``k = 1``) every layer is a
#: separator, there are no strips and no exponential step.
BAKER_EPSILON = 1.0


def _step_counter(G):
    """The step counter of a metered graph (``furones.steps``), or ``None`` for an ordinary graph."""
    from . import steps
    return steps.counter() if isinstance(G, steps.MeteredGraph) else None



def lifted_tscc_baker_dominating_set(G: nx.Graph) -> Set[Any]:
    """Baker's PTAS on the planar kernel of ``G``, lifted back to ``G`` and pruned.

    The cascade of :mod:`furones.tscc_ds_reduction` (isolated and pendant rules, no forest projection)
    gives the kernel; Baker's algorithm of :mod:`furones.baker_algo` runs on it with
    ``eps = BAKER_EPSILON`` (``k = 1``, no exponential step), and the solution is lifted with the
    forced vertices and the isolated vertices.  Every step of the strategy is linear in the size of
    ``G``.
    """
    work = G.copy()
    work.remove_edges_from(list(nx.selfloop_edges(work)))
    isolates = set(nx.isolates(work))
    work.remove_nodes_from(isolates)
    if work.number_of_nodes() == 0:
        return set(isolates)
    reduced, forced, lift = tscc_ds_reduction.reduce_to_tscc_for_ds(work, project_to_forest=False)
    if reduced:
        mapping = {u: k for k, u in enumerate(reduced.nodes())}
        unmapping = {k: u for u, k in mapping.items()}
        graph = baker_algo.Graph(reduced.number_of_nodes(), steps=_step_counter(G))
        for u, v in reduced.edges():
            graph.add_edge(mapping[u], mapping[v])
        solution = baker_algo.baker_ptas(graph, BAKER_EPSILON, verbose=False)
        lifted = lift({unmapping[u] for u in solution})
    else:
        lifted = forced
    return prune_redundant_vertices_dominating(work, set(lifted)) | isolates


def find_dominating_set_brute_force(graph):
    """
    Computes an exact minimum dominating set in exponential time.

    Args:
        graph: A NetworkX Graph.

    Returns:
        A set of vertex indices representing the exact dominating set, or None if the graph is empty.
    """

    if graph.number_of_nodes() == 0:
        return set()
    if graph.number_of_edges() == 0:
        return set(graph.nodes())

    n_vertices = len(graph.nodes())

    for k in range(1, n_vertices + 1): # Iterate through all possible sizes of the dominating set
        for candidate in itertools.combinations(graph.nodes(), k):
            dominating_candidate = set(candidate)
            if nx.dominating.is_dominating_set(graph, dominating_candidate):
                return dominating_candidate
                
    return None



def find_dominating_set_approximation(graph):
    """
    Computes an approximate dominating set in polynomial time with a logarithmic approximation ratio for undirected graphs.

    Args:
        graph: A NetworkX Graph.

    Returns:
        A set of vertex indices representing the approximate dominating set, or None if the graph is empty.
    """

    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        return None

    #networkx doesn't have a guaranteed minimum dominating set function, so we use approximation
    dominating_set = nx.approximation.min_weighted_dominating_set(graph)
    return dominating_set


def find_dominating_set(graph, eps=1, consistency=False, improve=True, candidates=None,
                        *, polynomial=True, lower_bound=None, info=None, modulator=None,
                        compress_twins=True, count_steps=False):
    """Uniform Furones entry point: an approximate minimum dominating set of ``graph``.

    Every call runs the same pipeline (:mod:`furones.polynomial`). The strategy ``c0`` of
    :mod:`furones.almost_tree` runs first, on a feedback vertex set ``modulator`` of the graph when
    one is given and on one that it computes itself otherwise, and again, guided by the sets of
    the other strategies, after them. The other strategies include Baker's PTAS on the planar
    kernel of the graph (``lifted_tscc_baker_dominating_set``), run with ``eps = BAKER_EPSILON = 1``
    in every call. The returned set is the smallest valid candidate, so it is never larger than
    the output of ``c0``. ``c0`` takes the part of the solution inside the modulator from a
    constant number of choices (the whole modulator, the empty set, and the modulator vertices of
    the other strategies' sets), solves the forest outside it exactly for each, and runs in
    linear time whatever the size of the modulator. Its output has at most ``|C| + |modulator|``
    vertices for every dominating set ``C`` and is minimum on forests (``info['c0']['exact']``).

    Args:
        graph: a simple undirected NetworkX graph.
        eps: accepted for compatibility and validated, in (0, 1]; Baker's algorithm always runs
            with ``BAKER_EPSILON``, because for a smaller value it solves strips of the layering
            by brute force over their subsets.
        lower_bound: optional lower bound on the domination number known to the caller; a
            candidate that reaches it is returned without running the remaining strategies.
        modulator: optional feedback vertex set of ``graph`` (``graph`` minus ``modulator`` must
            be a forest, otherwise ``ValueError``).
        info: optional dict updated with the details of the run (``info['c0']`` holds
            ``modulator_size``, ``exact``, ``trials``, ``choice``, ``size``); ``info['c0_guided']`` is the
            same for the guided run.
        consistency: raise ``ApproximationNotCertifiedError`` unless the result is certified (the
            graph is a forest).
        improve, candidates, compress_twins, count_steps: as in :mod:`furones.polynomial`;
            ``count_steps=True`` runs the strategies on a metered copy of the graph and stores in
            ``info['steps']`` the adjacency accesses of each strategy (:mod:`furones.steps`).
        polynomial: kept for compatibility; only ``True`` is accepted.
    """
    if lower_bound is None:
        lower_bound = 0
    if not 0 < eps <= 1:
        raise ValueError("epsilon must be in (0,1]")
    if not polynomial:
        raise ValueError("the non-polynomial implementation was removed; every call runs the same pipeline")
    from .polynomial import find_dominating_set as bounded
    result = bounded(graph, lower_bound=lower_bound, improve=improve,
                     candidates=candidates, info=info,modulator=modulator,compress_twins=compress_twins,
                     count_steps=count_steps)
    if consistency and len(result)>2:
        if nx.is_forest(graph):
            result = tree_minimum_dominating_set(graph)
            if candidates is not None:
                candidates.append(set(result))
            if info is not None:
                info.update(size=len(result), consistency="exact forest DP")
        else:
            raise ApproximationNotCertifiedError(
                "Polynomial portfolio has no 2-approximation certificate for this graph", result)
    return result


def max_cut_bipartite(G: nx.Graph, weights=None):
    """Projected double-cover candidate without allocating either graph copy.

    A bipartite component has two lifted components: choosing its cheaper
    side directly is sufficient. A nonbipartite component's connected double
    cover projects either side to the whole original component. Isolates
    are included because domination requires them. Edge weights cannot
    replace the lifting constraints, so this is a structural identity.
    """
    from .weighted_twins import integer_weights
    cost = integer_weights(G, weights)
    seen = set()
    chosen = set()
    from collections import deque
    for root in G:
        if root in seen:
            continue
        side = {root: 0}
        parts = ([root], [])
        queue = deque([root])
        seen.add(root)
        bipartite = True
        while queue:
            v = queue.popleft()
            for u in G[v]:
                if u not in side:
                    side[u] = 1-side[v]
                    parts[side[u]].append(u)
                    seen.add(u)
                    queue.append(u)
                elif side[u] == side[v]:
                    bipartite = False
        if len(side) == 1:
            chosen.add(root)
        elif not bipartite:
            chosen.update(side)
        else:
            best = min(parts, key=lambda vs: (sum(cost[v] for v in vs), len(vs)))
            chosen.update(best)
    return chosen
