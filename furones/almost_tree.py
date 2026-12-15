"""c0: dominating set of an almost-tree graph from a feedback vertex set, in linear time.

Let ``X`` be a feedback vertex set of ``G`` (``G - X`` is a forest ``F``). For a set ``I`` of
vertices of ``X`` (the part of the solution inside ``X``):

* ``F_I`` is the set of vertices of ``F`` with no neighbour in ``I``; the exact tree dynamic
  program gives a minimum-cost set ``D_I`` of vertices of ``F`` that dominates ``F_I``;
* ``P_I`` is the set of vertices of ``X - I`` with no neighbour in ``I + D_I``.

``S_I = I + D_I + P_I`` is a dominating set of ``G``. For a dominating set ``Q`` of ``G``, the set
``Q - X`` dominates ``F_{Q & X}``, so ``cost(D_I) <= cost(Q - X)`` for ``I = Q & X`` and
``cost(S_I) <= cost(Q) + cost(X - I)``. With ``I = X`` this holds for every dominating set ``Q``:
``cost(S_X) <= cost(Q) + cost(X)``.

The strategy never enumerates the subsets of ``X``. Its choices of ``I`` are ``X``, the empty set
and, when other strategies supply dominating sets (``seeds``), ``C & X`` for every seed ``C``, the
vertices of ``X`` chosen by at least half of the seeds and by at least one seed. That is a constant
number of choices, each ``O(n + m)``, for every size of ``X``. The result is the cheapest ``S_I``;
it is exact when ``X`` is empty (``G`` is a forest).
"""
import networkx as nx
from .weighted_twins import integer_weights

_INF = 1 << 80


def feedback_core(adj):
    """A feedback vertex set of the graph with adjacency lists ``adj`` (vertex indices) by
    reducing-peeling on the residual multigraph (``mult[v][y]`` parallel edges, ``deg[v]`` their
    sum):

    * degree 0 or 1: ``v`` lies on no cycle, removed into the forest;
    * degree 2, bypass: ``v`` with two edges to ``a != b`` is removed into the forest and an edge
      ``a - b`` is added (``deg(a)`` and ``deg(b)`` do not change);
    * degree 2, double edge: both edges of ``v`` go to the same ``b``; ``b`` goes to the core;
    * otherwise the vertex of largest residual degree goes to the core.

    Every rule removes one vertex with work proportional to its residual degree: ``O(n + m)``.
    The vertices outside the returned core induce a forest."""
    n = len(adj)
    mult = [{} for _ in range(n)]
    for v in range(n):
        for y in adj[v]:
            mult[v][y] = mult[v].get(y, 0) + 1
    deg = [len(a) for a in adj]
    gone = [False] * n
    max_deg = max(deg, default=0)
    buckets = [[] for _ in range(max_deg + 1)]
    low = []
    for v in range(n):
        buckets[deg[v]].append(v)
        if deg[v] <= 2:
            low.append(v)
    core = []
    ptr = max_deg
    left = n

    def touch(y):
        if deg[y] <= 2:
            low.append(y)
        else:
            buckets[deg[y]].append(y)

    def drop(v):
        nonlocal left
        gone[v] = True
        left -= 1
        for y, k in mult[v].items():
            del mult[y][v]
            deg[y] -= k
            touch(y)
        mult[v].clear()
        deg[v] = 0

    while left:
        while low:
            v = low.pop()
            if gone[v] or deg[v] > 2:
                continue
            if deg[v] <= 1:
                drop(v)
                continue
            items = list(mult[v].items())
            if len(items) == 1:
                b = items[0][0]
                core.append(b)
                drop(b)
                low.append(v)
                continue
            (a, _), (b, _) = items
            gone[v] = True
            left -= 1
            del mult[a][v]
            del mult[b][v]
            mult[v].clear()
            deg[v] = 0
            mult[a][b] = mult[a].get(b, 0) + 1
            mult[b][a] = mult[b].get(a, 0) + 1
            if mult[a][b] >= 2:
                touch(a)
                touch(b)
        if not left:
            break
        while ptr > 2:
            bucket = buckets[ptr]
            while bucket and (gone[bucket[-1]] or deg[bucket[-1]] != ptr):
                bucket.pop()
            if bucket:
                break
            ptr -= 1
        if ptr <= 2:
            low.extend(v for v in range(n) if not gone[v])
            continue
        v = buckets[ptr].pop()
        core.append(v)
        drop(v)
    return core


def feedback_set(graph):
    """A feedback vertex set of ``graph`` (vertex names), ``O(n + m)``."""
    names = list(graph)
    index = {v: i for i, v in enumerate(names)}
    adj = [[index[u] for u in graph[v]] for v in names]
    return [names[i] for i in feedback_core(adj)]


def resolve_modulator(graph, modulator=None):
    """The modulator as a list of vertices without repetitions: the supplied one, validated
    (``ValueError`` when ``graph`` minus it has a cycle), or a computed feedback vertex set."""
    if modulator is None:
        return [] if not graph or nx.is_forest(graph) else feedback_set(graph)
    X = list(dict.fromkeys(modulator))
    if not set(X) <= set(graph):
        raise ValueError('modulator must leave a forest')
    remainder = graph.subgraph(set(graph) - set(X))
    if len(remainder) > 1 and not nx.is_forest(remainder):
        raise ValueError('modulator must leave a forest')
    return X


class _Context:
    """Indexed graph, forest ``G - X`` as rooted trees (parents before children), costs."""

    def __init__(self, graph, X, cost):
        self.names = list(graph)
        self.index = {v: i for i, v in enumerate(self.names)}
        n = len(self.names)
        self.n = n
        self.adj = [[self.index[u] for u in graph[v]] for v in self.names]
        self.cost = [cost[v] for v in self.names]
        self.X = [self.index[x] for x in X]
        self.in_x = [False] * n
        for x in self.X:
            self.in_x[x] = True
        parent = [-2] * n
        order = []
        for root in range(n):
            if self.in_x[root] or parent[root] != -2:
                continue
            parent[root] = -1
            stack = [root]
            while stack:
                v = stack.pop()
                order.append(v)
                for u in self.adj[v]:
                    if not self.in_x[u] and parent[u] == -2:
                        parent[u] = v
                        stack.append(u)
        self.parent = parent
        self.order = order


def _solve_choice(ctx, I):
    """``(S_I, steps)`` for the vertex indices ``I`` of ``X``, with ``S_I = I + D_I + P_I``;
    ``O(n + m)``.

    ``steps`` counts the vertices visited and the adjacency entries read, pass by pass, as
    ``pyChoiceSteps`` of ``Vega.PySteps`` does: at most ``4 n + 8 m`` for ``n`` vertices and ``m``
    edges."""
    n, adj, cost, parent, order, in_x = ctx.n, ctx.adj, ctx.cost, ctx.parent, ctx.order, ctx.in_x
    steps = 0
    near = [False] * n
    for x in I:
        steps += 1 + len(adj[x])
        near[x] = True
        for y in adj[x]:
            near[y] = True
    gain = [0] * n
    total = 0
    for x in ctx.X:
        steps += 1
        if not near[x]:
            steps += len(adj[x])
            for v in adj[x]:
                if not in_x[v]:
                    gain[v] += cost[x]
                    total += cost[x]
    scale = total + 1
    steps += 2 * len(order)
    sum012 = [0] * n
    sum01 = [0] * n
    sum1 = [0] * n
    extra = [_INF] * n
    forced = [-1] * n
    a0 = [0] * n
    a1 = [0] * n
    a2 = [0] * n
    for v in reversed(order):
        c0 = cost[v] * scale - gain[v] + sum012[v]
        if near[v]:
            c1 = sum01[v]
            c2 = _INF
        else:
            c1 = sum01[v] + extra[v] if forced[v] >= 0 else _INF
            c2 = sum1[v]
        a0[v], a1[v], a2[v] = c0, c1, c2
        p = parent[v]
        if p >= 0:
            m01 = c0 if c0 <= c1 else c1
            sum012[p] += m01 if m01 <= c2 else c2
            sum01[p] += m01
            sum1[p] += c1
            if c0 - m01 < extra[p]:
                extra[p] = c0 - m01
                forced[p] = v
    state = [0] * n
    for v in order:
        p = parent[v]
        if p < 0:
            s = 0 if a0[v] <= a1[v] else 1
        else:
            ps = state[p]
            if ps == 0:
                s = 0
                best = a0[v]
                if a1[v] < best:
                    s, best = 1, a1[v]
                if a2[v] < best:
                    s = 2
            elif ps == 1:
                if not near[p] and forced[p] == v:
                    s = 0
                else:
                    s = 0 if a0[v] <= a1[v] else 1
            else:
                s = 1
        state[v] = s
    chosen = set(I)
    dominated = [False] * n
    for x in I:
        steps += 1 + len(adj[x])
        dominated[x] = True
        for y in adj[x]:
            dominated[y] = True
    steps += len(order)
    for v in order:
        if state[v] == 0:
            steps += len(adj[v])
            chosen.add(v)
            dominated[v] = True
            for y in adj[v]:
                dominated[y] = True
    steps += len(ctx.X)
    for x in ctx.X:
        if not dominated[x]:
            chosen.add(x)
    return chosen, steps


def _choices(ctx, seeds):
    """The sets ``I`` tried, as ``(label, tuple of indices)``, without repetitions."""
    X = ctx.X
    out = []
    seen = set()

    def add(label, items):
        key = frozenset(items)
        if key not in seen:
            seen.add(key)
            out.append((label, tuple(items)))

    add('all', X)
    add('none', ())
    if seeds:
        votes = {x: 0 for x in X}
        for seed in seeds:
            part = [x for x in X if ctx.names[x] in seed]
            add('seed', part)
            for x in part:
                votes[x] += 1
        add('majority', [x for x in X if 2 * votes[x] >= len(seeds)])
        add('union', [x for x in X if votes[x] > 0])
    return out


def c0_dominating_set(graph, modulator=None, weights=None, info=None, seeds=None):
    """Strategy c0: a dominating set of ``graph`` from a feedback vertex set (``modulator``, or one
    computed), in ``O(n + m)`` time for every size of the modulator.

    ``seeds`` (optional) are dominating sets of ``graph`` from other strategies; the part of the
    solution inside the modulator is also taken from them. Without seeds the choices are the
    whole modulator and the empty set. The result costs at most ``cost(Q) + cost(X)`` for every
    dominating set ``Q`` (and at most ``cost(Q) + cost(X - Q)`` when ``Q & X`` is among the
    choices); it is a minimum-cost dominating set when ``graph`` is a forest.

    ``info`` receives ``modulator_size``, ``trials``, ``exact`` (``graph`` is a forest), ``cost``,
    ``size``, ``choice`` (the label of the choice that gave the result), ``steps`` (vertices
    visited and adjacency entries read by the ``trials`` computations) and ``step_bound`` (the
    bound ``trials * (4 n + 8 m)`` of ``Vega.PySteps.pyChoiceSteps_le``)."""
    details = {} if info is None else info
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('expected simple undirected graph')
    g = graph
    if nx.number_of_selfloops(g):
        g = graph.copy()
        g.remove_edges_from(list(nx.selfloop_edges(g)))
    cost = integer_weights(g, weights)
    X = resolve_modulator(g, modulator)
    if not g:
        details.update(modulator_size=0, trials=0, exact=True, cost=0, size=0, choice=None,
                       steps=0, step_bound=0)
        return set()
    ctx = _Context(g, X, cost)
    best = None
    best_cost = None
    best_label = None
    trials = 0
    steps = 0
    for label, I in _choices(ctx, [set(s) for s in seeds] if seeds else None):
        found, used = _solve_choice(ctx, I)
        trials += 1
        steps += used
        value = sum(ctx.cost[v] for v in found)
        if best is None or value < best_cost:
            best, best_cost, best_label = found, value, label
    result = {ctx.names[v] for v in best}
    if not nx.is_dominating_set(g, result):
        raise RuntimeError('c0 reconstruction is not dominating')
    details.update(modulator_size=len(X), trials=trials, exact=not X, cost=best_cost,
                   size=len(result), choice=best_label, steps=steps,
                   step_bound=trials * (4 * g.number_of_nodes() + 8 * g.number_of_edges()))
    return result


def padded_graph(graph, n):
    """The padded graph of the paper (``padGraph`` of ``Vega.PadGraph``) on ``n`` vertices.

    ``graph`` has ``m < n`` vertices; they are relabelled ``0 .. m-1`` in iteration order and keep
    their edges. The vertex ``m`` is the centre, adjacent to each of ``m+1 .. n-1``, which have no
    other edge. Returns ``(padded, modulator, centre)``: ``modulator`` is the list ``0 .. m-1``,
    a feedback vertex set of ``padded``, and ``centre`` is ``m``. For ``n >= m + 2`` a minimum
    dominating set of ``padded`` is the centre plus a smallest subset of the modulator that
    dominates the modulator."""
    names = list(graph)
    m = len(names)
    if n < m + 1:
        raise ValueError('n must exceed the number of vertices')
    index = {v: i for i, v in enumerate(names)}
    padded = nx.Graph()
    padded.add_nodes_from(range(n))
    padded.add_edges_from((index[u], index[v]) for u, v in graph.edges() if u != v)
    padded.add_edges_from((m, v) for v in range(m + 1, n))
    return padded, list(range(m)), m


def true_twin_quotient(graph, weights=None):
    """The quotient of ``graph`` by true twins (equal closed neighbourhoods), one representative
    per class (``Vega.Twins``): returns ``(quotient, lifts)``. A dominating set of the quotient,
    expanded with ``weighted_twins.expand(chosen, lifts)``, dominates ``graph`` with the same
    number of vertices; a minimum one stays minimum, and a feedback vertex set of ``graph``
    gives one of the quotient of at most the same size."""
    from .weighted_twins import compress
    quotient, _, lifts, _ = compress(graph, weights, kind='true')
    return quotient, lifts


def elimination_order(graph, modulator=None):
    """An elimination ordering of ``graph`` of width at most ``|X| + 1`` for a feedback vertex set
    ``X`` (``Vega.Treewidth``, ``treewidth_of_forestOutside``), so the treewidth is at most
    ``|X| + 1``. The vertices outside ``X`` with at most one neighbour outside ``X`` come first,
    then those of ``X``. Returns ``(order, width)``, where ``width`` is the largest number of
    neighbours of a vertex when it is eliminated, the neighbours being made pairwise adjacent."""
    X = set(resolve_modulator(graph, modulator))
    work = {v: set(graph[v]) - {v} for v in graph}
    outside = {v for v in work if v not in X}
    order = []
    width = 0
    ready = [v for v in outside if sum(1 for u in work[v] if u in outside) <= 1]
    while outside:
        v = None
        while ready:
            c = ready.pop()
            if c in outside and sum(1 for u in work[c] if u in outside) <= 1:
                v = c
                break
        if v is None:
            raise ValueError('modulator must leave a forest')
        nbrs = work[v]
        width = max(width, len(nbrs))
        for a in nbrs:
            work[a].discard(v)
            work[a] |= nbrs - {a}
        order.append(v)
        outside.discard(v)
        del work[v]
        ready.extend(a for a in nbrs if a in outside)
    rest = list(X)
    for v in rest:
        nbrs = work[v]
        width = max(width, len(nbrs))
        for a in nbrs:
            work[a].discard(v)
            work[a] |= nbrs - {a}
        order.append(v)
        del work[v]
    return order, width


def exposed_vertices(graph, modulator, J):
    """The vertices of the modulator outside ``J`` with no neighbour in ``J`` (``exposed`` of
    ``Vega.Refined``). The output of ``c0`` has at most ``|C| + |exposed(C & X)|`` vertices for
    every seed ``C`` among the choices (``c0_guidedFamily_exposed``), and exactly the optimum when
    a seed is a minimum dominating set with no exposed vertex (``c0_guidedFamily_exact``)."""
    J = set(J)
    return [x for x in dict.fromkeys(modulator)
            if x not in J and not any(y in J for y in graph[x])]
