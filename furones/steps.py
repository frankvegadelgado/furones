"""Counting the steps of the strategies of the portfolio.

``metered(graph)`` returns a copy of ``graph`` whose node dictionary and adjacency dictionaries count
their reads in one shared counter. Every read of the graph is counted, whatever code makes it, the
strategies of this package or the networkx functions they call (``G.copy``, ``G.edges``,
``G.subgraph``, ``nx.connected_components``, ``nx.is_dominating_set`` and the others):

* a lookup (``G[v]``, ``G.adj[v]``, ``u in G[v]``, ``G._adj[v][u]``) adds one step;
* iterating a dictionary (the nodes of the graph, the neighbours of a vertex, ``items()``,
  ``values()``, ``keys()``, ``set(G[v])``, ``list(G.neighbors(v))``) adds one step for every entry
  it holds.

A scan of the neighbours of ``v`` therefore costs ``1 + |N(v)|`` and a scan of all vertices costs
``n``; a partial scan costs what it reads. Reads of lists, sets and dictionaries that the strategy
builds itself are the operations of the strategy and are not adjacency reads: ``sorted``, set union,
difference and intersection, ``set(...)`` and so on work on such collections, and the cost of each is
the size of the collection it is given. The strategies of the portfolio sort by bucket (no
comparison sort), and every set operation in them is applied to a closed neighbourhood or is a
single pass over a set of at most ``n`` vertices, so each of these costs is covered by the
adjacency reads that produced the collection or by ``n``.

The structure ``furones.baker_algo.Graph`` (used by the Baker strategy) counts in the same way: a
lookup ``adj[v]`` adds ``1 + |N(v)|``.

The strategies run on the copy unchanged, since only reads are counted, so their outputs are the
same as on the original graph. The counter is a measurement, not a proof: ``Vega.Portfolio`` proves
how the counts add up and what the output satisfies, assuming a linear bound for each strategy,
which ``car/car_portfolio_steps.py`` measures.
"""
import networkx as nx

_STEPS = [0]


def counter():
    """The shared counter (a one-element list) that metered structures add to."""
    return _STEPS


def steps_now():
    """The number of steps counted so far by every metered graph."""
    return _STEPS[0]


class _CountingDict(dict):
    """A dictionary that counts its reads: one step for a lookup, one step per entry iterated."""

    __slots__ = ()

    def __getitem__(self, key):
        _STEPS[0] += 1
        return dict.__getitem__(self, key)

    def __contains__(self, key):
        _STEPS[0] += 1
        return dict.__contains__(self, key)

    def get(self, key, default=None):
        _STEPS[0] += 1
        return dict.get(self, key, default)

    def __iter__(self):
        _STEPS[0] += len(self)
        return dict.__iter__(self)

    def keys(self):
        _STEPS[0] += len(self)
        return dict.keys(self)

    def values(self):
        _STEPS[0] += len(self)
        return dict.values(self)

    def items(self):
        _STEPS[0] += len(self)
        return dict.items(self)


class MeteredGraph(nx.Graph):
    """A ``networkx.Graph`` that counts its reads (see the module documentation)."""

    node_dict_factory = _CountingDict
    adjlist_outer_dict_factory = _CountingDict
    adjlist_inner_dict_factory = _CountingDict


def metered(graph):
    """A ``MeteredGraph`` with the nodes, edges and attributes of ``graph``, in the same order.

    Building the copy is not counted: the counter is read before and after the strategies run."""
    copy = MeteredGraph()
    copy.graph.update(graph.graph)
    copy.add_nodes_from(graph.nodes(data=True))
    copy.add_edges_from(graph.edges(data=True))
    return copy
