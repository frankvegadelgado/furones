"""Counting the steps of the strategies of the portfolio.

``metered(graph)`` returns a copy of ``graph`` whose adjacency accesses are counted in a shared
counter: every ``G[v]``, ``G.adj[v]`` and ``G.neighbors(v)`` adds ``1 + |N(v)|`` (one step for the
call and one for each entry of the adjacency list returned), and ``iter(G)`` adds ``n``. The
strategies of the portfolio run on the copy unchanged, since only reads are counted, so their
outputs are the same as on the original graph.

The counter is a count of the adjacency accesses made through those four entry points. Reads of
the internal dictionaries by networkx functions (``G.edges``, ``G.degree`` and the algorithms that
use ``G._adj`` directly) are not counted, so ``steps`` is a measurement of the strategies written in
this package and not a proof of a bound: ``Vega.Portfolio`` proves how the counts of the strategies
add up and what the output satisfies, assuming a linear bound for each strategy, which
``car/car_portfolio_steps.py`` measures.
"""
import networkx as nx
from networkx.classes.coreviews import AdjacencyView

_STEPS = [0]


def steps_now():
    """The number of steps counted so far by every metered graph."""
    return _STEPS[0]


class _CountingAdj(AdjacencyView):
    __slots__ = ()

    def __getitem__(self, name):
        atlas = super().__getitem__(name)
        _STEPS[0] += 1 + len(atlas)
        return atlas


class MeteredGraph(nx.Graph):
    """A ``networkx.Graph`` that counts adjacency accesses (see the module documentation)."""

    @property
    def adj(self):
        return _CountingAdj(self._adj)

    def neighbors(self, n):
        try:
            nbrs = self._adj[n]
        except KeyError as error:
            raise nx.NetworkXError(f"The node {n} is not in the graph.") from error
        _STEPS[0] += 1 + len(nbrs)
        return iter(nbrs)

    def __iter__(self):
        _STEPS[0] += len(self._node)
        return iter(self._node)


def metered(graph):
    """A ``MeteredGraph`` with the nodes, edges and attributes of ``graph``, in the same order."""
    copy = MeteredGraph()
    copy.graph.update(graph.graph)
    copy.add_nodes_from(graph.nodes(data=True))
    copy.add_edges_from(graph.edges(data=True))
    return copy
