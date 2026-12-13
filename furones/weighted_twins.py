"""Exact twin quotients with integer vertex weights and explicit lifting.

False twins (equal open neighborhoods) can be aggregated by SUM for maximum
independent set and independent domination. True twins (equal closed
neighborhoods) can be aggregated by MIN for ordinary domination. These rules
are not interchangeable. Structural gadget copies are not edge weights.
"""
import networkx as nx


def integer_weights(graph,weights=None):
    result={v:1 if weights is None else weights.get(v,1) for v in graph}
    if any(not isinstance(w,int) or w<0 for w in result.values()):
        raise ValueError('vertex weights must be nonnegative integers')
    return result


def compress(graph,weights=None,*,kind='false'):
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('twin compression requires a simple loop-free undirected graph')
    if kind not in ('false','true'):raise ValueError('unknown twin kind')
    cost=integer_weights(graph,weights);groups={};members={};mapping={}
    for v in graph:
        signature=frozenset(graph[v])|({v} if kind=='true' else set())
        if signature not in groups:
            groups[signature]=v;members[v]=[]
        rep=groups[signature];members[rep].append(v);mapping[v]=rep
    if len(members)==len(graph):
        return graph,cost,{v:(v,) for v in graph},mapping
    quotient=nx.Graph();quotient.add_nodes_from(members)
    for rep in members:
        for u in graph[rep]:
            other=mapping[u]
            if other!=rep:quotient.add_edge(rep,other)
    if kind=='false':
        qweights={rep:sum(cost[v] for v in group) for rep,group in members.items()}
        lifts={rep:tuple(group) for rep,group in members.items()}
    else:
        chosen={rep:min(group,key=lambda v:cost[v]) for rep,group in members.items()}
        qweights={rep:cost[v] for rep,v in chosen.items()}
        lifts={rep:(v,) for rep,v in chosen.items()}
    nx.set_node_attributes(quotient,qweights,'weight')
    return quotient,qweights,lifts,mapping


def expand(chosen,lifts):
    return {v for rep in chosen for v in lifts[rep]}
