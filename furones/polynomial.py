"""Bounded Furones portfolio for embedding in polynomial-time search pipelines.

Explicit polynomial sweeps, fixed-seed completion, tree DP, bounded weighted
search, fixed-epsilon auxiliary layering and Baker's PTAS on the planar
kernel, with the fixed parameter ``BAKER_EPSILON`` (no strip subset
enumeration), are called.
"""
import networkx as nx

#: Work of each bounded swap search, in units of n + m: its four segments get a quarter each, and the setup of a
#: segment costs 3(n + m), so the search runs only when the budget exceeds 12.  The total work of a search is at most
#: (20 + 4(8 + SWAP_BUDGET / 4 + 62))(n + m) (Vega.StrategyOps.swapCall_steps_le).
SWAP_BUDGET=40.0


def find_dominating_set(graph, *, lower_bound=0, improve=True, candidates=None, info=None, modulator=None, compress_twins=True, count_steps=False):
    from . import algorithm as base
    from . import improve as refiners
    from .weighted_search import weighted_swap_search
    if not isinstance(graph,nx.Graph) or graph.is_directed() or graph.is_multigraph():
        raise ValueError('Expected a simple undirected NetworkX graph')
    if not isinstance(lower_bound,int) or lower_bound<0:
        raise ValueError('lower_bound must be a nonnegative integer')
    details={} if info is None else info
    details.update(mode='polynomial',candidate_sizes=[],baker_subset_search=False,unbounded_bag_dp=False,baker_epsilon=1.0)
    from .weighted_twins import compress,expand
    from .almost_tree import c0_dominating_set, resolve_modulator
    original=graph
    g=graph.copy();g.remove_edges_from(list(nx.selfloop_edges(g)))
    original_x=None if modulator is None else set(modulator)
    if original_x is not None:
        remainder=g.subgraph(set(g)-original_x)
        if not original_x<=set(g) or (len(remainder)>1 and not nx.is_forest(remainder)):
            raise ValueError('modulator must leave a forest')
    if compress_twins:q,qcost,lifts,mapping=compress(g,kind='true')
    else:q,qcost,lifts,mapping=g,{v:1 for v in g},{v:(v,) for v in g},{v:v for v in g}
    structural_x=None if original_x is None else list(dict.fromkeys(mapping[v] for v in original_x))
    details['true_twin_compression']=dict(original_vertices=len(g),quotient_vertices=len(q),
                                         original_edges=g.number_of_edges(),quotient_edges=q.number_of_edges())
    g=q
    if count_steps:
        from . import steps as stepcount
        g=stepcount.metered(q)
        base_steps=stepcount.steps_now()
        details['steps']=dict(vertices=len(g),edges=g.number_of_edges(),by_strategy={},total=0)
        taken=[stepcount.steps_now()]
        internal=[0]
        def charge(name,extra=0):
            # ``extra``: steps made on the index lists that a strategy builds from the graph (not graph reads)
            now=stepcount.steps_now()
            details['steps']['by_strategy'][name]=now-taken[0]+extra
            taken[0]=now
            internal[0]+=extra
            details['steps']['total']=now-base_steps+internal[0]
    else:
        def charge(name,extra=0):pass
    nodes=set(g);pool=[];best=set(nodes)
    def record(name,raw):
        nonlocal best
        chosen=set(raw)&nodes
        if not nx.is_dominating_set(g,chosen):return
        chosen=base.prune_redundant_vertices_dominating(g,chosen)
        if not nx.is_dominating_set(g,chosen):return
        pool.append(chosen)
        details['candidate_sizes'].append({'name':name,'size':len(chosen)})
        if len(chosen)<len(best):best=chosen
    def done():
        if candidates is not None:candidates.extend(expand(c,lifts) for c in pool)
        details['size']=len(best)
        return expand(best,lifts)
    if not g:return done()
    c0_info={}
    modulus=resolve_modulator(g,structural_x)
    record('c0',c0_dominating_set(g,modulator=modulus,info=c0_info));charge('c0')
    details['c0']=c0_info
    if c0_info['exact'] or len(best)<=lower_bound:return done()
    record('reverse_delete_input',base.reverse_delete_dominating_set(g,'input'));charge('reverse_delete_input')
    generators=[
        ('max_coverage',lambda:base.greedy_max_coverage_dominating_set(g)),
        ('closed_degree',lambda:base.greedy_closed_degree_dominating_set(g)),
        ('low_degree_witness',lambda:base.low_degree_witness_dominating_set(g)),
        ('medium_degree_witness',lambda:base.medium_degree_witness_dominating_set(g)),
        ('owner_late',lambda:base.order_ownership_witness_dominating_set(g,'late')),
        ('owner_early',lambda:base.order_ownership_witness_dominating_set(g,'early')),
        ('reverse_delete_reverse',lambda:base.reverse_delete_dominating_set(g,'reverse_input')),
        ('reverse_delete_high',lambda:base.reverse_delete_dominating_set(g,'high_degree')),
        ('reverse_delete_low',lambda:base.reverse_delete_dominating_set(g,'low_degree')),
        ('spanning_forest_dp',lambda:base.spanning_tree_dominating_set(g)),
        ('baker_tscc',lambda:base.lifted_tscc_baker_dominating_set(g)),
        ('bipartite_double_cover',lambda:base.max_cut_bipartite(g)),
        ('four_seeds',lambda:base.seed_and_complete_dominating_set(g,seed_limit=4)),
    ]
    if len(g)<=3000 and g.number_of_edges()<=15000:
        generators.append(('auxiliary_fixed_layers',lambda:base.salvador_planar_bipartite_baker_candidate(g,eps=1.0)))
    for name,build in generators:
        if len(best)<=lower_bound:return done()
        record(name,build());charge(name)
    if len(best)>lower_bound:
        guided_info={}
        record('c0_guided',c0_dominating_set(g,modulator=modulus,seeds=list(pool),info=guided_info));charge('c0_guided')
        details['c0_guided']=guided_info
    if improve and len(best)>lower_bound:
        order=list(g);index={v:i for i,v in enumerate(order)}
        adj=[[index[u] for u in g[v]] for v in order]
        indexed=[{index[v] for v in c} for c in pool]
        if indexed:
            meter=[0]
            voted=refiners.union_reprune(adj,indexed,meter)
            record('union_reprune',{order[i] for i in voted});charge('union_reprune',meter[0] if count_steps else 0)
        for seed in (20261215,20261216):
            if len(best)<=lower_bound:break
            flags=[v in best for v in order]
            swap_stats={}
            chosen=weighted_swap_search(adj,flags,budget=SWAP_BUDGET,seed=seed,floor=0,target=lower_bound,stats=swap_stats)
            record('bounded_swap_'+str(seed),{v for v,yes in zip(order,chosen) if yes})
            charge('bounded_swap_'+str(seed),swap_stats.get('work',0) if count_steps else 0)
            if count_steps:details['steps'].setdefault('swap_iterations',{})[seed]=swap_stats.get('iterations',0)
    if not pool:record('all_vertices',nodes)
    return done()
