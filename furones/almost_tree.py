"""c0: integer-weighted MDS on a bounded feedback-vertex-set plus forest.

At most 2^6 modulator choices, with three forest states and a modulator
coverage mask. A deterministic table-work cap aborts inconclusively. Above
the fixed cap, two guided choices plus validated repair are used. No
independent-set constraint is imposed on ordinary dominating sets.
"""
from collections import deque
from fractions import Fraction
import heapq
import itertools
import networkx as nx
from .weighted_twins import integer_weights

MAX_MODULATOR=6
MAX_WORK=2000000


class _Budget(Exception):pass


def feedback_set(graph):
    names=list(graph);idx={v:i for i,v in enumerate(names)}
    adj=[{idx[u] for u in graph[v]} for v in names];degree=list(map(len,adj))
    alive=[True]*len(names);leaves=deque(i for i,d in enumerate(degree) if d<=1)
    heap=[(-d,i) for i,d in enumerate(degree)];heapq.heapify(heap);out=[]
    def remove(v):
        alive[v]=False
        for u in adj[v]:
            if alive[u]:
                degree[u]-=1;heapq.heappush(heap,(-degree[u],u))
                if degree[u]<=1:leaves.append(u)
    while True:
        while leaves:
            v=leaves.popleft()
            if alive[v]:remove(v)
        while heap and (not alive[heap[0][1]] or -heap[0][0]!=degree[heap[0][1]]):heapq.heappop(heap)
        if not heap:break
        _,v=heapq.heappop(heap);out.append(names[v]);remove(v)
    return out


def _fallback(graph,cost,selected=()):
    chosen=set(selected);dom=set(chosen)
    for v in chosen:dom.update(graph[v])
    if len(dom)==len(graph):return chosen
    index={v:i for i,v in enumerate(graph)}
    unit=all(cost[v]==1 for v in graph)
    order=sorted(graph,key=(lambda x:(-len(graph[x]),index[x])) if unit else
                 (lambda x:(Fraction(cost[x],len(graph[x])+1),index[x])))
    for v in order:
        if v not in dom:
            chosen.add(v);dom.add(v);dom.update(graph[v])
    return chosen


def _forest_trial(graph,cost,X,selected,masked,work,limit):
    F=set(graph)-set(X);parent={};children={v:[] for v in F};order=[];roots=[]
    for root in graph:
        if root not in F or root in parent:continue
        roots.append(root);parent[root]=None;stack=[root]
        while stack:
            v=stack.pop();order.append(v)
            for u in graph[v]:
                if u in F and u not in parent:
                    parent[u]=v;children[v].append(u);stack.append(u)
    bits={v:1<<i for i,v in enumerate(X)} if masked else {}
    covered=set(selected)
    for v in selected:covered.update(graph[v])
    start=sum(bits.get(v,0) for v in X if v in covered)
    tables={};traces={}
    for v in reversed(order):
        mask=0
        for u in graph[v]:mask|=bits.get(u,0)
        table={(0,mask):cost[v],(1 if v in covered else 2,0):0};folds=[]
        for child in children[v]:
            new={};trace={}
            for (state,mask),value in table.items():
                for (cs,cm),cv in tables[child].items():
                    work[0]+=1
                    if work[0]>limit:raise _Budget
                    if state!=0 and cs==2:continue
                    ns=0 if state==0 else 1 if state==1 or cs==0 else 2
                    key=(ns,mask|cm);val=value+cv
                    if key not in new or val<new[key]:
                        new[key]=val;trace[key]=((state,mask),(cs,cm))
            table=new;folds.append((child,trace))
        tables[v]=table;traces[v]=folds
    totals={start:sum(cost[v] for v in selected)};root_trace=[]
    for root in roots:
        new={};trace={}
        for mask,value in totals.items():
            for key,cv in tables[root].items():
                work[0]+=1
                if work[0]>limit:raise _Budget
                if key[0]==2:continue
                merged=mask|key[1];val=value+cv
                if merged not in new or val<new[merged]:
                    new[merged]=val;trace[merged]=(mask,key)
        totals=new;root_trace.append((root,trace))
    target=(1<<len(X))-1 if masked else 0
    if target not in totals:return None
    chosen=set(selected);pending=[];mask=target
    for root,trace in reversed(root_trace):mask,key=trace[mask];pending.append((root,key))
    while pending:
        v,key=pending.pop()
        if key[0]==0:chosen.add(v)
        for child,trace in reversed(traces[v]):
            key,ck=trace[key];pending.append((child,ck))
    if not masked:chosen=_fallback(graph,cost,chosen)
    return chosen


def c0_dominating_set(graph,modulator=None,weights=None,info=None):
    details={} if info is None else info
    if graph.is_directed() or graph.is_multigraph():raise ValueError('expected simple undirected graph')
    g=graph
    if nx.number_of_selfloops(g):
        g=graph.copy();g.remove_edges_from(list(nx.selfloop_edges(g)))
    cost=integer_weights(g,weights)
    X=([] if not g or nx.is_forest(g) else feedback_set(g)) if modulator is None else list(dict.fromkeys(modulator))
    remainder=g.subgraph(set(g)-set(X))
    if not set(X)<=set(g) or (len(remainder)>1 and not nx.is_forest(remainder)):
        raise ValueError('modulator must leave a forest')
    if not X and all(w==1 for w in cost.values()):
        from .algorithm import tree_minimum_dominating_set
        chosen=tree_minimum_dominating_set(g)
        details.update(modulator_size=0,trials=1,work=len(g)+g.number_of_edges(),
                       exact=True,budget_exhausted=False,cost=len(chosen),size=len(chosen))
        return chosen
    small=len(X)<=MAX_MODULATOR;work=[0];limit=min(MAX_WORK,max(10000,200*(len(g)+g.number_of_edges())))
    choices=itertools.chain.from_iterable(itertools.combinations(X,k) for k in range(len(X)+1)) if small else iter((tuple(X),()))
    best=None;trials=0;aborted=False
    for selected in choices:
        try:found=_forest_trial(g,cost,X,set(selected),small,work,limit)
        except _Budget:aborted=True;break
        trials+=1
        if found is None:continue
        if not nx.is_dominating_set(g,found):raise RuntimeError('c0 reconstruction is not dominating')
        if best is None or sum(cost[v] for v in found)<sum(cost[v] for v in best):best=found
    if best is None:best=_fallback(g,cost)
    details.update(modulator_size=len(X),trials=trials,work=work[0],limit=limit,
                   exact=small and not aborted,budget_exhausted=aborted,
                   cost=sum(cost[v] for v in best),size=len(best))
    return set(best)
