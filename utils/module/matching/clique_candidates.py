"""Greedy and MAC-style maximal-clique proposals on ASSGA graphs.

Node-guided selection follows section 3.3 / equation (4) of
Zhang et al., 3D Registration with Maximal Cliques, arXiv:2305.10854.
The input graph, rotation model and final verification remain those of ASSGA.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def clique_assignments(main, compatibility, candidate_observations,
                       candidate_templates, prior, seed_budget, minimum=3):
    """Keep the main assignment and all distinct seed-generated partial matchings.

    Vertices are already color-pruned (observation, template) pairs. An edge
    excludes repeated observations/templates and requires distance consistency.
    Each seed greedily grows one maximal clique; no clique enumeration or
    branch-and-bound search is performed. Ordering is deterministic.
    """
    hypotheses = [main.copy()]
    c = compatibility.toarray()
    oi, ti = candidate_observations, candidate_templates
    degree = c @ prior
    order = np.argsort(-degree, kind='stable').tolist()
    seeds = [int(max(np.flatnonzero(oi == row), key=lambda k: (degree[k], -k)))
             for row in np.unique(oi)]
    seeds = list(dict.fromkeys(seeds + order))[:seed_budget]
    cliques = {}
    for seed in seeds:
        chosen = [seed]
        candidates = np.flatnonzero(c[seed] > 0)
        while candidates.size:
            support = np.mean(c[np.ix_(candidates, chosen)], axis=1)
            selected = int(candidates[int(np.argmax(support))])
            chosen.append(selected)
            candidates = candidates[c[selected, candidates] > 0]
        if len(chosen) < minimum:
            continue
        nodes = tuple(sorted(chosen))
        pair_support = [c[a, b] for a, b in combinations(nodes, 2)]
        cliques[nodes] = (len(nodes), float(np.mean(pair_support)),
                         float(np.mean(prior[list(nodes)])))
    ranked = sorted(cliques, key=lambda nodes: (tuple(-v for v in cliques[nodes]), nodes))
    seen = {tuple(main.tolist())}
    for nodes in ranked:
        nodes = np.asarray(nodes, dtype=int)
        candidate = np.full(len(main), -1, dtype=np.int64)
        candidate[oi[nodes]] = ti[nodes]
        key = tuple(candidate.tolist())
        if key not in seen:
            hypotheses.append(candidate)
            seen.add(key)
    return hypotheses, len(seeds), len(cliques)


def node_guided_maximal_cliques(compatibility, minimum=3, selection='node_guided'):
    """Enumerate maximal cliques; retain each vertex's maximum-weight clique.

    All maximal cliques are visited, without a seed/time/count cutoff. Eligible
    cliques have at least ``minimum`` vertices. Weight is the sum of undirected
    edge weights, each counted once. Equal weights use lexicographic node order
    for a deterministic tie break. Only per-node winners are stored, so the
    selected union contains at most one clique per graph vertex.
    """
    import networkx as nx

    if selection not in {'node_guided', 'all'}:
        raise ValueError('Unknown maximal-clique selection policy')

    c = compatibility.toarray()
    graph = nx.Graph()
    graph.add_nodes_from(range(len(c)))
    left, right = np.nonzero(np.triu(c > 0, 1))
    graph.add_edges_from(zip(left.tolist(), right.tolist()))
    winners = [None] * len(c)
    all_cliques = []
    enumerated = eligible = 0
    for clique in nx.find_cliques(graph):
        enumerated += 1
        if len(clique) < minimum:
            continue
        eligible += 1
        nodes = tuple(sorted(clique))
        weight = float(sum(c[a, b] for a, b in combinations(nodes, 2)))
        key = (-weight, nodes)
        if selection == 'all':
            all_cliques.append(key)
        for node in nodes:
            if winners[node] is None or key < winners[node]:
                winners[node] = key
    guided = {winner for winner in winners if winner is not None}
    selected = sorted(guided if selection == 'node_guided' else all_cliques)
    return [(nodes, -negative_weight) for negative_weight, nodes in selected], {
        'enumerated': enumerated, 'eligible': eligible,
        'node_guided': len(guided),
    }


def maximal_clique_assignments(main, compatibility, candidate_observations,
                               candidate_templates, minimum=3, selection='node_guided'):
    """Keep the initial assignment and MAC node-guided clique proposals.

    Verify the full node-guided union, with no additional count truncation.
    The initial assignment is retained and duplicate assignments are removed.
    """
    hypotheses = [main.copy()]
    selected, stats = node_guided_maximal_cliques(compatibility, minimum, selection)
    seen = {tuple(main.tolist())}
    for nodes, _ in selected:
        nodes = np.asarray(nodes, dtype=int)
        candidate = np.full(len(main), -1, dtype=np.int64)
        candidate[candidate_observations[nodes]] = candidate_templates[nodes]
        key = tuple(candidate.tolist())
        if key in seen:
            continue
        seen.add(key)
        hypotheses.append(candidate)
    stats['retained'] = len(hypotheses) - 1
    return hypotheses, stats
