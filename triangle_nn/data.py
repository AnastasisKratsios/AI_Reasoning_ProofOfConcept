"""Graph data and an independent integer matrix triangle-count oracle."""
from __future__ import annotations

from itertools import combinations
import numpy as np


def edge_order(k):
    """Zero-based lexicographic (i,j), i<j; no loops, undirected graphs."""
    return list(combinations(range(k),2))


def triangle_counts(scores, k, *, chunk=1024):
    """Ground truth tr(A^3)/6, computed with exact int64 matrix arithmetic.

    This deliberately does not reuse the network's enumeration of triples.
    Scores >= 1/2 are edges, including scores exactly equal to 1/2.
    """
    scores = np.asarray(scores)
    scalar = scores.ndim == 1
    scores = np.atleast_2d(scores)
    edges = np.array(edge_order(k))
    if scores.shape[1] != len(edges):
        raise ValueError("Incorrect edge-vector dimension")
    result = []
    for start in range(0,len(scores),chunk):
        bits = (scores[start:start+chunk] >= .5).astype(np.int64)
        a = np.zeros((len(bits),k,k),dtype=np.int64)
        a[:,edges[:,0],edges[:,1]] = bits
        a[:,edges[:,1],edges[:,0]] = bits
        result.append(((a@a)*a).sum(axis=(1,2))//6)
    out = np.concatenate(result) if result else np.zeros(0,dtype=np.int64)
    return int(out[0]) if scalar else out


def graph_to_scores(bits, q, rng, mode="grid"):
    bits = np.asarray(bits,dtype=bool)
    if mode == "boolean":
        return bits.astype(np.float32)
    if mode == "boundary":
        return np.where(bits,.5,.5-2.**(-q)).astype(np.float32)
    if mode != "grid":
        raise ValueError("mode must be grid, boolean, or boundary")
    m = 2**(q-1)
    lower = rng.integers(0,m,size=bits.shape)
    upper = rng.integers(m,2*m+1,size=bits.shape)
    return (np.where(bits,upper,lower)/float(2*m)).astype(np.float32)


def topology_partition(bits, k):
    """Deterministic partition of LABELED graph topology: 70/15/15 percent.

    Thus an adjacency vector cannot occur in two splits, even with different
    real scores. This is not an isomorphism-class split.
    """
    bits = np.asarray(bits,dtype=bool)
    salts = np.random.default_rng(17011+k).integers(0,np.iinfo(np.uint64).max,size=bits.shape[1],dtype=np.uint64)
    value = np.bitwise_xor.reduce(np.where(bits,salts,np.uint64(0)),axis=1)
    with np.errstate(over="ignore"):
        value += np.uint64(0x9e3779b97f4a7c15)
        value = (value^(value>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        value = (value^(value>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        value ^= value>>np.uint64(31)
    bucket = value % np.uint64(1000)
    return np.where(bucket<700,0,np.where(bucket<850,1,2))


def make_dataset(k, q, n, seed, split):
    """Balanced detection labels from an ER density mixture near transition.

    p = min(.95, C(k,3)^(-1/3)*exp(U(log(.35),log(2)))).
    Rejection balances counts==0 and counts>0 after topology partitioning.
    Counts themselves are not balanced. Repeated training topologies may have
    different scores; full vectors are overwhelmingly distinct at these q,k.
    """
    rng = np.random.default_rng(seed)
    d = k*(k-1)//2
    t = k*(k-1)*(k-2)//6
    remaining = [n//2,n-n//2]
    bit_parts, count_parts = [], []
    proposals = 0
    while sum(remaining):
        batch = max(2048,min(16384,8*sum(remaining)))
        p = np.minimum(.95,t**(-1/3)*np.exp(rng.uniform(np.log(.35),np.log(2),size=(batch,1))))
        bits = rng.random((batch,d)) < p
        bits = bits[topology_partition(bits,k)==split]
        counts = triangle_counts(bits.astype(np.float32),k)
        for label in (0,1):
            pick = np.flatnonzero((counts>0)==label)[:remaining[label]]
            if len(pick):
                bit_parts.append(bits[pick]); count_parts.append(counts[pick])
                remaining[label] -= len(pick)
        proposals += batch
        if proposals > n*10000:
            raise RuntimeError("Rejection sampling did not fill the requested split")
    bits, counts = np.concatenate(bit_parts),np.concatenate(count_parts)
    scores = graph_to_scores(bits,q,rng)
    order = rng.permutation(n)
    return scores[order],counts[order]


def topology_keys(scores):
    return {r.tobytes() for r in np.packbits(np.asarray(scores)>=.5,axis=1)}


def diagnostic_graphs(k):
    """Named graph families; diagnostics, not an independent test distribution."""
    edges = edge_order(k)
    families = {
        "empty": set(),
        "path": {(i,i+1) for i in range(k-1)},
        "cycle": {(i,i+1) for i in range(k-1)} | {(0,k-1)},
        "star": {(0,i) for i in range(1,k)},
        "complete_bipartite": {(i,j) for i in range(k//2) for j in range(k//2,k)},
        "one_triangle": {(0,1),(0,2),(1,2)},
        "K4_plus_isolates": set(combinations(range(min(k,4)),2)),
        "complete": set(edges),
    }
    if k >= 6:
        families["two_disjoint_triangles"] = set(combinations(range(3),2)) | set(combinations(range(3,6),2))
    return list(families),np.array([[e in graph for e in edges] for graph in families.values()],dtype=bool)
