"""Spectral / random-walk analysis of a level's state graph, in four views.

A graph is (n, r, c): nodes 0..n-1, each undirected edge r[k] -- c[k] listed once.
A view applies two optional, combinable reductions to the level graph:

* pruned    -- keep states on near-shortest start->win paths (at most `slack` moves
               longer than the shortest) plus a `halo`-move neighbourhood of them.
* condensed -- one pass down to the junctions (states with >= 3 neighbours, plus
               start and wins): the unbranched segments between junctions become
               single edges, and dead ends and loops fold into their junction; each
               segment state is absorbed by its nearest junction (see condense).

and analyses the result:

* cheeger      -- conductance phi = cut / min(vol S, vol S') and edge expansion
                  h = cut / min(|S|, |S'|): exact by brute force for n <= 20, else a
                  Fiedler-vector sweep cut (an upper bound).
* random_walk  -- uniform random walk, win states absorbing: expected moves to a
                  win, chance of reaching each win first, stationary win rate.

Run `python viz/analysis.py` for the self-test.
"""
import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse.csgraph import shortest_path

EXACT_MAX_N = 20
VIEWS = {"full": (False, False), "pruned": (True, False),
         "condensed": (False, True), "pruned+condensed": (True, True)}


def adjacency(n, r, c):
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return (A + A.T).tocsr()


# --------------------------------------------------------------------------- reductions
def pruned_mask(A, start, wins, slack, halo):
    d = shortest_path(A, unweighted=True, directed=False, indices=[start, *wins])
    mask = (d[0] + d[1:] <= d[0, wins][:, None] + slack).any(0)
    for _ in range(halo):
        mask |= A @ mask.astype(float) > 0
    return mask


def condense(nodes, edges, protected):
    """Condense to junctions in one pass; returns (nodes, edges, groups = [[junction, *absorbed], ...]).

    Junctions are states with >= 3 neighbours, plus the protected start / win states.
    Every other state lies on a segment: a path of non-junction states leaving a junction.
    Walking out of each junction along each of its edges, a segment either
      * dead-ends           -> all its states join that junction,
      * returns to it       -> (a loop) all its states join that junction,
      * reaches junction b  -> becomes the edge a -- b; each state joins the nearer end
                               (a tie goes to the lower-numbered junction).
    """
    nb = {v: [] for v in nodes}
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)
    junctions = {v for v in nodes if len(nb[v]) >= 3 or v in protected}
    owner, out_edges = {j: j for j in junctions}, set()
    for a in junctions:
        for prev, cur in [(a, u) for u in nb[a]]:
            seg = []
            while cur is not None and cur not in junctions:
                seg.append(cur)
                prev, cur = cur, next((u for u in nb[cur] if u != prev), None)
            b = a if cur is None else cur
            if b != a:
                out_edges.add((min(a, b), max(a, b)))
            for k, v in enumerate(seg):          # v is k+1 moves from a, len(seg)-k from b
                da, db = k + 1, len(seg) - k
                if da < db or da == db and a < b or b == a:
                    owner[v] = a
    groups = {}
    for v, j in sorted(owner.items()):
        groups.setdefault(j, [j]).extend([v] if v != j else [])
    return sorted(junctions), sorted(out_edges), [g for g in groups.values() if len(g) > 1]


# --------------------------------------------------------------------------- Cheeger
def _fiedler(L, M=None):
    """Second-smallest eigenpair of L v = lam M v (M=None -> standard problem)."""
    if L.shape[0] < 400:          # dense is faster for small graphs; sparse shift-invert above
        vals, vecs = scipy.linalg.eigh(L.toarray(), None if M is None else M.toarray())
    else:
        vals, vecs = sla.eigsh(L.tocsc(), k=2, M=None if M is None else M.tocsc(), sigma=-1e-3, which="LM")
    o = np.argsort(vals)
    return float(vals[o[1]]), vecs[:, o[1]]


def _sweep(order, A, deg, score):
    """Best prefix cut along `order`; score(cut, size, vol) is minimised."""
    n, total = len(order), deg.sum()
    in_s = np.zeros(n, bool)
    cut = size = vol = 0
    best, best_k = np.inf, 1
    for k, v in enumerate(order[:-1], 1):
        nb = A.indices[A.indptr[v]:A.indptr[v + 1]]
        cut += deg[v] - 2 * in_s[nb].sum()
        in_s[v] = True
        size, vol = size + 1, vol + deg[v]
        val = score(cut, min(size, n - size), min(vol, total - vol))
        if val < best:
            best, best_k = val, k
    side = np.zeros(n, int)
    side[order[:best_k]] = 1
    return float(best), side


def _exact(n, r, c, deg):
    """Brute force over all bipartitions (node n-1 fixed outside S)."""
    best_phi, best_h = (np.inf, None), (np.inf, None)
    m = n - 1
    for lo in range(1, 2 ** m, 1 << 16):
        masks = np.arange(lo, min(lo + (1 << 16), 2 ** m))
        bits = np.zeros((len(masks), n), bool)
        bits[:, :m] = (masks[:, None] >> np.arange(m)) & 1
        cut = (bits[:, r] ^ bits[:, c]).sum(1)
        size, vol = bits.sum(1), bits @ deg
        phi, h = cut / np.minimum(vol, deg.sum() - vol), cut / np.minimum(size, n - size)
        i, j = phi.argmin(), h.argmin()
        if phi[i] < best_phi[0]:
            best_phi = (float(phi[i]), bits[i].astype(int))
        if h[j] < best_h[0]:
            best_h = (float(h[j]), bits[j].astype(int))
    return best_phi, best_h


def cheeger(n, r, c):
    r, c = np.asarray(r, int), np.asarray(c, int)
    if n < 2:
        return {"method": None, "lambda2_norm": None, "phi": None, "phi_bounds": [None, None],
                "h": None, "cut_size": 0, "smaller_side": 0, "side": [None] * n, "cut_edges": []}
    A = adjacency(n, r, c)
    deg = np.asarray(A.sum(1)).ravel()
    L = (sp.diags(deg) - A).tocsr()
    lam_norm, f_norm = _fiedler(L, sp.diags(deg))   # = lambda_2 of the normalized Laplacian
    if n <= EXACT_MAX_N:
        (phi, side), (h, _) = _exact(n, r, c, deg)
        method = "exact"
    else:
        phi, side = _sweep(np.argsort(f_norm), A, deg, lambda cut, s, v: cut / v)
        h, _ = _sweep(np.argsort(_fiedler(L)[1]), A, deg, lambda cut, s, v: cut / s)
        method = "sweep"
    cut = side[r] != side[c]
    return {"method": method, "lambda2_norm": lam_norm, "phi": phi,
            "phi_bounds": [lam_norm / 2, float(np.sqrt(2 * lam_norm))], "h": h,
            "cut_size": int(cut.sum()), "smaller_side": int(min(side.sum(), n - side.sum())),
            "side": side.tolist(), "cut_edges": np.stack([r[cut], c[cut]], 1).tolist()}


# --------------------------------------------------------------------------- random walk
def random_walk(n, r, c, start, wins):
    A = adjacency(n, r, c)
    deg = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1 / deg) @ A
    T = np.setdiff1d(np.arange(n), wins)                 # transient states
    hit, absorb = np.zeros(n), np.zeros((n, len(wins)))
    absorb[wins, np.arange(len(wins))] = 1
    if len(T):
        lu = sla.splu((sp.identity(len(T)) - P[T][:, T]).tocsc())
        hit[T] = lu.solve(np.ones(len(T)))
        absorb[T] = lu.solve(P[T][:, wins].toarray())
    return {"expected_moves": float(hit[start]), "first_win_prob": absorb[start].tolist(),
            "stationary_win_rate": float(deg[wins].sum() / deg.sum()), "hit": hit, "absorb": absorb}


# --------------------------------------------------------------------------- views
def view(n, r, c, types, name="full", slack=2, halo=3):
    """One view of the level graph, all node ids in full-graph indices.

    Per-node arrays (side, hit, absorb) are aligned with `nodes`."""
    pruned, condensed = VIEWS[name]
    r, c = np.asarray(r, int), np.asarray(c, int)
    start, wins = types.index("start"), [i for i, t in enumerate(types) if t == "win"]
    keep = pruned_mask(adjacency(n, r, c), start, wins, slack, halo) if pruned else np.ones(n, bool)
    ok = keep[r] & keep[c]
    nodes, edges, groups = np.flatnonzero(keep).tolist(), list(zip(r[ok].tolist(), c[ok].tolist())), []
    if condensed:
        nodes, edges, groups = condense(nodes, edges, {start, *wins})
    ix = {v: k for k, v in enumerate(nodes)}
    vr, vc = [ix[a] for a, _ in edges], [ix[b] for _, b in edges]
    ch = cheeger(len(nodes), vr, vc)
    rw = random_walk(len(nodes), vr, vc, ix[start], [ix[w] for w in wins])
    stats = {k: v for k, v in ch.items() if k not in ("side", "cut_edges")}
    stats.update(nodes=len(nodes), edges=len(edges),
                 **{k: v for k, v in rw.items() if k not in ("hit", "absorb")})
    return {"view": name, "slack": slack, "halo": halo, "nodes": nodes,
            "edges": [list(e) for e in edges], "groups": groups, "stats": stats,
            "cut": [[nodes[a], nodes[b]] for a, b in ch["cut_edges"]], "side": ch["side"],
            "hit": np.round(rw["hit"], 2).tolist(), "absorb": np.round(rw["absorb"], 4).tolist()}


def analyze_level(n, r, c, types, slack=2, halo=3):
    return {"params": {"slack": slack, "halo": halo},
            "views": {name: view(n, r, c, types, name, slack, halo) for name in VIEWS}}


# --------------------------------------------------------------------------- self-test
def _selftest():
    import json
    from pathlib import Path

    def close(a, b, tol=1e-9):
        assert abs(a - b) <= tol, (a, b)

    for n in (8, 12, 30):          # cycle C_n: phi = 2/n, h = 4/n
        r = np.arange(n); c = (r + 1) % n
        ch = cheeger(n, r, c)
        close(ch["phi"], 2 / n); close(ch["h"], 4 / n)
        assert ch["phi_bounds"][0] - 1e-12 <= ch["phi"] <= ch["phi_bounds"][1] + 1e-12
    for n in (10, 40):             # path P_n (n even): phi = 1/(n-1), h = 2/n
        r = np.arange(n - 1)
        ch = cheeger(n, r, r + 1)
        close(ch["phi"], 1 / (n - 1)); close(ch["h"], 2 / n)
    print("  cycles / paths: Cheeger constants ok")

    # condense: start 0 - 1 - 2 - 3 - 4 - 5 win, dead end 2 - 6 - 7, loop 4 - 8 - 9 - 10 - 4
    e = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (6, 7), (4, 8), (8, 9), (9, 10), (10, 4)]
    nodes, edges, groups = condense(list(range(11)), e, {0, 5})
    assert nodes == [0, 2, 4, 5] and edges == [(0, 2), (2, 4), (4, 5)], (nodes, edges)
    assert groups == [[0, 1], [2, 3, 6, 7], [4, 8, 9, 10]], groups
    # segment 0 - 1 - 2 - 3 - 4 between junctions 0 and 4 splits by distance: 1 -> 0, 3 -> 4, tie 2 -> 0
    e = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (4, 7)]
    nodes, edges, groups = condense(list(range(8)), e, {0})
    assert nodes == [0, 4] and edges == [(0, 4)] and groups == [[0, 1, 2], [4, 3, 5, 6, 7]], (nodes, edges, groups)
    print("  condense: junctions, segments, dead ends, loops ok")

    data = Path(__file__).resolve().parent / "data"

    def load(name):
        g = json.loads((data / f"{name}.json").read_text())
        ix = {x["id"]: i for i, x in enumerate(g["nodes"])}
        return (len(ix), np.array([ix[l["source"]] for l in g["links"]]),
                np.array([ix[l["target"]] for l in g["links"]]), [x["type"] for x in g["nodes"]])

    global EXACT_MAX_N
    for name in ("level_1-eatyourtail", "level_2-directionmatters", "level_18-lanterns"):
        n, r, c, _ = load(name)
        ex = cheeger(n, r, c)
        saved, EXACT_MAX_N = EXACT_MAX_N, 0
        sw = cheeger(n, r, c)
        EXACT_MAX_N = saved
        assert sw["phi"] >= ex["phi"] - 1e-12 and sw["h"] >= ex["h"] - 1e-12
        assert ex["phi_bounds"][0] - 1e-9 <= ex["phi"] <= ex["phi_bounds"][1] + 1e-9
    print("  exact vs sweep on small levels ok")

    n, r, c, types = load("level_3-chaseyourtail")       # random walk vs Monte Carlo
    start, wins = types.index("start"), [i for i, t in enumerate(types) if t == "win"]
    rw = random_walk(n, r, c, start, wins)
    A, rng, steps, first = adjacency(n, r, c), np.random.default_rng(0), [], np.zeros(len(wins))
    for _ in range(20000):
        v, k = start, 0
        while v not in wins:
            nb = A.indices[A.indptr[v]:A.indptr[v + 1]]
            v, k = nb[rng.integers(len(nb))], k + 1
        steps.append(k)
        first[wins.index(v)] += 1
    assert abs(np.mean(steps) - rw["expected_moves"]) / rw["expected_moves"] < 0.03
    assert np.allclose(first / first.sum(), rw["first_win_prob"], atol=0.02)
    print(f"  random walk: E[moves] {rw['expected_moves']:.1f} vs MC {np.mean(steps):.1f} ok")

    for name in ("level_9-stayeven", "level_24-thereandbackagain"):   # views are consistent
        n, r, c, types = load(name)
        for vn in VIEWS:
            v = view(n, r, c, types, vn)
            members = [i for g in v["groups"] for i in g]
            assert len(members) == len(set(members)) and set(v["nodes"]) >= {g[0] for g in v["groups"]}
            assert len(v["side"]) == len(v["hit"]) == len(v["nodes"])
            print(f"  {name} {vn:17s} {v['stats']['nodes']:5d} states  phi={v['stats']['phi']:.4f}")
    print("all self-tests passed")


if __name__ == "__main__":
    _selftest()
