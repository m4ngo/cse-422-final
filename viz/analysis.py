"""Analysis of a level's *directed* state graph (arc a -> b = a legal move), in four views.

A graph is (n, r, c): nodes 0..n-1 and arcs r[k] -> c[k]. Win states have no moves;
other states with no moves are *stuck* (the game is lost there).
A view applies two optional, combinable reductions to the level graph:

* pruned    -- keep states on near-shortest start->win move sequences (at most `slack`
               moves longer than the shortest) plus a `halo`-step neighbourhood of them
               (either direction). Moves that leave the view count as "stuck".
* condensed -- one pass down to the junctions (>= 3 neighbours either way), leaves (<= 1),
               start, wins and states with moves leaving the view; see condense. Exact for the
               win / stuck probabilities, since every condensed path is forced. Its dead
               ends (one neighbour, not start / win) are left out of the Cheeger cut.

and analyses the result:

* cheeger      -- on the graph with directions ignored: conductance phi and edge
                  expansion h, exact for n <= 20, else a Fiedler sweep (upper bound).
                  Also counts which way the cut's moves point, seen from the start's side.
                  Recursive: level d re-cuts every component left after removing the cuts
                  of levels < d (cheeger_levels); each cut move is tagged with its level.
* random_walk  -- a player picking uniformly among legal moves: chance of reaching each
                  win, of getting stuck, and expected moves until the game ends.

Run `python viz/analysis.py` for the self-test.
"""
from collections import Counter

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse.csgraph import breadth_first_order, connected_components, shortest_path

EXACT_MAX_N = 20
RECURSE_DEPTH = 6     # recursive Cheeger cuts computed per view (level 1 = the plain cut)
VIEWS = {"full": (False, False), "pruned": (True, False),
         "condensed": (False, True), "pruned+condensed": (True, True)}


def arc_matrix(n, r, c, w=None):
    """Weighted directed adjacency (duplicate arcs add up)."""
    return sp.csr_matrix((np.ones(len(r)) if w is None else w, (r, c)), shape=(n, n))


def adjacency(n, r, c):
    """Undirected 0/1 adjacency."""
    A = arc_matrix(n, r, c) + arc_matrix(n, c, r)
    A.data[:] = 1
    return A


# --------------------------------------------------------------------------- reductions
def pruned_mask(n, r, c, start, wins, slack, halo):
    M = arc_matrix(n, r, c)
    ds = shortest_path(M, unweighted=True, indices=start)            # moves from start
    dw = shortest_path(M.T.tocsr(), unweighted=True, indices=wins)   # moves to each win
    mask = (ds + dw <= ds[wins][:, None] + slack).any(0)
    A = adjacency(n, r, c)
    for _ in range(halo):
        mask |= A @ mask.astype(float) > 0
    return mask


def condense(nodes, arcs, protected, stuck_out=None):
    """Condense to junctions in one pass.

    Returns (nodes, arcs, groups, stuck_out): arcs is a Counter {(a, b): number of
    distinct forced paths a -> b}; groups = [[junction, *absorbed], ...]; stuck_out[a]
    counts a's moves that are forced into a stuck state (or out of the view).

    Kept states: junctions (>= 3 neighbours, either direction), leaves (<= 1 neighbour),
    protected (start / wins), or with moves leaving the view. Every other state has
    exactly 2 neighbours, so the paths between kept states are unbranched:
      * membership -- each other state joins its nearest kept state along its segment
        (ties to the lower-numbered one); a loop joins its junction.
      * moves      -- from each junction a, each move is followed forward (it is forced)
        until a junction b (arc a -> b; dropped if b == a, a loop changes no outcome)
        or a state with no moves (counted in stuck_out[a]).
    """
    stuck_out = Counter(stuck_out or {})
    succ, nb = {v: [] for v in nodes}, {v: set() for v in nodes}
    for a, b in arcs:
        succ[a].append(b)
        nb[a].add(b)
        nb[b].add(a)
    junctions = {v for v in nodes if len(nb[v]) != 2 or v in protected or stuck_out[v]}

    owner = {j: j for j in junctions}
    for a in junctions:                                 # membership, along each segment
        for prev, cur in [(a, u) for u in nb[a]]:
            seg = []
            while cur is not None and cur not in junctions:
                seg.append(cur)
                prev, cur = cur, next((u for u in nb[cur] if u != prev), None)
            b = a if cur is None else cur
            for k, v in enumerate(seg):                 # v is k+1 steps from a, len(seg)-k from b
                da, db = k + 1, len(seg) - k
                if da < db or da == db and a < b or b == a:
                    owner[v] = a

    out_arcs, out_stuck = Counter(), Counter({j: stuck_out[j] for j in junctions if stuck_out[j]})
    for a in junctions:                                 # moves, followed forward
        for cur in succ[a]:
            while cur not in junctions and succ[cur]:   # a non-junction entered by a move has <= 1 move
                cur = succ[cur][0]
            if cur in junctions:
                if cur != a:
                    out_arcs[a, cur] += 1
            else:
                out_stuck[a] += 1

    groups = {}
    for v, j in sorted(owner.items()):
        groups.setdefault(j, [j]).extend([v] if v != j else [])
    return sorted(junctions), out_arcs, [g for g in groups.values() if len(g) > 1], out_stuck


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
    """Cheeger cut of the undirected graph with edges r[k] -- c[k] (each listed once)."""
    r, c = np.asarray(r, int), np.asarray(c, int)
    if n < 2:
        return {"method": None, "lambda2_norm": None, "phi": None, "phi_bounds": [None, None],
                "h": None, "cut_size": 0, "smaller_side": 0, "side": [None] * n}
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
    return {"method": method, "lambda2_norm": lam_norm, "phi": phi,
            "phi_bounds": [lam_norm / 2, float(np.sqrt(2 * lam_norm))], "h": h,
            "cut_size": int((side[r] != side[c]).sum()), "smaller_side": int(min(side.sum(), n - side.sum())),
            "side": side.tolist()}


def cheeger_levels(n, r, c, depth=RECURSE_DEPTH):
    """Recursive Cheeger cuts of the undirected graph r[k] -- c[k] (each edge listed once).

    Level 1 is cheeger() on the whole graph. Level d >= 2: remove every edge cut at levels
    < d, then run cheeger() on each connected component left (>= 2 states).
    Returns (level-1 result, level per edge (0 = never cut), per-level stats)."""
    r, c = np.asarray(r, int), np.asarray(c, int)
    first, level, stats = cheeger(n, r, c), np.zeros(len(r), int), []
    if n < 2:
        return first, level, stats
    side = np.asarray(first["side"])
    level[side[r] != side[c]] = 1
    phis = [first["phi"]]
    for d in range(1, depth + 1):
        if d > 1:                                    # cut every component left by levels < d
            phis = []
            for comp in range(ncomp):
                nodes = np.flatnonzero(lab == comp)
                if len(nodes) < 2:
                    continue
                e = np.flatnonzero((level == 0) & (lab[r] == comp))
                loc = np.full(n, -1)
                loc[nodes] = np.arange(len(nodes))
                ch = cheeger(len(nodes), loc[r[e]], loc[c[e]])
                sd = np.asarray(ch["side"])
                level[e[sd[loc[r[e]]] != sd[loc[c[e]]]]] = d
                phis.append(ch["phi"])
            if not phis:
                break
        kept = level == 0
        ncomp, lab = connected_components(sp.csr_matrix((np.ones(kept.sum()), (r[kept], c[kept])), shape=(n, n)),
                                          directed=False)
        stats.append({"level": d, "parts_cut": len(phis), "cut_size": int((level == d).sum()),
                      "parts": int(ncomp), "phi_min": min(phis), "phi_max": max(phis)})
    return first, level, stats


# --------------------------------------------------------------------------- random walk
def reaches(M, targets):
    """Mask of nodes with a directed path in M to any target: BFS on the reversed graph
    from a virtual node n joined to every target."""
    n = M.shape[0]
    R = sp.bmat([[M.T, None], [sp.csr_matrix(targets.astype(float)[None, :]), None]], format="csr")
    R.resize(n + 1, n + 1)
    mask = np.zeros(n + 1, bool)
    mask[breadth_first_order(R, n, return_predecessors=False)] = True
    return mask[:n]


def random_walk(n, r, c, w, start, wins, stuck_out):
    """Uniform choice among legal moves (arc weights = multiplicities). Absorbed at a win,
    a state with no moves, or a stuck_out exit. A closed loop with no way out counts as
    stuck too: entering it ends the count of moves.

    Returns per-node hit (expected moves until absorbed; inf if it can loop forever)
    and absorb[:, k] (chance of ending at win k), plus the start's summary."""
    W = arc_matrix(n, r, c, w)
    out = np.asarray(W.sum(1)).ravel() + stuck_out
    ends = out == 0
    ends[wins] = True
    live = reaches(W, ends | (stuck_out > 0))      # the rest can loop forever: never absorbed
    T = np.flatnonzero(live & ~ends)
    hit, absorb = np.full(n, np.inf), np.zeros((n, len(wins)))
    hit[ends] = 0
    absorb[wins, np.arange(len(wins))] = 1
    if len(T):
        P = sp.diags(1 / np.where(out > 0, out, 1)) @ W
        lu = sla.splu((sp.identity(len(T)) - P[T][:, T]).tocsc())
        hit[T] = lu.solve(np.ones(len(T)))
        absorb[T] = lu.solve(P[T][:, wins].toarray())
    won = absorb[start].sum()
    return {"expected_moves": float(hit[start]) if np.isfinite(hit[start]) else None,
            "win_prob": float(won), "stuck_prob": float(1 - won),
            "first_win_prob": absorb[start].tolist(), "hit": hit, "absorb": absorb}


# --------------------------------------------------------------------------- views
def view(n, r, c, types, name="full", slack=2, halo=3, depth=RECURSE_DEPTH):
    """One view of the level graph, all node ids in full-graph indices.

    Per-node arrays (side, hit, absorb) are aligned with `nodes`. rcut lists the moves
    [a, b, level] cut by the recursive Cheeger cuts, levels 1..depth (cut = level 1)."""
    pruned, condensed = VIEWS[name]
    r, c = np.asarray(r, int), np.asarray(c, int)
    start, wins = types.index("start"), [i for i, t in enumerate(types) if t == "win"]
    keep = pruned_mask(n, r, c, start, wins, slack, halo) if pruned else np.ones(n, bool)
    ok = keep[r] & keep[c]
    nodes, groups = np.flatnonzero(keep).tolist(), []
    arcs = Counter(zip(r[ok].tolist(), c[ok].tolist()))
    stuck = Counter(r[keep[r] & ~keep[c]].tolist())               # moves leaving the view
    if condensed:
        nodes, arcs, groups, stuck = condense(nodes, arcs, {start, *wins}, stuck)
    ix = {v: k for k, v in enumerate(nodes)}
    ar = [ix[a] for a, _ in arcs]
    ac = [ix[b] for _, b in arcs]
    edges = sorted({tuple(sorted(e)) for e in zip(ar, ac)})       # undirected, for Cheeger
    deg = np.bincount(np.ravel(edges or np.zeros((0, 2), int)), minlength=len(nodes))
    dead = [bool(condensed and deg[k] <= 1 and v not in (start, *wins)) for k, v in enumerate(nodes)]
    keep = [(a, b) for a, b in edges if not (dead[a] or dead[b])]  # Cheeger ignores dead ends
    core = sorted({k for e in keep for k in e})                   # (and states left with no edge)
    cx = {k: i for i, k in enumerate(core)}
    ce = [(cx[a], cx[b]) for a, b in keep]
    ch, elevel, levels = cheeger_levels(len(core), [a for a, _ in ce], [b for _, b in ce], depth)
    lvl_of = {(core[a], core[b]): int(l) for (a, b), l in zip(ce, elevel)}   # view indices, a < b
    rw = random_walk(len(nodes), ar, ac, list(arcs.values()), ix[start], [ix[w] for w in wins],
                     np.array([stuck[v] for v in nodes], float))
    side = [None] * len(nodes)
    for k, sd in zip(core, ch["side"]):
        side[k] = sd
    s0 = side[ix[start]]
    cut = [(a, b) for a, b in arcs if None not in (side[ix[a]], side[ix[b]]) and side[ix[a]] != side[ix[b]]]
    rcut = [[a, b, lvl] for a, b in arcs
            if (lvl := lvl_of.get(tuple(sorted((ix[a], ix[b]))), 0))]
    stats = {k: v for k, v in ch.items() if k != "side"}
    stats["levels"] = levels
    stats.update(nodes=len(nodes), edges=len(arcs), dead_ends=sum(dead),
                 cut_forward=sum(side[ix[a]] == s0 for a, _ in cut),   # from the start's side
                 cut_back=sum(side[ix[a]] != s0 for a, _ in cut),
                 can_win=int((rw["absorb"].sum(1) > 0).sum()),
                 **{k: v for k, v in rw.items() if k not in ("hit", "absorb")})
    return {"view": name, "slack": slack, "halo": halo, "nodes": nodes,
            "dead": [v for v, d in zip(nodes, dead) if d],
            "edges": [[a, b] for a, b in arcs], "groups": groups, "stats": stats,
            "cut": [[a, b] for a, b in cut], "rcut": rcut, "side": side,
            "hit": [round(float(h), 2) if np.isfinite(h) else None for h in rw["hit"]],
            "absorb": np.round(rw["absorb"], 4).tolist()}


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

    r = np.arange(16); c = (r + 1) % 16      # C_16 -> 2 paths of 8 -> 4 of 4 -> 8 of 2 -> 16 singletons
    _, lvl, levels = cheeger_levels(16, r, c, depth=5)
    assert [s["parts"] for s in levels] == [2, 4, 8, 16], levels
    assert [s["cut_size"] for s in levels] == [2, 2, 4, 8] and (lvl > 0).all(), levels
    print("  recursive cuts on C_16 ok")

    # condense: start 0 -> 1 -> 2 -> 3 -> 4 -> 5 win; 2 -> 6 -> 7 stuck; loop 4 -> 8 -> 9 -> 10 -> 4
    a = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (6, 7), (4, 8), (8, 9), (9, 10), (10, 4)]
    nodes, arcs, groups, stuck = condense(list(range(11)), a, {0, 5})
    assert nodes == [0, 2, 4, 5, 7], nodes                          # leaf 7 is kept
    assert dict(arcs) == {(0, 2): 1, (2, 4): 1, (4, 5): 1, (2, 7): 1}, arcs
    assert groups == [[0, 1], [2, 3, 6], [4, 8, 9, 10]] and not stuck, (groups, stuck)
    rw = random_walk(5, [0, 1, 2, 1], [1, 2, 3, 4], [1] * 4, 0, [3], np.zeros(5))
    close(rw["win_prob"], 0.5)     # at junction 2: half the moves lead to the stuck leaf
    print("  condense: junctions, leaves, forced paths, loops ok")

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

    for name in ("level_3-chaseyourtail", "level_9-stayeven"):   # directed walk vs Monte Carlo
        n, r, c, types = load(name)
        start, wins = types.index("start"), [i for i, t in enumerate(types) if t == "win"]
        rw = random_walk(n, r, c, None, start, wins, np.zeros(n))
        M, rng, won, steps = arc_matrix(n, r, c), np.random.default_rng(0), 0, []
        for _ in range(20000):
            v, k = start, 0
            while (nb := M.indices[M.indptr[v]:M.indptr[v + 1]]).size and k < 10 ** 5:
                v, k = nb[rng.integers(nb.size)], k + 1
            won += v in wins
            steps.append(k)
        assert abs(won / 20000 - rw["win_prob"]) < 0.015, (won / 20000, rw["win_prob"])
        assert abs(np.mean(steps) - rw["expected_moves"]) / rw["expected_moves"] < 0.03
        print(f"  {name}: P(win) {rw['win_prob']:.3f} vs MC {won / 20000:.3f}, "
              f"E[moves] {rw['expected_moves']:.1f} vs MC {np.mean(steps):.1f} ok")

    for name in ("level_9-stayeven", "level_24-thereandbackagain"):   # views are consistent
        n, r, c, types = load(name)
        full = view(n, r, c, types, "full")["stats"]
        for vn in VIEWS:
            v = view(n, r, c, types, vn)
            members = [i for g in v["groups"] for i in g]
            assert len(members) == len(set(members)) and set(v["nodes"]) >= {g[0] for g in v["groups"]}
            assert len(v["side"]) == len(v["hit"]) == len(v["nodes"])
            if vn == "condensed":        # condensing forced paths keeps the outcome odds exactly
                close(v["stats"]["win_prob"], full["win_prob"], 1e-6)
            s = v["stats"]
            print(f"  {name} {vn:17s} {s['nodes']:5d} states  P(win)={s['win_prob']:.4f}  "
                  f"phi={s['phi']:.4f}  cut {s['cut_forward']} forward / {s['cut_back']} back")
    print("all self-tests passed")


if __name__ == "__main__":
    _selftest()
