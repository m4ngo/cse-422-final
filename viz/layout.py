"""Offline 3D force-directed layout for state graphs (numpy/scipy, no browser physics).

Model (same semantics as d3-force, which the first viewer used live):
  * springs: every edge pulls its endpoints toward rest length `link_len`.
    Spring strength is stiff / min(deg(a), deg(b)) and the correction is split
    by degree, so a low-degree node is dragged most of the way toward its
    neighbours while a hub settles at the balance point of all of them.
  * local repulsion: each node is pushed away from its k nearest nodes
    (KD-tree), which un-clumps dense regions.
  * far-field repulsion: every few steps, nodes are pushed away from the mass
    of coarse grid cells, which keeps separate branches apart.
  * a cooling schedule (alpha) so the layout settles instead of jittering.

Starts from a spectral embedding (Laplacian eigenvectors) so the global shape is
already right and the physics only has to refine it.
"""
import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

def spectral_seed(n, r, c, dim=3, link_len=10.0, seed=0):
    """3D coordinates from the generalized eigenproblem L v = lambda D v."""
    rng = np.random.default_rng(seed)
    if n <= dim + 1:
        return rng.normal(scale=link_len, size=(n, dim))
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = (A + A.T).tocsc()
    deg = np.asarray(A.sum(axis=1)).ravel()
    D = sp.diags(deg).tocsc()
    L = (D - A).tocsc()
    if n < 1500:
        vals, vecs = scipy.linalg.eigh(L.toarray(), D.toarray())
    else:
        vals, vecs = sla.eigsh(L, k=dim + 1, M=D, sigma=-1e-3, which="LM")
    pos = vecs[:, np.argsort(vals)[1:dim + 1]]
    pos -= pos.mean(axis=0)
    mean_edge = np.linalg.norm(pos[r] - pos[c], axis=1).mean()
    rms = np.sqrt((pos ** 2).sum(axis=1).mean())
    pos *= min(link_len / max(mean_edge, 1e-12), 2.5 * link_len * n ** (1 / 3) / max(rms, 1e-12))
    pos += rng.normal(scale=0.1 * link_len, size=pos.shape)  # break ties between twin nodes
    return pos


# The parameters build.py lays every level out with.
LAYOUT = dict(link_len=10.0, stiff=1.5, repel=15.0, far=0.03, iters=None)


def force_layout(n, r, c, pos=None, link_len=10.0, stiff=1.5, repel=15.0, k_near=12,
                 far=0.03, grid=8, iters=None, velocity_decay=0.3, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    r, c = np.asarray(r), np.asarray(c)
    if pos is None:
        pos = spectral_seed(n, r, c, link_len=link_len, seed=seed)
    pos = pos.astype(np.float64).copy()
    if n < 3:
        return pos
    if iters is None:
        iters = 300 if n < 200 else 500 if n < 2000 else 700

    deg = np.bincount(np.concatenate([r, c]), minlength=n).astype(np.float64)
    deg[deg == 0] = 1
    w = np.minimum(1.0, stiff / np.minimum(deg[r], deg[c]))   # spring strength per edge
    bias = deg[r] / (deg[r] + deg[c])                           # share of the move taken by c
    k = min(k_near, n - 1)

    vel = np.zeros_like(pos)
    alpha, alpha_min = 1.0, 0.001
    decay = 1 - alpha_min ** (1 / iters)
    far_force = np.zeros_like(pos)
    for it in range(iters):
        # --- springs (3 relaxation passes per step, like d3 link.iterations(3))
        for _ in range(3):
            d = (pos[c] + vel[c]) - (pos[r] + vel[r])
            dist = np.linalg.norm(d, axis=1)
            dist[dist < 1e-6] = 1e-6
            d *= (((dist - link_len) / dist) * alpha * w)[:, None]
            for ax in range(3):
                vel[:, ax] -= np.bincount(c, d[:, ax] * bias, minlength=n)
                vel[:, ax] += np.bincount(r, d[:, ax] * (1 - bias), minlength=n)

        # --- local repulsion from k nearest nodes
        tree = cKDTree(pos)
        dd, idx = tree.query(pos, k=k + 1, workers=-1)
        dd, idx = dd[:, 1:], idx[:, 1:]
        vec = pos[:, None, :] - pos[idx]                     # points away from neighbour
        l2 = np.maximum(dd ** 2, 1.0)
        zero = dd < 1e-9                                      # coincident points: random kick
        if zero.any():
            vec[zero] = rng.normal(size=(zero.sum(), 3))
        vel += (vec * (repel * alpha / l2)[:, :, None]).sum(axis=1)

        # --- far-field repulsion from coarse grid cells (recomputed every 4 steps)
        if far > 0 and it % 4 == 0:
            lo, hi = pos.min(0), pos.max(0)
            cell = np.minimum(((pos - lo) / np.maximum(hi - lo, 1e-9) * grid).astype(int), grid - 1)
            cid = (cell[:, 0] * grid + cell[:, 1]) * grid + cell[:, 2]
            uniq, inv, mass = np.unique(cid, return_inverse=True, return_counts=True)
            cent = np.stack([np.bincount(inv, pos[:, a]) for a in range(3)], 1) / mass[:, None]
            v = pos[:, None, :] - cent[None]                 # (n, cells, 3)
            l2c = np.maximum((v ** 2).sum(-1), (link_len * 2) ** 2)
            f = repel * far * mass[None] / l2c
            f[np.arange(n), inv] = 0                          # own cell handled by k-NN
            far_force = (v * f[:, :, None]).sum(1)
        vel += far_force * alpha

        vel *= 1 - velocity_decay
        pos += vel
        pos -= pos.mean(axis=0)                               # keep centred
        alpha += (0 - alpha) * decay
        if verbose and it % 100 == 0:
            print(f"    iter {it}/{iters}")
    return pos
