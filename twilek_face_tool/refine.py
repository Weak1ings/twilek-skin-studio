"""
refine - add mesh rings where a lekku gets stretched (long variants), so bends are smooth and colliders have no gaps.

The stretched middle of a long lekku used to have 9-14 unit edges on a tube of radius 1.5 (angular kinks, thin 'noodle' look, body triangles slipping between vertices).
refine_for_pose splits the SOURCE mesh edges whose posed length would exceed `thr` (longest-edge splitting, conforming), with UVs and vertex colours interpolated.
Usage:  Y0 = first pose of the unrefined mesh -> X2, T2, UV2, COL2 = refine_for_pose(X, T, UV, COL, Y0, thr)  -> pose again with X2/T2.
"""
import numpy as np


def _edges(T):
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e.sort(axis=1); return np.unique(e, axis=0)


def refine_for_pose(X, T, UV, COL, Y0, thr=2.3, max_rounds=6):
    X = np.asarray(X, float).copy(); T = np.asarray(T, int).copy(); UV = np.asarray(UV, float).copy(); COL = None if COL is None else np.asarray(COL, float).copy()
    E = _edges(T); src = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); pos = np.linalg.norm(np.asarray(Y0)[E[:, 0]] - np.asarray(Y0)[E[:, 1]], axis=1)
    _, g0 = np.unique(np.round(X, 3), axis=0, return_inverse=True); g0 = g0.ravel()                       # UV-seam duplicates share one position: their stretch ratio must be identical, or one copy of an edge is split and its twin is not (= a crack / hole in the tube)
    ng = g0.max() + 1; cnt = np.zeros(ng); acc = np.zeros(ng); r_e = pos / np.maximum(src, 1e-6)
    np.add.at(acc, g0[E[:, 0]], r_e); np.add.at(acc, g0[E[:, 1]], r_e); np.add.at(cnt, g0[E[:, 0]], 1); np.add.at(cnt, g0[E[:, 1]], 1); ratio = (acc / np.maximum(cnt, 1))[g0]
    for _ in range(max_rounds):
        e_all = np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1)                      # (nt, 3 edges, 2)
        key = np.sort(e_all, axis=2); L = np.linalg.norm(X[key[..., 0]] - X[key[..., 1]], axis=2) * 0.5 * (ratio[key[..., 0]] + ratio[key[..., 1]])
        marked = L > thr
        if not marked.any(): break
        uniq = np.unique(key[marked], axis=0); mid = {}; nv = len(X)
        a, b = uniq[:, 0], uniq[:, 1]; Xn = 0.5 * (X[a] + X[b]); UVn = 0.5 * (UV[a] + UV[b]); Rn = 0.5 * (ratio[a] + ratio[b])
        for i, (p, q) in enumerate(uniq): mid[(int(p), int(q))] = nv + i
        X = np.vstack([X, Xn]); UV = np.vstack([UV, UVn]); ratio = np.r_[ratio, Rn]
        if COL is not None: COL = np.vstack([COL, 0.5 * (COL[a] + COL[b])])
        newT = []
        for t, mk in zip(T, marked):
            v = [int(t[0]), int(t[1]), int(t[2])]; m = [mid.get((min(v[i], v[(i + 1) % 3]), max(v[i], v[(i + 1) % 3]))) if mk[i] else None for i in range(3)]       # m[i] = midpoint of edge v[i]-v[i+1]
            n = sum(x is not None for x in m)
            if n == 0: newT.append(v)
            elif n == 1:
                i = [k for k in range(3) if m[k] is not None][0]; a_, b_, c_ = v[i], v[(i + 1) % 3], v[(i + 2) % 3]; newT += [[a_, m[i], c_], [m[i], b_, c_]]
            elif n == 2:
                i = [k for k in range(3) if m[k] is None][0]                                  # the unmarked edge is v[i]-v[i+1]; rotate so it is the first
                a_, b_, c_ = v[i], v[(i + 1) % 3], v[(i + 2) % 3]; m_bc, m_ca = m[(i + 1) % 3], m[(i + 2) % 3]
                newT += [[a_, b_, m_bc], [a_, m_bc, m_ca], [m_ca, m_bc, c_]] if np.linalg.norm(X[a_] - X[m_bc]) < np.linalg.norm(X[b_] - X[m_ca]) else [[a_, b_, m_ca], [b_, m_bc, m_ca], [m_ca, m_bc, c_]]
            else: newT += [[v[0], m[0], m[2]], [m[0], v[1], m[1]], [m[2], m[1], v[2]], [m[0], m[1], m[2]]]
        T = np.array(newT, int)
    return X, T, UV, COL, ratio


def pose_refined(LP, inp, name, kw, thr=1.8):
    """make_pose + mesh rings where the pose stretches the mesh. returns Y, kl, Pn, info, mesh dict(X, T, UV, COL) (the mesh to write; X/T are the (refined) source vertices used for normals/welding)"""
    sh = inp["shell"]; UV = np.array(sh.uvs); COL = np.array(sh.colors) if sh.colors else None
    inp = dict(inp); inp.pop("Xr", None); inp.pop("Tr", None); X, T = inp["X"], inp["T"]
    Y, kl, Pn, info = LP.make_pose(inp, name, **kw); E = _edges(T); L = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1)
    if L.max() > thr * 1.15:
        X, T, UV, COL, _ = refine_for_pose(X, T, UV, COL, Y, thr); inp["Xr"], inp["Tr"] = X, T
        Y, kl, Pn, info = LP.make_pose(inp, name, **kw)
    inp_out = inp
    sidev_kv = inp["_last_map"]; UV_old = UV
    if NEW_UV:                                                     # the even-density layout (lekku_uv): the cap / strip ring is split (duplicates appended)
        import lekku_uv as LU
        key = id(inp["X"])
        if key not in _LAYOUTS: _LAYOUTS[key] = LU.Layout(inp)
        sidev, kv = sidev_kv; T, src, UV = LU.build(_LAYOUTS[key], X, T, UV_old, kv, sidev, Pn, Y=Y)
        Y = Y[src]; X = X[src]; COL = None if COL is None else COL[src]; sidev_kv = (sidev[src], kv[src]); UV_old = UV_old[src]
    return Y, kl, Pn, info, dict(X=X, T=T, UV=UV, UV_OLD=UV_old, COL=COL, sidev_kv=sidev_kv, inp=inp_out)


NEW_UV = True                        # False = the original layout (one 'V' island), for comparisons
_LAYOUTS = {}
