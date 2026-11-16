"""
lekku_markings - the MARKINGS layout of the lekku overlay layers (2026-11-12 prototype).

The skin layout (lekku_uv v9) shares texels between the two lekku (mirror pairs) and folds the tips back over the strip past A_REP, so a marking painted into it would
show on both lekku and repeat near the tips. The overlay layers get their own UVs instead, recovered per vertex from the v9 UVs:

  texture   1024 x 4096 (W x H), TRUE SIZE: one scale (K texels per game unit, the same along and around) for every style - no style is stretched to fit the
            picture (2026-11-12, the user: stretching makes painting annoying). The left half is the character's LEFT lekku (side -1, x < 0), the right half the
            right one, the scalp cap is a band across the top (left = left, the lekku roots at its lower edge): the picture reads like the lekku seen from behind.
  along     v = top of the lekku area + K * (posed arc - A_START): every style starts at the same row; longer styles use more of the picture
  around    u = centre of the half + K * (phi - 0.5) * W_REF(arc): every row has ONE width for every style and both sexes (W_REF = the female envelope,
            lekku_uv.W_ENV), so the tube's seam always lands on the outline's edges and a band painted across a row wraps without a step on every style (in game
            11-12: per-style widths put the seam at different columns -> wavy stripes broke). Thinner styles are squeezed a little around (strongest at the tips
            of the short styles), the thicker male lekku stretched (~1.4x at the root).
            phi is the v8 'around' coordinate (side -1 reads it mirrored): one picture painted the same in both halves gives mirror-symmetric markings
  cap       the scalp cap's flat coordinates (lekku_uv.cap_flat, game units) at the same scale, centred in the top band
  tips      markings tied to the tips need a picture per length class (optional variants picked by the in-game script)

Both sexes use the same picture: the male mesh is mapped through the male v9 plan into the same frame.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lekku_uv as LU
import twilek_face_tool as F

TEX_W, TEX_H = 1024, 4096
K = 29.0                            # texels per game unit (both directions): cap (~19 units) + the longest lekku (A_END - A_START = 119) fill the 4096 rows
GAP = 6.0                           # texels between the cap band and the lekku area
CAP_BOX = (-0.6, -0.6, 25.45, 18.35)  # flat cap coordinates of the female plan's cap pieces (the male's are within 1.2 units): one frame for both sexes
CAP_ROWS = (CAP_BOX[3] - CAP_BOX[1]) * K
LEKKU_TOP = 4 + CAP_ROWS + GAP      # first row of the lekku area (A_START)
CAP_BOTTOM = 4 + CAP_ROWS           # the scalp band's lower edge (rows)


C_MAX = (TEX_W / 2 - 48) / K         # the widest circumference a half holds (~16 units; female lekku <= 14.8, male roots ~20: squeezed). The margin keeps the triangles that straddle the hidden seam inside the half (11-13: they spilled into the other half / off the picture)


OFFSET = 0.03                        # game units the layer sits above the lekku surface (along the normals): identical depths flickered on static Back Long (in game 11-12)


def W_REF(a):
    """the width (units around) of the picture's row at posed arc a: the female envelope (the widest female style there)"""
    return LU.W(np.asarray(a, float), "female")


def circumference(X, arc, phi, sel, step=1.0, sigma=1.5):
    """circumference of one lekku of a style along its posed arc: 2 pi x the mean distance of the vertices of each arc slice from the slice's centre, smoothed.
    -> function arc -> circumference"""
    X = np.asarray(X, float); a = arc[sel]; x = X[sel]
    grid = np.arange(np.floor(a.min()), np.ceil(a.max()) + step, step); c = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        q = np.abs(a - g) < 0.75 * step
        if q.sum() >= 6: c[i] = 2 * np.pi * np.linalg.norm(x[q] - x[q].mean(0), axis=1).mean()
    ok = ~np.isnan(c); c = np.interp(grid, grid[ok], c[ok])
    k = np.exp(-0.5 * (np.arange(-4, 5) / sigma) ** 2); k /= k.sum(); cs = np.convolve(np.pad(c, 4, mode="edge"), k, mode="valid")
    cs[-1] = min(cs[-1], c[-1])                                                              # the tip closes
    return lambda q: np.minimum(np.interp(q, grid, cs), C_MAX)


def _piece_rect(p):
    w, h = (p["h"], p["w"]) if p["rot"] in (1, 3) else (p["w"], p["h"])
    return p["ox"], p["oy"], p["ox"] + w, p["oy"] + h


def _signed_areas(UV, T):
    e1, e2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]; return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


GEO_K = 0.88                        # distance along the mesh from the cap per unit of posed arc (measured on BackLong: t 70-80 -> 53)


def scalp_distance(X, T, seed):
    """shortest distance along the mesh edges (copies at one position welded) from the seed vertices"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    X = np.asarray(X, float); _, g = np.unique(np.round(X, 4), axis=0, return_inverse=True); g = g.ravel(); ng = g.max() + 1
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); w = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    G = coo_matrix((w, (g[E[:, 0]], g[E[:, 1]])), shape=(ng, ng)).tocsr(); G = G.maximum(G.T)
    src = np.unique(g[np.asarray(seed, bool)])
    if not len(src): return np.zeros(len(X))
    return dijkstra(G, directed=False, indices=src, min_only=True)[g]


def _side_by_root(X, T, kind, side, t, sgn):
    """a lekku keeps the side of the root it grows from along its WHOLE length (user 2026-11-12): crossing styles (Neck Tie, mirrored frontal / neck wraps)
    carry a lekku to the other side of the body, and an x-sign rule swapped the markings there. Each lekku = one connected tube of strip vertices (welded by
    position across the skin layout's UV seams; the scalp cap, which joins the two, left out). Its side: the majority of its own (v9 segment 0) pieces, else
    the x sign at its root (the lowest skin arc)."""
    strip = np.where(kind == 0)[0]
    if len(strip) == 0: return side
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, wid = np.unique(np.round(X[strip] / 1e-4).astype(np.int64), axis=0, return_inverse=True); wid = wid.ravel()
    loc = np.full(len(X), -1); loc[strip] = wid; nw = wid.max() + 1
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = loc[E]; E = E[(E >= 0).all(1)]
    nc, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nw, nw)), directed=False)
    vc = comp[wid]; out = side.copy(); xs = np.sign(X[strip, 0]); xs[xs == 0] = 1
    inv = {g: s for s, g in sgn.items()}
    for c in range(nc):
        m = vc == c; vs = strip[m]
        tv = t[vs]; root = tv <= tv.min() + 3.0; r = xs[m][root]
        if abs(r.sum()) < 0.8 * len(r): continue                         # both roots in one piece (tubes joined below the cap): keep the x-sign sides
        g = int(np.sign(r.sum())); out[vs] = inv.get(g, g)
    return out


def params(X, T, UV, sex):
    """per vertex of a lekku shell (v9 UVs) -> dict(kind 0 strip / 1 cap / -1 unknown, side +-1, arc (posed), phi, flat (cap, 2)).
    UVs that fall outside every piece (a few on the old LynMe meshes) are -1 and get the nearest valid vertex's values later."""
    X = np.asarray(X, float); T = np.asarray(T, int); UV = np.asarray(UV, float); n = len(X)
    P = LU.plan(sex); D = P["D"]; S = P.get("size", LU.SIZE); px = UV * S
    kind = np.full(n, -1); side = np.zeros(n, int); t = np.zeros(n); phi = np.zeros(n); flat = np.zeros((n, 2)); cand = np.full(n, -1)
    for k, p in enumerate(P["pieces"]):                                                     # the piece rectangle each vertex's skin UV falls in
        x0, y0, x1, y1 = _piece_rect(p); m = (px[:, 0] >= x0 - 2) & (px[:, 0] <= x1 + 2) & (px[:, 1] >= y0 - 2) & (px[:, 1] <= y1 + 2) & (cand < 0)
        cand[m] = k
    # ONE piece per skin-UV island (connected triangles; the skin layout splits its islands): the majority of its vertices. A few vertices of an island lie just
    # outside its rectangle or inside a neighbour's (cap slabs overlap in 3D) - read in the wrong frame they made long slivers across the picture.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]); _, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    piece = np.full(n, -1); ok = cand >= 0
    if ok.any():
        cnt = coo_matrix((np.ones(ok.sum()), (comp[ok], cand[ok])), shape=(comp.max() + 1, len(P["pieces"]))).toarray()
        best = np.where(cnt.sum(1) > 0, cnt.argmax(1), -1); piece = best[comp]
    for k, p in enumerate(P["pieces"]):
        m = piece == k
        if not m.any(): continue
        lx, ly = LU.from_tex(p, px[m, 0], px[m, 1])
        if p["kind"] == "strip":
            tt = ly / D + p["a0"] - LU.CUT_MARGIN; kind[m] = 0; t[m] = tt
            phi[m] = 0.5 + (lx - p["w"] / 2) / (LU.Wrow(tt, sex) * D)
            if p.get("lekku"): side[m] = p["lekku"]
        else:
            kind[m] = 1; flat[m, 0] = lx / p["s"] + p["bbox"][0]; flat[m, 1] = ly / p["s"] + p["bbox"][1]
    # side of the shared strips: the x sign that the lekku's own (v9 seg 0) pieces have
    own = (kind == 0) & (side != 0)
    sgn = {s: np.sign(np.median(X[own & (side == s), 0])) for s in (1, -1) if (own & (side == s)).any()}
    xs = np.sign(X[:, 0]); xs[xs == 0] = 1
    shared = (kind == 0) & (side == 0)
    if shared.any():                                                                         # one side per island: the majority x sign of its vertices
        xsum = np.bincount(comp[shared], xs[shared].astype(float), minlength=comp.max() + 1); g_ = np.where(xsum[comp] >= 0, 1, -1)
        for s, g in sgn.items(): side[shared & (g_ == g)] = s
    side[(kind == 0) & (side == 0)] = 1
    side = _side_by_root(X, T, kind, side, t, sgn)
    # mirrored stretch (posed arc past A_REP, texture arc t = 2 A_REP - a): told apart by the distance from the scalp cap ALONG the mesh, which grows with the posed
    # arc (~0.88 x (a - S_SPLIT)); the UV handedness is not reliable (the flip fixer leaves stray flipped triangles)
    dist = scalp_distance(X, T, kind == 1)
    f = lambda a: GEO_K * (a - LU.S_SPLIT)
    vote = (kind == 0) & (np.abs(dist - f(2 * LU.A_REP - t)) < np.abs(dist - f(t)))
    # decided per UV island (the skin layout splits its islands at the fold, so a whole island is either mirrored or not): majority of its vertices
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]); _, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    frac = np.bincount(comp, vote.astype(float)) / np.maximum(np.bincount(comp), 1)
    mir = (kind == 0) & (frac[comp] > 0.5)
    arc = np.where(mir & (kind == 0), 2 * LU.A_REP - t, t)
    return dict(kind=kind, side=side, arc=arc, phi=np.clip(phi, 0, 1), flat=flat, mirrored=mir, piece=piece)


STRAIGHT_FROM, STRAIGHT_FULL = 10.0, 13.0    # posed arc where the straight rows blend in (the root flare keeps the skin layout's arc)


def axis_point(x, nrm):
    """the tube's axis point seen from one slice of surface vertices (positions x, outward normals nrm): each vertex steps inwards by the slice's radius.
    Stays on the axis when the slice is skewed (a slice centroid drifts: coils, 2026-11-12)"""
    c0 = x.mean(0)
    if nrm is None: return c0
    rho = np.median(np.linalg.norm(x - c0, axis=1)); return (x - rho * nrm).mean(0)


def vertex_normals(X, T):
    X = np.asarray(X, float); T = np.asarray(T, int); n = np.zeros_like(X); f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for k in range(3): np.add.at(n, T[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def straight_arc(X, arc, sel, window=8.0, nrm=None):
    """the 'along' coordinate of one lekku as straight rings: the vertex's closest point on the lekku's centre line (slice centroids, smoothed, extended past the tip),
    measured along that line. The skin layout's harmonic arc bends up to ~1.5 units around the tube (a grid row hooked on the inner side, in game 2026-11-12).
    Blends from the skin layout's arc at the root flare (STRAIGHT_FROM .. STRAIGHT_FULL), where the lekku is not a tube. -> new arc of the sel vertices"""
    X = np.asarray(X, float); a = arc[sel]; x = X[sel]; nv = None if nrm is None else np.asarray(nrm, float)[sel]
    grid = np.arange(np.floor(a.min()), np.ceil(a.max()) + 1.0, 1.0); c = np.full((len(grid), 3), np.nan)
    for i, g in enumerate(grid):
        q = np.abs(a - g) < 0.75
        if q.sum() >= 6: c[i] = axis_point(x[q], None if nv is None else nv[q])
    ok = ~np.isnan(c[:, 0]); c = np.stack([np.interp(grid, grid[ok], c[ok, k]) for k in range(3)], 1)
    kk = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2); kk /= kk.sum()
    c = np.stack([np.convolve(np.pad(c[:, k], 3, mode="edge"), kk, mode="valid") for k in range(3)], 1)
    tail = c[-1] - c[-3]; tail /= max(np.linalg.norm(tail), 1e-9); c = np.vstack([c, c[-1] + 4.0 * tail])           # past the tip: the cap's vertices keep growing
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; gx = np.r_[grid, grid[-1] + 4.0]
    p0, p1 = c[:-1], c[1:]; d = p1 - p0; dd = np.maximum((d * d).sum(1), 1e-12)
    best = np.full(len(x), np.inf); proj = a.copy()
    for j in range(len(d)):                                                                           # closest point on the line, only segments near the old arc
        near = np.abs(a - gx[j]) < window
        if not near.any(): continue
        tt = np.clip(((x[near] - p0[j]) @ d[j]) / dd[j], 0, 1); q = p0[j] + tt[:, None] * d[j]
        dist = np.linalg.norm(x[near] - q, axis=1); idx = np.where(near)[0]; b = dist < best[idx]
        best[idx[b]] = dist[b]; proj[idx[b]] = L[j] + tt[b] * (L[j + 1] - L[j])
    ref = np.abs(a - STRAIGHT_FULL) < 1.0                                                             # same scale origin as the skin arc at the blend's end
    proj += (np.median(a[ref] - proj[ref]) if ref.any() else grid[0])
    w = np.clip((a - STRAIGHT_FROM) / (STRAIGHT_FULL - STRAIGHT_FROM), 0, 1); w = w * w * (3 - 2 * w)
    # tight bends (neck wraps): the closest point on the line is ambiguous on the inside of a bend whose radius is near the tube's -> folds (p90 stretch 3-6x on
    # NeckWrapBack, 2026-11-12). There the skin layout's smooth arc is kept: weight by the line's bend radius (skin arc below BEND_R0, straight above BEND_R1)
    tg = np.gradient(c[:-1], axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    kappa = np.linalg.norm(np.gradient(tg, axis=0), axis=1)                                          # per unit of arc (grid step 1)
    radius = 1.0 / np.maximum(kappa, 1e-6); wb = np.clip((radius - BEND_R0) / (BEND_R1 - BEND_R0), 0, 1)
    kk2 = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2); kk2 /= kk2.sum(); wb = np.convolve(np.pad(wb, 4, mode="edge"), kk2, mode="valid")
    w = w * np.interp(a, grid, wb)
    return (1 - w) * a + w * proj


STRAIGHT_ITERS = 4
BEND_R0, BEND_R1 = 0.0, 1e-3          # centre-line bend radius (units) below which the skin layout's arc is kept / above which the straight rows apply


BODY_AXIS = (0.0, -1.0)              # x, y of the vertical line through the neck / spine (head centre y ~ 1.5, the neck a little behind): a lekku's HIDDEN side faces it


def centreline(X, arc, sel, step=1.0, nrm=None):
    """the centre line of one lekku: slice centroids by arc, smoothed. -> (grid of arcs, points (n, 3), unit tangents (n, 3))"""
    X = np.asarray(X, float); a = arc[sel]; x = X[sel]; nv = None if nrm is None else np.asarray(nrm, float)[sel]
    grid = np.arange(np.floor(a.min()), np.ceil(a.max()) + step, step); c = np.full((len(grid), 3), np.nan)
    for i, g in enumerate(grid):
        q = np.abs(a - g) < 0.75 * step
        if q.sum() >= 4: c[i] = axis_point(x[q], None if nv is None else nv[q])
    ok = ~np.isnan(c[:, 0]); c = np.stack([np.interp(grid, grid[ok], c[ok, k]) for k in range(3)], 1)
    kk = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2); kk /= kk.sum()
    c = np.stack([np.convolve(np.pad(c[:, k], 4, mode="edge"), kk, mode="valid") for k in range(3)], 1)
    t = np.gradient(c, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return grid, c, t


def around(X, arc, sel, nrm=None, line=None):
    """the 'around' coordinate of one lekku, 0..1, measured as the angle about its centre line from its HIDDEN side (the side facing BODY_AXIS: towards the
    back / chest / neck), which is where the tube's seam goes. Geometric, so a coiled lekku (neck wraps) does not twist the pattern. 0.5 = the outward side."""
    X = np.asarray(X, float); grid, c, t = line if line is not None else centreline(X, arc, sel, nrm=nrm); a = arc[sel]; x = X[sel]
    C = np.stack([np.interp(a, grid, c[:, k]) for k in range(3)], 1); Tn = np.stack([np.interp(a, grid, t[:, k]) for k in range(3)], 1)
    Tn /= np.maximum(np.linalg.norm(Tn, axis=1, keepdims=True), 1e-9)
    r = np.stack([BODY_AXIS[0] - C[:, 0], BODY_AXIS[1] - C[:, 1], np.zeros(len(C))], 1)              # towards the body axis, horizontally
    r -= (r * Tn).sum(1, keepdims=True) * Tn; r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
    B = np.cross(Tn, r); d = x - C; d -= (d * Tn).sum(1, keepdims=True) * Tn
    th = np.arctan2((d * B).sum(1), (d * r).sum(1))                                                   # 0 = hidden side, +-pi = outward
    return np.mod(th, 2 * np.pi) / (2 * np.pi)


A_CUT = 15.0                         # posed arc of the scalp / lekku junction: ONE ring (measured along each lekku's centre line). The skin layout's own cap / strip border
                                     # (its S_SPLIT ring: whole triangles of the unposed source) is jagged by +-2 units: a pattern edge there came out toothed (in game 11-12)
ROOT_REACH = 6.0                     # scalp-cap vertices within this distance of a lekku's centre line are measured along it (the junction may run through the cap)


def project_on_line(grid, c, Xq):
    """closest point of points Xq on the centre line (points c at arcs grid): -> (arc, distance)"""
    p0, d = c[:-1], c[1:] - c[:-1]; dd = np.maximum((d * d).sum(1), 1e-12)
    best = np.full(len(Xq), np.inf); arc = np.full(len(Xq), grid[0], float)
    for j in range(len(d)):
        t = np.clip(((Xq - p0[j]) @ d[j]) / dd[j], 0, 1); dist = np.linalg.norm(Xq - (p0[j] + t[:, None] * d[j]), axis=1); b = dist < best
        best[b] = dist[b]; arc[b] = grid[j] + t[b] * (grid[j + 1] - grid[j])
    return arc, best


ARC_DEV = 1.5                                                        # units the centre-line arc may differ from the surface distance from the seam
TOP_BLEND = (16.0, 24.0)                                             # posed arc where the skin layout's arc hands over to the centre-line arc (root folds, 11-12)
def _monotone_fit(g, a):
    """the surface distance g rescaled by ONE factor per lekku to the centre-line lengths a (seam and tip fixed: a straight line through the 2nd and 98th
    percentiles): its order is kept and no stretch of it collapses (a running maximum flattened whole rows in coils, 11-12)"""
    g = np.asarray(g, float); a = np.asarray(a, float)
    g0, g1 = np.percentile(g, [2, 98]); a0, a1 = np.percentile(a, [2, 98])
    if g1 - g0 < 1e-6: return a
    return a0 + (g - g0) * max((a1 - a0) / (g1 - g0), 0.3)


def _geo_arc(X, T, kind, m, arc):
    """the posed arc of a lekku's vertices near its root, as the distance ALONG THE SURFACE from the scalp seam (the strip's top edge, where it is welded to
    the scalp) plus the seam's own arc, blended into the centre-line arc over TOP_BLEND. The centre-line projection folds where the tube bends into the
    scalp (11-12: ~70 folded triangles per lekku at arc 12-14, more on the male); a surface distance grows monotonically away from the seam."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    idx = np.where(m)[0]
    if not (kind == 1).any() or len(idx) < 10: return arc[m]
    seam = cKDTree(X[kind == 1]).query(X[idx])[0] < 1e-4
    if seam.sum() < 3: return arc[m]
    wid = _weld(X[idx]); nw = wid.max() + 1                                          # welded: the skin layout splits the strip into UV islands
    loc = np.full(len(X), -1); loc[idx] = wid
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = loc[E]; E = E[(E >= 0).all(1) & (E[:, 0] != E[:, 1])]
    Pw = np.zeros((nw, 3)); Pw[wid] = X[idx]
    w = np.linalg.norm(Pw[E[:, 0]] - Pw[E[:, 1]], axis=1) * 1.087                       # head units, like the posed arc
    G = coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nw, nw)).tocsr()
    d = dijkstra(G, indices=np.unique(wid[seam]), min_only=True)[wid]
    a0 = np.median(arc[idx][seam])
    return np.where(np.isfinite(d), a0 + d, arc[idx])


ARC_MODES = ("straight", "clamp", "geo")                            # tried per style, the cleanest kept (ties: the straighter rows)
def marking_uv(X, T, UV, sex):
    """the markings UVs of one lekku shell (see _marking_uv): the along-the-lekku coordinate is measured three ways - the centre line (straight rows), the
    centre line kept within ARC_DEV of the surface distance, the surface distance from the scalp seam alone (never folds) - and the layout with the fewest
    folded / squashed / far-shared triangles in its strips is kept (user 2026-11-12: a small brush must work on every part of the lekku)."""
    import hashlib, copy, pickle
    key = hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(x, np.float64)).tobytes() for x in (X, T, UV)) + sex.encode() + LAYOUT_VERSION.encode()).hexdigest()
    if key in _UV_CACHE: return copy.deepcopy(_UV_CACHE[key])                     # items repeat their style's lekku: laid out once
    disk = os.path.join(CACHE_DIR, key + ".pkl") if CACHE_DIR else None
    if disk and os.path.exists(disk):
        try: res = pickle.load(open(disk, "rb")); _UV_CACHE[key] = res; return copy.deepcopy(res)
        except Exception: pass
    best = None
    for i, mode in enumerate(ARC_MODES):
        res = _marking_uv(X, T, UV, sex, mode)
        sc = _strip_score(X, res)
        if best is None or sc < best[0]: best = (sc, res, mode)
        if sc == 0: break
    res = best[1]; res[1]["arc_mode"] = best[2]; res[1]["bad"] = best[0]
    if len(_UV_CACHE) > 64: _UV_CACHE.clear()
    _UV_CACHE[key] = copy.deepcopy(res)
    if disk:
        try: os.makedirs(CACHE_DIR, exist_ok=True); pickle.dump(res, open(disk, "wb"))
        except OSError: pass
    return res
_UV_CACHE = {}
LAYOUT_VERSION = "v2.2"                                              # change it when the layout code changes: cached layouts are keyed with it
CACHE_DIR = None                                                     # a folder for laid-out styles (the Skin Studio: work/markings_cache): a style is laid out once


def _strip_score(X, res):
    uv, pr, (src, T2) = res; px = uv * np.array([TEX_W, TEX_H]); P = np.asarray(X, float)[src]; tch = pr["chart"][T2[:, 0]]; total = 0
    for c_ in (-1, 1):
        tm = tch == c_
        if not tm.any(): continue
        Tm = T2[tm]; e = P[Tm]; a3 = 0.5 * np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1)
        total += _layout_bad(P, Tm, px, K * 1.087, a3 > 1e-4, a3, P[Tm].mean(1))[0]
    return total


def _marking_uv(X, T, UV, sex, mode="clamp"):
    """the markings UVs of one lekku shell. -> (uv, params, (src, T2)): the layer mesh is CUT (vertices duplicated) along the seam on each lekku's hidden side and
    along the scalp / lekku junction ring (A_CUT), so its vertices are the shell's vertices src (some twice or more) with triangles T2.
    Charts: 0 = the scalp cap band, -1 / +1 = the left / right lekku strip."""
    pr = params(X, T, UV, sex); kind, side, arc, flat = pr["kind"], pr["side"], pr["arc"], pr["flat"]
    X = np.asarray(X, float); T = np.asarray(T, int); n = len(kind); arc = arc.copy(); phi = np.zeros(n); width = np.zeros(n)
    vside = np.zeros(n, int); NV = vertex_normals(X, T); CX = {-1: TEX_W * 0.25, 1: TEX_W * 0.75}
    for s in (-1, 1):                                                     # left half = side -1 = the character's LEFT lekku (x < 0; seen from behind it is on the left)
        m = (kind == 0) & (side == s)
        if not m.any(): continue
        g = _geo_arc(X, T, kind, m, arc); arc[m] = g                          # the start: distance along the surface from the scalp seam (follows every coil, 11-12)
        for _it in range(STRAIGHT_ITERS): arc[m] = straight_arc(X, arc, m, nrm=NV)   # the centre line (searched near the current arc only): straight rows
        arc_geo = _monotone_fit(g, arc[m])                                    # the surface distance (its order: never folds) rescaled to the centre-line lengths
        if mode == "geo": arc[m] = arc_geo                                    # (edge paths zig-zag: raw it ran ~40 % long on the wraps, past the picture's end)
        elif mode == "clamp": arc[m] = arc_geo + np.clip(arc[m] - arc_geo, -ARC_DEV, ARC_DEV)   # straight rows by a little: a bend sharper than the tube is thick folds them
        line = centreline(X, arc, m, nrm=NV)
        root = m & (arc <= arc[m].min() + 3.0)                                # the root decides (a crossing lekku spends most of its length on the other side)
        sel = m; vside[sel] = s
        ph = around(X, arc, sel, nrm=NV, line=line)
        phi[sel] = ph if s == 1 else 1.0 - ph                               # the two lekku run mirrored: the picture reads the right way round on both, seen from outside
        a = np.clip(arc[sel], LU.A_START, LU.A_END); width[sel] = circumference(X, arc, phi, m)(a)     # TRUE SIZE around: this style's own circumference (the seam is hidden)
    # charts per triangle (v2, 11-12): the scalp island of the skin layout = the scalp chart (its own fold-free map); every other triangle = its lekku's
    # strip, from the strip's real top edge (posed arc ~13). v1 drew strip triangles below a junction ring into the scalp chart: folds, texels used twice.
    scalp_t = (kind[T] == 1).all(1); vs = vside[T][:, 0]
    chart = np.where(scalp_t, 0, np.where(vs == 0, 1, vs)); tp = phi[T]; wrap = (chart != 0) & ((tp.max(1) - tp.min(1)) > 0.5)
    cpx = np.zeros((len(T), 3, 2))
    if scalp_t.any(): cpx[scalp_t] = scalp_tri_px(X[T[scalp_t]], sex)
    key = {}; src = []; ch = []; ph2 = []; spx = []; T2 = np.zeros_like(T)
    for ti in range(len(T)):
        c_ = chart[ti]
        for k in range(3):
            v = int(T[ti, k])
            if c_ == 0: q_ = tuple(np.round(cpx[ti, k], 2)); kk = (v, 0, q_)
            else: w = bool(wrap[ti] and phi[v] < 0.5); kk = (v, c_, w)
            if kk not in key:
                key[kk] = len(src); src.append(v); ch.append(c_)
                ph2.append(0.0 if c_ == 0 else phi[v] + (1.0 if kk[2] else 0.0)); spx.append(cpx[ti, k] if c_ == 0 else (0.0, 0.0))
            T2[ti, k] = key[kk]
    src = np.asarray(src); ch = np.asarray(ch); ph2 = np.asarray(ph2); spx = np.asarray(spx, float); px = np.zeros((len(src), 2))
    lek = ch != 0
    a = np.clip(arc[src[lek]], LU.A_START, LU.A_END)
    px[lek, 0] = np.where(ch[lek] < 0, CX[-1], CX[1]) + K * (ph2[lek] - 0.5) * width[src[lek]]; px[lek, 1] = LEKKU_TOP + K * (a - LU.A_START)
    px[~lek] = spx[~lek]
    tch = ch[T2[:, 0]]
    for c_ in (-1, 1):                                                       # where a strip still folds (coils, the root bend): re-flatten that patch locally
        tm = tch == c_
        if not tm.any(): continue
        vv = np.unique(T2[tm]); li = np.full(len(src), -1); li[vv] = np.arange(len(vv))
        px[vv] = repair_chart(X[src[vv]], li[T2[tm]], px[vv], K * 1.087)
    out = px / np.array([TEX_W, TEX_H], float)
    bad = kind[src] < 0
    if bad.any():
        from scipy.spatial import cKDTree
        good = np.where(~bad)[0]; _, j = cKDTree(X[src][good]).query(X[src][bad]); out[bad] = out[good[j]]
    pr["arc"] = arc; pr["phi"] = phi; pr["chart"] = ch
    # UV v is in 'texture rows from the top' (DirectX / NIF convention): v = 0 is the top row of the picture
    return out, pr, (src, T2)


# ------------------------------------------------------------------------------------------------------------------------------- overlay meshes
LAYERS = 3
ITEM_SHAPES = ["TwilekMarking%d" % (i + 1) for i in range(LAYERS)]   # the layer shapes added to an item NIF (drawn in this order: layer 3 on top). Separate layer armatures
                                                                    # were tried (11-12): the game draws one armature per slot - they never showed
BLANK = r"textures\Twilek\Markings\Blank.dds"                       # the layers' default texture (fully transparent: an unset layer shows nothing)
LAYER_N = {"female": r"textures\Twilek\Markings\FemaleLayer_n.dds", "male": r"textures\Twilek\Markings\MaleLayer_n.dds"}
# the layers' normal maps: the lekku normal map (creases, folds, its specular mask in the alpha) BAKED into the markings layout (bake_layer_normal). Without a
# normal map the layer got the full specular strength (3.0): ~30x shinier than the lekku under it, and no creases (in game 11-12).
LAYER_SPEC_MASK = 8                                                  # the lekku's specular mask (alpha of FemaleLekku_n / MaleLekku_n, nearly everywhere)
# (11-13 v1 baked the wrinkle rings into this map too: every marking showed creases the smooth lekku under it lacks. Creases are a marking now, with
# their own relief map: lekku_creases, <pack>\_Normal)
ROOT_FLAT = (19.0, 25.0)                                             # posed arc: the layers' normal map is flat up to the first, full detail from the second
BROAD_SIGMA = 6.0                                                    # texels: tilts broader than this in the layers' normal map are bake faults
BROAD_TILT = (3.0, 6.0)                                              # (of 127.5) broad tilt where taking it out starts / is complete
TRI_TILT = (0.02, 0.05)                                              # a baked triangle's mean tilt (unit normal xy) where taking it out starts / is complete
BAKE_REF = {"female": r"Twilek\Styles\BackLong.nif", "male": r"Twilek\Male\MaleBackLong.nif"}   # the style the bake reads (true size: along the lekku every style matches)
# shader of a layer = RaceMenu's overlay template (meshes\actors\character\character assets\body_overlay.nif): skin tint (type 5; NiOverride key 7 sets its colour),
# alpha blended (NiAlphaProperty 4845, threshold 0), drawn on the lekku's own surface (same vertices). Changed: no model-space normals (no normal map here), no
# shadow casting (the lekku casts it), Own_Emit kept (glow = NiOverride keys 0 / 1).
LAYER_SF1 = 0x82601303 & ~0x1000 & ~0x200
LAYER_SF2 = 0x02008081
# SHADER 'skin' (RaceMenu overlays: soft light, b^2 + 2tb(1-b) -> mid grey patterns reach 25-75 % only) or 'hair' (hair tint: the colour MULTIPLIES -> white
# patterns give exactly the picked colour, black included; Community Shaders' Hair Specular may light it like hair). In game test 2026-11-12.
SHADER = "skin"
LAYER_ALPHA = (4845, 0)


def _copy_shape(dst, src, types, sh, nodemap, name, uvs=None, dynamic=False, layer=False, NODEID_NONE=0xFFFFFFFF, debug_tex=None, remap=None, sex=None, lift=None):
    """copy shape sh of NifFile src into dst (twilek_face_tool.rewrite_nif's logic); uvs replaces the UVs; layer=True gives it the overlay shader;
    remap = (src, T2): the copy's vertices are sh's vertices src (some twice: a cut seam) with triangles T2"""
    sv = np.arange(len(sh.verts)) if remap is None else np.asarray(remap[0]); tris = sh.tris if remap is None else [tuple(int(i) for i in t) for t in remap[1]]
    import ctypes
    props = type(sh.properties).from_buffer_copy(sh.properties)
    props.bufType = 30 if dynamic else 31
    props.shaderPropertyID = props.alphaPropertyID = props.skinInstanceID = props.collisionID = NODEID_NONE
    props.controllerID = NODEID_NONE; props.extraDataCount = 0
    bare = getattr(sh.shader, "blockname", None) != "BSLightingShaderProperty"                  # a physics collider: no shader of its own, must never draw
    verts = np.asarray(sh.verts, float)[sv]
    if layer and sh.normals:                                                                      # lifted off the lekku surface (no depth ties)
        nrm = np.asarray(sh.normals, float)[sv]; nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        verts = verts + (OFFSET if lift is None else np.asarray(lift, float)[sv][:, None]) * nrm      # lift: per vertex of sh (head_lift)
    new = dst.createShapeFromData(name, [tuple(map(float, v)) for v in verts], tris, [tuple(map(float, u)) for u in (uvs if uvs is not None else sh.uvs)],
                                  None if bare else ([tuple(map(float, x)) for x in np.asarray(sh.normals, float)[sv]] if sh.normals else None), props=props, parent=nodemap.get(sh.parent.id if sh.parent else src.root.id, dst.root))
    if bare:                                                                                     # as lekku_physics.write_physics_nif writes them: empty shader flags, no textures
        new.shader.properties.Shader_Flags_1 = 0; new.shader.properties.Shader_Flags_2 = 0; new.save_shader_attributes()
    else: new.properties.vertexDesc = sh.properties.vertexDesc
    cols = np.asarray(sh.colors, float)[sv] if sh.colors else (np.ones((len(sv), 4)) if layer and SHADER == "hair" else None)
    if cols is not None: new.set_colors([tuple(map(float, x)) for x in cols])                   # hair tint reads its mask from the vertex colours' green: white = full tint
    if bare: return _skin_copy(new, src, types, sh, sv)
    sp = sh.shader.properties; tex = dict(sh.shader.textures)
    if layer: tex = {"Diffuse": debug_tex or BLANK, "Normal": LAYER_N[sex or "female"]}
    for slot, path in tex.items():
        if slot in F.RAW_SLOT and path: new.set_texture(slot, path)
    newp = new.shader.properties
    keep = {k: getattr(newp, k) for k in ('nameID', 'controllerID', 'textureSetID', 'extraDataCount', 'bufSize', 'bufType')}
    ctypes.memmove(ctypes.addressof(newp), ctypes.addressof(sp), ctypes.sizeof(sp))
    for k, v in keep.items(): setattr(newp, k, v)
    newp.rootMaterialNameID = NODEID_NONE
    if layer:
        newp.Shader_Type = 0 if debug_tex else (6 if SHADER == "hair" else 5); newp.Shader_Flags_1 = LAYER_SF1; newp.Shader_Flags_2 = LAYER_SF2   # debug: plain shader (untinted)
        if SHADER == "hair": newp.Shader_Flags_2 |= 0x20                                    # Vertex_Colors: without it the hair tint is lerp(1, tint, 0) = white (in game 11-12)
        for i in range(4): newp.Emissive_Color[i] = 0.0
        newp.Emissive_Mult = 1.0; newp.Alpha = 1.0
        for i in range(3): newp.skinTintColor[i] = 1.0; newp.hairTintColor[i] = 1.0
    new.shader.name = sh.shader.name or ''; new.save_shader_attributes()
    if layer:
        new.has_alpha_property = True; nap = new.alpha_property.properties; nap.flags, nap.threshold = LAYER_ALPHA; new.save_alpha_property()
    elif sh.has_alpha_property:
        new.has_alpha_property = True; ap = sh.alpha_property.properties; nap = new.alpha_property.properties; nap.flags = ap.flags; nap.threshold = ap.threshold; new.save_alpha_property()
    return _skin_copy(new, src, types, sh, sv)



def _skin_copy(new, src, types, sh, sv=None):
    """skin of the copied shape = the source's (bones parents first, partitions, NiSkinInstance kept as such)"""
    if sh.has_skin_instance:
        new.skin(); new.transform = sh.transform; new.set_global_to_skin(sh.global_to_skin)
        for b in _parent_first(src, sh.bone_names):                                    # chained bones (physics) keep their parents, parents first
            bn = src.nodes.get(b); par = bn.parent.name if bn is not None and bn.parent is not None and bn.parent.name in sh.bone_names else None
            if par: new.add_bone(b, bn.transform, parent_name=par)
            else: new.add_bone(b, bn.transform if bn is not None else None)
        for b in sh.bone_names: new.set_skin_to_bone_xform(b, sh.get_shape_skin_to_bone(b))
        inv = {}
        for j, v in enumerate(sv if sv is not None else range(len(sh.verts))): inv.setdefault(int(v), []).append(j)
        for b, vw in sh.bone_weights.items(): new.setShapeWeights(b, [(j, w) for v, w in vw for j in inv.get(int(v), ())])
        if sh.partitions: new.set_partitions(sh.partitions, sh.partition_tris)
        if types[sh.properties.skinInstanceID] == 'NiSkinInstance': new.demote_skin_instance()
    else:
        new.transform = sh.transform
    new.flags = sh.flags
    return new


def _parent_first(src, names):
    names = list(names); S = set(names); out = []; seen = set()
    def visit(b):
        if b in seen: return
        nd = src.nodes.get(b); p = nd.parent.name if nd is not None and nd.parent is not None else None
        if p in S: visit(p)
        seen.add(b); out.append(b)
    for b in names: visit(b)
    return out


def _lekku_shape(nif):
    """the lekku shape of a style NIF: the one textured with a lekku diffuse (FemaleLekku / MaleLekku / LynMeLekku ...), the largest if several; None = no lekku
    (headpiece tops, colliders)"""
    c = [s for s in nif.shapes if "lekku" in (dict(s.shader.textures).get("Diffuse") or "").lower()]
    return max(c, key=lambda s: len(s.verts)) if c else None


def sex_of(path, shape):
    """the lekku layout (v9 plan) a mesh uses: male meshes live under Twilek/Male or use the male lekku texture / TwilekMaleHP"""
    p = path.replace("/", "\\").lower(); d = os.path.basename((dict(shape.shader.textures).get("Diffuse") or "").replace("\\", "/").lower())
    return "male" if ("\\male\\" in p or "malehp" in p or d.startswith("malelekku") or d.startswith("lekkumale")) else "female"   # (not 'malelekku' in d: FEMALElekku)


_HEADS = {}
def _head(sex, src_path):
    """(vertices, unit normals, KD tree) of the head the lekku sit on, in the head's own frame (lekku_snap.to_head): female = the mod's Twi'lekFHead.nif (next to
    the style meshes), male = the vanilla male head (the Skin Studio's copy read from the game, or Reference Assets). None when not found."""
    p = src_path.replace("/", "\\"); root = p[:p.lower().find("\\meshes\\")] if "\\meshes\\" in p.lower() else None
    tools = os.path.dirname(HERE)
    cands = ([os.path.join(root, "meshes", "Twilek", "Twi'lekFHead.nif")] if root else []) + [os.path.join(tools, "skin_studio", "data", "Twi'lekFHead.nif")] if sex == "female" else \
            [os.path.join(tools, "skin_studio", "work", "ref", "malehead.nif"), os.path.join(os.path.dirname(tools), "Reference Assets", "Vanilla Male", "malehead.nif")]
    f = next((c for c in cands if os.path.exists(c)), None)
    if f is None: return None
    if f not in _HEADS:
        from scipy.spatial import cKDTree
        NifFile, _ = F.load_pynifly(); sh = max(NifFile(f).shapes, key=lambda s: len(s.verts))
        H = np.asarray(sh.verts, float); HN = vertex_normals(H, np.asarray(sh.tris, int))          # from the triangles (the vanilla male head stores none)
        if (HN * (H - H.mean(0))).sum() < 0: HN = -HN                                               # outward
        _HEADS[f] = (H, HN, cKDTree(H))
    return _HEADS[f]


HEAD_NEAR = 2.0                                                      # head units: lekku vertices farther than this from every head vertex are lifted the full OFFSET
def head_lift(lk, sex, src_path):
    """per lekku vertex: how far its layer copy is lifted off the lekku. OFFSET, except where the lekku runs into / under the head: there the layer may only rise
    as high as the lekku itself is above the head (clamped to 0 .. OFFSET), so where the lekku hides under the head skin its layer hides too. A full OFFSET
    lifted the layer's buried border out through the head: a thin strip of marking over the face paint at the hairline (in game 11-12). None = no head found."""
    import lekku_snap as LS
    hd = _head(sex, src_path)
    if hd is None: return None
    H, HN, tree = hd; X = LS.to_head(np.asarray(lk.verts, float)); dist, idx = tree.query(X, k=8)
    d = np.median(((X[:, None, :] - H[idx]) * HN[idx]).sum(2), 1)               # height above the head surface (the planes of the 8 nearest head vertices)
    near = dist[:, 0] < HEAD_NEAR
    return np.where(near, np.clip(d / LS.SKIN_SCALE, 0.0, OFFSET), OFFSET)


STAMP = "TwilekMarkingsLayout"                                       # string extra data on the layer / item NIF root: the layout version it was built with
def _stamp(nif):
    from pyn.pynifly import NiStringExtraData
    NiStringExtraData.New(nif, STAMP, LAYOUT_VERSION, parent=nif.root)


def installed_layout(nif):
    """the layout version a built layer / item NIF carries (the Skin Studio reads such files instead of laying the style out again), or None"""
    try:
        for e in nif.root.extra_data():
            if getattr(e, "name", "") == STAMP: return getattr(e, "string_data", None)
    except Exception: return None
    return None


def write_layer_nif(src_path, dst_path, sex=None, debug_tex=None, twins=None):
    """the layer NIF of one style: ONLY the lekku shape, with the markings UVs, the overlay shader and lifted OFFSET off the surface, skinned like the lekku
    (bones with their parents; no physics XML link - the layer rides the lekku's simulated bones): a head part (BSDynamicTriShape 'LekkuMarking'; the style's
    3 layer head parts all use this file). debug_tex: a visible
    default texture (plain shader). -> dict(sex, verts, unknown = vertices outside every skin-layout piece) or None when the NIF has no lekku shape"""
    NifFile, NONE = F.load_pynifly()
    src = NifFile(src_path); types = F.block_types(src_path); lk = _lekku_shape(src)
    if lk is None: return None
    sex = sex or sex_of(src_path, lk)
    cand = (twins.get(sex, []) if isinstance(twins, dict) else twins) if twins is not None else twin_candidates(src_path, sex)   # a physics style shares its static twin's layout
    uv, pr, remap = marking_uv_twin(np.asarray(lk.verts, float), np.asarray(lk.tris, int), np.asarray(lk.uvs, float), sex, cand)
    dst = NifFile(); dst.initialize("SKYRIMSE", dst_path, root_type=src.root.blockname, root_name=src.rootName); dst.root.flags = src.root.flags
    _copy_shape(dst, src, types, lk, {src.root.id: dst.root}, "LekkuMarking", uvs=uv, dynamic=True, layer=True, NODEID_NONE=NONE, debug_tex=debug_tex, remap=remap, sex=sex,
                lift=head_lift(lk, sex, src_path))
    _stamp(dst)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True); dst.save()
    return dict(sex=sex, verts=len(uv), unknown=int((pr["kind"] < 0).sum()))


def write_item_nif(src_path, dst_path, sex=None, debug_tex=None, twins=None):
    """an item (armour) NIF with the layers: a copy of the item - every shape, the shapes' and the root's string extra data (BODYTRI, the HDT-SMP XML link) -
    plus ITEM_SHAPES, the lekku shape's layer copies (markings UVs, overlay shader, lifted OFFSET). Ships at the item's own path (the component overrides the
    base item). -> as write_layer_nif, or None (no lekku shape: nothing written)"""
    NifFile, NONE = F.load_pynifly()
    src = NifFile(src_path); types = F.block_types(src_path); lk = _lekku_shape(src)
    if lk is None: return None
    sex = sex or sex_of(src_path, lk)
    cand = (twins.get(sex, []) if isinstance(twins, dict) else twins) if twins is not None else twin_candidates(src_path, sex)   # a physics style shares its static twin's layout
    uv, pr, remap = marking_uv_twin(np.asarray(lk.verts, float), np.asarray(lk.tris, int), np.asarray(lk.uvs, float), sex, cand)
    dst = NifFile(); dst.initialize("SKYRIMSE", dst_path, root_type=src.root.blockname, root_name=src.rootName); dst.root.flags = src.root.flags
    bones = {b for s_ in src.shapes for b in s_.bone_names}; shape_ids = {s_.id for s_ in src.shapes}; nodemap = {src.root.id: dst.root}
    for nid in sorted(src.node_ids):
        nd = src.node_ids[nid]
        if nid in shape_ids or nid == src.root.id or nd.name in bones or not hasattr(nd, 'transform'): continue
        if types[nid] not in ('NiNode', 'BSFaceGenNiNode', 'BSFadeNode', 'BSOrderedNode', 'BSValueNode', 'NiBillboardNode'): continue
        nn = dst.add_node(nd.name, nd.transform, parent=nodemap.get(nd.parent.id if nd.parent else src.root.id, dst.root)); nn.flags = nd.flags; nodemap[nid] = nn
    from pyn.pynifly import NiStringExtraData
    for sh in src.shapes:
        new = _copy_shape(dst, src, types, sh, nodemap, sh.name, dynamic=False, NODEID_NONE=NONE)
        for e in sh.extra_data():
            if getattr(e, 'string_data', None) is not None: NiStringExtraData.New(dst, e.name, e.string_data, parent=new)
    lift = head_lift(lk, sex, src_path)
    for nm in ITEM_SHAPES: _copy_shape(dst, src, types, lk, nodemap, nm, uvs=uv, dynamic=False, layer=True, NODEID_NONE=NONE, debug_tex=debug_tex, remap=remap, sex=sex, lift=lift)
    _stamp(dst)
    for e in src.root.extra_data():
        if getattr(e, 'string_data', None) is not None: NiStringExtraData.New(dst, e.name, e.string_data, parent=dst.root)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True); dst.save()
    return dict(sex=sex, verts=len(uv), unknown=int((pr["kind"] < 0).sum()))


# ------------------------------------------------------------------------------------------------------------------------------- the layers' normal map
def _vertex_tangents(P, N, T, UV):
    """per-vertex tangent frames EXACTLY as nifly writes them into the NIF (BSTriShape::CalcTangentSpace; the game decodes the normal map in them):
    -> (U, V): U = the +u axis, V = the +v axis (image rows down). Per triangle the UV derivative directions are NORMALIZED (no area weight) and summed;
    a vertex whose sums are zero (all its triangles flat in UV: the scalp / lekku junction) gets nifly's fallback V = (n.y, n.z, n.x), U = n x V."""
    P = np.asarray(P, np.float64); N = np.asarray(N, np.float64); T = np.asarray(T, int); UV = np.asarray(UV, np.float64)
    e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    d1, d2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]
    r = np.where(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1] >= 0, 1.0, -1.0)[:, None]
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    unit = lambda v: v / np.where(np.linalg.norm(v, axis=1, keepdims=True) > 0, np.linalg.norm(v, axis=1, keepdims=True), 1.0)
    sdir, tdir = unit(sdir), unit(tdir)
    U = np.zeros_like(P); V = np.zeros_like(P)
    for k in range(3): np.add.at(U, T[:, k], sdir); np.add.at(V, T[:, k], tdir)
    zero = (np.abs(U).sum(1) < 1e-12) | (np.abs(V).sum(1) < 1e-12)
    U = unit(U); U = unit(U - N * (N * U).sum(1, keepdims=True))
    V = unit(V); V = V - N * (N * V).sum(1, keepdims=True); V = unit(V - U * (U * V).sum(1, keepdims=True))
    if zero.any():
        V[zero] = N[zero][:, [1, 2, 0]]; U[zero] = np.cross(N[zero], V[zero])
    return U, V


def bake_layer_normal(nif_path, normal_rgba, sex, size=(TEX_W, TEX_H), log=print):
    """the lekku's tangent-space normal map (RGBA uint8, its own skin layout; alpha = specular mask) re-drawn in the MARKINGS layout of one style -> RGBA uint8
    (H, W): every texel of the layer gets the lekku normal under it, turned from the lekku's tangent frame into the layer's. Texels outside the style are filled
    from the nearest baked texel (mipmaps), then flat. True size: along the lekku every style matches; around, a thinner / thicker style is off a little."""
    NifFile, _ = F.load_pynifly(); lk = _lekku_shape(NifFile(nif_path))
    X = np.asarray(lk.verts, float); T = np.asarray(lk.tris, int); UV = np.asarray(lk.uvs, float)
    N = np.asarray(lk.normals, float); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    uv, pr, (src, T2) = marking_uv(X, T, UV, sex)
    Ts, Bs = _vertex_tangents(X, N, T, UV)                                      # the lekku's frames (its own vertices and triangles)
    P2, N2 = X[src], N[src]; Tm, Bm = _vertex_tangents(P2, N2, T2, uv)          # the layer's frames (cut copy, markings UVs)
    Ts, Bs, US = Ts[src], Bs[src], UV[src]
    W, H = size; Hn, Wn = normal_rgba.shape[:2]; nm = normal_rgba.astype(np.float32)
    out = np.zeros((H, W, 4), np.float32); got = np.zeros((H, W), bool); px = uv * np.array([W, H], float)
    for tri in T2:
        a, b, c = px[tri]; x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(W - 1, np.ceil(max(a[0], b[0], c[0]))))
        y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(H - 1, np.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0: continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]; qx, qy = xx.ravel() + 0.5, yy.ravel() + 0.5
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12: continue
        w0 = ((b[1] - c[1]) * (qx - c[0]) + (c[0] - b[0]) * (qy - c[1])) / den; w1 = ((c[1] - a[1]) * (qx - c[0]) + (a[0] - c[0]) * (qy - c[1])) / den; w2 = 1 - w0 - w1
        ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not ins.any(): continue
        w = np.stack([w0[ins], w1[ins], w2[ins]], 1); i0, i1, i2 = tri
        lerp = lambda A: w[:, 0:1] * A[i0] + w[:, 1:2] * A[i1] + w[:, 2:3] * A[i2]
        su = lerp(US); n = lerp(N2); ts = lerp(Ts); bs = lerp(Bs); tm = lerp(Tm); bm = lerp(Bm)
        sx = np.clip(su[:, 0] * Wn - 0.5, 0, Wn - 1.001); sy = np.clip(su[:, 1] * Hn - 0.5, 0, Hn - 1.001)    # bilinear sample of the lekku normal map
        ix, iy = sx.astype(int), sy.astype(int); fx, fy = (sx - ix)[:, None], (sy - iy)[:, None]
        s = (nm[iy, ix] * (1 - fx) * (1 - fy) + nm[iy, ix + 1] * fx * (1 - fy) + nm[iy + 1, ix] * (1 - fx) * fy + nm[iy + 1, ix + 1] * fx * fy)
        t = s[:, :3] / 127.5 - 1.0
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        world = ts * t[:, 0:1] + bs * t[:, 1:2] + n * t[:, 2:3]
        world /= np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-12)
        loc = np.stack([(world * tm).sum(1), (world * bm).sum(1), (world * n).sum(1)], 1)
        loc /= np.maximum(np.linalg.norm(loc, axis=1, keepdims=True), 1e-12)
        mt = loc[:, :2].mean(0); g = float(np.clip((np.hypot(*mt) - TRI_TILT[0]) / (TRI_TILT[1] - TRI_TILT[0]), 0, 1))
        if g > 0:                                                                   # a whole triangle tilted one way: its frames broke (the junction), not skin
            loc[:, :2] -= g * mt; loc[:, 2] = np.sqrt(np.clip(1.0 - (loc[:, :2] ** 2).sum(1), 0.0, 1.0))
        ys, xs = yy.ravel()[ins], xx.ravel()[ins]
        out[ys, xs, :3] = (loc + 1.0) * 127.5; out[ys, xs, 3] = s[:, 3]; got[ys, xs] = True
    if got.any():                                                                  # outside the style: the nearest baked texel (no seams in the mipmaps), then flat
        from scipy.ndimage import distance_transform_edt
        d, (iy, ix) = distance_transform_edt(~got, return_indices=True); near = d <= 24
        out[near & ~got] = out[iy[near & ~got], ix[near & ~got]]; got |= near
    out[~got] = (128, 128, 255, LAYER_SPEC_MASK)
    # near the roots the lekku normal map has strong crease shading, and every style puts its root a little differently in this layout: baked from one style,
    # those creases sat beside the real ones on the others and looked painted into the marking (in game 11-13, PhysXLong) -> flat there; the lekku's own
    # creases still show through under a see-through marking
    rows = (np.arange(H) + 0.5) * (TEX_H / H); arc = LU.A_START + (rows - LEKKU_TOP) / K
    w = np.clip((arc - ROOT_FLAT[0]) / (ROOT_FLAT[1] - ROOT_FLAT[0]), 0, 1); w = (w * w * (3 - 2 * w))[:, None]
    lek = (rows > CAP_BOTTOM)[:, None]
    flat = np.array([128.0, 128.0, 255.0])
    out[..., :3] = np.where(lek[..., None], out[..., :3] * w[..., None] + flat * (1 - w[..., None]), out[..., :3])
    # broad tilts are bake faults, not skin: where the two layouts' tangent frames break (the jagged scalp / strip junction: whole triangles tilted ~18 deg)
    # and where the nearest-texel fill runs past the reference style's tip. In game they glinted as loose specks (user 11-13). The lekku normal map
    # itself has none (pores and fine relief only), so only the broad part is taken out, and only where it is strong
    from scipy.ndimage import gaussian_filter
    lo = np.stack([gaussian_filter(out[..., c] - 128.0, BROAD_SIGMA) for c in (0, 1)], -1); m = np.hypot(lo[..., 0], lo[..., 1])
    k = np.clip((gaussian_filter(m, BROAD_SIGMA) - BROAD_TILT[0]) / (BROAD_TILT[1] - BROAD_TILT[0]), 0, 1)[..., None]
    xy = out[..., :2] - 128.0 - k * lo; z = np.sqrt(np.clip(1.0 - (xy / 127.5) ** 2 @ np.ones((2, 1)), 0.0, 1.0)) * 127.5
    out[..., :2] = xy + 128.0; out[..., 2:3] = np.where(k > 0, z + 127.5, out[..., 2:3])
    log("  layer normal map (%s) baked from %s: %.0f %% of the picture" % (sex, os.path.basename(nif_path), 100.0 * got.mean()))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------------------------------------- the scalp chart (v2)
# The scalp (the skin layout's cap island: identical in nearly every style of a sex) is laid out ONCE per sex by a conformal flattening (LSCM) of the
# reference style's scalp - its slab cuts welded, so the scalp has no seams - scaled to true size, character's left = picture left, forehead up, in the
# band at the top of the picture. Every style maps its scalp vertices onto it by position (closest point on the reference scalp). No folds, no texel used
# twice: a small brush dab stays a small round dab (user 2026-11-12: one click painted streaks, a second spot, jagged teeth with the v1 cap mapping).
SCALP_FILE = os.path.join(LU.DATA, "markings_scalp_%s.json")


def bake_layer_map(nif_path, img, sex, size=(TEX_W, TEX_H)):
    """any map of the lekku's own layout (float (H, W, C), e.g. the Advanced Skin RFAOS map) re-drawn in the MARKINGS layout of one style -> float (H, W, C):
    each layer texel gets the value under it (no frame turning: plain data, not a normal map). Outside the style: the nearest baked texel (24 texels), then
    the median of the baked ones"""
    NifFile, _ = F.load_pynifly(); lk = _lekku_shape(NifFile(nif_path))
    X = np.asarray(lk.verts, float); T = np.asarray(lk.tris, int); UV = np.asarray(lk.uvs, float)
    uv, pr, (src, T2) = marking_uv(X, T, UV, sex); US = UV[src]
    W, H = size; Hn, Wn = img.shape[:2]; C = img.shape[2]; out = np.zeros((H, W, C), np.float32); got = np.zeros((H, W), bool); px = uv * np.array([W, H], float)
    for tri in T2:
        a, b, c = px[tri]; x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(W - 1, np.ceil(max(a[0], b[0], c[0]))))
        y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(H - 1, np.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0: continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]; qx, qy = xx.ravel() + 0.5, yy.ravel() + 0.5
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12: continue
        w0 = ((b[1] - c[1]) * (qx - c[0]) + (c[0] - b[0]) * (qy - c[1])) / den; w1 = ((c[1] - a[1]) * (qx - c[0]) + (a[0] - c[0]) * (qy - c[1])) / den; w2 = 1 - w0 - w1
        ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not ins.any(): continue
        su = w0[ins, None] * US[tri[0]] + w1[ins, None] * US[tri[1]] + w2[ins, None] * US[tri[2]]
        sx = np.clip(su[:, 0] * Wn - 0.5, 0, Wn - 1.001); sy = np.clip(su[:, 1] * Hn - 0.5, 0, Hn - 1.001)
        ix, iy = sx.astype(int), sy.astype(int); fx, fy = (sx - ix)[:, None], (sy - iy)[:, None]
        s = img[iy, ix] * (1 - fx) * (1 - fy) + img[iy, ix + 1] * fx * (1 - fy) + img[iy + 1, ix] * (1 - fx) * fy + img[iy + 1, ix + 1] * fx * fy
        out[yy.ravel()[ins], xx.ravel()[ins]] = s; got[yy.ravel()[ins], xx.ravel()[ins]] = True
    if got.any():
        from scipy.ndimage import distance_transform_edt
        med = np.median(out[got], 0); d, (iy, ix) = distance_transform_edt(~got, return_indices=True); near = d <= 24
        out[near & ~got] = out[iy[near & ~got], ix[near & ~got]]; out[~(got | near)] = med
    return out


def _weld(X, tol=1e-4):
    _, inv = np.unique(np.round(np.asarray(X, float) / tol).astype(np.int64), axis=0, return_inverse=True); return inv.ravel()


def lscm(P, T, pins=None):
    """least squares conformal map of a triangle mesh (P (n, 3), T (m, 3)) -> (n, 2). pins: two vertex indices fixed at (0, 0) and (1, 0)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    P = np.asarray(P, float); T = np.asarray(T, int); n = len(P)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e1 = b - a; e2 = c - a; ux = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    nz = np.cross(e1, e2); area2 = np.linalg.norm(nz, axis=1); ok = area2 > 1e-12
    uy = np.cross(nz / np.maximum(area2, 1e-12)[:, None], ux)
    z = [np.zeros(len(T), complex), (e1 * ux).sum(1) + 1j * (e1 * uy).sum(1), (e2 * ux).sum(1) + 1j * (e2 * uy).sum(1)]
    W = [z[2] - z[1], z[0] - z[2], z[1] - z[0]]; s = 1.0 / np.sqrt(np.maximum(area2, 1e-12))
    rows, cols, vals = [], [], []; tri = np.where(ok)[0]
    for j in range(3):
        wr, wi = (W[j].real * s)[tri], (W[j].imag * s)[tri]; v = T[tri, j]
        rows += [2 * tri, 2 * tri, 2 * tri + 1, 2 * tri + 1]; cols += [v, v + n, v, v + n]; vals += [wr, -wi, wi, wr]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * len(T), 2 * n)).tocsc()
    if pins is None:
        i0 = int(np.argmin(P[:, 0])); i1 = int(np.argmax(np.linalg.norm(P - P[i0], axis=1))); pins = (i0, i1)
    fixed = {pins[0]: (0.0, 0.0), pins[1]: (1.0, 0.0)}; free = np.ones(2 * n, bool); x0 = np.zeros(2 * n)
    for k, (u, v) in fixed.items(): free[k] = free[k + n] = False; x0[k] = u; x0[k + n] = v
    rhs = -A[:, ~free] @ x0[~free]; sol = lsqr(A[:, free], rhs, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    x = x0.copy(); x[free] = sol; return np.stack([x[:n], x[n:]], 1)


def make_scalp_map(nif_path, sex, log=print):
    """the reference scalp's layout -> data/markings_scalp_<sex>.json: the scalp island of the reference style, welded (its slab cuts closed), each lekku
    root opening cut open to the outer border along the low (hidden) side so the root flares unroll, flattened (LSCM, then ARAP: true shapes and sizes),
    overlaps between far-apart places repaired, true size, character's left = picture left, forehead up, in the band above the lekku rows.
    Stored: the cut mesh's vertices (NIF frame), triangles and picture coordinates (full-size texels)."""
    import json
    import lekku_snap as LS
    NifFile, _ = F.load_pynifly(); lk = _lekku_shape(NifFile(nif_path))
    X = np.asarray(lk.verts, float); T = np.asarray(lk.tris, int); pr = params(X, T, np.asarray(lk.uvs, float), sex)
    cap = pr["kind"] == 1; Tc = T[cap[T].all(1)]
    w = _weld(X); used = np.unique(w[Tc.ravel()]); remap = np.full(w.max() + 1, -1); remap[used] = np.arange(len(used))
    rep = np.zeros(len(used), int); rep[remap[w[cap]]] = np.where(cap)[0]; P = X[rep]; Tw = remap[w[Tc]]
    Tw = Tw[(Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])]
    up = LS.SKIN_R.T @ np.array([0.0, 0.0, 1.0])
    loops = _boundary_loops(Tw); outer = max(loops, key=len); holes = [l for l in loops if l is not outer and len(l) > 8]
    for hl in holes:                                                                  # each root opening: cut open towards the border on its own side
        hx = LS.to_head(P[hl]).mean(0)[0]; Ho = LS.to_head(P[outer])
        goal = [v for v, hp in zip(outer, Ho) if np.sign(hp[0]) == np.sign(hx) and abs(hp[0]) > abs(hx)] or outer
        P, Tw, _o = _cut(P, Tw, _cut_path(P, Tw, set(hl), set(goal), up)); outer = max(_boundary_loops(Tw), key=len)
    scale = K * LS.SKIN_SCALE
    uv = arap(P, Tw, lscm(P, Tw)); uv = untangle(P, Tw, uv, scale, log=log)
    H = LS.to_head(P); A = uv - uv.mean(0); B = H[:, :2] - H[:, :2].mean(0)
    U_, S_, Vt = np.linalg.svd(A.T @ B); q = A @ (U_ @ Vt)                         # rotation (or mirror) to head x / y: character's left = left, forehead (+y) up
    px = np.c_[q[:, 0], -q[:, 1]] * scale
    lo, hi = px.min(0), px.max(0); room = np.array([TEX_W - 16.0, CAP_BOTTOM - 8.0]); fit = min(1.0, *(room / (hi - lo)))
    px = (px - (lo + hi) / 2) * fit + np.array([TEX_W / 2, (CAP_BOTTOM - 3.0) - (hi[1] - lo[1]) * fit / 2])
    d = dict(sex=sex, ref=os.path.basename(nif_path), fit=fit, X=P.round(5).tolist(), T=Tw.tolist(), px=px.round(3).tolist())
    os.makedirs(os.path.dirname(SCALP_FILE % sex), exist_ok=True); json.dump(d, open(SCALP_FILE % sex, "w"))
    sa = _signed_area(px, Tw); log("  scalp map (%s): %d vertices, %d triangles, %d root cuts, %.0f x %.0f texels, %.2f of true size, folded triangles %d"
        % (sex, len(P), len(Tw), len(holes), *(px.max(0) - px.min(0)), fit, int((np.sign(sa) != np.sign(np.median(sa))).sum())))
    _SCALP.pop(sex, None)
    return d


def _signed_area(px, T):
    e = px[T]; return 0.5 * ((e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 2, 0] - e[:, 0, 0]) * (e[:, 1, 1] - e[:, 0, 1]))


_SCALP = {}
def _scalp_ref(sex):
    if sex not in _SCALP:
        import json
        from scipy.spatial import cKDTree
        if not os.path.exists(SCALP_FILE % sex): raise FileNotFoundError("the scalp map %s is missing (lekku_markings.make_scalp_map)" % (SCALP_FILE % sex))
        d = json.load(open(SCALP_FILE % sex)); P = np.asarray(d["X"]); Tw = np.asarray(d["T"]); px = np.asarray(d["px"])
        key = {}
        for ti, t in enumerate(Tw): key[tuple(sorted(tuple(np.round(P[v], 3)) for v in t))] = ti
        cen = P[Tw].mean(1); _SCALP[sex] = (P, Tw, px, key, cKDTree(cen))
    return _SCALP[sex]


def scalp_tri_px(Xt, sex):
    """picture coordinates (full-size texels) of the corners of scalp triangles (Xt: (m, 3, 3), NIF frame) -> (m, 3, 2). A triangle that is in the
    reference scalp takes its corners exactly (the cut sides stay apart); any other takes the affine map of the reference triangle nearest its centre."""
    P, Tw, px, key, tree = _scalp_ref(sex); Xt = np.asarray(Xt, float); out = np.zeros((len(Xt), 3, 2))
    for i, tri in enumerate(Xt):
        ti = key.get(tuple(sorted(tuple(np.round(x, 3)) for x in tri)))
        if ti is not None:
            R = P[Tw[ti]]
            for k in range(3): out[i, k] = px[Tw[ti][int(np.argmin(np.linalg.norm(R - tri[k], axis=1)))]]
            continue
        _, cand = tree.query(tri.mean(0), k=8); best = (np.inf, None)
        for c in np.atleast_1d(cand):
            a, b, cc = P[Tw[c]]; wq = _closest_bary(tri.mean(0), a, b, cc); dd = np.linalg.norm(wq @ np.array([a, b, cc]) - tri.mean(0))
            if dd < best[0]: best = (dd, c)
        a, b, cc = P[Tw[best[1]]]; e1, e2 = b - a, cc - a; G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
        for k in range(3):
            r = tri[k] - a; uvw = np.linalg.solve(G, [r @ e1, r @ e2]); out[i, k] = (1 - uvw.sum()) * px[Tw[best[1]][0]] + uvw[0] * px[Tw[best[1]][1]] + uvw[1] * px[Tw[best[1]][2]]
    return out


def _closest_bary(p, a, b, c):
    """barycentric weights of the point of triangle abc closest to p"""
    ab, ac, ap = b - a, c - a, p - a; d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0: return np.array([1.0, 0, 0])
    bp = p - b; d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3: return np.array([0, 1.0, 0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0: v = d1 / (d1 - d3); return np.array([1 - v, v, 0])
    cp = p - c; d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6: return np.array([0, 0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0: w = d2 / (d2 - d6); return np.array([1 - w, 0, w])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0: w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return np.array([0, 1 - w, w])
    den = 1.0 / (va + vb + vc); v = vb * den; w = vc * den; return np.array([1 - v - w, v, w])


def _closest_bary_v(p, tri):
    """_closest_bary for many points at once: p (n, 3), tri (n, 3, 3) -> barycentric weights (n, 3)"""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]; ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1); d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1); d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    sd = lambda x: np.where(np.abs(x) > 1e-30, x, 1e-30)
    den = 1.0 / sd(va + vb + vc); v, w = vb * den, vc * den
    out = np.stack([1 - v - w, v, w], 1); done = np.zeros(len(p), bool)
    t3 = d1 / sd(d1 - d3); t5 = d2 / sd(d2 - d6); t6 = (d4 - d3) / sd((d4 - d3) + (d5 - d6)); z = np.zeros(len(p)); o = np.ones(len(p))
    for m, wts in (((d1 <= 0) & (d2 <= 0), (o, z, z)), ((d3 >= 0) & (d4 <= d3), (z, o, z)), ((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1 - t3, t3, z)),
                   ((d6 >= 0) & (d5 <= d6), (z, z, o)), ((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1 - t5, z, t5)),
                   ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), (z, 1 - t6, t6))):
        m = m & ~done; out[m] = np.stack(wts, 1)[m]; done |= m
    return out


def arap(P, T, uv, iters=60, pins=None, hold=0.0):
    """as-rigid-as-possible refinement of a flattening (Liu et al. 2008, local / global): every triangle as close to its true shape AND size as the surface
    allows (a conformal map shrinks bumps such as the lekku roots and leaves slivers at the border). -> (n, 2)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized
    P = np.asarray(P, float); T = np.asarray(T, int); n = len(P); uv = np.asarray(uv, float).copy()
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e1 = b - a; e2 = c - a; ux = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12); nz = np.cross(e1, e2)
    ar = np.linalg.norm(nz, axis=1); uy = np.cross(nz / np.maximum(ar, 1e-12)[:, None], ux)
    L = np.zeros((len(T), 3, 2)); L[:, 1, 0] = (e1 * ux).sum(1); L[:, 2, 0] = (e2 * ux).sum(1); L[:, 2, 1] = (e2 * uy).sum(1)   # local 2D shapes
    cot = np.zeros((len(T), 3))                                                    # cotangent of the angle opposite each edge (i, i+1)
    for k in range(3):
        o = (k + 2) % 3; u_ = L[:, k] - L[:, o]; v_ = L[:, (k + 1) % 3] - L[:, o]
        cr = u_[:, 0] * v_[:, 1] - u_[:, 1] * v_[:, 0]; cot[:, k] = np.clip((u_ * v_).sum(1) / np.maximum(np.abs(cr), 1e-12), -50, 50)
    cot = np.maximum(cot, 1e-3)
    if not pins:
        sa = 0.5 * np.abs(_signed_area(uv, T)).sum(); uv = (uv - uv.mean(0)) * np.sqrt(0.5 * ar.sum() / max(sa, 1e-12))   # the start at true size
    # a MIRRORED layout (the left lekku's half reads mirrored on purpose): ARAP only knows rotations and would un-mirror the whole chart -> work mirrored
    mir = np.median(np.sign(_signed_area(uv, T))[ar > 1e-12] * np.sign(L[ar > 1e-12, 2, 1] * L[ar > 1e-12, 1, 0])) < 0
    if mir:
        uv = uv * np.array([-1.0, 1.0]); pins = {i: np.asarray(q, float) * np.array([-1.0, 1.0]) for i, q in (pins or {}).items()}
    I, J, V = [], [], []
    for k in range(3):
        i, j = T[:, k], T[:, (k + 1) % 3]; w = cot[:, k]
        I += [i, j, i, j]; J += [j, i, i, j]; V += [-w, -w, w, w]
    Lap = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsc()
    Lap = Lap + coo_matrix(([1e-6] * n, (range(n), range(n))), shape=(n, n)).tocsc(); Lap = Lap.tolil(); Lap[0, 0] += 1e3     # pin the translation
    pins = dict(pins or {}); PW = 50.0
    for i in pins: Lap[i, i] += PW                                                # soft position constraints (the overlap repair)
    uv0 = uv.copy()
    if hold > 0:                                                                  # a weak pull to the start: a freed piece cannot float away (11-12)
        for i in range(n): Lap[i, i] += hold
    solve = factorized(Lap.tocsc())
    for _ in range(iters):
        R = np.zeros((len(T), 2, 2))
        S = np.zeros((len(T), 2, 2))
        for k in range(3):
            j = (k + 1) % 3; dl = L[:, k] - L[:, j]; du = uv[T[:, k]] - uv[T[:, j]]
            S += cot[:, k][:, None, None] * (du[:, :, None] * dl[:, None, :])
        U_, _, Vt = np.linalg.svd(S); R = U_ @ Vt
        flip = np.linalg.det(R) < 0
        if flip.any(): U_[flip, :, 1] *= -1; R[flip] = U_[flip] @ Vt[flip]
        bx = np.zeros((n, 2))
        for k in range(3):
            k2 = (k + 1) % 3; i, j = T[:, k], T[:, k2]; dl = L[:, k] - L[:, k2]; r = np.einsum("tab,tb->ta", R, dl) * cot[:, k][:, None]
            np.add.at(bx, i, r); np.add.at(bx, j, -r)
        bx[0] += 1e3 * uv[0]
        for i, q in pins.items(): bx[i] += PW * np.asarray(q, float)
        if hold > 0: bx += hold * uv0
        uv = np.stack([solve(bx[:, 0]), solve(bx[:, 1])], 1)
    return uv * np.array([-1.0, 1.0]) if mir else uv


def _boundary_loops(T):
    """the boundary loops of a triangle mesh (vertex index lists)"""
    from collections import defaultdict
    cnt = defaultdict(int); nxt = {}
    for t in T:
        for k in range(3): a, b = int(t[k]), int(t[(k + 1) % 3]); cnt[(min(a, b), max(a, b))] += 1
    for t in T:
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            if cnt[(min(a, b), max(a, b))] == 1: nxt[a] = b
    loops = []; seen = set()
    for s in nxt:
        if s in seen: continue
        lp = [s]; seen.add(s); v = nxt[s]
        while v != s and v not in seen and v in nxt: lp.append(v); seen.add(v); v = nxt[v]
        loops.append(lp)
    return loops


def _cut_path(P, T, start, goal, up):
    """shortest edge path from any vertex of `start` to any of `goal`, preferring the side away from `up` (low = hidden under the lekku)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    h = P @ up; h = (h - h.min()) / max(np.ptp(h), 1e-9)
    w = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) * (1.0 + 3.0 * (h[E[:, 0]] + h[E[:, 1]]) / 2)
    n = len(P); G = coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    dist, pred, _src = dijkstra(G, indices=list(start), min_only=True, return_predecessors=True)
    g = min(goal, key=lambda v: dist[v]); path = [g]
    while path[-1] not in start: path.append(int(pred[path[-1]]))
    return path[::-1]


def _cut(P, T, path):
    """cut the mesh open along a vertex path (boundary to boundary): the triangles on one side get copies of the path vertices -> (P2, T2, copied from)"""
    T = T.copy(); P = list(P); orig = list(range(len(P)))
    pe = {(min(a, b), max(a, b)) for a, b in zip(path[:-1], path[1:])}
    from collections import defaultdict
    vt = defaultdict(list)
    for ti, t in enumerate(T):
        for v in t: vt[int(v)].append(ti)
    # the 'left' triangles of the path: those holding a path edge in the path's direction
    left = set()
    for a, b in zip(path[:-1], path[1:]):
        for ti in vt[a]:
            t = list(T[ti])
            if b in t and t[(t.index(a) + 1) % 3] == b: left.add(ti)
    for v in path:
        fan = vt[v]; side = set(ti for ti in fan if ti in left); grow = True
        while grow:                                                                  # spread over the fan without crossing a path edge
            grow = False
            for ti in fan:
                if ti in side: continue
                for tj in side:
                    sh = set(T[ti]) & set(T[tj]) - {v}
                    if sh and (min(v, next(iter(sh))), max(v, next(iter(sh)))) not in pe: side.add(ti); grow = True; break
        if not side or len(side) == len(fan): continue
        nv = len(P); P.append(P[v]); orig.append(v)
        for ti in side: T[ti][T[ti] == v] = nv
    return np.asarray(P), T, np.asarray(orig)


def _overlaps(uv, T, scale):
    """pairs of triangles that cover the same texels (each triangle shrunk 15 % towards its centre: shared edges do not count) at `scale` texels per unit"""
    from PIL import Image, ImageDraw
    q = uv * scale; lo = q.min(0) - 4; q = q - lo; W, H = int(q[:, 0].max()) + 8, int(q[:, 1].max()) + 8
    buf = np.full((H, W), -1, np.int32); pairs = set()
    e = q[T]; ar = np.abs(_signed_area(q, T)); lmax = np.max(np.linalg.norm(e - np.roll(e, 1, axis=1), axis=2), 1)
    thick = ar * 2 / np.maximum(lmax, 1e-9) >= 1.5                              # slivers thinner than 1.5 texels cover (almost) nothing: not counted
    for ti, t in enumerate(T):
        if not thick[ti]: continue
        c = q[t].mean(0); pts = c + (q[t] - c) * 0.85; x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
        im = Image.new("1", (x1 - x0, y1 - y0), 0); ImageDraw.Draw(im).polygon([tuple(x - (x0, y0)) for x in pts], fill=1)   # only the triangle's own box
        m = np.asarray(im)
        if not m.any(): continue
        sub = buf[y0:y1, x0:x1]; hit = sub[m]; other = np.unique(hit[hit >= 0])
        for o in other: pairs.add((int(o), ti))
        sub[m] = ti
    return pairs


def untangle(P, T, uv, scale, rounds=12, log=print):
    """push the border vertices of overlapping triangles apart and re-relax (ARAP with those vertices held) until no texel is used by two places of the
    head more than FAR units apart (neighbours that overlap a little - slivers, tiny creases of the mesh - paint the same spot anyway)"""
    uv = np.asarray(uv, float).copy(); B = {v for lp in _boundary_loops(T) for v in lp}; cen = np.asarray(P, float)[T].mean(1); FAR = 1.0
    far = lambda pr: {(a, b) for a, b in pr if np.linalg.norm(cen[a] - cen[b]) > FAR}
    for r in range(rounds):
        pairs = far(_overlaps(uv, T, scale))
        if not pairs: log("    no far-apart overlaps after %d repair rounds" % r); return uv
        pins = {}
        for a, b in pairs:
            ca, cb = uv[T[a]].mean(0), uv[T[b]].mean(0); d = ca - cb; d = d / max(np.linalg.norm(d), 1e-9); step = 2.5 / scale
            for t_, sgn in ((a, 1.0), (b, -1.0)):
                for v in T[t_]:
                    if v in B: pins[int(v)] = pins.get(int(v), uv[v]) + sgn * d * step
        if not pins:                                                                 # interior overlap: hold nothing, just relax more
            uv = arap(P, T, uv, iters=20); continue
        uv = arap(P, T, uv, iters=30, pins=pins)
    log("    %d far-apart triangle pairs still overlap" % len(far(_overlaps(uv, T, scale)))); return uv


FAR_UNITS = 2.5                                                      # texels shared by places farther apart than this (a small brush's reach) count as broken
def _layout_bad(P, T, px, scale, real, a3, cen):
    """(score, bad triangles): folded, squashed (< 10 % of the true area) and triangles sharing texels with a place more than a unit away"""
    sa = _signed_area(px, T); sg = np.sign(np.median(sa[real]))
    bad = real & ((np.sign(sa) != sg) | (np.abs(sa) < 0.1 * a3 * scale * scale)); far = np.zeros(len(T), bool)
    for a_, b_ in _overlaps(px, T, 1.0):
        if np.linalg.norm(cen[a_] - cen[b_]) * 1.087 > FAR_UNITS: far[a_] = far[b_] = True
    return int(bad.sum() + far.sum()), bad | far


def repair_chart(P, T, px, scale, rings=(2, 4, 7, 11), rounds=4, log=None):
    """local repair of a strip chart's layout (px, full-size texels): triangles that fold, are squashed or share texels with a far place are re-flattened with a
    few rings around them (ARAP, true shapes) while everything else stays where it is; an attempt is kept only when it leaves fewer bad triangles (a
    freed patch can drift over another part, 11-12). Coils and the root bend cannot be measured cleanly from a centre line. -> px"""
    P = np.asarray(P, float); T = np.asarray(T, int); px = np.asarray(px, float).copy()
    e = P[T]; a3 = 0.5 * np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1); real = a3 > 1e-4; cen = P[T].mean(1)
    nb = [set() for _ in range(len(P))]
    for t in T:
        for k in range(3): nb[t[k]].update(int(x) for x in t)
    score, bad = _layout_bad(P, T, px, scale, real, a3, cen); start = score
    for _ in range(rounds):
        if score == 0: break
        best = (score, None)
        for rg in rings:
            free = set(int(v) for v in T[bad].ravel())
            for _r in range(rg): free |= set(x for v in list(free) for x in nb[v])
            pins = {i: px[i] / scale for i in range(len(P)) if i not in free}
            if len(pins) < 3: continue
            cand = arap(P, T, px / scale, iters=70, pins=pins, hold=0.02) * scale
            sc, bd = _layout_bad(P, T, cand, scale, real, a3, cen)
            if sc < best[0]: best = (sc, (cand, bd))
        if best[1] is None: break
        score, (px, bad) = best[0], best[1]
    if log: log("    repair: %d -> %d bad triangles" % (start, score))
    return px


# ------------------------------------------------------------------------------------------------------------------------------- twin styles
# A physics style's lekku has the same shape as its static style (in game 11-13: PhysXLong vs BackExtraLong, 4317 / 4320 vertices in place) but each was laid
# out on its own: the same spot of the lekku landed ~1 unit apart, so a marking designed on the static style in the Studio sat off on the physics one.
# A style now takes the layout of its twin (the static style of the same sex whose lekku vertices it shares most) wherever the two coincide.
TWIN_MIN = 0.6                                                       # share of the strip vertices that must sit where the twin's do
TWIN_TOL = 0.01                                                      # NIF units
_TWINS = {}


def twin_candidates(path, sex):
    """the static style NIFs a physics / other style may share its layout with: the Styles (female) or Male folder next to the style's own folder"""
    p = os.path.normpath(path); d = os.path.dirname(p); root = d
    if "physics" not in [x.lower() for x in p.split(os.sep)[:-1]]: return []          # only physics styles take a twin (static styles keep their own: no chains)
    while root and os.path.basename(root).lower() not in ("twilek",) and os.path.dirname(root) != root: root = os.path.dirname(root)
    if os.path.basename(root).lower() != "twilek": return []
    import glob
    sub = "Styles" if sex == "female" else "Male"
    return [f for f in glob.glob(os.path.join(root, sub, "*.nif")) if "_helm" not in f.lower() and not os.path.basename(f).lower().startswith("helm") and os.path.normcase(f) != os.path.normcase(p)]


def _layout_of(path, sex):
    if path not in _TWINS:
        NifFile, _ = F.load_pynifly(); lk = _lekku_shape(NifFile(path))
        if lk is None: _TWINS[path] = None; return None
        X = np.asarray(lk.verts, float); uv, pr, (src, T2) = marking_uv(X, np.asarray(lk.tris, int), np.asarray(lk.uvs, float), sex)
        from scipy.spatial import cKDTree
        strip = pr["kind"] == 0; tree = cKDTree(X[strip]) if strip.any() else None
        _TWINS[path] = dict(X=X, uv=uv, ch=pr["chart"], src=src, T2=T2, tree=tree)
    return _TWINS[path]


_VERTS = {}
TWIN_MED = 0.6                                                       # NIF units: a twin's lekku lies this close (median) to this one's
def find_twin(X, kind, sex, candidates):
    """the candidate NIF whose lekku surface this lekku lies closest to (median distance of the strip vertices <= TWIN_MED, 80 % within 1.5 units), or
    None. Physics styles are exact copies of a static style (PhysXLong, PhysLong, PhysTight) or re-shaped a little for their bones (PhysNeckTie ~0.13,
    the male ones ~0.35). Raw positions first: only the winner is laid out."""
    from scipy.spatial import cKDTree
    strip = np.asarray(X, float)[kind == 0]
    if not len(strip): return None
    best = (TWIN_MED, None)
    for c in candidates:
        if c not in _VERTS:
            NifFile, _ = F.load_pynifly(); lk = _lekku_shape(NifFile(c))
            _VERTS[c] = None if lk is None else cKDTree(np.asarray(lk.verts, float))
        if _VERTS[c] is None: continue
        d = _VERTS[c].query(strip)[0]; med = float(np.median(d))
        if med <= best[0] and (d < 1.5).mean() >= 0.8: best = (med, c)
    return best[1]


def marking_uv_twin(X, T, UV, sex, candidates=()):
    """marking_uv, then every strip triangle takes its coordinates from the twin style (find_twin): each corner the twin's layout at the point of the twin's
    surface nearest to it (same lekku), on the side of the hidden-side cut of the twin triangle nearest the triangle's centre; an exact copy gets exactly
    the twin's layout. -> (uv, pr, (src, T2)) like marking_uv; pr['twin'] = the twin used.
    Before 11-13 the twin triangle nearest the centre mapped all three corners (affine in its plane): on a lekku that is not an exact copy, the triangles
    around a corner gave it different coordinates, and a marking edge showed saw teeth in game (user, PhysXLong)."""
    uv, pr, (src, T2) = marking_uv(X, T, UV, sex)
    X = np.asarray(X, float); T = np.asarray(T, int)
    tw = find_twin(X, pr["kind"], sex, candidates) if len(candidates) else None
    if tw is None: return uv, pr, (src, T2)
    L = _layout_of(tw, sex); from scipy.spatial import cKDTree
    tch = pr["chart"][T2[:, 0]]; Lch = L["ch"][L["T2"][:, 0]]; cpx = uv[T2].copy(); moved = 0
    for c_ in (-1, 1):
        tm = np.where(tch == c_)[0]; lt = np.where(Lch == c_)[0]
        if not len(tm) or not len(lt): continue
        LP = L["X"][L["src"][L["T2"][lt]]]; LU_ = L["uv"][L["T2"][lt]]               # twin triangles of this lekku: corners (m, 3, 3), coordinates (m, 3, 2)
        tree = cKDTree(LP.mean(1)); mine = X[src[T2[tm]]]; n = len(tm); c0 = mine.mean(1); ar = np.arange(n)
        kc = min(6, len(lt)); _, cand = tree.query(c0, k=kc); cand = cand.reshape(n, kc)
        W = _closest_bary_v(np.repeat(c0, kc, 0), LP[cand.ravel()]); Q = (W[:, :, None] * LP[cand.ravel()]).sum(1)
        dd = np.linalg.norm(Q - np.repeat(c0, kc, 0), axis=1).reshape(n, kc); bi = np.argmin(dd, 1); k0 = cand[ar, bi]
        ok = dd[ar, bi] <= 1.5                                                      # nothing of the twin here (a longer tip ...): own layout
        a = LP[k0, 0]; e1, e2 = LP[k0, 1] - a, LP[k0, 2] - a                         # that triangle's affine map of the corners: tells the side of the cut
        g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); det = g11 * g22 - g12 * g12; ok &= np.abs(det) > 1e-14
        r = mine - a[:, None]; r1, r2 = (r * e1[:, None]).sum(2), (r * e2[:, None]).sum(2); dt = np.where(ok, det, 1.0)[:, None]
        u_, v_ = (g22[:, None] * r1 - g12[:, None] * r2) / dt, (g11[:, None] * r2 - g12[:, None] * r1) / dt
        pred = (1 - u_ - v_)[..., None] * LU_[k0, 0][:, None] + u_[..., None] * LU_[k0, 1][:, None] + v_[..., None] * LU_[k0, 2][:, None]   # (n, 3, 2)
        P = mine.reshape(-1, 3); kk = min(10, len(lt)); _, cc = tree.query(P, k=kk); cc = cc.reshape(-1, kk)   # each corner: the twin's surface near it
        W2 = _closest_bary_v(np.repeat(P, kk, 0), LP[cc.ravel()]); Q2 = (W2[:, :, None] * LP[cc.ravel()]).sum(1)
        d2 = np.linalg.norm(Q2 - np.repeat(P, kk, 0), axis=1).reshape(-1, kk); UVc = (W2[:, :, None] * LU_[cc.ravel()]).sum(1).reshape(-1, kk, 2)
        jump = np.linalg.norm((UVc - pred.reshape(-1, 1, 2)) * [TEX_W, TEX_H], axis=2)    # texels from the centre triangle's map: the far side of the cut is a whole
        right = jump <= jump.min(1, keepdims=True) + 20.0                          # circumference away, a neighbour on this side a few texels
        pick = np.argmin(np.where(right, d2, np.inf), 1); proj = UVc[np.arange(len(P)), pick].reshape(n, 3, 2)
        cpx[tm[ok]] = proj[ok]; moved += int(ok.sum())
    own = uv[T2]; kept = []
    for c_ in (-1, 1):                                                           # per lekku: the twin's layout only where it is as clean as this style's own
        tm = tch == c_
        if not tm.any(): continue
        P3 = X[src[T2[tm]]]; a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1); real = a3 > 1e-6
        def bad(q):
            q = q * np.array([TEX_W, TEX_H]); sa = 0.5 * ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))
            sg = np.sign(np.median(sa[real])); return int((real & ((np.sign(sa) != sg) | (np.abs(sa) < 0.1 * a3 * (K * 1.087) ** 2))).sum())
        if bad(cpx[tm]) > bad(own[tm]) + 3: cpx[tm] = own[tm]                  # a re-shaped lekku the twin's layout folds: its own layout
        else: kept.append(c_)
    if not kept: return uv, pr, (src, T2)
    key = {}; nsrc = []; nuv = []; nch = []; T3 = np.zeros_like(T2)
    for ti in range(len(T2)):
        for j in range(3):
            v = int(src[T2[ti, j]]); kk = (v, int(tch[ti]), round(float(cpx[ti, j, 0]), 5), round(float(cpx[ti, j, 1]), 5))
            if kk not in key: key[kk] = len(nsrc); nsrc.append(v); nuv.append(cpx[ti, j]); nch.append(int(tch[ti]))
            T3[ti, j] = key[kk]
    pr = dict(pr); pr["chart"] = np.asarray(nch); pr["twin"] = os.path.basename(tw) + " " + "".join("LR"[c > 0] for c in kept); pr["twin_tris"] = moved
    return np.asarray(nuv), pr, (np.asarray(nsrc), T3)
