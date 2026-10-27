"""
lekku_uv - the lekku texture layout (version 3, 2026-10-15): one texture for every style, length and both sexes, packed, the same texel density everywhere.

History: the original layout (one 'V' island) was made for ONE lekku length - the long styles had ~5x fewer texels along the lekku than around it and 75% of the map was
unused. Version 2 (2026-10-15 morning) unrolled each lekku into one straight strip (10% of the width each) next to the original scalp cap: even density along, but half the
map was still empty (~37 texels / unit; the head has ~140) and the 'around' coordinate (an angle about the source centre line) folded near the root (flipped triangles =
dark slivers by the ear on the male lekku).

Version 3:
  pieces     each lekku is cut (by posed arc) into k pieces; every piece is a TAPERED band: as long as its stretch of lekku, as wide as the lekku is round there
             (W_ENV = the largest circumference of any style, female or male, at that arc). The scalp cap keeps its original layout (scaled) - its islands are pieces too.
             All pieces are packed into the square (rotated by 0 / 90 / 180 / 270 degrees, never mirrored) at the highest density that fits (see plan()).
  along      v-direction of a piece = posed arc (the same scale for every style: a short style uses the root part of each piece row-range)
  around     phi = a HARMONIC function on each strip (0 on one side of the tube's seam, 1 on the other): smooth, monotone, no folds; the piece maps it across the
             local width W_ENV(arc) -> round features stay round (exactly for the thickest styles, a little narrower on thin ones).
  cuts       a piece covers CUT_MARGIN units beyond each of its cuts (the cut runs along whole triangles); the normal map is generated on the unrolled lekku and
             copied into every piece with that overlap, so the cut does not show.
Version 7 (2026-10-16, the user: the lekku looked stretched next to the head - ~60 texels / unit vs the head's ~140): BOTH lekku share the strip pieces, and past
A_REP the lekku mirror back over the texture (texture arc t = 2 A_REP - a; a mirrored stretch is its own island, so its tangents stay right, and the normal map /
color frames are read mirrored past A_REP, so the mirror line does not show). ~1.5x the density of v6 (female 91, male 80 texels / unit at 4096).
Version 8 (2026-10-26): the side -1 lekku reads the shared strips mirrored (phi -> 1 - phi): a shared texel is the SAME place on both lekku (mirror images), so the
Skin Studio's hairline transition can match the head on both sides (v7 shared one lekku's inner side with the other's outer side; the back of the head showed a
10-18 % lighter lekku edge). Same plan (pieces) as v7; that lekku's strip triangles have the opposite UV handedness (like the cap since v6).
The islands are separate: build() duplicates the vertices along every island boundary (same position: normals, weights and the male smoothing weld them).
The plan (piece positions) is computed once and stored in data/lekku_layout_v3.json - the meshes, the normal map (lekku_detail) and the colour conversion
(lekku_tex) all read it.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _sys
DATA = os.path.join(os.path.dirname(os.path.abspath(_sys.executable)), "data") if getattr(_sys, "frozen", False) else os.path.join(HERE, "data")   # the Skin Studio exe ships the plans in its data folder
PLAN_FILE = os.path.join(DATA, "lekku_layout_v7_%s.json")             # % sex
PLAN_FILE_V9 = os.path.join(DATA, "lekku_layout_v9_%s.json")          # % sex: with the lekku's own hairline band (A_UNSHARE)
A_UNSHARE = {"male": 22.0, "female": 22.0}                            # v9 (2026-10-26; male tested in game, female for consistency): from A_START to here each lekku has its OWN strip piece - the
                                                                      # visible seam lies at texture arc 12-15.6 (the rest of it on the cap, which was never shared) + the 6-unit
                                                                      # regional width. Shared (v8 mirror pairs) the band could only hold the mean of both sides of the head, whose
                                                                      # skin texture differs up to ~10 % behind the ears. None = v8 (shared from A_START).


def plan_path(sex):
    return (PLAN_FILE_V9 if A_UNSHARE.get(sex) else PLAN_FILE) % sex
S_SPLIT = 13.0                       # source arc (from the lekku root) where the strips start - the same ring in every style
A_START, A_END = 12.0, 131.0         # posed arc range of the lekku (longest style ~128)
A_REP = 78.0                         # v7: past this posed arc the lekku MIRROR back over the texture (texture arc t = 2 A_REP - a: the tips of the longest styles reuse arc 25+, past the
                                     # hairline transition). The strips cover t = A_START .. A_REP only, and BOTH lekku share them: ~1.5x the texels per unit of v6 (2026-10-16)
MIRL = 20                            # island label: side * (1 + segment + MIRL * mirrored)
CAP_MARGIN = 1.5                     # source-arc units past S_SPLIT that the cap islands of the original layout cover (the ring is a jagged line of whole triangles)
CAP_SLABS = 4                        # the flattened scalp cap (one wide, smile-shaped island) is cut into this many slabs across its long axis (packs better)
CAP_PAD = 0.6                        # game units each cap slab reaches past its cuts / its triangles (refined styles' triangles reach a little past the source slab)
CUT_MARGIN = 4.0                     # units beyond each cut (and beyond both ends) that a piece covers
SIZE = 4096                          # the normal map; the plan is in texels of this size (other sizes scale)
CELL = 8                             # packing grid (texels)
PAD = 16                             # texels between pieces (mip levels 0-4 stay clean)
# the largest circumference (units) of any lekku style of that sex at posed arc 0, 1, 2 ... (measured 2026-10-15 as the perimeter of {posed arc = a} on every static
# and physics style, + 3 units running max, + 6%). One layout per sex (2026-10-16): with a shared one the thinner female lekku had their texture squeezed ~1.5x around.
W_ENV = {
    "female": [14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 13.2, 13.1, 12.4,
               12.7, 12.7, 13.1, 13.1, 13.1, 13.1, 13.1, 13.1, 13.1, 12.5, 11.7, 11.7, 11.8, 11.8, 11.8, 11.8, 11.8, 11.8, 11.8, 11.8, 11.8, 11.9, 11.9, 11.9, 11.9,
               11.9, 11.9, 11.9, 11.9, 11.9, 11.9, 11.9, 11.9, 11.8, 11.8, 11.8, 11.8, 11.8, 11.9, 11.9, 11.9, 11.9, 11.9, 11.9, 11.9, 11.8, 11.7, 11.7, 11.5, 11.4,
               11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4, 11.4,
               11.4, 11.4, 11.4, 11.3, 11.3, 11.3, 11.3, 11.3, 11.2, 10.9, 10.7, 10.3, 10.0, 9.6, 9.2, 8.7, 8.2, 7.7, 7.2, 6.6, 6.0, 5.4, 4.8, 4.1, 3.5, 3.5, 3.5,
               3.5, 3.5, 3.5, 3.5, 3.5],
    "male": [19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.6, 19.7, 20.7, 20.7, 20.7, 20.7, 20.7,
             20.7, 20.7, 20.3, 19.7, 18.5, 18.5, 17.3, 16.7, 16.7, 16.0, 16.0, 16.0, 15.9, 15.6, 15.6, 15.5, 15.3, 15.3, 15.2, 15.1, 15.1, 15.1, 15.0, 15.0, 14.9,
             14.9, 14.9, 14.9, 14.7, 14.6, 14.6, 14.5, 14.5, 14.5, 14.4, 14.4, 14.4, 14.3, 14.2, 14.2, 14.1, 14.0, 14.0, 13.8, 13.7, 13.7, 13.7, 13.6, 13.6, 13.3,
             13.1, 13.1, 13.1, 12.9, 12.9, 12.8, 12.7, 12.7, 12.7, 12.6, 12.6, 12.5, 12.5, 12.5, 12.4, 12.3, 12.3, 12.2, 12.2, 12.2, 12.1, 12.1, 12.0, 12.0, 11.9,
             11.9, 11.9, 11.8, 11.7, 11.7, 11.6, 11.5, 11.5, 11.4, 11.4, 11.3, 11.3, 11.2, 11.1, 10.9, 10.7, 10.4, 10.1, 9.7, 9.3, 8.9, 8.4, 8.0, 7.5, 6.9, 6.4,
             5.8, 5.2, 4.5, 3.8, 3.5, 3.5]}


def W(a, sex):
    e = W_ENV[sex]; return np.interp(np.asarray(a, float), np.arange(len(e), dtype=float), e)


def tex_arc(a, mirrored):
    """posed arc -> texture arc (v7): mirrored parts (past A_REP) fold back"""
    a = np.asarray(a, float); return np.where(mirrored, 2 * A_REP - a, a)


def Wrow(t, sex):
    """the width (units around) a texture row at texture arc t is laid out for: it serves arc t and its mirror 2 A_REP - t (symmetric about A_REP)"""
    t = np.asarray(t, float); return np.maximum(W(t, sex), W(2 * A_REP - t, sex))


def _tangents(P):
    t = np.gradient(np.asarray(P, float), axis=0); return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _arcs(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]


# ----------------------------------------------------------------------------------------------------------------------------------------- piece geometry
def _rot(rot, w, h, lx, ly):
    """local piece coordinates (texels; w x h before rotation) -> offset inside the placed piece. Proper rotations only (no mirroring: tangent handedness)."""
    if rot == 0: return lx, ly
    if rot == 1: return h - ly, lx
    if rot == 2: return w - lx, h - ly
    return ly, w - lx


def _unrot(rot, w, h, x, y):
    if rot == 0: return x, y
    if rot == 1: return y, h - x
    if rot == 2: return w - x, h - y
    return w - y, x


def _rot_mask(M, rot):
    return [M, M.T[:, ::-1], M[::-1, ::-1], M.T[::-1, :]][rot]


def strip_dims(a0, a1, D, sex):
    lo, hi = a0 - CUT_MARGIN, a1 + CUT_MARGIN; aa = np.linspace(lo, hi, 200)
    return float(Wrow(aa, sex).max() * D), float((hi - lo) * D)


def strip_local(p, phi, t, D):
    """(phi, TEXTURE arc t - tex_arc) -> local texels of strip piece p (phi outside 0..1 = continued around: used for the gutters)"""
    lx = p["w"] / 2 + (np.asarray(phi, float) - 0.5) * Wrow(t, p["sex"]) * D; ly = (np.asarray(t, float) - (p["a0"] - CUT_MARGIN)) * D
    return lx, ly


def to_tex(p, lx, ly):
    x, y = _rot(p["rot"], p["w"], p["h"], lx, ly); return p["ox"] + x, p["oy"] + y


def from_tex(p, x, y):
    return _unrot(p["rot"], p["w"], p["h"], np.asarray(x, float) - p["ox"], np.asarray(y, float) - p["oy"])


def cap_local(p, flat):
    """flat cap coordinates (game units, cap_flat) -> local texels of cap piece p"""
    f = np.asarray(flat, float); return (f[:, 0] - p["bbox"][0]) * p["s"], (f[:, 1] - p["bbox"][1]) * p["s"]


# ----------------------------------------------------------------------------------------------------------------------------------------- the plan (packing)
def arap_flatten(X, T, init, iters=60):
    """as-rigid-as-possible flattening (Liu et al. 2008, local/global with cotangent weights): the 3D triangle shapes kept as well as possible, i.e. the same
    texel density everywhere. init: starting 2D coordinates (n, 2). Vertex T[0, 0] is pinned."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import factorized
    X = np.asarray(X, float); T = np.asarray(T, int); n = len(X); nt = len(T)
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; e1, e2 = p1 - p0, p2 - p0; l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-12); ex = e1 / l1[:, None]
    loc = np.zeros((nt, 3, 2)); loc[:, 1, 0] = l1; loc[:, 2, 0] = (e2 * ex).sum(1); loc[:, 2, 1] = np.linalg.norm(np.cross(ex, e2), axis=1)
    cot = np.zeros((nt, 3))
    for k in range(3):
        u = loc[:, (k + 1) % 3] - loc[:, k]; v = loc[:, (k + 2) % 3] - loc[:, k]; cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        cot[:, k] = (u * v).sum(1) / np.maximum(np.abs(cr), 1e-12)
    cot = np.clip(cot, 1e-3, 1e3)
    E_i = np.concatenate([T[:, (k + 1) % 3] for k in range(3)]); E_j = np.concatenate([T[:, (k + 2) % 3] for k in range(3)]); w = 0.5 * np.concatenate([cot[:, k] for k in range(3)])
    A = coo_matrix((np.r_[w, w], (np.r_[E_i, E_j], np.r_[E_j, E_i])), shape=(n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel()
    L = (diags(deg) - A).tocsr(); pin = int(T[0, 0]); free = np.setdiff1d(np.arange(n), [pin]); solve = factorized(L[free][:, free].tocsc())
    U = np.asarray(init, float).copy()
    for _ in range(iters):
        S = np.zeros((nt, 2, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3; du = U[T[:, i]] - U[T[:, j]]; dx = loc[:, i] - loc[:, j]
            S += cot[:, k, None, None] * du[:, :, None] * dx[:, None, :]
        Uu, sg, Vt = np.linalg.svd(S); R = Uu @ Vt
        bad = np.linalg.det(R) < 0; Uu[bad, :, 1] *= -1; R = Uu @ Vt
        rhs = np.zeros((n, 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3; dx = loc[:, i] - loc[:, j]; r = 0.5 * cot[:, k, None] * np.einsum("tab,tb->ta", R, dx)
            np.add.at(rhs, T[:, i], r); np.add.at(rhs, T[:, j], -r)
        rhs = rhs[free] - np.asarray(L[free][:, [pin]] @ U[[pin]])
        U[free, 0] = solve(rhs[:, 0]); U[free, 1] = solve(rhs[:, 1])
    return U


def _cap_flat(UV, T, sa_t, X3, dens_old):
    """the scalp cap (source arc < S_SPLIT + CAP_MARGIN) flattened as rigidly as possible, in game units, its long axis along x. -> (cap triangle indices, flat
    coordinates per triangle corner (m, 3, 2))"""
    m = np.where(sa_t < S_SPLIT + CAP_MARGIN)[0]; Tc = np.asarray(T)[m]; X3 = np.asarray(X3, float)
    # WELDED by position: the original layout has a seam inside the cap (coincident vertex copies); flattened apart, its two sides lay ~20 units apart and refined
    # styles' vertices near it landed on either side (stretched / dark triangles at the crown, 2026-10-16). Welded the cap is a disk with 2 holes (the lekku roots).
    _, g = np.unique(np.round(X3, 4), axis=0, return_inverse=True); g = g.ravel(); rep = np.zeros(g.max() + 1, int); rep[g] = np.arange(len(g))
    vs, inv = np.unique(g[Tc].ravel(), return_inverse=True); Tl = inv.reshape(Tc.shape); vs = rep[vs]
    UVv = np.asarray(UV, float)[vs]; flat = arap_flatten(X3[vs], Tl, UVv / dens_old)
    c = flat - flat.mean(0); w, V = np.linalg.eigh(np.cov(c.T)); ax = V[:, 1]; R = np.array([[ax[0], ax[1]], [-ax[1], ax[0]]]); flat = c @ R.T
    if np.corrcoef(flat[:, 0], UVv[:, 0])[0, 1] < 0: flat[:, 0] *= -1
    if np.corrcoef(flat[:, 1], UVv[:, 1])[0, 1] < 0: flat[:, 1] *= -1
    flat -= flat.min(0); return m, flat[Tl]


def _cap_components(flat_t):
    """the flattened cap cut into CAP_SLABS slabs across its long axis: ([(triangle positions in the cap list, flat bbox)], cuts)"""
    x0, x1 = flat_t[:, :, 0].min(1), flat_t[:, :, 0].max(1); edges = np.linspace(x0.min(), x1.max(), CAP_SLABS + 1); cuts = edges[1:-1]; out = []
    for j in range(CAP_SLABS):                                                                  # a slab also covers CAP_PAD past its cuts (a triangle of a refined style
        tri = np.where((x1 >= edges[j] - CAP_PAD) & (x0 <= edges[j + 1] + CAP_PAD))[0]; u = flat_t[tri].reshape(-1, 2)   # near a cut lies wholly in its slab)
        out.append((tri, (float(u[:, 0].min()) - CAP_PAD, float(u[:, 1].min()) - CAP_PAD, float(u[:, 0].max()) + CAP_PAD, float(u[:, 1].max()) + CAP_PAD)))
    return out, cuts.tolist()


def _raster_tris(P2, T, w, h, cell):
    from PIL import Image, ImageDraw
    im = Image.new("L", (int(np.ceil(w / cell)) + 1, int(np.ceil(h / cell)) + 1), 0); d = ImageDraw.Draw(im)
    for t in T: d.polygon([(P2[i, 0] / cell, P2[i, 1] / cell) for i in t], fill=1, outline=1)
    return np.array(im, bool)


def _dilate(M, r):
    from scipy.ndimage import binary_dilation
    M = np.pad(M, r); return binary_dilation(M, iterations=r) if r else M


def _pack(pieces, G):
    """greedy bottom-left packing of boolean cell masks (already padded). pieces: [(mask)] -> [(rot, row, col)] or None"""
    from scipy.signal import fftconvolve
    occ = np.zeros((G, G), np.float32); out = [None] * len(pieces)
    order = sorted(range(len(pieces)), key=lambda i: -pieces[i].sum())
    for i in order:
        best = None
        for rot in range(4):
            M = _rot_mask(pieces[i], rot)
            if M.shape[0] > G or M.shape[1] > G: continue
            ov = fftconvolve(occ, M[::-1, ::-1].astype(np.float32), mode="valid")
            ok = np.argwhere(ov < 0.5)
            if not len(ok): continue
            r, c = ok[np.lexsort((ok[:, 1], ok[:, 0] + M.shape[0]))][0]          # lowest bottom edge, then leftmost
            sc = (r + M.shape[0], c)
            if best is None or sc < best[0]: best = (sc, rot, r, c, M)
        if best is None: return None
        _, rot, r, c, M = best; occ[r:r + M.shape[0], c:c + M.shape[1]] += M; out[i] = (rot, int(r), int(c))
    return out


def make_plan(UV, T, sa_t, X3, sex):
    """the packing for the strips + the scalp cap (flattened, cut into slabs) of the shell (old UV, T, per-triangle source arc sa_t, 3D positions X3)"""
    T = np.asarray(T); UV = np.asarray(UV, float); X3 = np.asarray(X3, float)
    mc = sa_t < S_SPLIT
    e1, e2 = UV[T[mc, 1]] - UV[T[mc, 0]], UV[T[mc, 2]] - UV[T[mc, 0]]; auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    a3 = 0.5 * np.linalg.norm(np.cross(X3[T[mc, 1]] - X3[T[mc, 0]], X3[T[mc, 2]] - X3[T[mc, 0]]), axis=1).sum(); dens_old = np.sqrt(auv / a3)   # old UV units per unit
    cap_m, flat_t = _cap_flat(UV, T, sa_t, X3, dens_old); caps, cap_cuts = _cap_components(flat_t)
    G = SIZE // CELL; pc = PAD // CELL
    best = None; au = A_UNSHARE.get(sex)
    for k in (2, 3, 4):
        cuts = np.linspace(au or A_START, A_REP, k + 1)
        if au: cuts = np.r_[A_START, cuts]                                                       # v9: segment 0 = the hairline band, one piece per lekku
        def attempt(D):
            masks, meta = [], []
            for j in range(len(cuts) - 1):                                                       # v7: both lekku share the strips (v9: not segment 0)
                for own in ((1, -1) if au and j == 0 else (0,)):
                    a0, a1 = cuts[j], cuts[j + 1]; w, h = strip_dims(a0, a1, D, sex)
                    rows = int(np.ceil(h / CELL)); aa = a0 - CUT_MARGIN + (np.arange(rows) + 0.5) * CELL / D
                    half = Wrow(aa, sex) * D / 2 + CELL; xs = (np.arange(int(np.ceil(w / CELL))) + 0.5) * CELL
                    M = np.abs(xs[None, :] - w / 2) <= half[:, None]
                    masks.append(_dilate(M, pc)); meta.append(dict(kind="strip", sex=sex, side=0, lekku=own, seg=j, a0=float(a0), a1=float(a1), w=w, h=h))
            s = D                                                                              # the flattened cap is in game units
            for ci, (tri, bb) in enumerate(caps):
                P2 = ((flat_t[tri] - np.array(bb[:2])) * s).reshape(-1, 2); w, h = (bb[2] - bb[0]) * s, (bb[3] - bb[1]) * s
                masks.append(_dilate(_raster_tris(P2, np.arange(len(P2)).reshape(-1, 3), w, h, CELL), pc)); meta.append(dict(kind="cap", sex=sex, comp=ci, bbox=list(bb), s=float(s), w=float(w), h=float(h)))
            pl = _pack(masks, G)
            if pl is None: return None
            for m_, (rot, r, c) in zip(meta, pl): m_.update(rot=int(rot), ox=float((c + pc) * CELL), oy=float((r + pc) * CELL))
            return meta
        lo, hi, got = 30.0, 200.0, None
        while hi - lo > 0.25:
            mid = (lo + hi) / 2; r = attempt(mid)
            if r is None: hi = mid
            else: lo, got = mid, r
        if got is not None and (best is None or lo > best["D"]): best = dict(D=lo, k=k, cuts=cuts.tolist(), pieces=got)
    best.update(version=9 if au else 7, a_unshare=au, a_rep=A_REP, sex=sex, size=SIZE, dens_old=float(dens_old), caps=[list(bb) for _, bb in caps], cap_cuts=cap_cuts,
                cap_tris=[np.round(flat_t[tri], 5).tolist() for tri, _ in caps],                         # the cap slabs' triangles (flat, game units): their footprints, for the textures
                cap_map=dict(old=np.round(UV[T[cap_m]], 6).tolist(), flat=np.round(flat_t, 5).tolist(),       # source cap triangles: original-layout UV,
                             x3=np.round(X3[T[cap_m]], 5).tolist()))                                    # flat cap coordinates, 3D corners (per triangle)
    return best


_CAPLOOK = {}


def cap_flat(X3, sex):
    """flat cap coordinates (game units) of points on the source shell's cap (3D, the source frame: the refined source mesh Xm): projected onto the nearest
    source cap triangle and interpolated there. (By position, not by the original-layout UV: that layout's islands touch where the 3D surface does not, and a
    lookup there sent a few crown vertices to the wrong place = dark / stretched triangles, 2026-10-16.)"""
    from scipy.spatial import cKDTree
    if sex not in _CAPLOOK:
        P = plan(sex); X = np.array(P["cap_map"]["x3"]); Fl = np.array(P["cap_map"]["flat"]); _CAPLOOK[sex] = (X, Fl, cKDTree(X.mean(1)))
    X, Fl, tree = _CAPLOOK[sex]; q = np.asarray(X3, float).reshape(-1, 3); k = min(12, len(X)); _, cand = tree.query(q, k=k)
    a, b, c = X[cand, 0], X[cand, 1], X[cand, 2]; e0, e1, w = b - a, c - a, q[:, None, :] - a
    d00 = (e0 * e0).sum(-1); d01 = (e0 * e1).sum(-1); d11 = (e1 * e1).sum(-1); d20 = (w * e0).sum(-1); d21 = (w * e1).sum(-1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-18, 1e-18, d00 * d11 - d01 * d01)
    l1 = (d11 * d20 - d01 * d21) / den; l2 = (d00 * d21 - d01 * d20) / den; l0 = 1 - l1 - l2
    L = np.stack([l0, l1, l2], -1); Lc = np.clip(L, 0, None); Lc /= np.maximum(Lc.sum(-1, keepdims=True), 1e-12)
    proj = Lc[..., 0:1] * a + Lc[..., 1:2] * b + Lc[..., 2:3] * c; dist = np.linalg.norm(proj - q[:, None, :], axis=-1)
    best = np.argmin(dist, 1); r = np.arange(len(q)); t = cand[r, best]
    return (Lc[r, best][:, :, None] * Fl[t]).sum(1)


_PLAN = {}


def plan(sex):
    """the stored plan of a sex (data/lekku_layout_v6_<sex>.json); made from that sex's source shell when missing"""
    if sex not in _PLAN:
        path = plan_path(sex)
        if not os.path.exists(path):
            import lekku_pose as LP
            if sex == "male":
                import male_lekku as ML
                inp = ML.load_male_inputs()
            else: inp = LP.load_inputs()
            X = np.asarray(inp["X"], float); T = np.asarray(inp["T"]); lay = Layout(inp, need_plan=False)
            sa = lay.source_arc(X, lay.kv0, lay.side0); pl = make_plan(np.asarray(inp["shell"].uvs, float), T, sa[T].mean(1), X, sex)
            os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(pl, open(path, "w"), indent=1)
        _PLAN[sex] = json.load(open(path))
    return _PLAN[sex]


# ----------------------------------------------------------------------------------------------------------------------------------------- per shell
class Layout:
    """the source side of the layout for one lekku shell (female / male): source centre lines (source arc of any refined vertex) and the 'around' lines of the
    original layout (which side of the tube's seam a seam copy belongs to)"""

    def __init__(self, inp, ds=0.2, need_plan=True):
        import lekku_pose as LP
        from scipy.spatial import cKDTree
        X = np.asarray(inp["X"], float); UV = np.asarray(inp["shell"].uvs, float)
        lk = LP.Lekku(X, inp["T"], ds=ds); self.P0 = {sd: lk.sides[sd]["P"] for sd in (1, -1)}; self.s0 = {sd: lk.sides[sd]["s"] for sd in (1, -1)}
        allP = np.vstack([self.P0[1], self.P0[-1]]); lab = np.r_[np.ones(len(self.P0[1]), int), -np.ones(len(self.P0[-1]), int)]; idx = np.r_[np.arange(len(self.P0[1])), np.arange(len(self.P0[-1]))]
        _, near = cKDTree(allP).query(X); sidev, kv = lab[near], idx[near]; self.side0, self.kv0 = sidev, kv
        sa = self.source_arc(X, kv, sidev)
        self.band = {}
        for sd in (1, -1):                                                                   # the 'around' line of every source slice (original layout)
            k = (sidev == sd) & (sa > S_SPLIT - 6); a = sa[k]; uv = UV[k]; prev = None; rows = []
            for c0 in np.arange(np.floor(a.min()), np.ceil(a.max()) + 0.5, 0.5):
                q = np.abs(a - c0) < 0.75
                if q.sum() < 5: continue
                uq = uv[q]; c = uq.mean(0); w, V = np.linalg.eigh(np.cov((uq - c).T)); ax = V[:, 1]
                if prev is None: ax = ax if ax[0] >= 0 else -ax
                elif ax @ prev < 0: ax = -ax
                prev = ax; p = (uq - c) @ ax; rows.append([c0, c[0], c[1], ax[0], ax[1], p.min(), p.max()])
            self.band[sd] = np.array(rows)
        self.sex = "male" if "X_female" in inp else "female"                                      # male_lekku.load_male_inputs() keeps the female shell as X_female
        self.plan = plan(self.sex) if need_plan else None

    def source_arc(self, Xm, kv, sidev):
        out = np.zeros(len(Xm))
        for sd in (1, -1):
            m = np.where(sidev == sd)[0]; A = self.P0[sd]; k = kv[m]; t0 = _tangents(A)
            out[m] = self.s0[sd][k] + ((Xm[m] - A[k]) * t0[k]).sum(1)
        return out

    def pose_arc(self, Xm, kv, sidev, Pn):
        out = np.zeros(len(Xm))
        for sd in (1, -1):
            m = np.where(sidev == sd)[0]
            if not len(m): continue
            A, B = self.P0[sd], np.asarray(Pn[sd], float); k = kv[m]; t0 = _tangents(A)
            dt = ((Xm[m] - A[k]) * t0[k]).sum(1); k1, k2 = np.maximum(k - 1, 0), np.minimum(k + 1, len(A) - 1)
            stretch = np.linalg.norm(B[k2] - B[k1], axis=1) / np.maximum(np.linalg.norm(A[k2] - A[k1], axis=1), 1e-9)
            out[m] = _arcs(B)[k] + dt * stretch
        return out

    def around_old(self, uv_old, sarc, sidev):
        """position across the strip in the ORIGINAL layout (0..1 between the tube's seam copies)"""
        phi = np.zeros(len(sarc))
        for sd in (1, -1):
            m = sidev == sd; B = self.band[sd]; a = sarc[m]
            if not m.any(): continue
            c = np.stack([np.interp(a, B[:, 0], B[:, 1]), np.interp(a, B[:, 0], B[:, 2])], 1)
            ax = np.stack([np.interp(a, B[:, 0], B[:, 3]), np.interp(a, B[:, 0], B[:, 4])], 1); ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
            p = ((uv_old[m] - c) * ax).sum(1); ctr, lo_, hi_ = [], [], []
            for c0 in np.arange(np.floor(a.min()), np.ceil(a.max()) + 0.25, 0.25):
                q = np.abs(a - c0) < 0.5
                if q.sum() >= 3: ctr.append(c0); lo_.append(p[q].min()); hi_.append(p[q].max())
            lo, hi = np.interp(a, ctr, lo_), np.interp(a, ctr, hi_)
            phi[m] = (p - lo) / np.maximum(hi - lo, 1e-6)
        return np.clip(phi, 0, 1)


# ----------------------------------------------------------------------------------------------------------------------------------------- per style
def harmonic(X, T, fixed_idx, fixed_val):
    """harmonic function on the mesh (positive cotangent weights) with the given Dirichlet values; vertices not in T get nan"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    X = np.asarray(X, float); T = np.asarray(T, int); n = len(X); I, J, Wt = [], [], []
    for k in range(3):
        i, j, o = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = X[i] - X[o], X[j] - X[o]; cr = np.linalg.norm(np.cross(u, v), axis=1)
        cot = (u * v).sum(1) / np.maximum(cr, 1e-12); I += [i, j]; J += [j, i]; Wt += [cot / 2, cot / 2]
    I, J, Wt = np.concatenate(I), np.concatenate(J), np.concatenate(Wt)
    Wt = np.maximum(Wt, 1e-3 * max(float(np.median(np.abs(Wt))), 1e-9))                          # positive weights: a convex-combination map, no fold-overs
    A = coo_matrix((Wt, (I, J)), shape=(n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel()
    used = np.zeros(n, bool); used[T.ravel()] = True; fixed = np.zeros(n, bool); fixed[fixed_idx] = True; val = np.zeros(n); val[fixed_idx] = fixed_val
    free = np.where(used & ~fixed)[0]; fx = np.where(fixed)[0]
    from scipy.sparse import diags
    L = (diags(deg) - A).tocsr(); out = np.full(n, np.nan); out[fx] = val[fx]
    if len(free): out[free] = spsolve(L[free][:, free].tocsc(), -(L[free][:, fx] @ val[fx]))
    return out


CAP0 = 100


def _smooth_along(X, g, idx, val, sigma=1.5):
    """values on the seam vertices idx, smoothed along the seam line (ordered by value, gaussian in 3D distance along the line) and made non-decreasing;
    copies at one position (g = position group) share one value"""
    grp, inv = np.unique(g[idx], return_inverse=True)
    gv = np.bincount(inv, val) / np.bincount(inv); gp = np.array([X[idx[inv == k][0]] for k in range(len(grp))])
    o = np.argsort(gv); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gp[o], axis=0), axis=1))]
    w = np.exp(-0.5 * ((t[:, None] - t[None, :]) / sigma) ** 2); sm = (w @ gv[o]) / w.sum(1)
    sm = np.maximum.accumulate(sm); out = np.empty(len(grp)); out[o] = sm
    return out[inv]


def tri_islands(T, sarc, parc, sidev, cuts, flat, cap_cuts):
    """island of every triangle: CAP0 + slab = scalp cap (mean source arc < S_SPLIT; slab by its flat x), else side * (1 + piece index + MIRL * mirrored):
    the piece by the triangle's TEXTURE arcs (a triangle past A_REP is mirrored as a whole, its own island: no triangle folds over the mirror line)"""
    a = sarc[T].mean(1); s = np.sign(sidev[T].sum(1)); s[s == 0] = 1
    mir = parc[T].mean(1) > A_REP; ta = tex_arc(parc[T], mir[:, None])
    seg = np.clip(np.searchsorted(np.asarray(cuts[1:-1]), ta.mean(1), side="right"), 0, len(cuts) - 2)
    lo, hi = ta.min(1), ta.max(1); c = np.asarray(cuts, float)                                   # a long triangle near a cut: the piece that holds all its corners
    fits = lambda j: (lo >= c[j] - CUT_MARGIN + 0.1) & (hi <= c[j + 1] + CUT_MARGIN - 0.1)
    for j in range(len(cuts) - 1): seg = np.where(~fits(seg) & fits(np.full_like(seg, j)), j, seg)
    slab = np.searchsorted(np.asarray(cap_cuts), flat[T].mean(1)[:, 0])
    return np.where(a < S_SPLIT, CAP0 + slab, s * (1 + seg + MIRL * mir)).astype(int)


def split_islands(T, isl):
    """one vertex per (vertex, island): -> T2, src (original index of every new vertex), island of every new vertex"""
    T = np.asarray(T, int); K = 2 * (np.abs(isl).max() + 2); key = T * K + (isl[:, None] + K // 2)
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    return inv.reshape(T.shape), uk // K, uk % K - K // 2


def _fix_flips(UV, T, lab, X=None, iters=150):
    """last resort: relax the UVs around flipped / zero-area triangles of the STRIP islands (against the island's majority orientation). Interior vertices move to the
    mean of their neighbours; island-border vertices only to the mean of their two BORDER neighbours (straightens the jagged ring - triangle-level islands - without
    moving the border off its line). Triangles with (almost) no area in 3D are ignored. -> UV, number of bad triangles before"""
    UV = UV.copy(); n = len(UV)
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); ue, cnt = np.unique(E, axis=0, return_counts=True)
    border = np.zeros(n, bool); be = ue[cnt == 1]; border[be.ravel()] = True
    nb = [[] for _ in range(n)]; bnb = [[] for _ in range(n)]
    for a, b in ue: nb[a].append(b); nb[b].append(a)
    for a, b in be: bnb[a].append(b); bnb[b].append(a)
    tl = lab[T[:, 0]]; strips = [l for l in np.unique(tl) if abs(l) < CAP0]; first = None
    real = np.ones(len(T), bool)
    if X is not None:
        a3 = 0.5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); real = a3 > 1e-4 * np.median(a3)
    for _ in range(iters):
        e1, e2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]; sa = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        bad = np.zeros(len(T), bool)
        for l in strips:
            m = tl == l; maj = np.sign(np.median(sa[m])); bad |= m & real & ((np.sign(sa) != maj) | (np.abs(sa) < 1e-13))
        if first is None: first = int(bad.sum())
        if not bad.any(): break
        grow = set(np.unique(T[bad].ravel()).tolist())
        for _r in range(3): grow |= {w for v in list(grow) for w in nb[v]}
        for v in grow:
            if not border[v]: UV[v] = UV[nb[v]].mean(0)
            elif len(bnb[v]) == 2: UV[v] = 0.5 * UV[v] + 0.25 * (UV[bnb[v][0]] + UV[bnb[v][1]])
    return UV, first


def build(layout, Xm, T, uv_old, kv, sidev, Pn, Y=None):
    """the layout for one posed style. Xm / T / uv_old / kv / sidev: the (refined) source mesh and its centre mapping; Pn: posed centre lines.
    -> (T2, src, UV2): new triangles, original index of every vertex (island borders duplicated), new UVs"""
    P = layout.plan; D = P["D"]; cuts = P["cuts"]; Xm = np.asarray(Xm, float)
    T = np.asarray(T, int); uv_old = np.asarray(uv_old, float); n = len(Xm)
    Xg = Xm if Y is None else np.asarray(Y, float)                                                # the harmonic maps are solved on the POSED shape (bends, flattening by the body)
    sarc = layout.source_arc(Xm, kv, sidev); parc = np.clip(layout.pose_arc(Xm, kv, sidev, Pn), A_START - CUT_MARGIN + 0.05, A_END + CUT_MARGIN - 0.05)
    flat = cap_flat(Xm, layout.sex)                                                                      # (only used on the cap)
    isl = tri_islands(T, sarc, parc, sidev, cuts, flat, P["cap_cuts"])                                         # (cap vs strips; the strip pieces again below, by the final arc)
    # around (phi) and along (parc) are both HARMONIC on each strip: phi = 0 / 1 on the two sides of the tube's own seam (its duplicated vertices; the original
    # layout tells the sides apart), parc = the posed arc of the centre line at the seam vertices' source arc (monotone), free everywhere else. On a tube that
    # gives smooth cylinder coordinates: no folds at the scalp ring or where the projection onto the centre line is noisy (flipped triangles, v2).
    phi = np.full(n, 0.5); pold = layout.around_old(uv_old, sarc, sidev)
    _, g = np.unique(np.round(Xm, 4), axis=0, return_inverse=True); g = g.ravel()
    for side in (1, -1):
        Ts = T[(np.abs(isl) < CAP0) & (np.sign(isl) == side)]
        if not len(Ts): continue
        vs = np.unique(Ts.ravel()); cnt = np.bincount(g[vs], minlength=g.max() + 1); seam = vs[cnt[g[vs]] > 1]
        fi, fv = [], []
        for grp in np.unique(g[seam]):
            mem = seam[g[seam] == grp]; o = mem[np.argsort(pold[mem])]
            fi += [o[0]] + list(o[1:]); fv += [0.0] + [1.0] * (len(o) - 1)
        if len(fi) < 4: continue
        fi = np.array(fi); h = harmonic(Xg, Ts, fi, np.array(fv)); ok = ~np.isnan(h); phi[ok] = h[ok] if side == 1 else 1.0 - h[ok]   # v8: the side -1 lekku reads the shared strips
                                                                                      # MIRRORED, so a shared texel is a mirror pair (same place on both lekku; v7 paired one lekku's
                                                                                      # inner side with the other's outer side: the hairline colour could not match on both, 2026-10-26)
        Fc = lambda sa_: np.interp(sa_, layout.s0[side], _arcs(np.asarray(Pn[side], float)))           # posed arc of the centre line at a source arc (monotone)
        ring = np.intersect1d(vs, np.unique(T[np.abs(isl) >= CAP0].ravel())); ring = np.setdiff1d(ring, fi)   # the strip's border with the scalp cap
        sa_seam = _smooth_along(Xm, g, fi, np.maximum(sarc[fi], S_SPLIT))                              # the projection's source arc jitters along the seam (zigzag wrinkles, 2026-10-16)
        hv = harmonic(Xg, Ts, np.r_[fi, ring], np.r_[Fc(sa_seam), np.full(len(ring), Fc(S_SPLIT))])   # the ring is ONE arc: nothing folds back over it
        ok = ~np.isnan(hv); parc[ok] = np.clip(hv[ok], A_START - CUT_MARGIN + 0.05, A_END + CUT_MARGIN - 0.05)
    isl = tri_islands(T, sarc, parc, sidev, cuts, flat, P["cap_cuts"])
    T2, src, lab = split_islands(T, isl); UV = np.zeros((len(src), 2))
    pieces = P["pieces"]
    al = np.abs(lab); strip = al < CAP0; segv = (al - 1) % MIRL; mirv = (al - 1) // MIRL == 1
    for p in pieces:
        if p["kind"] != "strip": continue
        m = strip & (segv == p["seg"])                                                                     # both lekku, straight and mirrored parts
        if p.get("lekku"): m &= np.sign(lab) == p["lekku"]                                                 # v9: that lekku's own hairline piece
        if not m.any(): continue
        tv = np.clip(tex_arc(parc[src[m]], mirv[m]), p["a0"] - CUT_MARGIN + 0.05, p["a1"] + CUT_MARGIN - 0.05)   # no corner outside its piece (long triangles)
        lx, ly = strip_local(p, np.clip(phi[src[m]], 0, 1), tv, D); x, y = to_tex(p, lx, ly); UV[m] = np.stack([x, y], 1) / SIZE
    for p in pieces:
        if p["kind"] != "cap": continue
        m = lab == CAP0 + p["comp"]
        if not m.any(): continue
        lx, ly = cap_local(p, flat[src[m]]); x, y = to_tex(p, lx, ly); UV[m] = np.stack([x, y], 1) / SIZE
    UV, _ = _fix_flips(UV, T2, lab, Xm[src])
    return T2, src, UV


def report(UV, T):
    """(flipped triangles, zero-area triangles, used fraction) of a laid-out mesh"""
    UV = np.asarray(UV, float); T = np.asarray(T); e1, e2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]; sa = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    return int((np.sign(sa) != np.sign(np.median(sa))).sum()), int((np.abs(sa) < 1e-12).sum()), float(np.abs(sa).sum() / 2)
