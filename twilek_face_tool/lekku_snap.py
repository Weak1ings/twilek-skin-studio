#!/usr/bin/env python3
"""
lekku_snap - make pieces (straps, caps, wraps) sit exactly on the Twi'lek lekku shell: no gaps, nothing under the skin.

Everything here is computed OFFLINE and baked into the NIF. The game does not snap anything at run time, so results do not follow
face morphs, and they must be regenerated if the lekku shell changes. (Skinning is separate: give the piece the same bone weights as
the shell and it will move with it.)

Two commands
  fit    Push the vertices of a piece OUT of the shell (and optionally the head) until every vertex is at least --lift above the
         surface. Seam-duplicate vertices stay welded. Optional --pull pulls floating vertices (within --pull-range) down to --lift.
  remap  Re-fit a piece that was modelled for an OLD lekku (e.g. Aayla's original ribbons) onto the NEW shell, keeping its pattern:
         each vertex is described by (position along the lekku, angle around it, height above the surface) on the old lekku and
         rebuilt with the same three numbers on the new one.

Examples (paths relative to the mod folder):
  python lekku_snap.py fit   --shell-nif meshes/Twilek/LynMeLekku.nif --shell-shape Lekku \\
         --piece-nif meshes/Twilek/Helm.nif --piece-shape Object001 --lift 0.12 --out out/Helm.nif
  python lekku_snap.py remap --old-nif _PRE/Twi'lekMesh.nif --old-shape Object001 \\
         --new-nif meshes/Twilek/LynMeLekku.nif --new-shape Lekku \\
         --piece-nif _PRE/Twi'lekMesh.nif --piece-shape Helmet --components 700 900 --out out/Twi'lekMesh.nif

The shell/lekku triangle winding must point OUTWARD (it does in this mod); use --flip if a shell is inside-out.
Requires numpy, scipy and PyNifly (bundled in ./pynlib, see twilek_face_tool.py).
"""
import argparse, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SKIN_SCALE = 1.08695650100708                                                      # head-bone skin transform of the Twi'lek hair/armour parts (exact values from LynMeLekku.nif, incl. its ~0.6 degree rotation)
SKIN_T = np.array([-0.16735405, 1.66805542, -131.21156311])
SKIN_R = np.array([[0.9999455213546753, -0.010377634316682816, 0.001154994941316545], [0.010378699749708176, 0.9999457001686096, -0.0009191989665850997], [-0.001145393238402903, 0.0009311608737334609, 0.999998927116394]])
to_head = lambda P: np.asarray(P, float) @ SKIN_R.T * SKIN_SCALE + SKIN_T
from_head = lambda X: ((np.asarray(X, float) - SKIN_T) / SKIN_SCALE) @ SKIN_R

# ----------------------------------------------------------------------------------------------------- basic geometry
def weld_ids(P, tol=3):
    _, g = np.unique(np.round(P, tol), axis=0, return_inverse=True); return g.ravel()

def components(P, T):
    g = weld_ids(P); par = list(range(g.max() + 1))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b, c in g[T]:
        par[f(a)] = f(b); par[f(b)] = f(c)
    return np.array([f(x) for x in g])

class Surface:
    """Triangle soup with outward normals: nearest-point samples (for fitting) and exact ray queries (for snapping)."""
    def __init__(self, X, T, flip=False, n=6):
        self.X, self.T = np.asarray(X, float), np.asarray(T)
        a = self.X[self.T[:, 0]]; self.e1 = self.X[self.T[:, 1]] - a; self.e2 = self.X[self.T[:, 2]] - a; self.a = a
        fn = np.cross(self.e1, self.e2); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        self.fn = -fn if flip else fn
        g = weld_ids(self.X); N = np.zeros((g.max() + 1, 3))
        for k in range(3): np.add.at(N, g[self.T[:, k]], np.cross(self.e1, self.e2))
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); self.vn = (-N if flip else N)[g]
        pts, nr = [], []
        for t in self.T:
            p0, p1, p2 = self.X[t]; q0, q1, q2 = self.vn[t]
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    u, v = i / n, j / n; w = 1 - u - v; pts.append(p0 * w + p1 * u + p2 * v); q = q0 * w + q1 * u + q2 * v; nr.append(q / max(np.linalg.norm(q), 1e-9))
        self.P, self.N = np.array(pts), np.array(nr); self.tree = cKDTree(self.P)

    def gap(self, X):
        """signed height of points above the nearest surface sample (negative = under the skin) and the distance to it"""
        d, i = self.tree.query(X); return ((X - self.P[i]) * self.N[i]).sum(1), d

    def ray(self, c, d, tmin, tmax):
        """first wall hit of the ray c + t*d (smallest t in [tmin,tmax]; the ray starts inside the tube); returns (point, outward normal) or None. Moller-Trumbore."""
        h = np.cross(d, self.e2); a = (self.e1 * h).sum(1); ok = np.abs(a) > 1e-9
        f = np.where(ok, 1.0 / np.where(ok, a, 1), 0); s = c - self.a; u = f * (s * h).sum(1); q = np.cross(s, self.e1)
        v = f * (q * d).sum(1); t = f * (self.e2 * q).sum(1)
        m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > tmin) & (t < tmax)
        if not m.any(): return None
        k = np.where(m)[0][np.argmin(t[m])]; n = self.fn[k] * (1 if self.fn[k] @ d > 0 else -1); return c + d * t[k], n

# ----------------------------------------------------------------------------------------------------- fit (push out / pull in)
def sub_tris(T, sel):
    """triangles of the selected vertices, renumbered to the selection"""
    idx = -np.ones(len(sel), int); idx[sel] = np.arange(sel.sum()); return idx[T[sel[T].all(1)]]

def _nbrs(T, n):
    nb = [set() for _ in range(n)]
    for a, b, c in T: nb[a].update((b, c)); nb[b].update((a, c)); nb[c].update((a, b))
    return [np.array(sorted(s)) for s in nb]

def fit(X, T, surfaces, lift=0.1, contact=1.6, passes=4, blur_iters=4, pull_range=0.0, only=None):
    """Move vertices along the surface normal until they sit >= lift above every surface; weld-safe. only: bool mask of movable verts."""
    X = np.asarray(X, float).copy(); n = len(X); mov = np.ones(n, bool) if only is None else only
    g = weld_ids(X); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float)
    wavg = lambda A: (np.array([np.bincount(g, A[:, k], ng) for k in range(A.shape[1])]).T / cnt[:, None])[g]
    nb = _nbrs(T, n)
    def blur(F, it):
        F = F.copy()
        for _ in range(it):
            G = np.array([F[q].mean(0) if len(q) else F[i] for i, q in enumerate(nb)]); F = np.where(mov.reshape((-1,) + (1,) * (F.ndim - 1)), G, F)
        return F
    lifts = list(lift) if hasattr(lift, "__len__") else [lift] * len(surfaces)                # lift may be one value or one per surface (body / head)
    for _ in range(passes):
        best = np.zeros(n); bdir = np.tile([0, 0, 1.0], (n, 1))
        for si, S in enumerate(surfaces):
            lift = lifts[si]; gp, d = S.gap(X); _, i = S.tree.query(X); nn = S.N[i]
            req = np.where(d < contact, np.maximum(lift - gp, 0.0), 0.0)             # push out only
            if pull_range > 0: req = np.where((gp > lift) & (gp < pull_range) & (d < contact), lift - gp, req)     # pull floating verts down
            upd = np.abs(req) > np.abs(best); best = np.where(upd, req, best); bdir = np.where(upd[:, None], nn, bdir)
        best = np.where(mov, best, 0.0)
        if np.abs(best).max() < 1e-4: break
        sm = np.where(best > 0, np.maximum(best, blur(best[:, None], blur_iters)[:, 0]), best)
        dr = blur(bdir * (best != 0)[:, None] + bdir * 1e-3, 2); dr /= np.maximum(np.linalg.norm(dr, axis=1, keepdims=True), 1e-9)
        X = wavg(X + dr * np.where(mov, sm, 0)[:, None])
    return X

# ----------------------------------------------------------------------------------------------------- lekku centreline (slab marching)
def centreline(V, side, step=0.8):
    """Centreline of one lekku from ROOT to TIP. V = candidate vertices (head space). Starts at the tip, repeatedly takes a thin slice
    perpendicular to the current direction, moves to its centre and updates the direction: follows the arch as well as the hanging part."""
    V = V[np.sign(V[:, 0]) == side]; tip = V[np.argmin(V[:, 2])]
    near = V[np.linalg.norm(V - tip, axis=1) < 7]; tg = near.mean(0) - tip; tg /= np.linalg.norm(tg)
    c = tip + tg * 2.2; R = 0.6; pts = [(c.copy(), R)]
    for _ in range(160):
        p = c + tg * step; rel = V - p; ax = rel @ tg; rad = np.linalg.norm(rel - np.outer(ax, tg), axis=1)
        for w in (0.55, 0.9, 1.4, 2.0):
            m = (np.abs(ax) < w) & (rad < max(2.8 * R, 2.2))
            if m.sum() >= 6: break
        if m.sum() < 6: break
        cn = V[m].mean(0); Rn = float(np.median(np.linalg.norm(V[m] - cn, axis=1)))
        if Rn > 6.5 or abs(cn[0]) < 1.6: break
        d = cn - c; dn = np.linalg.norm(d)
        if dn < 1e-3: break
        tg = 0.6 * tg + 0.4 * d / dn; tg /= np.linalg.norm(tg); c = cn; R = 0.7 * R + 0.3 * Rn; pts.append((c.copy(), R))
    C = np.array([np.append(p, r) for p, r in pts])[::-1]
    for _ in range(3): C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    Tn = np.gradient(C[:, :3], axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True); return C, Tn

class Axis:
    """arc-length parametrised centreline with a frame anchored to the INNER side (towards the head's middle) so angles are comparable
    between two different lekku meshes"""
    def __init__(self, V, side):
        self.side = side; self.C, self.T = centreline(V, side); seg = np.linalg.norm(np.diff(self.C[:, :3], axis=0), axis=1)
        self.s_root = np.concatenate([[0], np.cumsum(seg)]); self.L = self.s_root[-1]
        self.s = self.L - self.s_root                          # arc length from the TIP
    def at(self, u):
        """u = fraction from the tip (0 tip .. 1 root) -> centre, tangent (root->tip pointing), inner reference, e2, radius"""
        s = np.clip(u, 0, 1) * self.L; i = np.searchsorted(self.s[::-1], s); i = np.clip(len(self.s) - 1 - i, 0, len(self.s) - 2)   # segment i..i+1 (root->tip)
        s0, s1 = self.s[i], self.s[i + 1]; f = 0 if s0 == s1 else (s0 - s) / (s0 - s1)
        c = self.C[i, :3] * (1 - f) + self.C[i + 1, :3] * f; t = self.T[i] * (1 - f) + self.T[i + 1] * f; t /= np.linalg.norm(t); R = self.C[i, 3] * (1 - f) + self.C[i + 1, 3] * f
        inner = np.array([-self.side, 0, 0.0]); r = inner - t * (inner @ t)
        if np.linalg.norm(r) < 0.3: r = np.array([0, 1.0, 0]) - t * t[1]
        r /= np.linalg.norm(r); return c, t, r, np.cross(t, r), R
    def locate(self, v):
        """project a point on the polyline -> (u from tip, axial offset a, angle theta, radial distance h)"""
        P = self.C[:, :3]; A = P[:-1]; B = P[1:]; AB = B - A; ab2 = (AB * AB).sum(1)
        tt = np.clip(((v - A) * AB).sum(1) / np.maximum(ab2, 1e-12), 0, 1); Q = A + AB * tt[:, None]; k = np.argmin(np.linalg.norm(v - Q, axis=1))
        sloc = self.s[k] * (1 - tt[k]) + self.s[k + 1] * tt[k]; u = sloc / self.L
        c, t, r, e2, R = self.at(u); rel = v - c; a = rel @ t; rad = rel - t * a; th = np.arctan2(rad @ e2, rad @ r); return u, a, th, np.linalg.norm(rad)

# ----------------------------------------------------------------------------------------------------- remap
def settle(X, T, surface, h_target, lift=0.08, hmax=0.6, reach=3.0, blur_iters=2):
    """Slide vertices along the shell normal so each sits at h_target above the surface (clamped to [lift, hmax]); the correction
    is blurred over the mesh so strips don't kink, and seam duplicates stay welded. Only vertices within `reach` of the shell move."""
    X = np.asarray(X, float).copy(); gp, d = surface.gap(X); _, i = surface.tree.query(X); n = surface.N[i]
    corr = np.where(d < reach, np.clip(h_target, lift, hmax) - gp, 0.0); nb = _nbrs(T, len(X)); g = weld_ids(X); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng)
    for _ in range(blur_iters):
        corr = 0.5 * corr + 0.5 * np.array([corr[q].mean() if len(q) else corr[k] for k, q in enumerate(nb)])
        corr = (np.bincount(g, corr, ng) / np.maximum(cnt, 1))[g]
    return X + n * corr[:, None]

def _map_point(v, old_surface, new_surface, old_axes, new_axes, root_from, root_to):
    """One point (head space) from the old lekku to the new: (u, axial offset, angle, height) -> same numbers on the new axis,
    found with a ray against the shell. Between root_from and root_to (fractions of the length, 1 = root) it fades to a
    nearest-surface-point transfer, because the axis is ill-defined where the two lekku merge. Returns (point, ray_missed)."""
    side = 1 if v[0] > 0 else -1; ao, an = old_axes[side], new_axes[side]
    u, a, th, rad = ao.locate(v); c, t, r, e2, R = ao.at(u); d = np.cos(th) * r + np.sin(th) * e2
    ho = old_surface.ray(c + t * a, d, 0.1 * R, 3.0 * R + 3); miss = ho is None
    hh = rad - R if miss else (v - ho[0]) @ ho[1]
    c2, t2, r2, e22, R2 = an.at(u); d2 = np.cos(th) * r2 + np.sin(th) * e22
    hn = new_surface.ray(c2 + t2 * a, d2, 0.1 * R2, 3.0 * R2 + 3)
    Xa = (c2 + t2 * a + d2 * (R2 + hh)) if hn is None else hn[0] + hn[1] * hh
    w = float(np.clip((u - root_from) / max(root_to - root_from, 1e-6), 0, 1)); w = w * w * (3 - 2 * w)
    if w > 0:
        _, io = old_surface.tree.query(v); po, no = old_surface.P[io], old_surface.N[io]; h2 = (v - po) @ no
        _, jn = new_surface.tree.query(po); Xa = Xa * (1 - w) + (new_surface.P[jn] + new_surface.N[jn] * h2) * w
    return Xa, miss

def remap(Xp, old_surface, new_surface, old_axes, new_axes, root_from=0.68, root_to=0.80, landmarks=1200, smoothing=1.0, neighbors=60, T=None, hmax=0.6):
    """Carry the points Xp (head space; modelled for the old lekku) over to the new lekku. A set of landmark points on the old
    surface is mapped with _map_point, a smooth thin-plate field is fitted through them (old -> new), and the field moves Xp,
    so a strip deforms as one piece instead of every vertex jumping on its own. old_surface must contain only the lekku."""
    from scipy.interpolate import RBFInterpolator
    idx = np.linspace(0, len(old_surface.P) - 1, min(landmarks, len(old_surface.P))).astype(int); L0 = old_surface.P[idx]
    res = [_map_point(v, old_surface, new_surface, old_axes, new_axes, root_from, root_to) for v in L0]
    L1 = np.array([r[0] for r in res]); miss = sum(r[1] for r in res)
    F = RBFInterpolator(L0, L1 - L0, kernel="thin_plate_spline", smoothing=smoothing, neighbors=neighbors)
    Y = Xp + F(Xp)
    if T is not None:                                      # keep each vertex's height above the surface as it was on the old lekku
        Y = settle(Y, T, new_surface, old_surface.gap(Xp)[0], hmax=hmax)
    return Y, int(miss)

# ----------------------------------------------------------------------------------------------------- CLI
def _load(NifFile, path, shape):
    n = NifFile(path); s = [x for x in n.shapes if shape is None or x.name == shape]
    if not s: sys.exit(f"shape {shape!r} not in {path}: {[x.name for x in n.shapes]}")
    return n, s[0]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--shell-nif", required=True); f.add_argument("--shell-shape", default="Lekku")
    f.add_argument("--head-nif"); f.add_argument("--head-shape"); f.add_argument("--piece-nif", required=True); f.add_argument("--piece-shape", required=True)
    f.add_argument("--lift", type=float, default=0.12); f.add_argument("--contact", type=float, default=1.6); f.add_argument("--pull", type=float, default=0.0, help="also pull floating vertices within this height down to --lift")
    f.add_argument("--flip", action="store_true"); f.add_argument("--out", required=True)
    r = sub.add_parser("remap"); r.add_argument("--old-nif", required=True); r.add_argument("--old-shape", required=True)
    r.add_argument("--new-nif", required=True); r.add_argument("--new-shape", default="Lekku"); r.add_argument("--piece-nif", required=True); r.add_argument("--piece-shape", required=True)
    r.add_argument("--components", nargs=2, type=int, metavar=("MINV", "MAXV"), help="only remap connected pieces whose vertex count is in this range")
    r.add_argument("--lift", type=float, default=0.1, help="afterwards guarantee at least this height above the new shell"); r.add_argument("--flip", action="store_true"); r.add_argument("--out", required=True)
    for p in (f, r): p.add_argument("--pynifly"); p.add_argument("--dynamic", action="store_true", help="force BSDynamicTriShape (head parts); default keeps the source shape type")
    a = ap.parse_args()
    from twilek_face_tool import load_pynifly, rewrite_nif
    NifFile, NODEID_NONE = load_pynifly(a.pynifly)
    _, ps = _load(NifFile, a.piece_nif, a.piece_shape); X = to_head(ps.verts); T = np.array(ps.tris)
    if a.cmd == "fit":
        _, sh = _load(NifFile, a.shell_nif, a.shell_shape); surfs = [Surface(to_head(sh.verts), np.array(sh.tris), a.flip)]
        if a.head_nif:
            _, hd = _load(NifFile, a.head_nif, a.head_shape); surfs.append(Surface(np.array(hd.verts), np.array(hd.tris)))
        Y = fit(X, T, surfs, a.lift, a.contact, pull_range=a.pull)
    else:
        _, ol = _load(NifFile, a.old_nif, a.old_shape); _, nw = _load(NifFile, a.new_nif, a.new_shape)
        Vo, To = to_head(ol.verts), np.array(ol.tris); comp = components(Vo, To); ids, cn = np.unique(comp, return_counts=True)
        # biggest connected piece = the lekku (small pieces are ear fillers etc.)
        new_s = Surface(to_head(nw.verts), np.array(nw.tris), a.flip)
        To_t = To[comp[To[:, 0]] == ids[np.argmax(cn)]]; old_s = old_t = Surface(Vo, To_t, a.flip)       # lekku-only triangles; dense samples, so a sparse mesh still marches
        old_axes = {s: Axis(old_t.P, s) for s in (-1, 1)}; new_axes = {s: Axis(new_s.P, s) for s in (-1, 1)}
        print("lekku lengths (old/new):", {s: (round(old_axes[s].L, 1), round(new_axes[s].L, 1)) for s in (-1, 1)})
        pc = components(X, T); sel = np.ones(len(X), bool)
        if a.components:
            sel = np.zeros(len(X), bool)
            for c in np.unique(pc):
                n_ = (pc == c).sum()
                if a.components[0] <= n_ <= a.components[1]: sel |= pc == c
        Y = X.copy(); Y[sel], miss = remap(X[sel], old_s, new_s, old_axes, new_axes, T=sub_tris(T, sel)); print(f"remapped {sel.sum()} vertices ({miss} without a ray hit on the old lekku)")
        Y = fit(Y, T, [new_s], a.lift, only=sel)
    print("moved vertices:", int((np.linalg.norm(Y - X, axis=1) > 1e-4).sum()), "| max move %.2f" % np.linalg.norm(Y - X, axis=1).max())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rewrite_nif(NifFile, NODEID_NONE, a.piece_nif, a.out, {a.piece_shape: from_head(Y)}, dynamic=a.dynamic); print("wrote", a.out)

if __name__ == "__main__":
    main()
