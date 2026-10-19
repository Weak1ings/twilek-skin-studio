#!/usr/bin/env python3
"""
Twi'lek face tool - applies our face adjustments to an existing Twi'lek head.

What it does (all optional, each works from UNMODIFIED inputs and writes to a separate --out folder):
  1. EARS (mesh)     reshapes the ear domes into smooth rounded cones. The vertex count/order is unchanged, so
                     RaceMenu face morphs (.tri) keep working.
  2. EARS (normals)  re-bakes the ear area of the model-space normal map (femalehead_msn) so it shades as a smooth dome.
  3. EARS (diffuse)  removes the blotchy / stippled / block-compressed look from the ear islands of the diffuse, leaving
                     a light grain that matches the surrounding skin.
  4. FACEGEOM        applies the same ear change to baked NPC FaceGeom heads and points their normal map at the Twilek one.

Works at any texture resolution (tested 512 -> 4096). The head mesh must be the original 996-vertex Twi'lek head
(Skyrim SE format; an LE/BSTriShape or BSDynamicTriShape file is fine). It does NOT support other head topologies.

Example (Bijin skin set):
  python twilek_face_tool.py ^
     --head-nif "Twi'lekFHead.nif" ^
     --diffuse femalehead.dds --msn femalehead_msn.dds ^
     --facegeom-dir "FaceGeom\\Weak1ing's Twi'lek Race.esp" ^
     --texconv "E:\\Modlists\\SME\\tools\\Octagon\\texconv.exe" ^
     --out out_bijin

Output layout (copy straight over the mod folder):
  <out>/meshes/Twilek/<head nif name>
  <out>/meshes/actors/character/FaceGenData/FaceGeom/Weak1ing's Twi'lek Race.esp/<npc>.NIF
  <out>/textures/Twilek/<diffuse name>.dds, <msn name>.dds   (.png instead if no --texconv is given)

Requires: Python 3.10+, numpy, scipy, Pillow.  PyNifly's runtime is bundled in ./pynlib (BadDogSkyrim/PyNifly, MIT).
"""
import argparse, ctypes, os, struct, subprocess, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_dilation

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------------------- PyNifly loading
def load_pynifly(path=None):
    for p in (path, os.environ.get("PYNIFLY_LIB"), os.path.join(HERE, "pynlib")):
        if p and os.path.exists(os.path.join(p, "NiflyDLL.dll")):
            sys.path.insert(0, p)
            from pyn.pynifly import NifFile
            from pyn.nifconstants import NODEID_NONE
            return NifFile, NODEID_NONE
    sys.exit("PyNifly not found: pass --pynifly <folder containing pyn/ and NiflyDLL.dll> or set PYNIFLY_LIB")

# --------------------------------------------------------------------------------------- ear geometry
EAR_R, EAR_H, EAR_R_OUT, EAR_P, EAR_EPS = 1.7, 1.3, 3.0, 1.7, 0.38   # base radius, height, blend radius, profile exponent, tip roundness

def weld_groups(P):
    _, gid = np.unique(np.round(P, 3), axis=0, return_inverse=True); return gid.ravel()

def group_adjacency(gid, T):
    nb = [set() for _ in range(gid.max() + 1)]
    for a, b, c in T:
        ga, gb, gc = gid[a], gid[b], gid[c]
        nb[ga].update((gb, gc)); nb[gb].update((ga, gc)); nb[gc].update((ga, gb))
    for g in range(len(nb)): nb[g].discard(g)
    return [sorted(s) for s in nb]

def ear_frame(P, s):
    """Base plane, centre and axis of the ear on side s (+1/-1). Expects the stock Twi'lek head."""
    X = P.copy(); X[:, 0] *= s
    apex = np.argmax(X[:, 0]); C0 = np.array([5.3, 2.5, 1.8])
    for _ in range(3):
        r = np.hypot(X[:, 1] - C0[1], X[:, 2] - C0[2])
        ring = (r > 1.95) & (r < 2.8) & (X[:, 0] < 5.5) & (X[:, 0] > 3.5)
        A = np.c_[np.ones(ring.sum()), X[ring, 1], X[ring, 2]]; coef = np.linalg.lstsq(A, X[ring, 0], rcond=None)[0]
        rimv = (r > 1.3) & (r < 2.0) & (X[:, 0] > 5.0) & (X[:, 0] < 6.2)
        C0 = np.array([0, X[rimv, 1].mean(), X[rimv, 2].mean()]); C0[0] = coef[0] + coef[1] * C0[1] + coef[2] * C0[2]
    n = np.array([1, -coef[1], -coef[2]]); n /= np.linalg.norm(n)
    return dict(apex=apex, C0=C0, coef=coef, n=n)

def profile(rho, m=EAR_P, eps=EAR_EPS):
    """Rounded-tip cone that eases to ZERO slope at the base rim: (1-rho)^m. Larger eps = blunter, rounder tip."""
    re = np.sqrt(np.minimum(rho, 1.2) ** 2 + eps ** 2)
    return np.clip((1 - re) / (1 - eps), 0, 1) ** m

def rebuild_ear(P, T, gid, s, R, H, Rout, p, lean=0.5, layers=2, frame=None, extra=None):
    """frame: use this ear frame (dict with C0, a, e1, e2 - e.g. the 996 head's) instead of detecting it (needed for other heads, e.g. HD).
    extra: welded-group ids that also belong to the old ear (e.g. found from the UV footprint of the human ear); they are flattened too."""
    ng = gid.max() + 1
    G = np.zeros((ng, 3)); cnt = np.zeros(ng); np.add.at(G, gid, P); np.add.at(cnt, gid, 1); G /= cnt[:, None]
    X = G.copy(); X[:, 0] *= s
    if frame is not None:
        C0, a, e1, e2 = frame['C0'], frame['a'], frame['e1'], frame['e2']
    else:
        fr = ear_frame(P, s); C0 = fr['C0']
        a = X[np.argmax(X[:, 0])] - C0; a /= np.linalg.norm(a); a = a * lean + fr['n'] * (1 - lean); a /= np.linalg.norm(a)
        e1 = np.cross(a, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    u = X - C0; r = np.hypot(u @ e1, u @ e2)
    nbr = group_adjacency(gid, T)
    inreg = set(np.where((r < Rout) & (X[:, 0] > 3.6))[0])
    if extra is not None: inreg |= {g for g in extra if X[g, 0] > 2.5}
    fixed, frontier = set(), set(inreg)
    for _ in range(layers):
        nxt = {q for g in frontier for q in nbr[g] if q not in inreg and q not in fixed}
        fixed |= nxt; frontier = nxt
    U = sorted(inreg); F = sorted(fixed); nodes = U + F; idx = {g: i for i, g in enumerate(nodes)}
    n = len(nodes); L = np.zeros((n, n))
    for g in nodes:                                   # uniform Laplacian over the weld graph (biharmonic fill below)
        nb = [q for q in nbr[g] if q in idx]
        if not nb: continue
        i = idx[g]; L[i, i] = 1.0
        for q in nb: L[i, idx[q]] -= 1.0 / len(nb)
    nu = len(U); Lu, Lf = L[:, :nu], L[:, nu:]
    keep = np.array([nodes[i] not in frontier for i in range(n)])      # outermost ring has a truncated stencil
    base = np.linalg.solve(Lu[keep].T @ Lu[keep] + 1e-9 * np.eye(nu), -(Lu[keep].T @ Lf[keep]) @ X[F])
    Xn = X.copy(); Xn[U] = base
    Xbase = Xn.copy(); Xbase[:, 0] *= s               # the skull with the ear removed (used for the normal bake)
    ub = base - C0; rho = np.hypot(ub @ e1, ub @ e2) / R
    Xn[U] = base + np.outer(H * profile(rho, m=p), a); Xn[:, 0] *= s
    return Xn[gid], dict(a=a, C0=C0, e1=e1, e2=e2, R=R, H=H, Rout=Rout, s=s, p=p, Xbase=Xbase[gid])

def reshape_ears(P, T, R=EAR_R, H=EAR_H, Rout=EAR_R_OUT, p=EAR_P, frames=None, extra=None):
    """frames: {+1: frame, -1: frame} to reuse another head's ear frames (HD head); extra: welded-group ids of the old ear (see rebuild_ear)."""
    gid = weld_groups(P); Q = P.copy(); infos = {}
    for s in (1, -1): Q, infos[s] = rebuild_ear(Q, T, gid, s, R, H, Rout, p, frame=None if frames is None else frames[s], extra=extra)
    return Q, infos, gid

# --------------------------------------------------------------------------------------- UV rasterising
def raster_tris(UV, tris, W, tol=0.0):
    m = np.zeros((W, W), bool)
    for t in tris:
        x = UV[t, 0] * W; y = UV[t, 1] * W
        x0, x1 = int(max(0, np.floor(x.min()))), int(min(W - 1, np.ceil(x.max())))
        y0, y1 = int(max(0, np.floor(y.min()))), int(min(W - 1, np.ceil(y.max())))
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-9: continue
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
        m[y0:y1 + 1, x0:x1 + 1] |= (l0 >= -tol) & (l1 >= -tol) & (1 - l0 - l1 >= -tol)
    return m

def sstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

# --------------------------------------------------------------------------------------- parallel blur
_POOL = []


def gauss(a, sigma):
    """= scipy gaussian_filter(a, sigma) (same result, bit for bit) on every core: the two 1-D passes are cut into bands of columns / rows, each band on its own thread (scipy releases
    the GIL). a: 2-D, or 3-D blurred per channel (..., c); float arrays only (others go to gaussian_filter)."""
    a = np.asarray(a)
    if a.dtype.kind != "f" or a.ndim not in (2, 3) or sigma <= 0 or a.size < 1 << 18: return gaussian_filter(a, sigma) if a.ndim != 3 else np.stack([gaussian_filter(a[..., c], sigma) for c in range(a.shape[2])], -1)
    from scipy.ndimage import gaussian_filter1d
    if not _POOL:
        from concurrent.futures import ThreadPoolExecutor
        _POOL.append(ThreadPoolExecutor(max(1, min(32, os.cpu_count() or 1))))
    pool = _POOL[0]; chans = [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[2])]
    outs = [np.empty(ch.shape, a.dtype) for ch in chans]; H, W = chans[0].shape; k = max(1, (os.cpu_count() or 1) * 2 // len(chans))
    def run(jobs): [f.result() for f in [pool.submit(*j) for j in jobs]]
    def p0(ci, s): outs[ci][:, s] = gaussian_filter1d(chans[ci][:, s], sigma, axis=0)
    def p1(ci, s): outs[ci][s] = gaussian_filter1d(outs[ci][s], sigma, axis=1)
    cuts = lambda n: [slice(i * n // k, (i + 1) * n // k) for i in range(k) if (i + 1) * n // k > i * n // k]
    run([(p0, ci, s) for ci in range(len(chans)) for s in cuts(W)]); run([(p1, ci, s) for ci in range(len(chans)) for s in cuts(H)])
    return outs[0] if a.ndim == 2 else np.stack(outs, -1)

# --------------------------------------------------------------------------------------- normal map bake
GAIN = 0.8            # strength of the dome shading (the geometry's own profile is a pointed cone; shading is a round dome)

def dome_slope(rho):
    r = np.clip(rho, 0, 1); return GAIN * (-3.0 * r * np.sqrt(np.maximum(1 - r * r, 0)))   # d/drho of (1-rho^2)^1.5

def welded_normals(P, T, gid, smooth_iters=0, nbr=None):
    ng = gid.max() + 1
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros((ng, 3))
    for k in range(3): np.add.at(N, gid[T[:, k]], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    for _ in range(smooth_iters):
        N2 = np.array([N[[g] + nbr[g]].sum(0) for g in range(ng)]); N = N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-12)
    return N[gid]

def _poly(q1, q2):
    return np.stack([np.ones_like(q1), q1, q2, q1 * q1, q1 * q2, q2 * q2, q1 ** 3, q1 * q1 * q2, q1 * q2 * q2, q2 ** 3], -1)

def skull_fit(inf, Xbase, s, rmax=4.6):
    """Smooth cubic height field of the skull around the ear (ear removed), in the ear's own frame."""
    X = Xbase.copy(); X[:, 0] *= s; u = X - inf['C0']
    h = u @ inf['a']; r1 = u @ inf['e1']; r2 = u @ inf['e2']
    m = (np.hypot(r1, r2) < rmax) & (X[:, 0] > 2.6)
    return np.linalg.lstsq(_poly(r1[m] / 3, r2[m] / 3), h[m], rcond=None)[0]

def analytic_normal(pos, inf, c):
    u = pos - inf['C0']; r1 = u @ inf['e1']; r2 = u @ inf['e2']; r = np.hypot(r1, r2); rho = r / inf['R']
    q1, q2 = r1 / 3, r2 / 3
    g1 = (c[1] + 2 * c[3] * q1 + c[4] * q2 + 3 * c[6] * q1 * q1 + 2 * c[7] * q1 * q2 + c[8] * q2 * q2) / 3
    g2 = (c[2] + c[4] * q1 + 2 * c[5] * q2 + c[7] * q1 * q1 + 2 * c[8] * q1 * q2 + 3 * c[9] * q2 * q2) / 3
    dz = inf['H'] * dome_slope(rho) / inf['R']
    rh1 = r1 / np.maximum(r, 1e-6); rh2 = r2 / np.maximum(r, 1e-6)
    n = inf['a'] - ((g1 + dz * rh1)[..., None] * inf['e1']) - ((g2 + dz * rh2)[..., None] * inf['e2'])
    return n / np.linalg.norm(n, axis=-1, keepdims=True), r

def rotate_to(v, n_from, n_to):
    """Rotate vectors v by the minimal rotation taking unit vector n_from to n_to (all arrays (...,3))."""
    k = np.cross(n_from, n_to); s = np.linalg.norm(k, axis=-1, keepdims=True); c = (n_from * n_to).sum(-1, keepdims=True)
    k = k / np.maximum(s, 1e-9)
    out = v * c + np.cross(k, v) * s + k * (k * v).sum(-1, keepdims=True) * (1 - c)
    return np.where(s < 1e-6, v, out)

def bake_msn(P_old, Q, T, UV, gid, infos, msn_rgb, r_out=4.4, tol=0.08):
    """Update the ear area of a model-space normal map (R=x, G=z, B=y) by APPLYING THE CHANGE ONLY: every texel keeps its
    original normal, rotated by (new geometry normal - old geometry normal). Where the geometry did not change the
    result is exactly the original map, so there are no seams. Inside the dome the geometry normal is a smooth analytic
    dome (the pointed cone's own faceted normals look wrong when shaded)."""
    H, W = msn_rgb.shape[:2]
    nbr = group_adjacency(gid, T)
    N_old = welded_normals(P_old, T, gid, smooth_iters=3, nbr=nbr)
    N_new = welded_normals(Q, T, gid, smooth_iters=3, nbr=nbr)
    Xbase = Q.copy()
    for s in (1, -1):
        m = Q[:, 0] * s > 3.6; Xbase[m] = infos[s]['Xbase'][m]
    fits = {s: skull_fit(infos[s], Xbase, s) for s in (1, -1)}
    vw = np.zeros(len(Q), np.float32)
    for s in (1, -1):
        X = Q.copy(); X[:, 0] *= s; u = X - infos[s]['C0']; r = np.hypot(u @ infos[s]['e1'], u @ infos[s]['e2'])
        t = sstep((r_out - r) / 1.2); t[X[:, 0] < 2.6] = 0; vw = np.maximum(vw, t)
    orig = msn_rgb.astype(np.float32) / 255 * 2 - 1
    orig = np.stack([orig[..., 0], orig[..., 2], orig[..., 1]], -1)                 # -> (x, y, z)
    orig /= np.maximum(np.linalg.norm(orig, axis=-1, keepdims=True), 1e-6)
    acc = np.zeros((H, W, 3), np.float32); wsum = np.zeros((H, W), np.float32)
    px = UV[:, 0] * W; py = UV[:, 1] * H
    for i in np.where(vw[T].max(1) > 1e-3)[0]:
        t = T[i]; x = px[t]; y = py[t]
        x0, x1 = int(max(0, np.floor(x.min() - 1))), int(min(W - 1, np.ceil(x.max() + 1)))
        y0, y1 = int(max(0, np.floor(y.min() - 1))), int(min(H - 1, np.ceil(y.max() + 1)))
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(dd) < 1e-9: continue
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd; l2 = 1 - l0 - l1
        m = (l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol)
        if not m.any(): continue
        c0, c1, c2 = [np.clip(a, 0, 1) for a in (l0, l1, l2)]; sm = c0 + c1 + c2; c0, c1, c2 = c0 / sm, c1 / sm, c2 / sm
        pos = c0[..., None] * Q[t[0]] + c1[..., None] * Q[t[1]] + c2[..., None] * Q[t[2]]
        nn_new = c0[..., None] * N_new[t[0]] + c1[..., None] * N_new[t[1]] + c2[..., None] * N_new[t[2]]
        nn_old = c0[..., None] * N_old[t[0]] + c1[..., None] * N_old[t[1]] + c2[..., None] * N_old[t[2]]
        nn_new /= np.maximum(np.linalg.norm(nn_new, axis=-1, keepdims=True), 1e-9)
        nn_old /= np.maximum(np.linalg.norm(nn_old, axis=-1, keepdims=True), 1e-9)
        s = 1 if Q[t].mean(0)[0] > 0 else -1; inf = infos[s]
        pm = pos.copy(); pm[..., 0] *= s
        nan, _ = analytic_normal(pm, inf, fits[s]); nan[..., 0] *= s                  # analytic dome, back to head space
        rho = np.hypot((pm - inf['C0']) @ inf['e1'], (pm - inf['C0']) @ inf['e2']) / inf['R']
        # outside the dome: original map, rotated by the geometry change (identity where the mesh did not change)
        o_patch = orig[y0:y1 + 1, x0:x1 + 1]
        res = rotate_to(o_patch, nn_old, nn_new)
        wd = (1 - sstep((rho - 1.2) / 1.4))[..., None]                                 # fade the adjustment out smoothly (no seam at the bake edge)
        res = o_patch * (1 - wd) + res * wd
        # inside the dome: REPLACE with the smooth analytic dome (the original human-ear folds don't belong on a dome)
        w = (1 - sstep((rho - 1.0) / 0.5))[..., None]
        res = res * (1 - w) + nan * w; res /= np.maximum(np.linalg.norm(res, axis=-1, keepdims=True), 1e-9)
        wv = c0 * vw[t[0]] + c1 * vw[t[1]] + c2 * vw[t[2]]
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1)); better = m & (wv > wsum[sl])
        wsum[sl] = np.where(better, wv, wsum[sl]); acc[sl] = np.where(better[..., None], res, acc[sl])
    out = orig * (1 - wsum[..., None]) + acc * wsum[..., None]
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    enc = np.stack([out[..., 0], out[..., 2], out[..., 1]], -1) * 0.5 + 0.5
    # texels that were never touched keep their original 8-bit values exactly
    res8 = np.clip(np.rint(enc * 255), 0, 255).astype(np.uint8)
    return np.where((wsum > 0)[..., None], res8, msn_rgb), int((wsum > 0).sum())

# --------------------------------------------------------------------------------------- diffuse cleanup
def clean_diffuse(P, T, UV, infos, dif_rgb, grain_amp=2.2, seed=7, inpaint=0.0, ear_rmax=3.8):
    """Smooth the ear islands of the diffuse and add light grain. dif_rgb: (H,W,3) uint8.
    inpaint > 0: instead of a small blur, refill the (larger) ear area from the surrounding non-ear skin with a kernel of `inpaint` x (W/512)
    texels; needed for skin sets whose human ear / blush is strongly coloured."""
    Hd, Wd = dif_rgb.shape[:2]; dif = dif_rgb.astype(np.float32)
    ear_tris = []
    for s in (1, -1):
        X = P.copy(); X[:, 0] *= s; u = X - infos[s]['C0']
        r = np.hypot(u @ infos[s]['e1'], u @ infos[s]['e2']); ev = (r < ear_rmax) & (X[:, 0] > 3.6) if inpaint else (r < 3.4) & (X[:, 0] > 3.6)
        if inpaint: ev = ev | ((np.linalg.norm(u, axis=1) < 6.5) & (X[:, 0] > 2.5) & (u[:, 2] < 0.5) & (u[:, 1] < 2.5))      # old earlobe: extend only downward/backward
        ear_tris.append(T[ev[T].all(1)])
    mask = raster_tris(UV, np.concatenate(ear_tris), Wd, 0.02)
    valid = binary_dilation(raster_tris(UV, T, Wd), iterations=3)         # only blend with texels that belong to a UV island
    sc = Wd / 512.0; sig = 3.0 * sc
    w = gauss(valid.astype(np.float32), sig)
    sm = gauss(dif[..., :3] * valid[..., None], sig) / np.maximum(w, 1e-6)[..., None]
    if inpaint:                                           # multi-scale normalised convolution over the known (non-ear) skin; wider kernels fill what narrow ones miss
        known = (valid & ~binary_dilation(mask, iterations=int(5 * sc))).astype(np.float32); fill = None
        for mult in (27, 9, 3, 1):                        # widest first; each finer scale takes over SMOOTHLY (alpha from how much known skin it sees): no brightness steps
            ks = inpaint * sc * mult; f = int(min(16, max(1, ks // 12)))
            kd = known[::f, ::f]; dd = dif[::f, ::f]; kw = gauss(kd, ks / f)
            cur = gauss(dd[..., :3] * kd[..., None], ks / f) / np.maximum(kw, 1e-9)[..., None]
            if f > 1: kw = np.repeat(np.repeat(kw, f, 0), f, 1)[:Hd, :Wd]; cur = np.repeat(np.repeat(cur, f, 0), f, 1)[:Hd, :Wd]
            al = np.clip((kw - 0.02) / 0.5, 0, 1)[..., None]; fill = cur if fill is None else fill * (1 - al) + cur * al
        sm = fill
    g = gaussian_filter(np.random.default_rng(seed).normal(0, 1, (Hd, Wd)).astype(np.float32), 1.0); g = g / g.std() * grain_amp
    sm = sm + g[..., None] * np.array([1.0, 0.9, 0.85], np.float32)
    feather = gaussian_filter(binary_dilation(mask, iterations=int(2 * sc)).astype(np.float32), 2.5 * sc) * valid
    out = dif * (1 - feather[..., None]) + sm * feather[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), int(mask.sum())


# --------------------------------------------------------------------------------------- lekku colour (skin-dependent)
# Calibrated once in game against the Bijin-based head (mean face colour REF_HEAD_MEAN): the lekku diffuse needs this per-channel
# gain over the ORIGINAL mod texture so that the hair-part shell (skin-tint shader) matches the head (face-tint shader) at the hairline.
# On screen the response is ~ gain**2.4 (sRGB + tonemapping), which is why a correction of r needs gain factor r**(-1/2.4).
REF_HEAD_MEAN = np.array([98.4, 75.1, 66.0])          # face_mean() of the Bijin femalehead.dds used for the calibration
REF_LEKKU_GAIN = np.array([1.324, 1.223, 1.250])      # measured match for that head (2026-10-06)

def face_mean(dif_rgb):
    """Mean colour of the lit face region of a head diffuse (central UV area, excluding the black gutter)."""
    H, W = dif_rgb.shape[:2]; c = dif_rgb[int(.25 * H):int(.8 * H), int(.25 * W):int(.75 * W)].reshape(-1, 3).astype(np.float64)
    return c[c.sum(1) > 60].mean(0)

def lekku_gain_for(head_dif_rgb):
    """Skin-adaptive gain: scale the calibrated gain by how the new head's base colour differs from the calibration head's."""
    return REF_LEKKU_GAIN * (face_mean(head_dif_rgb) / REF_HEAD_MEAN)

def make_lekku_diffuse(lekku_rgba, head_dif_rgb):
    g = lekku_gain_for(head_dif_rgb); out = lekku_rgba.astype(np.float32).copy()
    out[..., :3] = np.clip(out[..., :3] * g, 0, 255); out[..., 3] = 255
    return np.rint(out).astype(np.uint8), g


# --------------------------------------------------------------------------------------- lekku skin detail
# The head carries fine skin relief/grain; the lekku shell uses a flat normal map and a smooth diffuse, so it looks lower-res.
# We measure the head's fine-detail strength and radial spectrum on plain cheek/forehead skin, then synthesize matching detail at
# the lekku's (lower) texel density, so the detail has the same PHYSICAL size and strength on both.
def _skin_mask(P, T, UV, W):
    face = (np.abs(P[:, 0]) < 3.5) & (P[:, 1] > 2) & (P[:, 2] > -4.5) & (P[:, 2] < 5)
    return raster_tris(UV, T[face[T].all(1)], W)

def _density(P, T, UV, W, sel=None):
    t = T if sel is None else T[sel]
    a3 = 0.5 * np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1)
    u = UV[t]; a2 = 0.5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]))
    ok = a3 > 1e-6; return float(np.sqrt(np.median(a2[ok] / a3[ok])) * W)

def _patch_stats(img_ch, mask, win):
    """img_ch: list of 2D float arrays. Choose a skin window with typical (median) high-pass energy; return (patch slices, per-channel std)."""
    hp = [c - gaussian_filter(c, 2.0) for c in img_ch]; e = sum(h * h for h in hp)
    cands = []
    for y in range(0, mask.shape[0] - win, win // 2):
        for x in range(0, mask.shape[1] - win, win // 2):
            if mask[y:y + win, x:x + win].mean() > 0.995: cands.append((float(e[y:y + win, x:x + win].mean()), y, x))
    if not cands: sys.exit("no skin window found for detail measurement")
    cands.sort(); _, y, x = cands[len(cands) // 2]
    return hp, y, x

def _radial_psd(patch, bins=48):
    n = patch.shape[0]; w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2((patch - patch.mean()) * w))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(np.fft.fftfreq(n)), indexing="ij"); r = np.hypot(fx, fy)
    edges = np.linspace(0, 0.5, bins + 1); psd = np.array([F[(r >= edges[i]) & (r < edges[i + 1])].mean() for i in range(bins)])
    return 0.5 * (edges[1:] + edges[:-1]), psd

def _synth(N, centers, psd, f_scale, seed):
    """Unit-std noise on an NxN grid whose radial spectrum equals psd (defined in HEAD cycles/texel); f_scale = head_density/target_density."""
    fx = np.fft.fftfreq(N)[None, :]; fy = np.fft.fftfreq(N)[:, None]; fh = np.hypot(fx, fy) * f_scale
    amp = np.sqrt(np.interp(fh, centers, psd, right=0.0)); amp[0, 0] = 0
    n = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).normal(size=(N, N))) * amp).real
    return (n / n.std()).astype(np.float32)

def make_lekku_detail(P, T, UV, head_msn_rgb, head_dif_rgb, lekku_P, lekku_T, lekku_UV, lekku_rgba, size=4096, gain=1.5):
    """Returns (lekku diffuse RGB uint8 [size], lekku tangent-space normal RGB uint8 [size], info dict)."""
    Wm = head_msn_rgb.shape[0]; Wd = head_dif_rgb.shape[0]
    face = (np.abs(P[:, 0]) < 3.5) & (P[:, 1] > 2) & (P[:, 2] > -4.5) & (P[:, 2] < 5)
    dens_m = _density(P, T, UV, Wm, face[T].all(1)); dens_l = _density(lekku_P, lekku_T, lekku_UV, size)
    mm = _skin_mask(P, T, UV, Wm); win = 256
    m = head_msn_rgb.astype(np.float64); hpR, y, x = _patch_stats([m[..., 0], m[..., 2]], mm, win)    # model-space normal x,y channels
    sl = (slice(y, y + win), slice(x, x + win)); tilt_std = np.mean([h[sl].std() for h in hpR]) / 127.5
    cen, psd = _radial_psd(hpR[0][sl] + hpR[1][sl])
    fs = dens_m / dens_l
    tx = _synth(size, cen, psd, fs, 1) * tilt_std * gain; ty = _synth(size, cen, psd, fs, 2) * tilt_std * gain
    nz = 1.0 / np.sqrt(1.0 + tx * tx + ty * ty); nrm = np.stack([tx * nz * 0.5 + 0.5, ty * nz * 0.5 + 0.5, nz * 0.5 + 0.5], -1)
    nmap = np.clip(np.rint(nrm * 255), 0, 255).astype(np.uint8)
    # diffuse: luminance grain with the head diffuse's own fine-detail spectrum/strength
    md = _skin_mask(P, T, UV, Wd); d = head_dif_rgb.astype(np.float64).mean(-1)
    hpd, y, x = _patch_stats([d], md, 512); sld = (slice(y, y + 512), slice(x, x + 512)); rel = hpd[0][sld].std() / max(d[sld].mean(), 1.0)
    cen2, psd2 = _radial_psd(hpd[0][sld]); g = _synth(size, cen2, psd2, (Wd / Wm) * dens_m / dens_l * (dens_m * 0 + 1) if False else (dens_m * (Wd / Wm)) / dens_l, 3) * rel * gain
    lk = np.asarray(Image.fromarray(lekku_rgba[..., :3]).resize((size, size), Image.LANCZOS)).astype(np.float32)
    lk = lk * (1.0 + g[..., None])
    return np.clip(np.rint(lk), 0, 255).astype(np.uint8), nmap, dict(dens_head=dens_m, dens_lekku=dens_l, tilt_std=tilt_std, diffuse_rel_std=rel)

# --------------------------------------------------------------------------------------- NIF writing
RAW_SLOT = {'Diffuse', 'Normal', 'SoftLighting', 'EnvMap', 'EnvMask', 'FacegenDetail', 'Specular'}

def block_types(path):
    b = open(path, 'rb').read(); i = b.index(b'\n') + 1
    _, _, _, nb = struct.unpack('<IBII', b[i:i + 13]); o = i + 17
    for _ in range(3): o += 1 + b[o]
    nt, = struct.unpack('<H', b[o:o + 2]); o += 2; types = []
    for _ in range(nt):
        l, = struct.unpack('<I', b[o:o + 4]); types.append(b[o + 4:o + 4 + l].decode()); o += 4 + l
    return [types[k] for k in struct.unpack('<%dH' % nb, b[o:o + 2 * nb])]

def rewrite_nif(NifFile, NODEID_NONE, src_path, dst_path, shape_verts=None, normal_tex=None, dynamic=True, textures=None, drop_tris=None, retri=None, only_shapes=None, shape_normals=None, shader_from=None, buftype=None, string_extra=None, copy_extra=False):
    """Copy an SSE NIF through PyNifly, optionally replacing vertex positions of named shapes ({name: verts}) and the
    Normal texture slot of named shapes ({name: path}). Head parts / FaceGeom shapes are written as BSDynamicTriShape
    (dynamic=True); pass dynamic=False for armour, which must stay a plain BSTriShape."""
    shape_verts = shape_verts or {}; normal_tex = normal_tex or {}
    src = NifFile(src_path); types = block_types(src_path)
    dst = NifFile(); dst.initialize("SKYRIMSE", dst_path, root_type=src.root.blockname, root_name=src.rootName)
    dst.root.flags = src.root.flags
    bones = {b for s_ in src.shapes for b in s_.bone_names}; shape_ids = {s_.id for s_ in src.shapes}; nodemap = {src.root.id: dst.root}
    for nid in sorted(src.node_ids):                       # non-bone, non-shape nodes (e.g. BSFaceGenNiNodeSkinned)
        nd = src.node_ids[nid]
        if nid in shape_ids or nid == src.root.id or nd.name in bones or not hasattr(nd, 'transform'): continue
        if types[nid] not in ('NiNode', 'BSFaceGenNiNode', 'BSFadeNode', 'BSOrderedNode', 'BSValueNode', 'NiBillboardNode'): continue
        nn = dst.add_node(nd.name, nd.transform, parent=nodemap.get(nd.parent.id if nd.parent else src.root.id, dst.root))
        nn.flags = nd.flags; nodemap[nid] = nn
    for sh in src.shapes:
        if only_shapes is not None and sh.name not in only_shapes: continue
        props = type(sh.properties).from_buffer_copy(sh.properties)
        if dynamic: props.bufType = 30
        if buftype is not None: props.bufType = buftype                                  # e.g. 31 = plain BSTriShape (armour)
        props.shaderPropertyID = props.alphaPropertyID = props.skinInstanceID = props.collisionID = NODEID_NONE
        props.controllerID = NODEID_NONE; props.extraDataCount = 0
        verts = shape_verts.get(sh.name, sh.verts)
        keep = None if not drop_tris or sh.name not in drop_tris else ~np.asarray(drop_tris[sh.name], bool)       # {shape: bool mask of triangles to remove}
        base_tris = sh.tris if not retri or sh.name not in retri else [tuple(int(x) for x in t) for t in retri[sh.name]]      # {shape: full replacement triangle list}
        tris_out = base_tris if keep is None else [t for t, k in zip(base_tris, keep) if k]
        new = dst.createShapeFromData(sh.name, [tuple(map(float, v)) for v in verts], tris_out, sh.uvs, (shape_normals or {}).get(sh.name, sh.normals or None), props=props,
                                      parent=nodemap.get(sh.parent.id if sh.parent else src.root.id, dst.root))
        new.flags = sh.flags; new.properties.vertexDesc = sh.properties.vertexDesc
        if sh.colors: new.set_colors(sh.colors)
        sp = (shader_from or {}).get(sh.name, sh.shader.properties); tex = dict(sh.shader.textures)
        if sh.name in normal_tex: tex['Normal'] = normal_tex[sh.name]
        if textures and sh.name in textures: tex.update(textures[sh.name])          # {shape: {slot: path}} replaces whole texture slots
        for slot, path in tex.items():
            if slot in RAW_SLOT and path: new.set_texture(slot, path)
        newp = new.shader.properties
        keepp = {k: getattr(newp, k) for k in ('nameID', 'controllerID', 'textureSetID', 'extraDataCount', 'bufSize', 'bufType')}
        ctypes.memmove(ctypes.addressof(newp), ctypes.addressof(sp), ctypes.sizeof(sp))
        for k, v in keepp.items(): setattr(newp, k, v)
        newp.rootMaterialNameID = NODEID_NONE
        new.shader.name = sh.shader.name or ''; new.save_shader_attributes()
        if sh.has_alpha_property:
            new.has_alpha_property = True; ap = sh.alpha_property.properties; nap = new.alpha_property.properties
            nap.flags = ap.flags; nap.threshold = ap.threshold; new.save_alpha_property()
        if sh.has_skin_instance:
            new.skin(); new.transform = sh.transform; new.set_global_to_skin(sh.global_to_skin)
            for b in sh.bone_names:
                bn = src.nodes.get(b); new.add_bone(b, bn.transform if bn is not None else None)
            for b in sh.bone_names: new.set_skin_to_bone_xform(b, sh.get_shape_skin_to_bone(b))
            for b, vw in sh.bone_weights.items(): new.setShapeWeights(b, vw)
            if sh.partitions: new.set_partitions(sh.partitions, sh.partition_tris if keep is None else [t for t, k in zip(sh.partition_tris, keep) if k])
            if types[sh.properties.skinInstanceID] == 'NiSkinInstance': new.demote_skin_instance()
        else:
            new.transform = sh.transform
        new.flags = sh.flags
        if copy_extra:                                           # string extra data of the shape (BODYTRI of the collider body)
            from pyn.pynifly import NiStringExtraData
            for e in sh.extra_data():
                if getattr(e, 'string_data', None) is not None: NiStringExtraData.New(dst, e.name, e.string_data, parent=new)
    if copy_extra:                                               # root string extra data (the HDT-SMP XML link)
        from pyn.pynifly import NiStringExtraData
        for e in src.root.extra_data():
            if getattr(e, 'string_data', None) is not None: NiStringExtraData.New(dst, e.name, e.string_data, parent=dst.root)
    if string_extra:
        from pyn.pynifly import NiStringExtraData
        for nm_, val_ in string_extra: NiStringExtraData.New(dst, nm_, val_, parent=dst.root)
    dst.save()

# --------------------------------------------------------------------------------------- main
def save_texture(rgb, name, outdir, texconv, fmt):
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, name + ".png"); Image.fromarray(rgb).save(png)
    if not texconv: print("  wrote", png, "(no --texconv: PNG only, convert to DDS yourself)"); return
    extra = ["-bc", "x"] if fmt.startswith("BC7") else []                        # highest-quality BC7: least recompression noise
    r = subprocess.run([texconv, "-nologo", "-f", fmt, "-m", "0", "-y"] + extra + ["-o", outdir, png], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console window flashing up from the GUI
    if r.returncode: sys.exit("texconv failed:\n" + r.stdout + r.stderr)
    os.remove(png); print("  wrote", os.path.join(outdir, name + ".dds"), f"({fmt}, full mip chain)")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head-nif", required=True, help="the ORIGINAL (pre-ear-edit) Twilek female head part NIF, SSE format")
    ap.add_argument("--diffuse", help="head diffuse (femalehead.dds), any resolution, any DDS/PNG")
    ap.add_argument("--msn", help="head model-space normal map (femalehead_msn.dds)")
    ap.add_argument("--facegeom-dir", help="folder of ORIGINAL baked FaceGeom .NIF files for NPCs using this head")
    ap.add_argument("--msn-path-in-nif", default="textures\\Twilek\\femalehead_msn.dds", help="normal-map path written into FaceGeom heads")
    ap.add_argument("--head-shape", help="shape name inside --head-nif (default: its first shape)")
    ap.add_argument("--facegeom-shape", default="Twilek", help="name of the head shape inside the FaceGeom NIFs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--texconv", help="path to texconv.exe; if given, textures are written as DDS with mipmaps")
    ap.add_argument("--diffuse-format", default="BC1_UNORM"); ap.add_argument("--msn-format", default="BC7_UNORM")
    ap.add_argument("--ear-height", type=float, default=EAR_H); ap.add_argument("--ear-radius", type=float, default=EAR_R)
    ap.add_argument("--lekku-diffuse", help="ORIGINAL LynMeLekku.dds; writes a copy colour-matched to the head diffuse given with --diffuse")
    ap.add_argument("--lekku-nif", help="hair-part NIF containing the 'Lekku' shell; with --lekku-diffuse also writes a 4096 detail normal map and detailed diffuse")
    ap.add_argument("--detail-gain", type=float, default=1.5)
    ap.add_argument("--pynifly", help="folder with pyn/ and NiflyDLL.dll (default: ./pynlib)")
    a = ap.parse_args()

    NifFile, NODEID_NONE = load_pynifly(a.pynifly)
    head = NifFile(a.head_nif)
    sh = [s for s in head.shapes if s.name == a.head_shape] if a.head_shape else head.shapes[:1]
    if not sh: sys.exit(f"shape '{a.head_shape}' not found in {a.head_nif}; shapes: {[s.name for s in head.shapes]}")
    sh = sh[0]; head_name = sh.name; P = np.array(sh.verts); T = np.array(sh.tris); UV = np.array(sh.uvs)
    if len(P) != 996: sys.exit(f"head has {len(P)} vertices; this tool only supports the stock 996-vertex Twi'lek head")
    print(f"head: {len(P)} verts {len(T)} tris")

    Q, infos, gid = reshape_ears(P, T, R=a.ear_radius, H=a.ear_height)
    n0 = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n1 = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]])
    folded = int(((n0 * n1).sum(1) < 0).sum())
    print(f"ears: {int((np.abs(Q - P).max(1) > 1e-4).sum())} verts moved, tip x {P[:, 0].max():.2f} -> {Q[:, 0].max():.2f}, folded triangles: {folded}")
    if folded > 2: print("  WARNING: several folded triangles; check the result before using it")

    mesh_dir = os.path.join(a.out, "meshes", "Twilek"); os.makedirs(mesh_dir, exist_ok=True)
    rewrite_nif(NifFile, NODEID_NONE, a.head_nif, os.path.join(mesh_dir, os.path.basename(a.head_nif)), {head_name: Q})
    print("  wrote", os.path.join(mesh_dir, os.path.basename(a.head_nif)))

    tex_dir = os.path.join(a.out, "textures", "Twilek")
    if a.msn:
        msn = np.asarray(Image.open(a.msn).convert("RGB")); print(f"normal map: {msn.shape[1]}x{msn.shape[0]}")
        new, touched = bake_msn(P, Q, T, UV, gid, infos, msn); print(f"  re-baked {touched} ear texels")
        save_texture(new, os.path.splitext(os.path.basename(a.msn))[0], tex_dir, a.texconv, a.msn_format)
    if a.diffuse:
        dif = np.asarray(Image.open(a.diffuse).convert("RGB")); print(f"diffuse: {dif.shape[1]}x{dif.shape[0]}")
        new, touched = clean_diffuse(P, T, UV, infos, dif); print(f"  cleaned {touched} ear texels")
        save_texture(new, os.path.splitext(os.path.basename(a.diffuse))[0], tex_dir, a.texconv, a.diffuse_format)
    if a.lekku_diffuse:
        if not a.diffuse: sys.exit("--lekku-diffuse needs --diffuse (the head diffuse the lekku should match)")
        lk = np.asarray(Image.open(a.lekku_diffuse).convert("RGBA")); hd = np.asarray(Image.open(a.diffuse).convert("RGB"))
        new, g = make_lekku_diffuse(lk, hd); print("lekku gain for this head:", np.round(g, 3), "(head face mean", np.round(face_mean(hd), 1), ")")
        os.makedirs(tex_dir, exist_ok=True)
        if a.lekku_nif and a.msn:
            sh = [x for x in NifFile(a.lekku_nif).shapes if x.name == "Lekku"][0]
            SK, TR = 1.087, np.array([-0.17, 1.67, -131.21])
            dif8, nmap, info = make_lekku_detail(P, T, UV, np.asarray(Image.open(a.msn).convert("RGB")), hd, np.array(sh.verts) * SK + TR,
                                                 np.array(sh.tris), np.array(sh.uvs), new, gain=a.detail_gain)
            print("lekku detail:", {k: round(v, 4) for k, v in info.items()})
            save_texture(dif8, "LynMeLekku", tex_dir, a.texconv, "BC7_UNORM")
            al = np.full(nmap.shape[:2] + (1,), 9, np.uint8)           # alpha = specular mask (head-matched)
            save_texture(np.concatenate([nmap, al], -1), "LynMeLekku_n", tex_dir, a.texconv, "BC7_UNORM")
        else:
            save_texture(new[..., :3], "LynMeLekku", tex_dir, a.texconv, "BC7_UNORM")
    if a.facegeom_dir:
        fg_out = os.path.join(a.out, "meshes", "actors", "character", "FaceGenData", "FaceGeom", os.path.basename(os.path.normpath(a.facegeom_dir)))
        os.makedirs(fg_out, exist_ok=True); delta = Q - P
        for f in sorted(os.listdir(a.facegeom_dir)):
            if not f.lower().endswith(".nif"): continue
            n = NifFile(os.path.join(a.facegeom_dir, f)); hs = [s for s in n.shapes if s.name == a.facegeom_shape]
            if not hs or len(hs[0].verts) != len(P): print("  skip", f, "(no matching head shape)"); continue
            rewrite_nif(NifFile, NODEID_NONE, os.path.join(a.facegeom_dir, f), os.path.join(fg_out, f),
                        {a.facegeom_shape: np.array(hs[0].verts) + delta}, {a.facegeom_shape: a.msn_path_in_nif})
            print("  wrote FaceGeom", f)
    print("done ->", a.out)

if __name__ == "__main__":
    main()
