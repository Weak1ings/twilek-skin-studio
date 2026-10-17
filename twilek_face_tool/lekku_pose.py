#!/usr/bin/env python3
"""
lekku_pose - bend the Twi'lek lekku shell into a new static pose and/or length, clear of the head and body.

Each lekku is described by its centreline (lekku_snap.Axis). A pose = new centreline path (waypoints, +x side; the -x side is mirrored unless
given separately) and a length factor. Every vertex keeps its position in the tube's own (parallel-transport) frame, so thickness, taper and the
UV layout are untouched; the new path is pushed out of the body / head so nothing goes through them. Static only: the pose is baked into the
mesh, it does not move with animation (it follows the head bone like the current lekku).

  from lekku_pose import load_inputs, make_pose
"""
import os, sys
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import twilek_face_tool as F
import lekku_snap as LS

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
HEAD_TR = np.array([-0.00025573611492291093, -1.5475261211395264, 120.34358215332031])      # body/HD-head nif frame -> 996 head-local frame (the shell's 'head space')

def load_inputs(shell_nif=None, body_nif=None):
    NifFile, _ = F.load_pynifly()
    shell_nif = shell_nif or os.path.join(ROOT, "Weak1ing's Twilek Race Mod V1.2", "Meshes", "Twilek", "LynMeLekku.nif")
    body_nif = body_nif or "E:/Modlists/SME/mods/CBBE 3BA/meshes/actors/character/character assets/femalebody_0.nif"
    sh = [s for s in NifFile(shell_nif).shapes if s.name == "Lekku"][0]
    X, T = LS.to_head(sh.verts), np.array(sh.tris)
    b = [s for s in NifFile(body_nif).shapes if len(s.verts) > 5000][0]
    Bv, Bt = np.array(b.verts) - HEAD_TR, np.array(b.tris)
    tw = NifFile(os.path.join(ROOT, "_CONVERTED_BACKUP/meshes/Twilek/Twi'lekFHead.nif")).shapes[0]
    Q, _, _ = F.reshape_ears(np.array(tw.verts), np.array(tw.tris))
    return dict(NifFile=NifFile, shell=sh, X=X, T=T, Bv=Bv, Bt=Bt, Qh=Q, Th=np.array(tw.tris), head_shape=tw, shell_nif=shell_nif)

def _resample(poly, ds):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    g = np.arange(0, s[-1], ds); return np.stack([np.interp(g, s, poly[:, k]) for k in range(3)], 1), g

def _frames(P):
    """tangents + parallel-transport normals/binormals along polyline P (n,3); initial normal fixed so two curves that share a start share frames"""
    t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.zeros_like(P); b = np.zeros_like(P); ref = np.array([0.0, 1.0, 0.0]); n0 = ref - t[0] * (ref @ t[0]); n[0] = n0 / np.linalg.norm(n0)
    for i in range(1, len(P)):
        v = n[i - 1] - t[i] * (n[i - 1] @ t[i]); n[i] = v / np.linalg.norm(v)
    b = np.cross(t, n); return t, n, b

class Lekku:
    def __init__(self, X, T, ds=0.5):
        surf = LS.Surface(X, T, n=6); self.surf = surf; self.ds = ds; self.sides = {}
        for side in (1, -1):
            ax = LS.Axis(surf.P, side); P, s = _resample(ax.C[:, :3], ds); R = np.interp(s, ax.s_root, ax.C[:, 3])
            self.sides[side] = dict(P=P, s=s, R=R, L=s[-1])

def centre_path(L, side, keep, waypoints, end_z, surfs, margin=0.3, iters=150, ramp=4.0, smooth=2.5, soft=4.0, tip=14.0, self_margin=0.8):
    """new centreline for one side. The part before `keep` (arc length from the root; the base that hugs the head, up to the bend behind the ear)
    is NEVER touched. After it the path follows `waypoints` (given for the +x side, mirrored for -x; None = the old path) down to height end_z.
    Returns (Pn, klen): same number of points as L['P'], and the length factor of the tail (taper stretched/compressed, tip shape preserved)."""
    P0, s0, R0 = L["P"], L["s"], L["R"]; n = len(P0); ik = int(np.searchsorted(s0, keep)); tail = n - ik
    old_tail = P0[ik:]
    if waypoints is None and (end_z is None or end_z == ("scale", 1.0)): return P0.copy(), 1.0, s0[ik:] - s0[ik]                    # nothing to change: exactly the current lekku
    if waypoints is None: path = old_tail.copy()                                      # only the length changes: the old path itself
    else:
        w = np.array(waypoints, float) * np.array([side, 1, 1])
        ds = s0[1] - s0[0]; ctrl = np.vstack([P0[max(ik - int(6 / ds), 0):ik:max(int(2 / ds), 1)], P0[ik], w])
        _, u = np.unique(np.round(ctrl, 4), axis=0, return_index=True); ctrl = ctrl[np.sort(u)]
        tck, _ = splprep(ctrl.T, k=min(3, len(ctrl) - 1), s=0.0); S = np.array(splev(np.linspace(0, 1, 6000), tck)).T
        j0 = int(np.argmin(np.linalg.norm(S - P0[ik], axis=1))); path = S[j0:]
        if smooth:                                                                    # round every corner: low-pass the path, the start stays fixed
            rs, _ = _resample(path, 0.5); sm = gaussian_filter1d(rs, smooth / 0.5, axis=0, mode="nearest"); w = np.clip(np.arange(len(rs)) * 0.5 / 6.0, 0, 1)[:, None]
            path = rs * (1 - w) + sm * w
    def lengths(pth): return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=1))])
    def hang(pth, extra):                                                             # continue straight down from the end of the path
        return np.vstack([pth, np.array([0, 0, -1.0]) * np.arange(0.5, extra + 0.5, 0.5)[:, None] + pth[-1]])
    def cut_at(pth, c, L_):                                                           # cut the path at EXACTLY arc length L_ (interpolating the last point; a sample-snapped cut is up to 0.5 units too long)
        i = int(np.searchsorted(c, L_))
        if i >= len(c): return pth, c
        if i == 0 or c[i] <= L_ + 1e-9: return pth[:i + 1], c[:i + 1]
        f = (L_ - c[i - 1]) / max(c[i] - c[i - 1], 1e-9); pt = pth[i - 1] * (1 - f) + pth[i] * f
        return np.vstack([pth[:i], pt]), np.r_[c[:i], L_]
    cs = lengths(path); Lt = L["L"] - keep; so = s0[ik:] - s0[ik]
    mode = ("z", end_z) if isinstance(end_z, (int, float)) else (end_z if end_z is not None else ("z", old_tail[-1, 2]))
    if mode[0] == "z":                                                                # tip at a given height (back-hanging poses)
        if path[-1, 2] > mode[1]: path = hang(path, path[-1, 2] - mode[1]); cs = lengths(path)
        cut = int(np.argmax(path[:, 2] <= mode[1])) if (path[:, 2] <= mode[1]).any() else len(path) - 1
        path, cs = path[:cut + 1], cs[:cut + 1]; want = cs[-1]; klen = (want - ramp / 2) / (Lt - ramp / 2)
    elif mode[0] == "len":                                                            # tail length = L units exactly (used to give both lekku the SAME length)
        want = float(mode[1])
        if cs[-1] < want: path = hang(path, want - cs[-1] + 1); cs = lengths(path)
        path, cs = cut_at(path, cs, want); want = cs[-1]; klen = want / Lt
    elif mode[0] == "scale":                                                          # tail length = k x the existing tail, measured ALONG the lekku
        klen = float(mode[1]); want = klen * Lt - (klen - 1) * ramp / 2
        if cs[-1] < want: path = hang(path, want - cs[-1] + 1); cs = lengths(path)
        path, cs = cut_at(path, cs, want); want = cs[-1]
    else:                                                                             # ("hang", h): the whole waypoint path + h more units hanging straight down
        path = hang(path, float(mode[1])); cs = lengths(path); want = cs[-1]; klen = (want - ramp / 2) / (Lt - ramp / 2)
    want = cs[-1]
    if want > Lt + 1e-6 and tip is not None:
        # LONGER: keep the root end and the TIP exactly as they are (same thickness, same taper) and put all the extra length into the middle,
        # where the lekku is nearly constant in thickness. bump = 0 near the root and in the last `tip` units, 1 in between (smooth edges).
        a, b = ramp, Lt - tip; sm = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
        bump = sm((so - a) / ramp) * sm((b - so) / ramp); I = float(np.sum(0.5 * (bump[1:] + bump[:-1]) * np.diff(so))); f = 1 + (want - Lt) / I; q = 1 + (f - 1) * bump; klen = want / Lt
    else:                                                                             # shorter (or tip=None): smooth uniform scaling after the root ramp
        klen = (want - ramp / 2) / (Lt - ramp / 2); x = np.clip(so / ramp, 0, 1); q = 1 + (klen - 1) * (x * x * (3 - 2 * x))
    sn = np.minimum(np.concatenate([[0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(so))]), cs[-1]); sn_out = sn.copy()
    Pt = np.stack([np.interp(sn, cs, path[:, k]) for k in range(3)], 1)
    Pn = np.vstack([P0[:ik], Pt]); Rn = R0; Pbase = Pn.copy()
    kp = 0.5 / (s0[1] - s0[0])                                                        # points per 0.5 units: the smoothing widths below were tuned for 0.5-unit spacing
    wgt = np.clip((np.arange(n) - ik) / (8.0 * kp), 0, 1)[:, None]                    # push-out corrections fade in over ~4 units after the junction
    Rt = L.get("Rc", Rn)[ik:]; arc = s0[ik] + sn_out; worst = 0.0
    for it in range(iters):                                                           # resolve REAL penetration: body / head surface (signed distance) and the lekku against itself
        Pt_ = Pn[ik:]; corr = np.zeros_like(Pt_); worst = 0.0
        for si_, S_ in enumerate(surfs):
            mg_ = margin if si_ == 0 else min(margin, 0.6)                                  # the HEAD only needs a small clearance (the tube is meant to lie close to it); the big physics margin is for the body
            g, dd_ = S_.gap(Pt_); _, ii = S_.tree.query(Pt_); need = Rt + mg_ - g; m = (need > 0) & (dd_ < Rt + margin + 3.0)        # only NEARBY surface counts: the open head mesh has a wrong sign far below the head
            if m.any(): corr[m] += S_.N[ii][m] * need[m][:, None]; worst = max(worst, float(need[m].max()))
        pairs = cKDTree(Pt_).query_pairs(2 * float(Rt.max()) + self_margin, output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]; dv = Pt_[i] - Pt_[j]; dist = np.maximum(np.linalg.norm(dv, axis=1), 1e-6)
            need = Rt[i] + Rt[j] + self_margin - dist; m = (np.abs(arc[i] - arc[j]) > 2.5 * (Rt[i] + Rt[j])) & (need > 0)     # not neighbours along the lekku
            if m.any():
                u = dv[m] / dist[m][:, None]; np.add.at(corr, i[m], u * need[m][:, None] / 2); np.add.at(corr, j[m], -u * need[m][:, None] / 2); worst = max(worst, float(need[m].max()))
        if worst < 0.03: break
        Pn[ik:] = Pt_ + 0.8 * corr * wgt[ik:]
        D = gaussian_filter1d(Pn - Pbase, soft * kp, axis=0, mode="nearest") * wgt; Pn = Pbase + D                         # smooth displacement: no kinks
    return Pn, klen, sn_out

def body_surfaces(inp):
    """real surfaces (signed distance, outward normals) of the body and the head; orientation is checked against points known to be inside"""
    if "_surfs" not in inp:
        out = []
        Bv_ = inp["Bv"].copy(); infl = float(inp.get("inflate", 4.4)); infl_h = float(inp.get("inflate_hip", 2.5))      # reference body = the ZEROED 3BA; bust / hips in game are bigger (RaceMenu / OBody sliders): extra clearance there only, no floating elsewhere
        if infl > 0 or infl_h > 0:
            fn = np.cross(Bv_[inp["Bt"][:, 1]] - Bv_[inp["Bt"][:, 0]], Bv_[inp["Bt"][:, 2]] - Bv_[inp["Bt"][:, 0]]); N_ = np.zeros_like(Bv_)
            for k in range(3): np.add.at(N_, inp["Bt"][:, k], fn)
            N_ /= np.maximum(np.linalg.norm(N_, axis=1, keepdims=True), 1e-9); out_dir = Bv_ - np.stack([np.zeros(len(Bv_)), np.full(len(Bv_), 1.0), Bv_[:, 2]], 1); N_ *= np.where((N_ * out_dir).sum(1) < 0, -1.0, 1.0)[:, None]
            w_ = np.zeros(len(Bv_)); wh = np.zeros(len(Bv_))
            for cx in (-7.3, 7.3):
                d_ = np.linalg.norm(Bv_ - np.array([cx, 10.5, -25.0]), axis=1); t_ = np.clip((14.0 - d_) / 6.0, 0, 1); w_ = np.maximum(w_, t_ * t_ * (3 - 2 * t_))
            for cx in (-8.5, 8.5):                                                         # hips / buttocks (rear-most point z -50.5)
                d_ = np.linalg.norm(Bv_ - np.array([cx, -7.5, -50.0]), axis=1); t_ = np.clip((19.0 - d_) / 8.0, 0, 1); wh = np.maximum(wh, t_ * t_ * (3 - 2 * t_))
            nb_ = LS._nbrs(inp["Bt"], len(Bv_)); lap = lambda A: np.array([A[q].mean(0) if len(q) else A[i] for i, q in enumerate(nb_)])
            for _ in range(20): N_ = lap(N_)                                                  # smooth normals: sharp normals (nipple) would turn the offset into a spike (knots in the lekku)
            N_ /= np.maximum(np.linalg.norm(N_, axis=1, keepdims=True), 1e-9)
            wmix = np.maximum(w_, wh); Bv_ = Bv_ + N_ * (infl * w_ + infl_h * wh)[:, None]
            for _ in range(6): Bv_ = Bv_ * (1 - 0.8 * wmix)[:, None] + lap(Bv_) * (0.8 * wmix)[:, None]
        for X_, T_, probe in ((Bv_, inp["Bt"], [0.0, -1.0, -40.0]), (inp["Qh"], inp["Th"], [0.0, 1.0, 4.0])):
            S_ = LS.Surface(X_, T_, n=3); g, _ = S_.gap(np.array([probe]))
            if g[0] > 0: S_ = LS.Surface(X_, T_, flip=True, n=3)
            out.append(S_)
        inp["_surfs"] = out
    return inp["_surfs"]

def clip_report(inp, Y, Pn=None, info=None):
    """penetration of the finished mesh: lekku vertices under the body / head skin (signed distance < 0), and (with the centrelines) tube against tube"""
    res = {}; mv = np.linalg.norm(Y - inp["X"], axis=1) > 0.02                           # the unchanged base is tucked under the head border on purpose: count only what moved
    for nm, S_ in zip(("body", "head"), body_surfaces(inp)):
        g, dd = S_.gap(Y[mv]); g0, _ = S_.gap(inp["X"][mv]); bad = (g < np.minimum(g0, 0.0) - 0.05) & (dd < 2.5)   # only penetration that is NEW (deeper than in the original shell); the head is open at the neck, far-away points would get a wrong sign
        res[nm] = (int(bad.sum()), float((g - np.minimum(g0, 0.0)).min()) if len(g) else 9.0)
    if Pn is not None and "_last_map" in inp:                                          # MESH-level self contact: a vertex inside the skin of a DISTANT part of the same lekku, or of the other one
        sidev, kv = inp["_last_map"]; arcv = np.zeros(len(Y))
        for sd in (1, -1):
            a_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pn[sd], axis=0), axis=1))]; m = sidev == sd; arcv[m] = a_[kv[m]] + (0 if sd == 1 else 1000.0)
        S_ = LS.Surface(Y, inp["T"], n=3); _, iv = cKDTree(Y).query(S_.P); arcs = arcv[iv]; tr = cKDTree(S_.P); nbad = 0; deep = 0.0
        tail_ = (arcv % 1000.0) > 20.0
        for v in np.where(tail_)[0]:
            ix = np.array(tr.query_ball_point(Y[v], 1.5), int)
            if not len(ix): continue
            far = ix[(np.abs(arcs[ix] - arcv[v]) > 8.0) & ((arcs[ix] % 1000.0) > 20.0)]
            if not len(far): continue
            j = far[np.argmin(np.linalg.norm(Y[v] - S_.P[far], axis=1))]; g = float((Y[v] - S_.P[j]) @ S_.N[j])
            if g < -0.05: nbad += 1; deep = min(deep, g)
        res["mesh_self"] = (nbad, deep)
    if Pn is not None:
        best = 9.0
        for sd in (1, -1):
            ik = info[sd]["ik"]; P_ = Pn[sd][ik:]; R_ = info[sd]["R"][ik:]; arc = np.cumsum(np.r_[0, np.linalg.norm(np.diff(P_, axis=0), axis=1)])
            pr = cKDTree(P_).query_pairs(5.0, output_type="ndarray")
            if len(pr):
                i, j = pr[:, 0], pr[:, 1]; m = np.abs(arc[i] - arc[j]) > 2.5 * (R_[i] + R_[j])
                if m.any(): best = min(best, float((np.linalg.norm(P_[i] - P_[j], axis=1) - R_[i] - R_[j])[m].min()))
        P1, P2 = Pn[1][info[1]["ik"]:], Pn[-1][info[-1]["ik"]:]; d, i = cKDTree(P2).query(P1)
        far = np.arange(len(P1)) * 0 + 1; res["self"] = best; res["sides"] = float((d - info[1]["R"][info[1]["ik"]:] - info[-1]["R"][info[-1]["ik"]:][i]).min())
    return res

def separate_sides(lk, Pn, keep, ds, margin=0.7, iters=80, inner=None):
    """push the two centrelines apart where the tubes of the LEFT and RIGHT lekku overlap (centre_path only handles one side at a time). Smooth displacement, the rigid base stays fixed.
    inner: side (+1 / -1) that stays where it is (it lies against the body, pushing it inwards would bury it); the OTHER lekku moves the whole way"""
    ik = {sd: int(np.searchsorted(lk.sides[sd]["s"], keep)) for sd in (1, -1)}; Rc = {sd: lk.sides[sd]["Rc"] for sd in (1, -1)}; kp = 0.5 / ds
    wgt = {sd: np.clip((np.arange(len(Pn[sd])) - ik[sd]) / (8.0 * kp), 0, 1)[:, None] for sd in (1, -1)}
    for it in range(iters):
        A, B = Pn[1][ik[1]:], Pn[-1][ik[-1]:]; ra, rb = Rc[1][ik[1]:], Rc[-1][ik[-1]:]
        pairs = cKDTree(A).query_ball_tree(cKDTree(B), float(ra.max() + rb.max() + margin)); ca = np.zeros_like(A); cb = np.zeros_like(B); worst = 0.0
        for i, js in enumerate(pairs):
            for j in js:
                dv = A[i] - B[j]; dist = float(np.linalg.norm(dv)); need = ra[i] + rb[j] + margin - dist
                if need <= 0: continue
                u = dv / dist if dist > 1e-6 else np.array([0.0, -1.0, 0.0]); worst = max(worst, need)
                if inner is None: ca[i] += u * need / 2; cb[j] -= u * need / 2
                elif inner == 1 and need > np.linalg.norm(cb[j]): cb[j] = -u * need                                  # one-sided: the moving lekku takes the largest push of its neighbours (not their sum)
                elif inner == -1 and need > np.linalg.norm(ca[i]): ca[i] = u * need
        if worst < 0.03: break
        for sd, c, off in ((1, ca, ik[1]), (-1, cb, ik[-1])):
            D = np.zeros_like(Pn[sd]); D[off:] = 0.8 * c; Pn[sd] = Pn[sd] + gaussian_filter1d(D, 2.0 * kp, axis=0, mode="nearest") * wgt[sd] * (2.0 if inner is None else 1.4)

def settle_panel(Y, Xm, Tm, head, others=()):
    """The scalp PANEL (shell vertices that lie on the head in the unposed shell Xm) must stay ON the skull: whatever posing / smoothing carried away from it (a 'shelf') is settled back to its original
    clearance (0.06..0.2), blended out over the first units of the tube. `others`: further head surfaces (the High Poly Head): the panel is judged against the NEAREST-SURFACE-BELOW of all of them, so it is
    also pushed back out where any of them would poke through (<= 0.6). Border vertices that were tucked under the skin keep their tuck. Weld-aware and smoothed (no creases)."""
    gX, dX = head.gap(Xm); _, iiX = head.tree.query(Y); gY, dY = head.gap(Y)
    for o in others: gO, _ = o.gap(Y); gY = np.minimum(gY, gO)
    wp = np.clip((2.6 - dX) / 1.3, 0, 1); wp = wp * wp * (3 - 2 * wp) * (Xm[:, 2] > -1.5); target = np.where(gX < 0.06, gX, np.clip(gX, 0.06, 0.2))
    shift = np.clip(gY - target, -0.6, 3.0) * wp; gW = LS.weld_ids(Xm); ngW = gW.max() + 1; cntW = np.bincount(gW, minlength=ngW).astype(float)
    D_ = -head.N[iiX] * shift[:, None]; nbW = LS._nbrs(Tm, len(Y))
    for _ in range(3):
        A_ = np.array([D_[q].mean(0) if len(q) else D_[i_] for i_, q in enumerate(nbW)]); D_ = 0.5 * D_ + 0.5 * A_; D_ = (np.array([np.bincount(gW, D_[:, k_], ngW) for k_ in range(3)]).T / cntW[:, None])[gW]
    return Y + D_


def make_pose(inp, name, left=None, right=None, end_z_left=None, end_z_right=None, keep=18.0, margin=0.3, smooth=2.5, soft=4.0, tip=14.0, ds=0.2, match=True, thick=1.0, thick_from=24.0, thick_ramp=14.0, inner=None, ringfit=True, side_margin=0.7, despike=False, panel_settle=True):
    """left/right: waypoint lists (head space, +x side values; 'mirror' on the left copies the right) for the -x / +x lekku (None = the current path);
    end_z_*: height of the tip (None = the current length). Returns new vertex positions (head space) + per-side info"""
    X, T = inp["X"], inp["T"]; lk = Lekku(X, T, ds=ds)
    surfs = body_surfaces(inp)
    allP0 = np.vstack([lk.sides[1]["P"], lk.sides[-1]["P"]]); lab0 = np.r_[np.ones(len(lk.sides[1]["P"]), int), -np.ones(len(lk.sides[-1]["P"]), int)]; idx0 = np.r_[np.arange(len(lk.sides[1]["P"])), np.arange(len(lk.sides[-1]["P"]))]
    _, near0 = cKDTree(allP0).query(X)
    for sd in (1, -1):                                                                # REAL tube radius per centre point (the shell is not a perfect circle): max radial offset of its vertices
        L_ = lk.sides[sd]; t_, n_, b_ = _frames(L_["P"]); Rc = L_["R"].copy(); mk = lab0[near0] == sd; vi = np.where(mk)[0]; k_ = idx0[near0[vi]]; dd = X[vi] - L_["P"][k_]
        rad = np.hypot((dd * n_[k_]).sum(1), (dd * b_[k_]).sum(1)); keep_ = np.abs((dd * t_[k_]).sum(1)) < 1.0; np.maximum.at(Rc, k_[keep_], rad[keep_])
        Rc = np.maximum(Rc, L_["R"]); Rc = gaussian_filter1d(np.maximum.accumulate(Rc[::-1])[::-1] * 0 + Rc, 3.0, mode="nearest"); L_["Rc"] = np.maximum(Rc, L_["R"])
        if thick != 1.0:                                                              # a fatter tube must keep off the body by its NEW radius
            tkv = 1.0 + (thick - 1.0) * np.clip((L_["s"] - thick_from) / thick_ramp, 0, 1); L_["Rc"] = L_["Rc"] * tkv; L_["R"] = L_["R"] * tkv
    cfg = {1: (right, end_z_right), -1: (right if (isinstance(left, str) and left == "mirror") else left, end_z_left)}; Pn, fr_old, fr_new, kl, sn = {}, {}, {}, {}, {}
    for side in (1, -1):
        wp, ez = cfg[side]
        Pn[side], kl[side], sn[side] = centre_path(lk.sides[side], side, keep, wp, ez, surfs, margin, smooth=smooth, soft=soft, tip=tip)
        fr_old[side] = _frames(lk.sides[side]["P"]); fr_new[side] = _frames(Pn[side])
    if match:                                                                         # BOTH lekku must be exactly the same length: the shorter one is redone with the longer one's length
        base_ = {sd: float(lk.sides[sd]["s"][int(np.searchsorted(lk.sides[sd]["s"], keep))]) for sd in (1, -1)}      # the rigid bases differ by ~0.4 units in the original shell
        t1, t2 = base_[1] + float(sn[1][-1]), base_[-1] + float(sn[-1][-1])
        if abs(t1 - t2) > 0.05:
            sh_ = 1 if t1 < t2 else -1; wp_s = cfg[sh_][0]; target = max(t1, t2)
            Pn[sh_], kl[sh_], sn[sh_] = centre_path(lk.sides[sh_], sh_, keep, wp_s, ("len", target - base_[sh_]), surfs, margin, smooth=smooth, soft=soft, tip=tip)
            fr_new[sh_] = _frames(Pn[sh_])
    separate_sides(lk, Pn, keep, ds, margin=side_margin, inner=inner)                                                  # the two lekku must not pass through each other (crossings, double wraps)
    for side in (1, -1): fr_new[side] = _frames(Pn[side])
    allP = np.vstack([lk.sides[1]["P"], lk.sides[-1]["P"]]); lab = np.r_[np.ones(len(lk.sides[1]["P"]), int), -np.ones(len(lk.sides[-1]["P"]), int)]; idx = np.r_[np.arange(len(lk.sides[1]["P"])), np.arange(len(lk.sides[-1]["P"]))]
    Xm = inp.get("Xr", X); Tm = inp.get("Tr", T); tree = cKDTree(allP); _, near = tree.query(Xm); Y = Xm.copy()
    for v in range(len(Xm)):
        side, k = lab[near[v]], idx[near[v]]; P0 = lk.sides[side]["P"]; t, nn, b = fr_old[side]; tn, nnn, bn = fr_new[side]; d = Xm[v] - P0[k]
        dt, dn, db = d @ t[k], d @ nn[k], d @ b[k]; k2 = min(k + 1, len(P0) - 1); k1 = max(k - 1, 0)
        stretch = np.linalg.norm(Pn[side][k2] - Pn[side][k1]) / max(np.linalg.norm(P0[k2] - P0[k1]), 1e-9)
        tk = 1.0 + (thick - 1.0) * float(np.clip((lk.sides[side]["s"][k] - thick_from) / thick_ramp, 0, 1)) if thick != 1.0 else 1.0            # fatter tube along the stretched part (same seam at the head)
        if tk != 1.0:                                                                    # thicken the TUBE only: vertices of the scalp panel (further from the axis than the tube, they lie ON the head) must not be pushed away from the head (that made a visible shelf)
            Rv = float(lk.sides[side]["Rc"][k]); rad = float(np.hypot(dn, db)); wr = float(np.clip((2.3 * Rv - rad) / (0.9 * Rv), 0, 1)); wr = wr * wr * (3 - 2 * wr); tk = 1.0 + (tk - 1.0) * wr
        Y[v] = Pn[side][k] + dt * stretch * tn[k] + tk * (dn * nnn[k] + db * bn[k])
    _, near0m = cKDTree(allP0).query(Xm); inp["_last_map"] = (lab0[near0m].copy(), idx0[near0m].copy())                       # which centre point (side, index) each vertex belongs to, for clip_report
    moved = np.linalg.norm(Y - Xm, axis=1) > 0.02                                       # final guarantee on the mesh itself: no vertex under the skin
    if ringfit:                                                                         # residual penetration: shift whole RINGS (all vertices of one centre point together), smoothly along the lekku - a round tube that bulges around the obstacle instead of dents
        side_v, k_v = lab[near], idx[near]; lift_ = max(0.05, 0.7 * (margin - 0.3)); lift_h_ = min(lift_, 0.2); mv = np.where(moved)[0]; kpp = 0.5 / ds; ikk = {sd: int(np.searchsorted(lk.sides[sd]["s"], keep)) for sd in (1, -1)}
        wb = {sd: np.clip((np.arange(len(lk.sides[sd]["P"])) - ikk[sd]) / (8.0 * kpp), 0, 1)[:, None] for sd in (1, -1)}
        allc = np.vstack([Pn[1], Pn[-1]]); allr = np.r_[lk.sides[1]["Rc"], lk.sides[-1]["Rc"]]; alls = np.r_[lk.sides[1]["s"], lk.sides[-1]["s"]]; alls_side = np.r_[np.ones(len(Pn[1])), -np.ones(len(Pn[-1]))]; tr_ = cKDTree(allc)
        sm_ = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        for sd in (1, -1):                                                                    # rings squeezed between this lekku's other windings / the other lekku / the neck keep (most of) their place: SOFT weights, smoothed along the lekku, so no step appears where the shift starts / stops
            P_ = Pn[sd]; Rc_ = lk.sides[sd]["Rc"]; s_ = lk.sides[sd]["s"]; wsoft = np.ones(len(P_))
            for i in range(0, len(P_)):
                gap = 99.0
                for j in tr_.query_ball_point(P_[i], float(2.2 * Rc_[i] + 4.5)):
                    if alls_side[j] == sd and abs(alls[j] - s_[i]) < 6.0 * Rc_[i]: continue
                    gap = min(gap, float(np.linalg.norm(allc[j] - P_[i]) - Rc_[i] - allr[j]))
                w1 = float(sm_((gap - 0.4) / 3.2)); w2 = 1.0
                if P_[i][2] > -16.0: w2 = float(sm_((np.hypot(P_[i][0], P_[i][1] + 1.2) - 10.5) / 3.5))                    # around the neck (wraps, ties): held by the neck and the other windings
                wsoft[i] = min(w1, w2)
            wb[sd] = wb[sd] * gaussian_filter1d(wsoft, 2.5 / ds, mode="nearest")[:, None]
        for it in range(10):
            req = np.zeros(len(mv)); dirs = np.zeros((len(mv), 3))
            for si2_, S_ in enumerate(surfs):
                gp_, d_ = S_.gap(Y[mv]); _, ii_ = S_.tree.query(Y[mv]); r_ = np.where(d_ < 5.0, np.maximum((lift_ if si2_ == 0 else lift_h_) - gp_, 0.0), 0.0); upd = r_ > req; req = np.where(upd, r_, req); dirs = np.where(upd[:, None], S_.N[ii_], dirs)
            if req.max() < 0.04: break
            order = np.argsort(req); vec = dirs * req[:, None]; shift = {}
            for sd in (1, -1):
                Dk = np.zeros((len(lk.sides[sd]["P"]), 3)); sel = (side_v[mv][order] == sd) & (req[order] > 0); Dk[k_v[mv][order][sel]] = vec[order][sel]      # per ring: the push of its deepest vertex
                w_ = int(4.0 / ds); Dm = Dk.copy()
                for sh in range(1, w_ + 1):                                                    # widen: every ring takes the strongest push within +-4 units (the peak stays), then a wide gaussian turns the plateau edges into long smooth ramps: a bulge, never a kink
                    for R_ in (np.roll(Dk, sh, axis=0), np.roll(Dk, -sh, axis=0)): Dm = np.where((np.linalg.norm(R_, axis=1) > np.linalg.norm(Dm, axis=1))[:, None], R_, Dm)
                shift[sd] = gaussian_filter1d(Dm, 2.0 / ds, axis=0, mode="nearest") * wb[sd] * 1.3
            for sd in (1, -1):
                m_ = side_v[mv] == sd; Y[mv[m_]] += shift[sd][k_v[mv][m_]]
    lift_b = max(0.05, 0.7 * (margin - 0.3)); lift_h = min(lift_b, 0.2)                                                   # body: the margin (bodies in game are bigger than the reference mesh); head: always close
    Y = LS.fit(Y, Tm, surfs, lift=[lift_b, lift_h], contact=5.0, passes=8, blur_iters=3, only=moved)
    if panel_settle: Y = settle_panel(Y, Xm, Tm, surfs[1])
    if despike:                                                                          # kinks where the tube is squeezed between neck / shoulder / the other windings (the 'crumpled collar'): relax ONLY the kinked vertices, then restore the clearance; repeat
        g = LS.weld_ids(Xm); ng = g.max() + 1; nbs = LS._nbrs(Tm, len(Xm)); E = np.unique(np.sort(np.vstack([Tm[:, [0, 1]], Tm[:, [1, 2]], Tm[:, [2, 0]]]), axis=1), axis=0); lift_d = max(0.05, 0.7 * (margin - 0.3))
        for it_ in range(6):
            fn = np.cross(Y[Tm[:, 1]] - Y[Tm[:, 0]], Y[Tm[:, 2]] - Y[Tm[:, 0]]); N_ = np.zeros_like(Y)
            for k_ in range(3): np.add.at(N_, g[Tm[:, k_]], fn)
            N_ = N_[g]; N_ /= np.maximum(np.linalg.norm(N_, axis=1, keepdims=True), 1e-12)
            ang = np.degrees(np.arccos(np.clip((N_[E[:, 0]] * N_[E[:, 1]]).sum(1), -1, 1))); badv = np.zeros(len(Y), bool); badE = E[(ang > 26.0) & (np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) > 0.04)]
            badv[badE.ravel()] = True; badv &= moved
            for _ in range(2): badv |= np.array([bool(badv[q].any()) if len(q) else False for q in nbs]) & moved                  # grow a little: relax the neighbourhood, not just the kink
            if not badv.any(): break
            avg = np.array([Y[q].mean(0) if len(q) else Y[i_] for i_, q in enumerate(nbs)]); cnt = np.bincount(g, minlength=ng).astype(float)
            Yn = np.where(badv[:, None], 0.5 * Y + 0.5 * avg, Y); acc = np.array([np.bincount(g, Yn[:, k_], ng) for k_ in range(3)]).T / cnt[:, None]; Y = np.where(badv[:, None], acc[g], Y)         # seam duplicates move together
            Y = LS.fit(Y, Tm, surfs, lift=lift_d, contact=5.0, passes=6, blur_iters=2, only=moved)
    return Y, kl, Pn, {sd: dict(R=lk.sides[sd]["R"], Rc=lk.sides[sd]["Rc"], s=lk.sides[sd]["s"], sn=sn[sd], total=float(lk.sides[sd]["s"][int(np.searchsorted(lk.sides[sd]["s"], keep))] + sn[sd][-1]), ik=int(np.searchsorted(lk.sides[sd]["s"], keep))) for sd in (1, -1)}

def neck_ellipse(inp, z, xlim=8.0, band=0.8):
    """centre and half-widths of the neck at height z (body + head points with |x|<xlim)"""
    P = np.vstack([inp["Bv"], inp["Qh"]]); m = (np.abs(P[:, 2] - z) < band) & (np.abs(P[:, 0]) < xlim); q = P[m]
    return (q[:, 0].min() + q[:, 0].max()) / 2, (q[:, 1].min() + q[:, 1].max()) / 2, (q[:, 0].max() - q[:, 0].min()) / 2, (q[:, 1].max() - q[:, 1].min()) / 2

def neck_wrap(inp, z0, z1, deg0=-5.0, deg1=270.0, off=2.5, step=22.5, fixed=None):
    """waypoints (for the +x lekku) winding around the neck: angle 0 = +x side, 90 = front (+y), 180 = -x side, 270 = back. Height goes z0 -> z1
    linearly with the angle; off = distance of the centreline from the neck surface (lekku radius + gap)."""
    pts = []
    for d in np.arange(deg0, deg1 + 1e-6, step):
        z = z0 + (z1 - z0) * (d - deg0) / (deg1 - deg0); cx, cy, a, b = fixed if fixed is not None else neck_ellipse(inp, z); th = np.radians(d)
        pts.append((cx + (a + off) * np.cos(th), cy + (b + off) * np.sin(th), z))
    return pts

def _bt(inp, key, cols):
    if key not in inp: inp[key] = cKDTree(inp["Bv"][:, cols])
    return inp[key]

def body_top_z(inp, x, y, r=1.8):
    i = _bt(inp, "_t_xy", [0, 1]).query_ball_point([x, y], r); return inp["Bv"][i, 2].max() if i else np.nan

def body_back_y(inp, x, z, r=1.8):
    i = _bt(inp, "_t_xz", [0, 2]).query_ball_point([x, z], r); return inp["Bv"][i, 1].min() if i else np.nan

def body_front_y(inp, x, z, r=1.8):
    i = _bt(inp, "_t_xz", [0, 2]).query_ball_point([x, z], r); return inp["Bv"][i, 1].max() if i else np.nan

def helix_wrap(inp, deg0, deg1, z0, pitch, off=2.8, fixed=None, sag=1.4, step=10.0, grow=0.03):
    """looser neck wrap (+x lekku frame): a helix that descends `pitch` per full turn, droops by `sag` over the front half, and gets slightly wider
    as it goes down (the neck widens into the shoulders). Returns waypoints."""
    cx, cy, a, b = fixed; pts = []
    for d in np.arange(deg0, deg1 + 1e-6, step):
        th = np.radians(d); z = z0 - pitch * (d - deg0) / 360.0 - sag * max(0.0, np.sin(th)) ** 2; g = 1 + grow * (z0 - z)
        pts.append((cx + (a * g + off) * np.cos(th), cy + (b * g + off) * np.sin(th), z))
    return pts

def drape_down(inp, x0, x1, z0, z1, front=True, gap=3.2, n=7, y0=None, smooth=0.0, bridge=0.0):
    """waypoints that lie on the body: z from z0 to z1 (descending), x gliding x0 -> x1, y = body front (or back) surface +- gap.
    y0: starting y (e.g. where the previous segment ended); y glides from y0 to the surface over the first third so nothing jumps.
    smooth: width (in waypoints) of a low-pass over the surface line, so the lekku follows the SHAPE of the back (waist, hips) instead of every bump"""
    ts = np.linspace(0, 1, n); zs = z0 + (z1 - z0) * ts; xs = x0 + (x1 - x0) * (ts * ts * (3 - 2 * ts))
    ys = np.array([body_front_y(inp, x, z) + gap if front else body_back_y(inp, x, z) - gap for x, z in zip(xs, zs)])
    if np.isnan(ys).any():                                                             # below / beside the body: keep the last valid value
        ok = np.where(~np.isnan(ys))[0]; ys = np.interp(np.arange(n), ok, ys[ok]) if len(ok) else np.full(n, y0 if y0 is not None else 0.0)
    if bridge > 0:                                                                     # straight over hollows: the lekku rests on the PROTRUDING parts (shoulder blades, hips / bust, belly) and bridges the waist instead of dipping into it
        wn = max(int(round(bridge / max(abs(z1 - z0) / (n - 1), 1e-6))), 1); pad = np.pad(ys, wn, mode="edge")
        env = np.array([(pad[i:i + 2 * wn + 1].max() if front else pad[i:i + 2 * wn + 1].min()) for i in range(n)]); ys = gaussian_filter1d(env, max(wn / 2.0, 1.0), mode="nearest")
    if smooth: ys = gaussian_filter1d(ys, smooth, mode="nearest")
    if y0 is not None: s = np.clip(ts * 3, 0, 1); s = s * s * (3 - 2 * s); ys = y0 * (1 - s) + ys * s
    return [(float(x), float(y), float(z)) for x, y, z in zip(xs, ys, zs)]

def arc_exit(p_end, p_prev, r=4.5, n=7):
    """quarter-circle that turns the direction of travel at p_end (coming from p_prev) smoothly into straight down: the lekku keeps going the way it was
    going and then FALLS (gravity), instead of snapping to a new direction. Returns waypoints (the first one is p_end itself, the last is heading straight down)."""
    p_end = np.array(p_end, float); t = p_end - np.array(p_prev, float); t[2] = 0; t /= max(np.linalg.norm(t), 1e-9); pts = []
    for ph in np.linspace(0, np.pi / 2, n):
        pts.append(tuple(p_end + r * np.sin(ph) * t + np.array([0, 0, -r * (1 - np.cos(ph))])))
    return pts

def over_shoulder(inp, pts_xy, gap=2.6):
    """waypoints on top of the shoulder: for each (x, y) the z is the body top there + gap"""
    return [(x, y, body_top_z(inp, x, y) + gap) for x, y in pts_xy]

def chain(*segs, n=5, pull=1.0):
    """join waypoint segments with cubic Hermite curves that carry the direction through (no right-angle corners): the curve leaves the end of one
    segment along its last direction and arrives at the start of the next along its first direction."""
    out = [tuple(p) for p in segs[0]]
    for A, B in zip(segs[:-1], segs[1:]):
        a, b = np.array(A[-1], float), np.array(B[0], float); ta = a - np.array(A[-2], float); tb = np.array(B[1], float) - b
        d = np.linalg.norm(b - a); ta = ta / max(np.linalg.norm(ta), 1e-9) * d * pull; tb = tb / max(np.linalg.norm(tb), 1e-9) * d * pull
        for t in np.linspace(0, 1, n + 2)[1:-1]:
            h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
            out.append(tuple(h00 * a + h10 * ta + h01 * b + h11 * tb))
        out += [tuple(p) for p in B]
    return out

def tube_gap(Pa, Ra, Pb, Rb):
    """smallest (centreline distance - radii) between two lekku centrelines (negative = the tubes overlap)"""
    d, i = cKDTree(Pb).query(Pa); return float((d - Ra - Rb[i]).min())

def clearance(inp, Y):
    """distance of the lekku vertices to the nearest body / head vertex (mesh-vertex distance, so ~0.3 coarser than the true surface)"""
    db, _ = cKDTree(inp["Bv"]).query(Y); dh, _ = cKDTree(inp["Qh"]).query(Y); return db.min(), dh.min()
