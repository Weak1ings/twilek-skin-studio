"""
male_lekku - the male Twi'lek lekku: the female shell conformed to the standard male head, made THICKER (and wider apart), in poses designed for the male body.

Inputs: vanilla male head (Reference Assets/Vanilla Male/malehead.nif, 898 verts, same head-local frame as the female head nif) and the HIMBO 'Vanilla Nude' body (the standard male body of
the HIMBO BodySlide project; world frame -> head-local by subtracting HEAD_TR like the female bodies). The poses reuse lekku_pose (make_pose) with male waypoints.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lekku_pose as LP, lekku_snap as LS, twilek_face_tool as F

ROOT = LP.ROOT
MALE_HEAD = os.path.join(ROOT, "Reference Assets", "Vanilla Male", "malehead.nif")
MALE_HEAD_HD = os.path.join(ROOT, "Reference Assets", "HD High Poly Head", "01 Loose", "meshes", "KL", "High Poly Head", "malehead.nif")      # High Poly Head male head (world frame: head-local + HEAD_TR)
MALE_BODY = os.path.join(ROOT, "Reference Assets", "Vanilla Male", "HIMBO SOS.nif")          # the NUDE HIMBO body (SOS variant: 11007 verts, no underwear - the Tempered nude / SOS skin sets use it); the NeverNude one has a hole filled by boxers
THICK = 1.38                       # tube radius factor of the male lekku (the female ones are slender); applied from arc THICK_FROM with a ramp
THICK_FROM, THICK_RAMP = 12.0, 12.0                         # the crown / lobe stay as shaped; the thickening starts below them (more facets otherwise)
WRAP_Z = float(os.environ.get("WZ", -10.0))
CR_Z, CL_Z, COLLAR_END, COLLAR_X1 = float(os.environ.get("CRZ", -6.5)), float(os.environ.get("CLZ", -8.5)), float(os.environ.get("CEND", 150)), float(os.environ.get("CX1", -2.0))


EAR_CLEAR = 1.8                      # units: shell triangles with a vertex this close to the male ear are removed (the ear opening of the shell was made for the female cone ear)


def trim_ear(X, T, Q, UV, clear=EAR_CLEAR):
    """T without the triangles that come within `clear` units of the (human) ear of the male head. The ear = head vertices in the ear UV islands at the sides of the map."""
    from scipy.spatial import cKDTree
    ear = ((UV[:, 0] < 0.15) | (UV[:, 0] > 0.85)) & (UV[:, 1] > 0.26) & (UV[:, 1] < 0.60) & (np.abs(Q[:, 0]) > 4.0)
    if not ear.any(): return T
    d, _ = cKDTree(Q[ear]).query(X)
    return np.asarray(T)[~(d[np.asarray(T)] < clear).any(1)]


def load_male_inputs(thick_head_lift=0.12):
    inp = LP.load_inputs(); NifFile = inp["NifFile"]; HDNIF[:] = [NifFile]
    h = NifFile(MALE_HEAD).shapes[0]; Qm, Tm = np.array(h.verts, float), np.array(h.tris)
    b = [s for s in NifFile(MALE_BODY).shapes if len(s.verts) > 5000][0]; Bv, Bt = np.array(b.verts, float) - LP.HEAD_TR, np.array(b.tris)
    m = dict(inp, Qh=Qm, Th=Tm, Bv=Bv, Bt=Bt, head_shape=h, inflate=0.0, inflate_hip=0.0)
    m.pop("_surfs", None)
    # conform the female shell to the male head: a SMOOTH displacement field (push out where the shell sinks into the male skull, pull in where it floats), diffused over the shell so it never creates creases / facets
    S_head = LP.body_surfaces(m)[1]; X = m["X"].copy(); T = m["T"]; n = len(X); gp, d = S_head.gap(X); _, ii = S_head.tree.query(X); Nn = S_head.N[ii]
    g = LS.weld_ids(X); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); nb = LS._nbrs(T, n)
    wavg = lambda A: (np.array([np.bincount(g, A[:, k], ng) for k in range(A.shape[1])]).T / cnt[:, None])[g]
    w = np.clip((3.0 - d) / 1.5, 0, 1); w = w * w * (3 - 2 * w); amt = np.clip(thick_head_lift - gp, -1.5, 2.2) * (d < 3.0); D = Nn * (amt * w)[:, None]
    for _ in range(30):
        A = np.array([D[q].mean(0) if len(q) else D[i] for i, q in enumerate(nb)]); D = wavg(D + 0.65 * (A - D))
    Xc = X + D; near = d < 3.5
    m["X"] = LS.fit(Xc, T, [S_head], lift=thick_head_lift, contact=2.5, passes=6, blur_iters=4, only=near)
    T = trim_ear(m["X"], T, Qm, np.array(h.uvs, float)); m["T"] = T                                 # the female ear holes are too small for the human ear: clear the shell around it (no flap over the ear top)
    m["X"] = tuck_border(m["X"], T, [S_head] + hd_surfaces(inp["NifFile"]), lift=thick_head_lift)
    m["X_female"] = X; m["_surfs"] = None; m.pop("_surfs")
    return m


def bone_surface(NifFile, path, n=3):
    """a head NIF as a Surface in head-local space = NPC Head bone space, through the shape's own skin-to-bone transform (as the game places it; the High Poly Head is rotated
    0.6 degrees against its nif frame: 0.12 units at the scalp, more than the clearances of the lekku edge)"""
    h = NifFile(path).shapes[0]; x = h.get_shape_skin_to_bone("NPC Head [Head]")
    V = np.array(h.verts, float) @ np.array(x.rotation, float).T * float(x.scale) + np.array(list(x.translation), float); T = np.array(h.tris)
    S = LS.Surface(V, T, n=n); g, _ = S.gap(np.array([[0.0, 1.0, 4.0]]))
    return S if g[0] <= 0 else LS.Surface(V, T, flip=True, n=n)


def hd_surfaces(NifFile):
    """the High Poly Head male head as a Surface in head-local space (empty list when the reference is missing)"""
    if not os.path.exists(MALE_HEAD_HD): return []
    return [bone_surface(NifFile, MALE_HEAD_HD)]


def tuck_border(X, T, surfs, lift=0.12, tuck=0.25, width=2.4):
    """The open border of the shell (the hairline) tucks just UNDER the skin of BOTH male heads (vanilla and High Poly Head), blending to the normal lift over `width` units, and the interior stays above
    every head: no gap, no visible edge on either head. Weld-aware (seam duplicates move together)."""
    n = len(X); g = LS.weld_ids(X); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float)
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1); u, c = np.unique(E, axis=0, return_counts=True); bd = np.zeros(n, bool)
    for a, b in u[c == 1]: bd[a] = bd[b] = True
    bg = np.zeros(ng, bool); np.maximum.at(bg, g, bd); bd = bg[g]
    nbr = [[] for _ in range(n)]
    for a, b in u: nbr[a].append(b); nbr[b].append(a)
    dist = np.where(bd, 0.0, 1e9)                                                                         # graph distance from the border (Dijkstra-ish relaxation, a few sweeps)
    for _ in range(40):
        ch = False
        for i in range(n):
            for j in nbr[i]:
                dd = dist[j] + float(np.linalg.norm(X[i] - X[j]))
                if dd < dist[i] - 1e-9: dist[i] = dd; ch = True
        if not ch: break
    bw = np.clip((width - dist) / width, 0, 1); bw = bw * bw * (3 - 2 * bw)
    gaps = []; norms = []
    for S in surfs:
        gp, d = S.gap(X); _, ii = S.tree.query(X); gaps.append(np.where(d < 4.0, gp, 99.0)); norms.append(S.N[ii])
    G = np.array(gaps); Nn = norms[0]; gmax = np.max(np.where(G < 90, G, -99), axis=0); gmin = np.min(G, axis=0)
    inward = np.clip(gmax + tuck, 0, 2.0) * bw * (gmax > -50)                                              # border band: below both heads
    outward = np.clip(lift - gmin, 0, 1.0) * (1 - bw) * (gmin < 90)                                        # interior: above both heads
    D = Nn * (outward - inward)[:, None]; nb = LS._nbrs(T, n)
    D0 = D.copy(); hold = bw > 0.55                                                                          # the border band keeps its full tuck; the correction is smoothed only where it blends into the interior
    for _ in range(6):
        A = np.array([D[q].mean(0) if len(q) else D[i] for i, q in enumerate(nb)]); D = 0.6 * D + 0.4 * A
        acc = np.array([np.bincount(g, D[:, k], ng) for k in range(3)]).T / cnt[:, None]; D = np.where(hold[:, None], D0, acc[g])
    return X + D


if __name__ == "__main__":
    inp = load_male_inputs(); X, Xf = inp["X"], inp["X_female"]; mv = np.linalg.norm(X - Xf, axis=1)
    print("shell verts moved onto the male head: %d (max %.2f, mean of moved %.2f)" % ((mv > 0.02).sum(), mv.max(), mv[mv > 0.02].mean()))
    print("male head bbox", inp["Qh"].min(0).round(1), inp["Qh"].max(0).round(1), "| male body bbox", inp["Bv"].min(0).round(1), inp["Bv"].max(0).round(1))


# ------------------------------------------------------------------------------------------------------------------ catalogue
REGULAR, LONG = 1.0, 1.57


def catalog(inp):
    """{key: dict(title, desc, pose=<make_pose kwargs>, ...)} for the male: waypoints are for the +x side (head space, x grows to the male's wider neck / shoulders)"""
    C = LP.chain; xs = 1.2; SIDE = [(9.6, -9.0, -1.0), (11.0, -6.0, -4.0)]; KW = dict(smooth=5.0, soft=12.0, thick=THICK, thick_from=THICK_FROM, thick_ramp=THICK_RAMP); S = {}
    def put(key, title, desc, pose, **kw): S[key] = dict(title=title, desc=desc, pose=pose, **kw)
    BACK = C([(8.6 * xs, -9.6, -3.0), (9.2 * xs, -10.6, -8.5)], LP.drape_down(inp, 9.2 * xs, 8.4 * xs, -16.0, -112.0, front=False, gap=3.4, n=24, y0=-11.0, smooth=2.5, bridge=14.0), n=6, pull=1.4)
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
        put("MaleBack" + nm, "Back (%s)" % nm, "Both lekku hang down the back behind the shoulders; %s length." % nm.lower(), dict(right=BACK, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.5, **KW))
    # ---- pose 2: one lekku over the shoulder and across the front of the body (sash), the other behind
    FRONT_SH = LP.over_shoulder(inp, [(11.6, -3.0), (11.8, 0.8), (10.4, 3.8)], gap=3.0)
    SASH = C(SIDE, FRONT_SH, LP.drape_down(inp, 9.0, -4.0, -15.0, -70.0, front=True, gap=3.2, y0=FRONT_SH[-1][1], n=14, smooth=1.5), n=7, pull=1.5)
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
        put("MaleSashBack" + nm, "Front Sash + Back (%s)" % nm, "The right lekku passes over the shoulder and across the front of the body; the left lekku hangs down the back. %s length." % nm.lower(),
            dict(right=SASH, left=BACK, end_z_right=("scale", k), end_z_left=("scale", k), margin=0.5, **KW), body=True)
        put("MaleSashBack" + nm + "Mirror", "Front Sash + Back (%s, Mirrored)" % nm, "The left lekku passes over the shoulder and across the front of the body; the right lekku hangs down the back. %s length." % nm.lower(),
            dict(right=BACK, left=SASH, end_z_right=("scale", k), end_z_left=("scale", k), margin=0.5, **KW), body=True)
    # ---- more male styles: the female hanging / frontal shapes re-routed for the wider male shoulders (the paths are taken at the male body surface, so they line up)
    SHORT, XLONG = 0.5, 3.0
    for k, nm in ((SHORT, "Short"), (XLONG, "Extra Long")):
        put("MaleBack" + nm.replace(" ", ""), "Back (%s)" % nm, "Both lekku hang down the back behind the shoulders; %s length." % nm.lower(), dict(right=BACK, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.5, **KW))
    TIGHT = C([(8.0, -8.6, -1.0), (8.6, -6.4, -4.0)], [(8.4, -9.8, -6.0), (8.2, -10.6, -12.0)], LP.drape_down(inp, 8.0, 7.4, -16.0, -52.0, front=False, gap=3.0, n=10, y0=-10.6, smooth=1.5, bridge=10.0), n=6, pull=1.4)
    for k, nm in ((SHORT, "Short"), (REGULAR, "Regular"), (LONG, "Long")):
        put("MaleTight" + nm, "Tight (%s)" % nm, "Both lekku hang close behind the neck and lie against the back; %s length." % nm.lower(), dict(right=TIGHT, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.5, **KW))
    FLARED = C([(8.4, -8.2, -1.0), (9.8, -6.0, -4.0)], [(12.0, -8.6, -5.5), (16.0, -9.0, -11.0), (19.0, -9.2, -19.0), (19.6, -9.2, -32.0), (19.6, -9.2, -48.0)], n=6, pull=1.4)
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
        put("MaleFlared" + nm, "Flared (%s)" % nm, "Both lekku swing out over the shoulder blades and then hang straight down beside the arms; %s length." % nm.lower(), dict(right=FLARED, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.5, **KW))
    FSH = LP.over_shoulder(inp, [(11.4, -3.0), (11.8, 0.5), (10.6, 3.4)], gap=3.0)
    FRONT = C(SIDE, FSH, LP.drape_down(inp, 10.0, 8.0, -14.5, -62.0, front=True, gap=3.0, y0=FSH[-1][1], n=10), n=7, pull=1.5)
    CSH = LP.over_shoulder(inp, [(9.4, -2.6), (7.4, 0.8), (6.0, 3.6)], gap=3.0)
    CENTER = C(SIDE, CSH, LP.drape_down(inp, 6.0, 5.0, -14.5, -62.0, front=True, gap=3.0, y0=CSH[-1][1], n=14, smooth=1.0), n=7, pull=1.5)
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
        put("MaleFrontalParted" + nm, "Frontal, Parted (%s)" % nm, "Both lekku pass over the shoulders and rest against the chest, one at each side; %s length." % nm.lower(), dict(right=FRONT, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.6, **KW), body=True)
        put("MaleFrontalCentered" + nm, "Frontal, Centered (%s)" % nm, "Both lekku pass over the shoulders and rest against the centre of the chest; %s length." % nm.lower(), dict(right=CENTER, left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), margin=0.6, **KW), body=True)
    # ---- neck wraps, the male way: the helix sits at the base of the neck (chin at z -11, shoulders from z -10), one lekku winds round and its end falls down the back, the other hangs behind
    NECKM = LP.neck_ellipse(inp, WRAP_Z - 0.5, xlim=7.5); ENTRY_M = [(8.2, -8.6, -2.0), (8.5, -8.2, -6.0)]
    def helixM(d0, d1, z0, pitch=4.2, off=3.4, grow=0.03, sag=1.0): return LP.helix_wrap(inp, d0, d1, z0, pitch, fixed=NECKM, off=off, grow=grow, sag=sag)
    def fallM(h, x1, z1, front):
        arc = LP.arc_exit(h[-1], h[-2], r=5.0); p = arc[-1]
        if not front: return arc + LP.drape_down(inp, p[0], x1, p[2] - 2.0, z1, front=False, gap=3.4, n=10, y0=p[1], smooth=1.2, bridge=8.0)[1:]
        return arc + LP.drape_down(inp, p[0], x1, p[2] - 2.0, z1, front=True, gap=3.2, y0=p[1], n=10, bridge=6.0)[1:]
    HSM = helixM(-40, 250, WRAP_Z); WSB = C(ENTRY_M, HSM, fallM(HSM, 1.0, -30.0, False)[1:], n=6, pull=1.4)
    for mir in (False, True):
        pw = dict(right=WSB, left=BACK, end_z_right=("hang", 0.0), end_z_left=None, margin=0.3, side_margin=0.8, **KW) if not mir else dict(left=WSB, right=BACK, end_z_left=("hang", 0.0), end_z_right=None, margin=0.3, side_margin=0.8, **KW)
        put("MaleNeckWrapBack" + ("Mirror" if mir else ""), "Neck Wrap, Back" + (" (Mirrored)" if mir else ""), "The %s lekku winds once around the neck and its end hangs down the back; the %s lekku hangs down the back to the same length." % (("left", "right") if mir else ("right", "left")), pw, body=True, wraps=((-1,) if mir else (1,)))
    # (the neck scarf / collar experiments were dropped: two thick tubes crossing in front of the throat kinked; the neck wraps above are the male wraps)
    return S


HDNIF = []                                   # set to [NifFile] by the builders so smooth_roots can judge against the High Poly Head too


def smooth_roots(Y, T, Xw, surfs, margin, zmin=-3.0, iters=10, lam=0.55):
    """relax the faceted lumps where the thick male lekku leave the head (crown / lobes): weld-aware Laplacian smoothing of the INTERIOR vertices above zmin (the open border of the shell stays put so
    the fit to the skull is kept), then restore the clearance to the head / body"""
    g = LS.weld_ids(Xw); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); nb = LS._nbrs(T, len(Y))
    TG = g[np.asarray(T)]; E = np.sort(np.vstack([TG[:, [0, 1]], TG[:, [1, 2]], TG[:, [2, 0]]]), axis=1); E = E[E[:, 0] != E[:, 1]]
    u, c = np.unique(E, axis=0, return_counts=True); bg = np.zeros(ng, bool); bg[u[c == 1].ravel()] = True; border = bg[g]
    # border on the WELDED mesh: the tube's UV seam and the cap / strip ring of the texture layout (lekku_uv.split_ring) are duplicated vertices, not open edges
    # (counting them as border froze that ring while the rest was smoothed = a crease across the crown, 2026-10-15)
    w = np.clip((Y[:, 2] - zmin) / 3.0, 0, 1); w = (w * w * (3 - 2 * w)) * (~border)
    for _ in range(iters):
        A = np.array([Y[q].mean(0) if len(q) else Y[i] for i, q in enumerate(nb)]); Yn = Y + lam * w[:, None] * (A - Y)
        acc = np.array([np.bincount(g, Yn[:, k], ng) for k in range(3)]).T / cnt[:, None]; Y = np.where(w[:, None] > 0, acc[g], Y)
    lb = max(0.05, 0.7 * (margin - 0.3))
    Y = LS.fit(Y, T, surfs, lift=[lb, min(lb, 0.2)], contact=3.0, passes=6, blur_iters=2, only=(w > 0))
    return LP.settle_panel(Y, Xw, T, surfs[1], others=hd_surfaces(HDNIF[0]) if HDNIF else ())                      # head clearance always small (the big physics margin is for the body)
