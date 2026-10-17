#!/usr/bin/env python3
"""
make_hd_head - build the Twi'lek head for the HD High Poly Head: same vertex count and order as the HD head (so its .tri morph files keep working),
human ears flattened into the skull, Twi'lek dome ears raised exactly where (and as big as) they are on the standard 996-vertex Twi'lek head.

  python make_hd_head.py [--hd-nif <HD femalehead.nif>] [--out <folder>]

Needs (paths are the project defaults): the ORIGINAL Twi'lek head (_CONVERTED_BACKUP), the vanilla female head (Reference Assets/Vanilla Head),
the HD head (Reference Assets/HD High Poly Head/05 Female UV). Writes <out>/meshes/Twilek/Twi'lekFHeadHD.nif and prints a validation report.
"""
import argparse, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import twilek_face_tool as F
import twilek_skin_match as M

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

def load_hd_setup(hd_nif=None, tw_nif=None, vanilla_nif=None):
    """tw_nif = the standard 996-vertex Twi'lek head, vanilla_nif = the vanilla female head, hd_nif = High Poly Head's female head (the project defaults are used for what is not given)"""
    NifFile, NODEID_NONE = F.load_pynifly()
    tw = NifFile(tw_nif or os.path.join(ROOT, "_CONVERTED_BACKUP/meshes/Twilek/Twi'lekFHead.nif")).shapes[0]
    P, T = np.array(tw.verts), np.array(tw.tris)
    va = NifFile(vanilla_nif or os.path.join(ROOT, "Reference Assets/Vanilla Head/femalehead.nif")).shapes[0]
    V, Tv, UVv = np.array(va.verts), np.array(va.tris), np.array(va.uvs)
    hd_path = hd_nif or os.path.join(ROOT, "Reference Assets/HD High Poly Head/05 Female UV/meshes/KL/High Poly Head/femalehead.nif")
    hd = NifFile(hd_path).shapes[0]
    tr = np.array(tw.transform.translation[:], float)            # the 996 heads store local vertices + this skin offset; the HD head stores them already offset
    return dict(NifFile=NifFile, NODEID_NONE=NODEID_NONE, tw=tw, P=P, T=T, V=V, Tv=Tv, UVv=UVv, hd=hd, hd_path=hd_path, tr=tr,
                H=np.array(hd.verts) - tr, Th=np.array(hd.tris), UVh=np.array(hd.uvs))

def hd_ear_groups(S, size=1024):
    """welded-group ids (HD head) of the human ear: HD triangles whose UV centroid lies inside the vanilla ear footprint (ear triangles of the vanilla head)"""
    V, Tv, UVv, P, H, Th, UVh = S["V"], S["Tv"], S["UVv"], S["P"], S["H"], S["Th"], S["UVh"]
    ear = np.linalg.norm(V - P, axis=1) > 0.3
    _, fp = M._raster_normals(Tv[ear[Tv].all(1)], np.zeros((len(V), 3), np.float32), UVv, size, size)
    c = UVh[Th].mean(1); px = np.clip((c[:, 0] * size).astype(int), 0, size - 1); py = np.clip((c[:, 1] * size).astype(int), 0, size - 1)
    sel = fp[py, px]; gid = F.weld_groups(H)
    return set(gid[np.unique(Th[sel])].tolist()), int(sel.sum())

def build_hd_head(S):
    Q996, infos996, _ = F.reshape_ears(S["P"], S["T"])
    frames = {s: {k: infos996[s][k] for k in ("C0", "a", "e1", "e2")} for s in (1, -1)}
    extra, ntri = hd_ear_groups(S)
    Qh, infosh, gid = F.reshape_ears(S["H"], S["Th"], frames=frames, extra=extra)
    return Qh, infosh, gid, Q996, infos996, extra, ntri

def report(S, Qh, infosh, Q996, infos996, extra, ntri):
    H, Th = S["H"], S["Th"]
    d, _ = cKDTree(S["V"]).query(H); print("registration: HD (local frame) vs vanilla head, nearest-vertex distance: median %.3f  p95 %.3f  max %.3f" % (np.median(d), np.percentile(d, 95), d.max()))
    print("human ear found on the HD head: %d triangles by UV footprint, %d welded vertices" % (ntri, len(extra)))
    mv = np.linalg.norm(Qh - H, axis=1); moved = mv > 1e-4
    print("vertices moved: %d (max move %.2f); ear tip |x| %.2f (996 head: %.2f)" % (moved.sum(), mv.max(), np.abs(Qh[:, 0]).max(), np.abs(Q996[:, 0]).max()))
    far = [np.linalg.norm(Qh[moved] * np.array([s, 1, 1]) - infos996[s]["C0"], axis=1) for s in (1, -1)]
    side = np.sign(Qh[moved][:, 0]); dist = np.where(side > 0, far[0], far[1]); print("farthest moved vertex from its ear centre: %.2f (blend radius %.1f)" % (dist.max(), F.EAR_R_OUT))
    n0 = np.cross(H[Th[:, 1]] - H[Th[:, 0]], H[Th[:, 2]] - H[Th[:, 0]]); n1 = np.cross(Qh[Th[:, 1]] - Qh[Th[:, 0]], Qh[Th[:, 2]] - Qh[Th[:, 0]])
    print("flipped triangles after reshape: %d of %d" % (int(((n0 * n1).sum(1) < 0).sum()), len(Th)))
    # dome comparison against the 996 head's dome (dense samples of its surface)
    import lekku_snap as LS
    surf = LS.Surface(Q996, S["T"], n=6); dd, _ = cKDTree(surf.P).query(Qh[moved])
    print("HD dome vs 996 dome surface (moved HD vertices): mean %.3f  p95 %.3f  max %.3f" % (dd.mean(), np.percentile(dd, 95), dd.max()))
    for s in (1, -1):
        hh = ((Qh * np.array([s, 1, 1]) - infosh[s]["Xbase"] * np.array([s, 1, 1])) * infosh[s]["a"]).sum(1); h9 = ((Q996 * np.array([s, 1, 1]) - infos996[s]["Xbase"] * np.array([s, 1, 1])) * infos996[s]["a"]).sum(1)
        print("side %+d: dome height above the flattened skull  HD %.2f  vs 996 %.2f" % (s, hh.max(), h9.max()))

def open_edges(Tri, gid):
    """number of edges used by exactly one triangle on the welded graph = holes / mesh borders"""
    from collections import Counter
    c = Counter()
    for a_, b_, d_ in gid[Tri]:
        for u, v in ((a_, b_), (b_, d_), (d_, a_)): c[(min(u, v), max(u, v))] += 1
    return sum(1 for k in c.values() if k == 1)

def resolve_flipped(S, Qh, infosh, gid):
    """Triangles whose orientation the flattening reversed are the back faces of the old ear's folds, now lying on the front surface.
    PER TRIANGLE: if the other triangles fully cover its footprint (seen along the ear axis) it is redundant -> drop it; otherwise it is the only
    cover of that spot (and already faces outward) -> keep it unchanged so no hole opens. Returns (retri, drop mask, counts)."""
    H, Th = S["H"], S["Th"]
    n0 = np.cross(H[Th[:, 1]] - H[Th[:, 0]], H[Th[:, 2]] - H[Th[:, 0]]); n1 = np.cross(Qh[Th[:, 1]] - Qh[Th[:, 0]], Qh[Th[:, 2]] - Qh[Th[:, 0]])
    flip = (n0 * n1).sum(1) < 0; drop = np.zeros(len(Th), bool); retri = Th.copy(); W = 1024
    for s in (1, -1):
        inf = infosh[s]; side = np.sign(Qh[Th].mean(1)[:, 0]) == s
        pts = (Qh * np.array([s, 1, 1]) - inf["C0"]); xy = np.c_[pts @ inf["e1"], pts @ inf["e2"]]; lo = xy[Th[side].ravel()].min(0) - 0.1; span = (xy[Th[side].ravel()].max(0) + 0.1 - lo).max()
        uv = (xy - lo) / span; keep = F.raster_tris(uv, Th[side & ~flip], W)
        for i in np.where(side & flip)[0]:
            one = F.raster_tris(uv, Th[i:i + 1], W, tol=0.0)
            cov = (one & keep).sum() / max(1, one.sum())
            if cov >= 0.98: drop[i] = True
            # else: it is the only cover of its spot and already faces outward after the flattening -> keep it exactly as is (never swap its winding: that would hide it)
    return retri, drop, int(flip.sum()), int(drop.sum()), int((flip & ~drop).sum())

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hd-nif"); ap.add_argument("--out", default=os.path.join(ROOT, "hd_work")); ap.add_argument("--name", default="Twi'lekFHeadHD.nif")
    a = ap.parse_args()
    S = load_hd_setup(a.hd_nif)
    print("HD head %s: %d verts %d tris" % (os.path.basename(os.path.dirname(a.hd_nif or S["hd_path"])), len(S["H"]), len(S["Th"])))
    Qh, infosh, gid, Q996, infos996, extra, ntri = build_hd_head(S)
    report(S, Qh, infosh, Q996, infos996, extra, ntri)
    retri, drop, nflip, ndrop, nrew = resolve_flipped(S, Qh, infosh, gid)
    print("reversed triangles: %d -> %d dropped (fully covered by others), %d kept unchanged (only cover of their spot, already facing outward)" % (nflip, ndrop, nrew))
    keep = ~drop; print("open (hole/border) edges: original HD head %d | result %d  (a rise = new holes)" % (open_edges(S["Th"], gid), open_edges(retri[keep], gid)))
    tex = {k: v for k, v in S["tw"].shader.textures.items() if v and k in ("Diffuse", "Normal", "SoftLighting", "Specular")}      # the Twi'lek head's own texture paths
    out = os.path.join(a.out, "meshes", "Twilek", a.name); os.makedirs(os.path.dirname(out), exist_ok=True)
    F.rewrite_nif(S["NifFile"], S["NODEID_NONE"], S["hd_path"], out, {S["hd"].name: Qh + S["tr"]}, textures={S["hd"].name: tex}, drop_tris={S["hd"].name: drop}, retri={S["hd"].name: retri})
    print("wrote", out, "| texture slots:", tex)

if __name__ == "__main__":
    main()
