#!/usr/bin/env python3
"""
twilek_skin_match - rebuild the Twi'lek head + lekku textures for ANY skin set (Bijin, BnP, Fair Skin, vanilla, ...).

A skin set supplies femalehead.dds / _msn / _s / _sk. For each set a small PROFILE (skin_profiles/*.json) says where those files are.
`build` then
  * cleans the ear area of the diffuse and re-bakes the ear normals (same as twilek_face_tool),
  * bakes the head normal map "as if the lekku were attached" (removes the shading seam where the lekku shell meets the head),
  * copies _s / _sk through (profile key clean_s_sk=true: smooths the human ear/blush out of them like the diffuse),
  * colour-matches the lekku texture to the head:   gain = AUTO (head face colour) x MANUAL multiplier, then saturation / brightness,
  * writes a preview PNG (head vs lekku swatches) and records what it did in the profile.
You can correct a mismatch three ways, any combination:
  1. edit the profile (lekku.gain_mult / gain_abs / saturation / brightness) or pass the same flags to `build` (add --save to keep them);
  2. look at skin_match_preview.png (no game needed);
  3. take an in-game screenshot across the seam and run `measure`; it computes the correction (and learns the response from
     earlier measurements stored in the profile).

Commands
  build   --profile skin_profiles/bnp.json [--install] [--texconv X] [--gain-mult R G B] [--gain-abs R G B] [--saturation S]
          [--brightness B] [--save]
  measure --profile P --screenshot shot.png --pair SKINX,SKINY:SHELLX,SHELLY [--pair ...] [--radius 12] [--apply]
          (each pair = a lit skin pixel and a lit lekku-shell pixel right next to each other across the hairline, in screenshot pixels)
  init    --name fair --skin-dir "path with femalehead.dds ..."   writes a starter profile

Output goes to  <out>/textures/Twilek  (default: skin_out/<name>); --install copies the result into the mod folder.
Run `build` again after any change to the shell mesh (the normal blend depends on it). Requires numpy, scipy, Pillow, texconv.
"""

import argparse, json, os, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twilek_face_tool as F

SK, TR = 1.087, np.array([-0.17, 1.67, -131.21])
DEFAULTS = {
    "lekku": {
        "gain_mult": [1, 1, 1],
        "gain_abs": None,
        "saturation": 1.0,
        "brightness": 1.0,
        "sk": None,
        "response_k": 2.3,
        "history": [],
    },
    "msn": {"ear_clean": False, "ear_dev_deg": 14.0, "lekku_blend": True, "blend_radius": 3.0, "blend_strength": 0.9},
    "aayla_lekku": False,
}


# ------------------------------------------------------------------------------------------------ profile
def load_profile(path):
    p = json.load(open(path, encoding="utf8"))
    base = os.path.dirname(os.path.abspath(path))
    p["_base"] = base
    p["_path"] = path
    for k, v in DEFAULTS.items():
        if isinstance(v, dict):
            d = dict(v)
            d.update(p.get(k, {}))
            p[k] = d
        else:
            p.setdefault(k, v)
    return p


def rel(p, f):
    return f if os.path.isabs(f) else os.path.normpath(os.path.join(p["_base"], f))


def save_profile(p):
    q = {k: v for k, v in p.items() if not k.startswith("_")}
    json.dump(q, open(p["_path"], "w", encoding="utf8"), indent=2)


def find_texconv(p, cli):
    for c in (
        cli,
        p.get("texconv"),
        shutil.which("texconv"),
        shutil.which("texconv.exe"),
    ):
        if c and os.path.exists(rel(p, c)):
            return rel(p, c)
    return None


# ------------------------------------------------------------------------------------------------ lekku normal blend ("as if attached")

# ------------------------------------------------------------------------------------------------ seam shading (head normals toward the lekku shell)
SEAM_ARC_MAX = 8.0          # only the part of the shell within this many units of the hairline takes part (the rest lies over the head and is not seen from there)
SEAM_SIGMA = 0.9            # units: the shell normal at a head texel is the Gaussian weighted mean of the nearby shell samples (one nearest sample gave facets and ridges)
SEAM_MAX_TURN = float(os.environ.get("TWILEK_SEAM_TURN", "22"))     # degrees: soft limit of how far the seam shading may turn a head normal (where the shell stands off the head a full turn made ridges)


def shell_arc(X, T):
    """distance (model units, along the surface) of every shell vertex from the open border (the hairline)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    X = np.asarray(X, float); T = np.asarray(T)
    _, g = np.unique(np.round(X, 3), axis=0, return_inverse=True); g = g.ravel(); ng = g.max() + 1
    E = np.sort(np.vstack([g[T][:, [0, 1]], g[T][:, [1, 2]], g[T][:, [2, 0]]]), axis=1); E = E[E[:, 0] != E[:, 1]]
    u, c = np.unique(E, axis=0, return_counts=True); border = np.unique(u[c == 1])
    cen = np.zeros((ng, 3)); cnt = np.bincount(g, minlength=ng).astype(float)
    for k in range(3): cen[:, k] = np.bincount(g, X[:, k], ng) / cnt
    w = np.linalg.norm(cen[u[:, 0]] - cen[u[:, 1]], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(ng, ng)).tocsr()
    dist = dijkstra(G, directed=False, indices=border, min_only=True) if len(border) else np.full(ng, 1e9)
    return dist[g]


def sample_arcs(arc_v, T, n=3):
    """arc of the samples of shell_samples(X, T, N, n) (same order: per triangle, i then j)"""
    ww = np.array([(1 - i / n - j / n, i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)])
    return (np.asarray(arc_v)[np.asarray(T)][:, None, :] * ww[None, :, :]).sum(-1).ravel()


class ShellField:
    """nearest-shell distance and a smooth shell normal at any point: the shell samples within SEAM_ARC_MAX of the hairline, Gaussian weighted over the 8 nearest, facing the head side."""

    def __init__(self, SP, SN, sample_arc=None, legacy=False):
        SP, SN = np.asarray(SP), np.asarray(SN)
        if sample_arc is not None and not legacy:
            keep = np.asarray(sample_arc) <= SEAM_ARC_MAX
            if int(keep.sum()) > 50: SP, SN = SP[keep], SN[keep]
        self.SP, self.SN, self.legacy = SP, SN, legacy; self.tree = cKDTree(SP)

    def query(self, pos, nh):
        if self.legacy: d, ix = self.tree.query(pos, workers=-1); return d, self.SN[ix]
        dk, ik = self.tree.query(pos, k=8, workers=-1); d = dk[:, 0]; w = np.exp(-(dk / SEAM_SIGMA) ** 2) + 1e-12          # all cores; the nearest of the 8 is the nearest
        w = w * F.sstep(((self.SN[ik] * nh[:, None, :]).sum(-1) + 0.2) / 0.7)          # samples facing away from the head surface count less, softly
        sn = (self.SN[ik] * w[..., None]).sum(1); ln = np.linalg.norm(sn, axis=1, keepdims=True)
        return d, np.where(ln > 1e-9, sn / np.maximum(ln, 1e-9), nh)


def cap_turn(nh, tgt, max_turn=None):
    """tgt, turned toward nh so that the angle between them never exceeds ~max_turn degrees (smoothly: tanh)"""
    mt = SEAM_MAX_TURN if max_turn is None else max_turn
    if mt <= 0: return tgt
    cap = np.radians(mt); c = np.clip((nh * tgt).sum(-1), -1.0, 1.0); eff = cap * np.tanh(np.arccos(c) / cap)
    u = tgt - nh * c[..., None]; ul = np.linalg.norm(u, axis=-1, keepdims=True)
    return np.where(ul > 1e-9, nh * np.cos(eff)[..., None] + u / np.maximum(ul, 1e-9) * np.sin(eff)[..., None], nh)


def lekku_blend_msn(msn, Q, T, UV, gid, SP, SN, radius, strength, sample_arc=None, legacy=False):
    """Rotate the head's model-space normals toward the nearest lekku-shell normal near the hairline, so lighting is continuous."""
    field = ShellField(SP, SN, sample_arc, legacy); tree = field.tree
    nbr = F.group_adjacency(gid, T)
    Nh = F.welded_normals(Q, T, gid, smooth_iters=3, nbr=nbr)
    dv, _ = tree.query(Q)
    active = np.where((dv[T] < radius + 1.5).any(1))[0]
    H, W = msn.shape[:2]
    orig = msn.astype(np.float32) / 255 * 2 - 1
    orig = np.stack([orig[..., 0], orig[..., 2], orig[..., 1]], -1)
    orig /= np.maximum(np.linalg.norm(orig, axis=-1, keepdims=True), 1e-6)
    out = orig.copy()
    changed = np.zeros((H, W), bool)
    px, py = UV[:, 0] * W, UV[:, 1] * H
    for i in active:
        t = T[i]
        x, y = px[t], py[t]
        x0, x1 = int(max(0, np.floor(x.min() - 1))), int(
            min(W - 1, np.ceil(x.max() + 1))
        )
        y0, y1 = int(max(0, np.floor(y.min() - 1))), int(
            min(H - 1, np.ceil(y.max() + 1))
        )
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(dd) < 1e-9:
            continue
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd
        l2 = 1 - l0 - l1
        m = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        if not m.any():
            continue
        c0, c1, c2 = [np.clip(a, 0, 1) for a in (l0, l1, l2)]
        s = c0 + c1 + c2
        c0, c1, c2 = c0 / s, c1 / s, c2 / s
        pos = (
            c0[..., None] * Q[t[0]] + c1[..., None] * Q[t[1]] + c2[..., None] * Q[t[2]]
        )[m]
        nh = (
            c0[..., None] * Nh[t[0]]
            + c1[..., None] * Nh[t[1]]
            + c2[..., None] * Nh[t[2]]
        )[m]
        nh /= np.maximum(np.linalg.norm(nh, axis=-1, keepdims=True), 1e-9)
        d, sn = field.query(pos, nh)
        w = (strength * F.sstep((radius - d) / radius))[:, None]
        tgt = nh * (1 - w) + sn * w
        tgt /= np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-9)
        if not legacy: tgt = cap_turn(nh, tgt)
        o = orig[y0 : y1 + 1, x0 : x1 + 1][m]
        res = F.rotate_to(o, nh, tgt)
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        cur = out[sl]
        cur[m] = res
        out[sl] = cur
        ch = changed[sl]
        ch[m] |= np.abs(res - o).sum(-1) > 1e-4
        changed[sl] = ch
    enc = np.clip(
        np.rint(
            (np.stack([out[..., 0], out[..., 2], out[..., 1]], -1) * 0.5 + 0.5) * 255
        ),
        0,
        255,
    ).astype(np.uint8)
    return np.where(changed[..., None], enc, msn), int(changed.sum())


def shell_samples(X, T, N, n=3):
    pts, nr = [], []
    for t in T:
        a, b, c = X[t]
        na, nb, nc = N[t]
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u, v = i / n, j / n
                w = 1 - u - v
                pts.append(a * w + b * u + c * v)
                q = na * w + nb * u + nc * v
                nr.append(q / max(np.linalg.norm(q), 1e-9))
    return np.array(pts), np.array(nr)


# ------------------------------------------------------------------------------------------------ ear normal-map cleanup
def ear_tris(P, T, infos, rmax=3.8, xmin=3.6, reach=None, lower=None):
    """triangles around the ears. Default: within rmax of the ear axis (ear-plane radius) and beyond xmin. reach: instead use TRUE 3D distance
    from the ear centre (so face / eye / temple can never be included by looking 'through' the ear plane)."""
    out = []
    for sd in (1, -1):
        X = P.copy(); X[:, 0] *= sd; u = X - infos[sd]["C0"]
        ev = (np.linalg.norm(u, axis=1) < reach) & (X[:, 0] > xmin) if reach else (np.hypot(u @ infos[sd]["e1"], u @ infos[sd]["e2"]) < rmax) & (X[:, 0] > xmin)
        if lower:                                         # the old earlobe hangs below the ear: extend ONLY downward/backward (never toward the eye)
            ev = ev | ((np.linalg.norm(u, axis=1) < lower) & (X[:, 0] > 2.5) & (u[:, 2] < 0.5) & (u[:, 1] < 2.5))
        out.append(T[ev[T].all(1)])
    return np.concatenate(out)

def _raster_normals(tris, Nh, UV, H, W, normalize=True, mask_only=False):
    """barycentric-interpolate vertex normals Nh over UV triangles -> (H,W,3) normals and a (H,W) coverage mask (mask_only: (None, mask))"""
    Nt = None if mask_only else np.zeros((H, W, 3), np.float32); mask = np.zeros((H, W), bool); px, py = UV[:, 0] * W, UV[:, 1] * H
    for t in tris:
        x, y = px[t], py[t]; x0, x1 = int(max(0, np.floor(x.min() - 1))), int(min(W - 1, np.ceil(x.max() + 1))); y0, y1 = int(max(0, np.floor(y.min() - 1))), int(min(H - 1, np.ceil(y.max() + 1)))
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5); dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(dd) < 1e-9: continue
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd; l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd; l2 = 1 - l0 - l1
        m = (l0 >= -.02) & (l1 >= -.02) & (l2 >= -.02)
        if not m.any(): continue
        if mask_only: mask[y0:y1 + 1, x0:x1 + 1] |= m; continue
        c0, c1, c2 = [np.clip(a, 0, 1) for a in (l0, l1, l2)]; sm = c0 + c1 + c2; c0, c1, c2 = c0 / sm, c1 / sm, c2 / sm
        nn = (c0[..., None] * Nh[t[0]] + c1[..., None] * Nh[t[1]] + c2[..., None] * Nh[t[2]])[m]
        if normalize: nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9)
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1)); cur = Nt[sl]; cur[m] = nn; mk = mask[sl]; mk[m] = True
    return Nt, mask

def flatten_ring(new, Q, T, infos, UV, gid, P, r_in=2.6, r_out=3.6, detail=0.6):
    """Around the dome the normal map still follows the OLD, larger ear (and the hairline-blended shell), which reads as a swollen halo. Outside
    the dome (planar ear radius r_in..r_out) replace the normals by the new mesh's own smooth normal (+ `detail` x fine detail of the map),
    inside the ear guard zone only, fading in with the radius and out at the zone border."""
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    H, W = new.shape[:2]; sc = W / 512.0; Nq = F.welded_normals(Q, T, gid, smooth_iters=2, nbr=F.group_adjacency(gid, T))
    rv = np.zeros(len(Q), np.float32)
    for sd in (1, -1):
        X = Q.copy(); X[:, 0] *= sd; u = X - infos[sd]["C0"]; r = np.hypot(u @ infos[sd]["e1"], u @ infos[sd]["e2"]); rv = np.where(Q[:, 0] * sd > 0, r, rv)
    tris = ear_tris(Q, T, infos, xmin=2.5, reach=4.6, lower=9.0); Nt, cov = _raster_normals(tris, Nq, UV, H, W); rr, _ = _raster_normals(tris, np.stack([rv] * 3, 1), UV, H, W, normalize=False)
    O = new.astype(np.float32) / 255 * 2 - 1; O = np.stack([O[..., 0], O[..., 2], O[..., 1]], -1); hp = O - F.gauss(O, 3 * sc)
    tgt = Nt + detail * hp; tgt /= np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-9)
    w = np.clip((rr[..., 0] - r_in) / (r_out - r_in), 0, 1); w = w * w * (3 - 2 * w); e = np.clip(distance_transform_edt(cov) / (6 * sc), 0, 1); w = (w * e * e * (3 - 2 * e) * cov)[..., None].astype(np.float32)
    out = O * (1 - w) + tgt * w; out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
    enc = np.clip(np.rint((np.stack([out[..., 0], out[..., 2], out[..., 1]], -1) * .5 + .5) * 255), 0, 255).astype(np.uint8); return np.where(w > 1e-3, enc, new)

def smooth_below_ear(msn, P, T, infos, UV, sigma=2.0, reach=9.0):
    """Soften the normals in the region BELOW each ear (where the dome's lower edge and the old lobe meet), blur sigma texels-at-512 wide, fading
    in with a distance ramp inside the region. Never touches the dome (above ear level), forward of the ear, or anything else."""
    from scipy.ndimage import gaussian_filter, binary_dilation, distance_transform_edt
    H, W = msn.shape[:2]; sc = W / 512.0; out = []
    for sd in (1, -1):
        X = P.copy(); X[:, 0] *= sd; u = X - infos[sd]["C0"]; sel = (np.linalg.norm(u, axis=1) < reach) & (X[:, 0] > 2.5) & (u[:, 2] < -1.0) & (u[:, 1] < 2.5); out.append(T[sel[T].all(1)])
    _, m = _raster_normals(np.concatenate(out), np.zeros((len(P), 3), np.float32), UV, H, W); m = binary_dilation(m, iterations=int(2 * sc))
    O = msn.astype(np.float32) / 255 * 2 - 1; O = np.stack([O[..., 0], O[..., 2], O[..., 1]], -1); B = F.gauss(O, sigma * sc)
    f = np.clip(distance_transform_edt(m) / (6 * sc), 0, 1); f = (f * f * (3 - 2 * f))[..., None].astype(np.float32); R_ = O * (1 - f) + B * f; R_ /= np.maximum(np.linalg.norm(R_, axis=-1, keepdims=True), 1e-9)
    enc = np.clip(np.rint((np.stack([R_[..., 0], R_[..., 2], R_[..., 1]], -1) * .5 + .5) * 255), 0, 255).astype(np.uint8); return np.where(f > 1e-3, enc, msn)

def ear_zone_mask(P, T, infos, UV, H, W, reach=5.2, lower=9.0):
    """texels of the UV triangles within `reach` (true 3D distance) of an ear centre, dilated a little: the only place the ear stages may write"""
    from scipy.ndimage import binary_dilation
    _, m = _raster_normals(ear_tris(P, T, infos, xmin=2.5, reach=reach, lower=lower), np.zeros((len(P), 3), np.float32), UV, H, W); return binary_dilation(m, iterations=max(2, int(W / 512 * 2)))

def ear_msn_clean(msn, P, T, UV, gid, infos, detail=0.6, rmax=3.8, dev_deg=14.0, zone=4.5, lower=9.0):
    """Skin sets paint a human ear (folds, rim, lobe) into the model-space normal map, well outside the small Twi'lek ear dome; re-aiming those
    normals (the ear bake) keeps them as ghost bumps. The area to clean = the dome footprint (radius rmax) UNION every texel, within a wider
    search zone, whose normal deviates from the smooth normal of the original head mesh by more than dev_deg (that is exactly the painted ear).
    Those texels get the smooth mesh normal (+ `detail` x the fine high-pass part of the original, so pores survive); the bake then carries it
    onto the new ear. The edge fades inside the cleaned area (distance ramp)."""
    from scipy.ndimage import gaussian_filter, binary_dilation, binary_fill_holes, binary_opening, distance_transform_edt
    H, W = msn.shape[:2]; sc = W / 512.0; O = msn.astype(np.float32) / 255 * 2 - 1; O = np.stack([O[..., 0], O[..., 2], O[..., 1]], -1)
    Nh = F.welded_normals(P, T, gid, smooth_iters=3, nbr=F.group_adjacency(gid, T))
    Nt, zmask = _raster_normals(ear_tris(P, T, infos, xmin=2.5, reach=zone, lower=lower), Nh, UV, H, W); _, core = _raster_normals(ear_tris(P, T, infos, rmax, 3.6), Nh, UV, H, W)
    mask = core.copy()
    if dev_deg:
        low = F.gauss(O, 1.5 * sc); ang = np.degrees(np.arccos(np.clip((low * Nt).sum(-1) / np.maximum(np.linalg.norm(low, axis=-1), 1e-9), -1, 1)))
        flag = binary_opening(zmask & (ang > dev_deg), iterations=max(1, int(sc / 2))); mask |= binary_dilation(flag, iterations=int(2 * sc)) & zmask
        mask = binary_fill_holes(mask)
    hp = O - F.gauss(O, 3 * sc); new = Nt + detail * hp; new /= np.maximum(np.linalg.norm(new, axis=-1, keepdims=True), 1e-9)
    f = np.clip(distance_transform_edt(mask) / (7 * sc), 0, 1); f = (f * f * (3 - 2 * f))[..., None].astype(np.float32)      # ramp INSIDE the cleaned area: no hard edge, area does not grow
    out = O * (1 - f) + np.where(mask[..., None], new, O) * f; out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
    enc = np.clip(np.rint((np.stack([out[..., 0], out[..., 2], out[..., 1]], -1) * .5 + .5) * 255), 0, 255).astype(np.uint8)
    return np.where((f > 1e-3), enc, msn), int(mask.sum())

# ------------------------------------------------------------------------------------------------ colour
def lekku_gain(p, head_dif):
    L = p["lekku"]
    auto = F.lekku_gain_for(head_dif)
    g = (
        np.array(L["gain_abs"], float)
        if L.get("gain_abs")
        else auto * np.array(L["gain_mult"], float)
    )
    return g, auto


def tweak(rgb, sat, bri):
    x = rgb.astype(np.float32)
    lum = (x * np.array([0.299, 0.587, 0.114])).sum(-1, keepdims=True)
    return np.clip((lum + (x - lum) * sat) * bri, 0, 255)


def lekku_texture(p, head_dif):
    L = p["lekku"]
    g, auto = lekku_gain(p, head_dif)
    lk = np.asarray(Image.open(rel(p, p["lekku_original"])).convert("RGB")).astype(
        np.float32
    )
    out = tweak(np.clip(lk * g, 0, 255), L["saturation"], L["brightness"])
    return np.rint(out).astype(np.uint8), g, auto


def preview(path, head_dif, lekku_rgb, g, auto):
    hm = F.face_mean(head_dif)
    lm = F.face_mean(lekku_rgb)
    im = Image.new("RGB", (640, 260), (30, 30, 34))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 310, 150], fill=tuple(int(v) for v in hm))
    d.rectangle([330, 20, 620, 150], fill=tuple(int(v) for v in lm))
    d.text(
        (20, 158), "head face mean  %s" % np.round(hm, 1).tolist(), fill=(230, 230, 230)
    )
    d.text(
        (330, 158),
        "lekku mean (as texture)  %s" % np.round(lm, 1).tolist(),
        fill=(230, 230, 230),
    )
    d.text((20, 185), "auto gain %s" % np.round(auto, 3).tolist(), fill=(200, 200, 200))
    d.text((330, 185), "final gain %s" % np.round(g, 3).tolist(), fill=(200, 200, 200))
    d.text(
        (20, 220),
        "The game lights textures non-linearly: judge in game, then use `measure` to correct.",
        fill=(160, 160, 160),
    )
    im.save(path)


# ------------------------------------------------------------------------------------------------ build
def prepare(p, NifFile, bc7_diffuse=False, log=print):
    """The expensive, colour-independent part: clean the ear out of the head maps and re-bake the ear normals.
    Returns a state dict: out = {name: ("arr", rgb_array, fmt) | ("copy", source_path)} (everything but the head normal map and the lekku colour),
    msn = the normal map before the lekku seam blend (or None), dif = the original head diffuse, plus the head geometry (Q, T, UV, gid)."""
    sh = NifFile(rel(p, p["original_head_nif"])).shapes[0]
    P, T, UV = np.array(sh.verts), np.array(sh.tris), np.array(sh.uvs)
    P996 = P                                                    # the standard Twi'lek head: the reference for which vertices are the ear
    if p.get("hd"):                                             # HD High Poly Head variant: 3832 vertices, same UVs, ear rebuilt by make_hd_head
        import make_hd_head as MH
        S_hd = MH.load_hd_setup(rel(p, p["hd_head_nif"]) if p.get("hd_head_nif") else None, tw_nif=rel(p, p["original_head_nif"]), vanilla_nif=rel(p, p["vanilla_head_nif"]) if p.get("vanilla_head_nif") else None)
        P, T, UV = S_hd["H"], S_hd["Th"], S_hd["UVh"]
        Q, infos, gid, _, _, _, _ = MH.build_hd_head(S_hd)
        log("HD head: %d verts %d tris" % (len(P), len(T)))
    else:
        if len(P) != 996:
            raise SystemExit("this tool only supports the stock 996-vertex head (or the HD head with profile key 'hd')")
        Q, infos, gid = F.reshape_ears(P, T)
    S = p["head"]
    sd = rel(p, p["skin_dir"])
    src = lambda k: os.path.join(sd, S[k]) if S.get(k) else None
    dif = np.asarray(Image.open(src("diffuse")).convert("RGB"))
    log("diffuse %d x %d" % (dif.shape[1], dif.shape[0]))
    EM = ED = None
    if p.get("ear_detect") and S.get("msn"):             # find the painted ear on the texture itself (no radius tests), same mask for every map
        import twilek_ear_detect as ED
        msn0 = np.asarray(Image.open(src("msn")).convert("RGB"))
        ref = None
        if p.get("vanilla_head_nif") and os.path.exists(rel(p, p["vanilla_head_nif"])):     # exact mode: the vanilla head the skin set was authored for
            vs = NifFile(rel(p, p["vanilla_head_nif"])).shapes[0]
            if len(vs.verts) == len(P996):
                ref = (np.array(vs.verts), np.array(vs.tris), np.array(vs.uvs)); log("  using the vanilla head as the ear reference")
            else:
                log("  vanilla head vertex count differs - using the heuristic ear detection")
        if ref is None and p.get("hd"):
            raise SystemExit("HD mode needs 'vanilla_head_nif' in the profile (the ear footprint comes from the vanilla head's UVs)")
        EM, M0, EC = ED.ear_mask(msn0, P996 if ref is not None else P, Q, T, UV, gid, dev_deg=p["msn"].get("ear_dev_deg", 14.0), ref=ref)
        log("ear found on the texture: %d texels (old-ear footprint %d)" % (EM.sum(), M0.sum()))
    detected = EM
    if p.get("ear_manual_mask") and os.path.exists(p["ear_manual_mask"]) and S.get("msn"):      # the ear area painted by hand on the 3D view (Skin Studio): replaces the detection or is added to it
        if ED is None:
            import twilek_ear_detect as ED
        Hm, Wm = Image.open(src("msn")).size[1], Image.open(src("msn")).size[0]
        um = np.asarray(Image.open(p["ear_manual_mask"]).convert("L").resize((Wm, Hm), Image.BILINEAR)) > 100
        cov = ED._raster(T, np.zeros((len(Q), 3), np.float32), UV, Hm, Wm)[1]
        if EM is None or p.get("ear_manual_mode", "replace") == "replace": EM, EC = um & cov, cov
        else: EM = EM | (um & cov)
        log("ear area: %s (%d texels painted by hand)" % ("hand-drawn only" if detected is None or p.get("ear_manual_mode", "replace") == "replace" else "detected + hand-drawn", int(um.sum())))
    rs = lambda m, h, w: m if m.shape == (h, w) else np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
    if EM is not None:
        h_, w_ = dif.shape[:2]
        newd = ED.fill_ear(dif, rs(EM, h_, w_), rs(EC, h_, w_), grain=2.2)
        n = int(rs(EM, h_, w_).sum())
    else:
        newd, n = F.clean_diffuse(P, T, UV, infos, dif, inpaint=p.get("ear_inpaint", 0.0), ear_rmax=p.get("ear_clean_radius", 3.8))
    log("  ear texels cleaned %d" % n)
    out = {"femalehead": ("arr", newd, "BC7_UNORM" if (bc7_diffuse or p.get("diffuse_bc7")) else "BC1_UNORM")}
    msn_pre = None
    if S.get("msn"):
        msn = np.asarray(Image.open(src("msn")).convert("RGB"))
        if EM is not None:
            filled = ED.fill_ear(msn, EM, EC, vector=True)            # painted ear replaced by normals computed from the surrounding map
            new, n = F.bake_msn(P, Q, T, UV, gid, infos, filled)      # cone-ear shading as before, on the clean base
            allowed = EM | ED.changed_footprint(P, Q, T, UV, *msn.shape[:2])
            new = np.where(allowed[..., None], new, msn)               # nothing outside the ear / changed geometry may differ from the source
        else:
            if p["msn"].get("ear_clean"):
                msn, n = ear_msn_clean(msn, P, T, UV, gid, infos, rmax=p.get("ear_clean_radius", 3.8), dev_deg=p["msn"].get("ear_dev_deg", 14.0)); log("  ear area of the source normal map flattened: %d texels" % n)
            new, n = F.bake_msn(P, Q, T, UV, gid, infos, msn)
            new = np.where(ear_zone_mask(P, T, infos, UV, *msn.shape[:2], reach=p.get("ear_guard_reach", 4.6))[..., None], new, msn)      # nothing outside the ear may change
            if p["msn"].get("ear_clean"):
                new = smooth_below_ear(new, P, T, infos, UV); new = flatten_ring(new, Q, T, infos, UV, gid, P)
        log("normal map %d x %d | ear texels re-baked %d" % (msn.shape[1], msn.shape[0], n))
        msn_pre = new
    for k, name in (("s", "femalehead_s.dds"), ("sk", "femalehead_sk.dds")):
        if not (src(k) and os.path.exists(src(k))):
            if S.get(k): log("  WARNING: missing %s" % src(k))
            continue
        stem = os.path.splitext(name)[0]
        if EM is not None:                               # _s / _sk are generated for the ear area from the surrounding skin of the same map
            im = np.asarray(Image.open(src(k)).convert("RGB")); h_, w_ = im.shape[:2]
            out[stem] = ("arr", ED.fill_ear(im, rs(EM, h_, w_), rs(EC, h_, w_)), "BC7_UNORM"); log("  generated ear area of " + name)
        elif p.get("clean_s_sk"):                        # skin sets paint the human ear (and blush) into _s / _sk too: smooth it like the diffuse
            im = np.asarray(Image.open(src(k)).convert("RGB")); new, n = F.clean_diffuse(P, T, UV, infos, im, grain_amp=0.0, inpaint=p.get("ear_inpaint", 0.0), ear_rmax=p.get("ear_clean_radius", 3.8))
            log("  cleaned ear texels in %s ( %d )" % (name, n)); out[stem] = ("arr", new, "BC7_UNORM")
        else: out[stem] = ("copy", src(k)); log("  copied " + name)
    return dict(out=out, msn=msn_pre, dif=dif, Q=Q, T=T, UV=UV, gid=gid, ear_mask=EM, ear_detected=detected)


def lekku_shell_samples(p, NifFile):
    lk = [s for s in NifFile(rel(p, p["lekku_nif"])).shapes if s.name == "Lekku"][0]
    X = np.array(lk.verts) * SK + TR; T = np.array(lk.tris)
    SP, SN = shell_samples(X, T, np.array(lk.normals))
    return SP, SN, sample_arcs(shell_arc(X, T), T)


def seam_blend(p, state, samples, radius=None, strength=None):
    """'as if the lekku were attached': rotate the head normals near the hairline toward the shell normals. Cheap enough to redo with other radius / strength."""
    M = p["msn"]
    SP, SN = samples[0], samples[1]; arcs = samples[2] if len(samples) > 2 else None
    return lekku_blend_msn(state["msn"], state["Q"], state["T"], state["UV"], state["gid"], SP, SN, M["blend_radius"] if radius is None else radius, M["blend_strength"] if strength is None else strength,
                           sample_arc=arcs, legacy=bool(os.environ.get("TWILEK_SEAM_LEGACY")))


def build(a):
    p = load_profile(a.profile)
    L = p["lekku"]
    if a.gain_mult:
        L["gain_mult"] = a.gain_mult
    if a.gain_abs:
        L["gain_abs"] = a.gain_abs
    if a.saturation is not None:
        L["saturation"] = a.saturation
    if a.brightness is not None:
        L["brightness"] = a.brightness
    texconv = find_texconv(p, a.texconv)
    out = a.out or os.path.join(HERE, "..", "..", "skin_out", p["name"])
    tex = os.path.join(out, "textures", "Twilek")
    if not texconv:
        print(
            "NOTE: no texconv found: writing PNG only (pass --texconv or set 'texconv' in the profile)"
        )
    NifFile, _ = F.load_pynifly(a.pynifly)
    st = prepare(p, NifFile, bc7_diffuse=a.bc7_diffuse)
    dif = st["dif"]
    for name, o in st["out"].items():
        if o[0] == "arr": F.save_texture(o[1], name, tex, texconv, o[2])
        else: os.makedirs(tex, exist_ok=True); shutil.copyfile(o[1], os.path.join(tex, name + ".dds"))
    if st["msn"] is not None:
        new = st["msn"]
        if p["msn"]["lekku_blend"]:
            new, n = seam_blend(p, st, lekku_shell_samples(p, NifFile))
            print("  'as if lekku attached' blend: texels adjusted", n)
        F.save_texture(new, "femalehead_msn", tex, texconv, "BC7_UNORM")
    os.makedirs(tex, exist_ok=True)
    lk, g, auto = lekku_texture(p, dif)
    print(
        "lekku gain: auto",
        np.round(auto, 3),
        "x manual -> final",
        np.round(g, 3),
        "| sat",
        L["saturation"],
        "bri",
        L["brightness"],
    )
    import lekku_tex as LT                                                       # the shipped name (texture_names): the lekku colour in the mod's layout; the original layout is not written
    F.save_texture(LT.to_new(lk, "female"), "FemaleLekku", tex, texconv, "BC7_UNORM")
    if L.get("sk"):
        F.save_texture(
            np.full((256, 256, 3), L["sk"], np.uint8),
            "FemaleLekku_sk",
            tex,
            texconv,
            "BC1_UNORM",
        )
    os.makedirs(out, exist_ok=True)
    preview(os.path.join(out, "skin_match_preview.png"), dif, lk, g, auto)
    p["last_build"] = {
        "gain": [round(float(x), 4) for x in g],
        "auto_gain": [round(float(x), 4) for x in auto],
    }
    if a.save or a.measure_save:
        save_profile(p)
    if a.install:
        dst = rel(p, p["mod_dir"])
        for root, _, fs in os.walk(os.path.join(out, "textures")):
            for f in fs:
                d = os.path.join(dst, os.path.relpath(root, out))
                os.makedirs(d, exist_ok=True)
                shutil.copyfile(os.path.join(root, f), os.path.join(d, f))
        print("installed into", dst)
    print("done ->", out)
    return p


# ------------------------------------------------------------------------------------------------ measure
def patch(img, x, y, r):
    h, w = img.shape[:2]
    return (
        img[max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)]
        .reshape(-1, 3)
        .astype(np.float64)
        .mean(0)
    )


def measure(a):
    p = load_profile(a.profile)
    L = p["lekku"]
    img = np.asarray(Image.open(a.screenshot).convert("RGB"))
    rs = []
    for pr in a.pair:
        (sx, sy), (hx, hy) = [
            tuple(int(v) for v in s.split(",")) for s in pr.split(":")
        ]
        sk, lk = patch(img, sx, sy, a.radius), patch(img, hx, hy, a.radius)
        rs.append(lk / np.maximum(sk, 1))
        print(
            "pair",
            pr,
            "skin",
            np.round(sk, 1),
            "shell",
            np.round(lk, 1),
            "ratio",
            np.round(lk / np.maximum(sk, 1), 3),
        )
    ratio = np.median(np.array(rs), 0)
    print("median shell/skin ratio", np.round(ratio, 3), "(1.0 = perfect)")
    used = np.array(
        a.gain_used or p.get("last_build", {}).get("gain") or [1, 1, 1], float
    )
    H = L["history"]
    H.append({"gain": used.tolist(), "ratio": ratio.tolist()})
    k = np.full(3, L["response_k"])
    if len(H) >= 2:  # learn the response exponent from two shots with different gains
        g1, g2 = np.array(H[-2]["gain"]), np.array(H[-1]["gain"])
        r1, r2 = np.array(H[-2]["ratio"]), np.array(H[-1]["ratio"])
        ok = np.abs(np.log(g2 / g1)) > 0.02
        if ok.any():
            est = np.log(r2 / r1) / np.where(ok, np.log(g2 / g1), 1)
            k = np.where(ok & (est > 1) & (est < 4), est, k)
            print("response exponent per channel", np.round(k, 2))
    corr = ratio ** (-1.0 / k)
    new = np.array(L["gain_mult"], float) * corr
    print(
        "suggested gain_mult",
        np.round(new, 4).tolist(),
        "(was",
        L["gain_mult"],
        ")  -> then run `build` again",
    )
    if a.apply:
        L["gain_mult"] = [round(float(v), 4) for v in new]
        L["response_k"] = float(np.mean(k))
        save_profile(p)
        print("profile updated")
    else:
        L["history"] = H[:-1] if not a.apply else H
        print("(not saved; add --apply to store it)")


def init(a):
    root = os.path.normpath(os.path.join(HERE, "..", ".."))
    base = os.path.dirname(os.path.abspath(a.out))
    R = lambda *f: os.path.relpath(os.path.join(root, *f), base).replace("\\", "/")
    sd = os.path.abspath(a.skin_dir)
    pick = lambda *n: next((x for x in n if os.path.exists(os.path.join(sd, x))), None)
    mod = "Weak1ing's Twilek Race Mod V1.2"
    p = {
        "name": a.name,
        "skin_dir": os.path.relpath(sd, base).replace("\\", "/"),
        "head": {
            "diffuse": pick("femalehead.dds", "femalehead.png"),
            "msn": pick("femalehead_msn.dds"),
            "s": pick("femalehead_s.dds"),
            "sk": pick("femalehead_sk.dds"),
        },
        "original_head_nif": R(
            "_CONVERTED_BACKUP", "meshes", "Twilek", "Twi'lekFHead.nif"
        ),
        "lekku_nif": R(mod, "meshes", "Twilek", "LynMeLekku.nif"),
        "lekku_original": R("_ORIGINAL_BACKUP", "textures", "Twilek", "LynMeLekku.dds"),
        "mod_dir": R(mod),
        "texconv": "E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe",
    }
    p.update({k: v for k, v in DEFAULTS.items()})
    os.makedirs(base, exist_ok=True)
    json.dump(p, open(a.out, "w", encoding="utf8"), indent=2)
    print("wrote", a.out, p["head"])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--profile", required=True)
    b.add_argument("--out")
    b.add_argument("--texconv")
    b.add_argument("--pynifly")
    b.add_argument("--install", action="store_true")
    b.add_argument("--gain-mult", nargs=3, type=float)
    b.add_argument("--gain-abs", nargs=3, type=float)
    b.add_argument("--saturation", type=float)
    b.add_argument("--brightness", type=float)
    b.add_argument(
        "--save", action="store_true", help="store the flags above in the profile"
    )
    b.add_argument("--bc7-diffuse", action="store_true")
    b.set_defaults(measure_save=False)
    m = sub.add_parser("measure")
    m.add_argument("--profile", required=True)
    m.add_argument("--screenshot", required=True)
    m.add_argument("--pair", action="append", required=True)
    m.add_argument("--radius", type=int, default=12)
    m.add_argument("--apply", action="store_true")
    m.add_argument(
        "--gain-used",
        nargs=3,
        type=float,
        help="gain the shot was taken with (default: from the last build)",
    )
    i = sub.add_parser("init")
    i.add_argument("--name", required=True)
    i.add_argument("--skin-dir", required=True)
    i.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": build, "measure": measure, "init": init}[a.cmd](a)


if __name__ == "__main__":
    main()
