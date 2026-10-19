"""
twilek_ear_detect - find the painted human ear on ANY skin set's head textures and replace it with computed skin.

No radius tests. The ear is found from the texture itself:
  1. FOOTPRINT: the UV triangles of the old ear mesh (every triangle with a vertex the ear reshape moved by more than `min_move`), plus any
     small UV island that contains moved vertices (the ear's own island).
  2. PAINTED EAR: texels whose normal differs from the smooth normal of the ORIGINAL head mesh by more than `dev_deg` (folds, rim, lobe are
     painted into the model-space normal map, so they deviate from the geometry). Only deviation that touches the footprint, inside a thin
     perimeter band (`band` texels at 512 res) around it, is kept - so nothing elsewhere (eyes, brows, ...) can ever be selected.
  3. The union of both = ear mask M, the same mask for every map (same UV layout).

Replacement ("calculated area"): the masked texels are refilled from the surrounding, unmasked texels of the same map with a soft multi-scale
normalised convolution, so the border is continuous by construction and a short ramp (`ramp` texels at 512 res) is enough. Normal maps are
filled as vectors and renormalised; diffuse also gets light grain; _s / _sk are generated this way too (they are smooth, low-contrast maps).
The cone-ear shading itself still comes from twilek_face_tool.bake_msn run on the filled map.
"""
import numpy as np
from scipy.ndimage import (gaussian_filter, binary_dilation, binary_opening, binary_fill_holes, distance_transform_edt, label)
import twilek_face_tool as F


def _raster(tris, attr, UV, H, W, normalize=True):
    import twilek_skin_match as M
    return M._raster_normals(tris, attr, UV, H, W, normalize, mask_only=not np.any(attr))         # an all-zero attribute: only the coverage is used


def uv_islands(T, n):
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b, c in T:
        par[find(a)] = find(b)
        par[find(b)] = find(c)
    return np.array([find(i) for i in range(n)])


def changed_footprint(P, Q, T, UV, H, W, thr=1e-4, grow=2):
    """texels of every UV triangle that has a vertex moved by the ear reshape (where the new geometry differs from the old)"""
    moved = np.linalg.norm(Q - P, axis=1) > thr
    _, m = _raster(T[moved[T].any(1)], np.zeros((len(P), 3), np.float32), UV, H, W)
    return binary_dilation(m, iterations=max(1, int(grow * W / 512)))


def ear_mask_ref(msn_rgb, P, ref, dev_deg=14.0, dev_low=12.0, band=9, min_move=0.3):
    """Exact version, needs the VANILLA head the skin set was authored for (same vertex order as the Twi'lek head; ref = (V, Tv, UVv)).
    Ear vertices = vertices where the Twi'lek head differs from vanilla. Triangles lying ENTIRELY in the ear are always masked; the triangles
    that straddle the ear base (and run onto the cheek) are masked only where the map clearly shows the painted ear, judged against the
    VANILLA mesh normals (the map was baked for that mesh). Strong painted-ear texels touching the ear are added inside a thin band."""
    V, Tv, UVv = ref
    H, W = msn_rgb.shape[:2]
    sc = W / 512.0
    ear = np.linalg.norm(V - P, axis=1) > min_move
    zeros = np.zeros((len(V), 3), np.float32)
    _, M_all = _raster(Tv[ear[Tv].all(1)], zeros, UVv, H, W)
    _, M_any = _raster(Tv[ear[Tv].any(1)], zeros, UVv, H, W)
    gv = F.weld_groups(V)
    Nv = F.welded_normals(V, Tv, gv, smooth_iters=3, nbr=F.group_adjacency(gv, Tv))
    Nall, cov = _raster(Tv, Nv, UVv, H, W)
    O = msn_rgb.astype(np.float32) / 255 * 2 - 1
    O = np.stack([O[..., 0], O[..., 2], O[..., 1]], -1)
    low = F.gauss(O, 1.5 * sc)
    ang = np.degrees(np.arccos(np.clip((low * Nall).sum(-1) / np.maximum(np.linalg.norm(low, axis=-1), 1e-9), -1, 1)))
    strad = binary_dilation(M_any, iterations=1) & ~M_all
    base_part = binary_dilation(binary_opening(strad & (ang > dev_low), iterations=max(1, int(sc / 2))), iterations=int(1.5 * sc)) & strad
    perimeter = binary_dilation(M_all, iterations=int(band * sc))
    D = binary_dilation(binary_opening(cov & perimeter & (ang > dev_deg), iterations=max(1, int(sc / 2))), iterations=int(2 * sc))
    lab, n = label(D)
    touch = binary_dilation(M_all, iterations=int(3 * sc))
    keep = np.zeros_like(D)
    for k in np.unique(lab[touch & D]):
        if k:
            keep |= lab == k
    M = binary_fill_holes(M_all | base_part | keep) & binary_dilation(cov, iterations=int(3 * sc))
    return M, M_all, cov


def ear_mask(msn_rgb, P, Q, T, UV, gid, dev_deg=14.0, band=9, min_move=0.3, ref=None):
    """returns (mask M, footprint M0, coverage of the UV layout). With ref=(V,Tv,UVv) the exact vanilla-reference version is used."""
    if ref is not None:
        return ear_mask_ref(msn_rgb, P, ref, dev_deg=dev_deg, band=band, min_move=min_move)
    H, W = msn_rgb.shape[:2]
    sc = W / 512.0
    moved = np.linalg.norm(Q - P, axis=1) > min_move
    comp = uv_islands(T, len(P))
    ids, cnt = np.unique(comp, return_counts=True)
    size = dict(zip(ids.tolist(), cnt.tolist()))
    small = [i for i in np.unique(comp[moved]) if size[i] < 0.2 * len(P)]          # the ear's own island(s), never the whole face island
    sel = moved[T].all(1) | np.isin(comp[T[:, 0]], small)          # triangles lying ENTIRELY in the old ear (base triangles straddle onto the cheek: left to the painted-ear test)
    zeros = np.zeros((len(P), 3), np.float32)
    _, M0 = _raster(T[sel], zeros, UV, H, W)
    Nh = F.welded_normals(P, T, gid, smooth_iters=3, nbr=F.group_adjacency(gid, T))
    Nall, cov = _raster(T, Nh, UV, H, W)
    O = msn_rgb.astype(np.float32) / 255 * 2 - 1
    O = np.stack([O[..., 0], O[..., 2], O[..., 1]], -1)
    low = F.gauss(O, 1.5 * sc)
    ang = np.degrees(np.arccos(np.clip((low * Nall).sum(-1) / np.maximum(np.linalg.norm(low, axis=-1), 1e-9), -1, 1)))
    perimeter = binary_dilation(M0, iterations=int(band * sc))
    D = binary_opening(cov & perimeter & (ang > dev_deg), iterations=max(1, int(sc / 2)))
    D = binary_dilation(D, iterations=int(2 * sc))
    lab, n = label(D)
    touch = binary_dilation(M0, iterations=int(3 * sc))
    keep = np.zeros_like(D)
    for k in np.unique(lab[touch & D]):
        if k:
            keep |= lab == k
    M = binary_fill_holes(M0 | keep) & binary_dilation(cov, iterations=int(3 * sc))
    return M, M0, cov


def soft_fill(img, known, base, box=None):
    """normalised convolution of `img` (H,W,C float) over the `known` texels; widest scale first, finer scales take over smoothly. box = (y0, y1, x0, x1): only that part of the result"""
    H, W = img.shape[:2]
    y0, y1, x0, x1 = box or (0, H, 0, W)
    kn = known.astype(np.float32)
    fill = None
    for mult in (27, 9, 3, 1):
        ks = base * mult
        f = int(min(16, max(1, ks // 12)))
        kd, dd = kn[::f, ::f], img[::f, ::f]
        kw = F.gauss(kd, ks / f)
        cur = F.gauss(dd * kd[..., None], ks / f) / np.maximum(kw, 1e-9)[..., None]
        rows, cols = np.arange(y0, y1) // f, np.arange(x0, x1) // f                                # the box of the full-size (pixel-repeated) result
        kw, cur = kw[rows][:, cols], cur[rows][:, cols]
        al = np.clip((kw - 0.02) / 0.5, 0, 1)[..., None]
        fill = cur if fill is None else fill * (1 - al) + cur * al
    return fill


def fill_ear(img_rgb, M, cov, vector=False, grain=0.0, seed=7, ramp=3.0, base=10.0):
    """replace the ear mask M of one map by skin computed from its surroundings"""
    H, W = img_rgb.shape[:2]
    sc = W / 512.0
    if vector:
        A = img_rgb.astype(np.float32) / 255 * 2 - 1
        A = np.stack([A[..., 0], A[..., 2], A[..., 1]], -1)
    else:
        A = img_rgb.astype(np.float32)
    known = binary_dilation(cov, iterations=int(3 * sc)) & ~binary_dilation(M, iterations=max(1, int(2 * sc)))
    ys, xs = np.nonzero(M)
    if not len(ys): return img_rgb.copy()
    y0, y1, x0, x1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, H), max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, W)
    bx = (slice(y0, y1), slice(x0, x1))                     # only the ear changes: everything below works on its box (+1 texel of background, so the distances inside are exact)
    fill = soft_fill(A, known, base * sc, (y0, y1, x0, x1))
    if vector:
        fill /= np.maximum(np.linalg.norm(fill, axis=-1, keepdims=True), 1e-9)
    elif grain:
        g = F.gauss(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), 1.0)
        fill = fill + (g[bx] / g.std() * grain)[..., None] * np.array([1.0, 0.9, 0.85], np.float32)
    f = np.clip(distance_transform_edt(M[bx]) / (ramp * sc), 0, 1)
    f = (f * f * (3 - 2 * f))[..., None].astype(np.float32)
    out = A[bx] * (1 - f) + fill * f; res = img_rgb.copy()
    if vector:
        out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
        enc = np.clip(np.rint((np.stack([out[..., 0], out[..., 2], out[..., 1]], -1) * .5 + .5) * 255), 0, 255).astype(np.uint8)
        res[bx] = np.where(f > 1e-3, enc, img_rgb[bx]); return res
    res[bx] = np.where(f > 1e-3, np.clip(np.rint(out), 0, 255).astype(np.uint8), img_rgb[bx]); return res
