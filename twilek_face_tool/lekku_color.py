#!/usr/bin/env python3
"""
lekku_color - the lekku diffuse in the lekku_uv layout: 4096, per sex and per skin (2026-10-16).

The lekku colour used to be the original artwork resampled ('literal splotches' next to the head's photographic skin). Now:
  base     the skin's matched lekku colour (the skin tools still make it in the ORIGINAL layout: their hairline match and the Skin Studio's colours stay), resampled
           into the layout and smoothed over ~1 unit: only its tone and gradients are kept, not its blotches.
  detail   the HEAD diffuse's own skin detail (pores, fine mottling; everything finer than ~0.6 units), cut into patches from plain-skin areas of the head texture
           (not eyes, lips, brows, background), scaled to the same size in game units on the lekku, and blended together over every lekku (variance-preserving
           overlaps, seamless around the tube and across the pieces - drawn on the same unrolled frames as the normal map). The male lekku get the male head's
           detail, the female lekku the female head's.
  folds    a touch darker and warmer in the wrinkle folds and pits of the normal map (lekku_detail: same seed, same frames), like the creases on the film lekku.
Outside the pieces the texture is transparent (the lekku shaders ignore diffuse alpha; it only makes the file readable).

  python lekku_color.py <old-layout lekku colour.dds> <head diffuse.dds> female|male <out.dds> [--preview out.png]
"""
import argparse, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation, zoom
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lekku_uv as LU, lekku_detail as LD, twilek_face_tool as F

HEAD_UV_PER_UNIT = {"female": 0.0342, "male": 0.0324}   # texture units per game unit on the head meshes (High Poly Head / vanilla, measured 2026-10-16)
DETAIL_SIGMA_U = 0.4                                     # head detail = the head diffuse minus its blur over this many units
PATCH_U = 1.6                                            # patch size (units)
COVER = 3.0                                              # how many patches overlap a point on average
BASE_SIGMA_U = 0.9                                       # the base colour is smoothed over this many units
CAVITY = 0.08                                            # darkening at the deepest folds
CAVITY_REF = 0.004                                       # game units: a dip this deep gets the full CAVITY (the old wrinkle folds were 0.01-0.026 deep)
SEED = 11
_HGT = {}


def _rgb_blur(a, s):
    return F.gauss(a, s)                                                                         # per channel, all cores


def donor(head_rgb, sex, D):
    """the head diffuse's skin detail scaled to D texels / unit, and where it may be taken from. -> (hp (h, w, 3) float, centres mask (h, w))"""
    H = np.asarray(head_rgb, np.float32)[..., :3] / 255.0; n = H.shape[0]; tpu = HEAD_UV_PER_UNIT[sex] * n
    lp = _rgb_blur(H, DETAIL_SIGMA_U * tpu); hp = H - lp
    c0, c1 = int(0.3 * n), int(0.7 * n); med = np.median(lp[c0:c1, c0:c1].reshape(-1, 3), 0)
    dist = np.linalg.norm(lp - med, axis=2); mask = dist < 0.10                                 # skin-coloured (not the background, not lips / eye area)
    lum = hp @ np.array([0.3, 0.59, 0.11], np.float32); e = F.gauss(np.abs(lum), DETAIL_SIGMA_U * tpu * 0.5)
    mask &= e < 1.5 * np.median(e[mask])                                                         # no strong features (brows, lashes, nostrils, lip lines)
    yy, xx = np.mgrid[0:n, 0:n] / n                                                              # only the scalp / forehead band and the neck of the (human) head layout:
    mask &= (((yy > 0.03) & (yy < 0.22)) | ((yy > 0.80) & (yy < 0.95))) & (xx > 0.15) & (xx < 0.85)   # no ears, eyes, nose or mouth - their shapes showed on the lekku
    scale = D / tpu
    if scale < 1: hp = _rgb_blur(hp, 0.5 / scale)                                                # anti-alias before shrinking
    hp = zoom(hp, (scale, scale, 1), order=1); mask = zoom(mask.astype(np.uint8), scale, order=0).astype(bool)
    r = int(PATCH_U * D / 2) + 1; mask = binary_erosion(mask, iterations=r)
    mask[:r] = mask[-r:] = False; mask[:, :r] = mask[:, -r:] = False
    if mask.sum() < 50: raise SystemExit("lekku_color: too little plain skin in the head texture")
    return hp.astype(np.float32), mask


def _window(n):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n); return np.outer(w, w).astype(np.float32)


def _bomb(shape, ys, xs, hp, cy, cx, rng, ps):
    """patches of hp (centred at cy, cx) added at (ys, xs) with a raised-cosine window; variance-preserving normalisation"""
    H, W = shape; r = ps // 2; win = _window(ps)
    out = np.zeros((H, W, 3), np.float32); w2 = np.zeros((H, W), np.float32)
    for y, x, dy, dx in zip(ys, xs, cy, cx):
        k = rng.integers(4); p = np.rot90(hp[dy - r:dy - r + ps, dx - r:dx - r + ps], k)
        y0, x0 = int(round(y)) - r, int(round(x)) - r; ya, xa = max(y0, 0), max(x0, 0); yb, xb = min(y0 + ps, H), min(x0 + ps, W)
        if yb <= ya or xb <= xa: continue
        ww = win[ya - y0:yb - y0, xa - x0:xb - x0]; out[ya:yb, xa:xb] += ww[..., None] * p[ya - y0:yb - y0, xa - x0:xb - x0]; w2[ya:yb, xa:xb] += ww * ww
    return out / np.sqrt(np.maximum(w2, 1e-3))[..., None]


def detail_frames(P, D, sex, hp, mask, seed=SEED):
    """skin detail on the two strip frames and the cap frame (same geometry as the normal map's)"""
    rng = np.random.default_rng(seed); cyx = np.argwhere(mask); ps = int(PATCH_U * D) // 2 * 2
    frames = {}
    for sd in (0,):                                                                                # v7: one strip frame, both lekku
        rows, cols, A0, Xc, a, Pr, phi = LD.frame_geom(D, sex)
        n = int(COVER * Pr.sum() / (ps * ps / 4.0)); yi = rng.uniform(0, rows, n); row = np.clip(yi.astype(int), 0, rows - 1)
        xi = Xc + (rng.uniform(0, 1, n) - 0.5) * Pr[row]; pick = cyx[rng.integers(len(cyx), size=n)]
        Y = np.r_[yi, yi, yi]; X = np.r_[xi, xi - Pr[row], xi + Pr[row]]; C = np.r_[pick, pick, pick]          # one turn either side: seamless around
        frames[sd] = (_bomb((rows, cols), Y, X, hp, C[:, 0], C[:, 1], rng, ps), A0, Xc)
    W, Hh, u0, v0, s = LD.cap_geom(P, D); n = int(COVER * W * Hh / (ps * ps / 4.0)); pick = cyx[rng.integers(len(cyx), size=n)]
    capf = (_bomb((Hh, W), rng.uniform(0, Hh, n), rng.uniform(0, W, n), hp, pick[:, 0], pick[:, 1], rng, ps), u0, v0, s)
    return frames, capf


def heights(sex, size=4096):
    """the normal map's height field in the layout (cached per process)"""
    if (sex, size) not in _HGT:
        _, _, _, Hgt, used = LD.build(size, sex=sex); _HGT[(sex, size)] = (Hgt, used)
    return _HGT[(sex, size)]


def pieces_mask(sex, size):
    """texels inside the layout's pieces (size x size, bool)"""
    P = LU.plan(sex); m = np.zeros((size, size), bool)
    for p in P["pieces"]:
        (y0, y1, x0, x1), inside, _, _, _ = LD._footprint(p, size / LU.SIZE, size, P); m[y0:y1, x0:x1] |= inside
    return m


def smooth_base(rgb, sex, size, cover=None):
    """a lekku colour IN THE LAYOUT (any size, 0..255) -> its tone and gradients only: smoothed per piece over BASE_SIGMA_U, float 0..1 (size x size x 3).
    cover: the texels that carry colour (default: inside the pieces)"""
    P = LU.plan(sex); D = P["D"] * size / LU.SIZE
    b = np.asarray(rgb, np.float32)[..., :3] / 255.0; n = b.shape[0]
    cov = pieces_mask(sex, n) if cover is None else cover
    small = zoom(b, (512 / n, 512 / n, 1), order=1); cs = zoom(cov.astype(np.float32), 512 / n, order=1)
    sg = BASE_SIGMA_U * D * 512 / size; num = _rgb_blur(small * cs[..., None], sg); den = gaussian_filter(cs, sg)
    mean = (small * cs[..., None]).sum((0, 1)) / max(cs.sum(), 1e-6)
    base = np.where(den[..., None] > 1e-3, num / np.maximum(den, 1e-6)[..., None], mean)              # far from every piece: the mean skin colour (never black)
    return zoom(base, (size / 512, size / 512, 1), order=1)


def detail_layer(head_rgb, sex, size):
    """what the head adds to the lekku: (detail (size, size, 3) float, zero mean; fold darkening k (size, size, 3); used (size, size) bool)"""
    P = LU.plan(sex); D = P["D"] * size / LU.SIZE
    hp, mask = donor(head_rgb, sex, D); frames, capf = detail_frames(P, D, sex, hp, mask)              # skin detail from the head
    det, used, _ = LD.render_layout(P, size, sex, frames, capf)
    Hgt, _ = heights(sex, size); c = F.gauss(Hgt, 3.0 * size / 4096) - Hgt                       # folds: darker / warmer where the height field dips
    k = np.clip(c / CAVITY_REF, 0, 1)[..., None] * CAVITY * np.array([0.85, 1.05, 1.2], np.float32)   # fixed depth scale (11-23): scaled to the map's own deepest
                                                                                                    # 1 % it made the ring-free lekku's tiny pits full-depth folds: dark blotches
    return det, k, used


def sync_overlaps(img, sex):
    """make the layout's strip pieces agree where they overlap (11-15: a thin light ring at arc 22 in game). Each piece carries CUT_MARGIN units of its
    neighbour past its cut, and a triangle crossing the cut reads part of its texture there. Below A_UNSHARE each lekku has its own hairline piece, beyond
    it both share one strip; the shared strip's lower margin held colour ~9 levels lighter than the lekku there. Now every margin copies what its neighbour
    holds on its OWN arcs: a hairline piece's upper margin = the shared strip, the shared strip's lower margin = the mean of the two hairline pieces, a
    shared piece's margins = the next shared piece. Nothing on a piece's own arcs changes (an earlier version faded the lekku into the wrong margin and made
    a wide band). img: uint8 or float (size, size, C) in the layout -> same type (alpha untouched)"""
    from scipy.ndimage import map_coordinates
    P = LU.plan(sex); n = img.shape[0]; sc = n / LU.SIZE; D = P["D"]; au = LU.A_UNSHARE[sex] if isinstance(LU.A_UNSHARE, dict) else LU.A_UNSHARE
    src = np.asarray(img, np.float32); out = src.copy(); C = min(3, src.shape[2])
    strips = [p for p in P["pieces"] if p["kind"] == "strip"]; shared = sorted([p for p in strips if p["a0"] >= au - 1e-6], key=lambda p: p["a0"])
    hair = [p for p in strips if p["a1"] <= au + 1e-6]
    def sample(p, a, phi):
        ly = (a - p["a0"] + LU.CUT_MARGIN) * D; lx = (phi - 0.5) * LU.Wrow(a, sex) * D + p["w"] / 2
        x, y = LU.to_tex(p, lx, ly)
        return np.stack([map_coordinates(src[..., c], [y * sc - 0.5, x * sc - 0.5], order=1, mode="nearest") for c in range(C)], -1)
    for p in strips:
        (y0, y1, x0, x1), inside, fill, lx, ly = LD._footprint(p, sc, n, P)
        a = ly / D + p["a0"] - LU.CUT_MARGIN; phi = (lx - p["w"] / 2) / (LU.Wrow(a, sex) * D) + 0.5
        yy, xx = np.nonzero(fill); aa, pp = a[yy, xx], phi[yy, xx]; sub = out[y0:y1, x0:x1]
        lo = (aa < p["a0"]) & (p["a0"] > LU.A_START + 1e-6); hi = (aa > p["a1"]) & (p["a1"] < LU.A_REP - 1e-6)
        if lo.any():                                                                  # below the piece: the hairline pieces (mean) or the shared piece before it
            if p in hair: pass
            elif abs(p["a0"] - au) < 1e-6 and hair: sub[yy[lo], xx[lo], :C] = np.mean([sample(h, aa[lo], pp[lo]) for h in hair], 0)
            else:
                q = max((q for q in shared if q["a1"] <= p["a0"] + 1e-6), key=lambda q: q["a1"], default=None)
                if q is not None: sub[yy[lo], xx[lo], :C] = sample(q, aa[lo], pp[lo])
        if hi.any():                                                                  # past the piece: the shared piece holding those arcs
            q = min((q for q in shared if q["a0"] >= p["a1"] - 1e-6 and q is not p), key=lambda q: q["a0"], default=None)
            if q is not None: sub[yy[hi], xx[hi], :C] = sample(q, aa[hi], pp[hi])
    if np.issubdtype(np.asarray(img).dtype, np.integer): out = np.clip(np.rint(out), 0, 255).astype(np.asarray(img).dtype)
    return out


def compose(base, layer):
    """base (size, size, 3) 0..1 + detail_layer(...) -> RGBA uint8 (transparent outside the pieces)"""
    det, k, used = layer
    rgb = np.clip((base + det) * (1 - k), 0, 1)
    alpha = np.where(binary_dilation(used, iterations=4), 255, 0).astype(np.uint8)
    return np.dstack([np.rint(rgb * 255).astype(np.uint8), alpha])


def make(old_rgb, head_rgb, sex, size=4096, base_map=None, new_rgb=None):
    """the lekku colour (old_rgb: in the ORIGINAL layout, the build's skin sources; or new_rgb: already in the layout) + that skin's head diffuse -> RGBA (size x size)"""
    if new_rgb is not None: base = smooth_base(new_rgb, sex, size)
    else:
        import lekku_tex as LT
        b = LT.to_new(old_rgb, sex, 2048)                                                             # 2048 is plenty for a smoothed tone
        base = smooth_base(b, sex, size, cover=LT._COVER[(sex, 2048)])
    return sync_overlaps(compose(base, detail_layer(head_rgb, sex, size)), sex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old"); ap.add_argument("head"); ap.add_argument("sex", choices=("female", "male")); ap.add_argument("out"); ap.add_argument("--preview")
    a = ap.parse_args()
    import lekku_tex as LT
    rgba = make(LT.read_dds(a.old), LT.read_dds(a.head), a.sex)
    if a.preview:
        from PIL import Image
        Image.fromarray(rgba[..., :3]).save(a.preview)
    LT.write_dds(rgba, a.out); print("wrote", a.out)


if __name__ == "__main__":
    main()
