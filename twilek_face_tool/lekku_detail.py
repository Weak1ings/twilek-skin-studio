#!/usr/bin/env python3
"""
lekku_detail - the lekku normal map: skin detail in the lekku_uv layout (version 3), one map for every style, both sexes.

Why: the original lekku normal map was FLAT (512 px) with a shine mask of 9/255: smooth tubes turn every light - and Community Shaders' wetness - into one long
clean streak, while the skin's normal detail breaks it into many small highlights. Version 2 (2026-10-15 morning) fixed the look of rain, but its pits, creases
and folds were too big ('giant splotches'; the user: 'if they were a lot smaller it'd be okay') and the layout wasted half the map.

How (version 3):
  strips   each lekku is drawn ONCE as an unrolled height field (the 'strip frame': rows = posed arc, columns = around, isotropic at the layout's density; every row
           repeats exactly around the lekku) and every piece of the layout is cut out of it with its overlap and gutter: the cuts and the tube's seam do not show.
             wrinkle rings across the lekku (the films' look: soft transverse folds) 0.35-0.8 units apart, each wavy and reaching part of the way around; fine
             creases between them; tiny pits (1-2 texels, scattered with a minimum distance); ridged micro relief. No rings on the first units past the scalp.
  cap      the scalp part: its own frame in the original layout's coordinates (scaled), cut into the cap slabs the same way: pores, faint creases in random
           directions, micro relief.
  normals  tangent space from the height field in TEXTURE space (each piece after its rotation), DirectX convention like Skyrim.
  alpha    the shine mask ~8/255 like the skin's _s maps, only mildly higher on ridges / lower in folds (v2's x3 variation made bright flecks); 0 outside the pieces.

  python lekku_detail.py <out.dds> [--sex female|male] [--size 4096] [--seed 7] [--preview out.png] [--strength 1.0]
"""
import argparse, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, binary_dilation
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lekku_uv as LU

# features (game units; 1 unit ~ 1 cm on a Twi'lek)
FOLD_DEPTH = (0.010, 0.026); FOLD_SPACING = (0.35, 0.80); FOLD_SIGMA = (0.05, 0.09); FOLD_COVER = (0.5, 1.0); FOLD_WAVE = 0.12
CREASE_DEPTH = (0.002, 0.005); CREASE_SPACING = (0.14, 0.30); CREASE_SIGMA = (0.04, 0.06); CREASE_COVER = (0.15, 0.55); CREASE_WAVE = 0.06
PIT_DEPTH = (0.0012, 0.003); PIT_RADIUS = (0.012, 0.03); PIT_SPACING = 0.10
MICRO = 0.0007
DETAIL_STRIP = 0.65                  # depth of all strip detail (pits, micro relief): 11-14 the lekku read as orange peel at grazing light next to the smooth head
DETAIL_CAP = 0.5                     # (head ~1.5 deg median tilt; strip was 2.3, cap 3.0) -> both scaled to about the head's; the strip root's cap creases use DETAIL_CAP
BASE_RINGS = 0.0                     # the wrinkle rings in the BASE map (1 = the 10-16 look). 0 since 11-13: drawn in the skin layout they skewed on posed styles;
                                     # they live in the markings layout now (lekku_creases: the layers' normal map + the crease markings)
ROOT_FADE = (14.0, 22.0)             # posed arc over which the rings fade in (none right at the scalp)
GUT = 16                             # texels of each piece's surroundings that are filled too (mip-maps)
# Line-like features are >= ~3 texels wide: SSE stores mesh UVs as half floats - at 4096 a vertex lands up to 1 texel off (2-texel steps for u, v >= 0.5),
# so 1-texel lines wobble from triangle to triangle (the 'zigzag' wrinkles, 2026-10-16). Dots and noise do not show it.


def _smooth(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def _ridged(rng, H, W, sizes=((0.7, 0.5), (1.4, 0.35), (2.8, 0.15))):
    out = np.zeros((H, W), np.float32)
    for sc, a in sizes:
        n = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sc); n /= max(float(n.std()), 1e-9)
        out += a * (1.0 - np.abs(np.tanh(n)))
    return (out - out.mean()) / max(float(out.std()), 1e-9)


def _kernels(rng, D, n=8):
    lib = []
    for _ in range(n):                                                         # round / oval pits (no rims: v2's rims lit up as rings)
        r = max(rng.uniform(*PIT_RADIUS) * D, 0.45); e = rng.uniform(0.75, 1.35); R = int(np.ceil(3 * r * max(e, 1 / e))) + 1
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32); th = rng.uniform(0, np.pi); u = xx * np.cos(th) + yy * np.sin(th); v = -xx * np.sin(th) + yy * np.cos(th)
        lib.append(-np.exp(-((u / (r * e)) ** 2 + (v * e / r) ** 2)).astype(np.float32))
    return lib


def _splat(h, ys, xs, ws, lib, which):
    """add pit kernels at fractional positions (bilinear impulses, one convolution per kernel shape)"""
    from scipy.signal import fftconvolve
    H, W = h.shape
    for k, K in enumerate(lib):
        m = which == k
        if not m.any(): continue
        I = np.zeros((H, W), np.float32); y, x, w = ys[m], xs[m], ws[m]; y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - y0, x - x0
        for dy, dx, ww in ((0, 0, (1 - fy) * (1 - fx)), (1, 0, fy * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 1, fy * fx)):
            yy, xx = y0 + dy, x0 + dx; ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W); np.add.at(I, (yy[ok], xx[ok]), (w * ww)[ok])
        h += fftconvolve(I, K, mode="same").astype(np.float32)


def frame_geom(D, sex):
    """the unrolled 'strip frame' of one lekku at D texels / unit: rows = posed arc (a = A0 + (y + 0.5) / D), columns = around (phi = (x - Xc) / P(a) + 0.5,
    P = texels once around at that arc). -> rows, cols, A0, Xc, a (rows), P (rows), phi (rows x cols)"""
    m = LU.CUT_MARGIN + (GUT + 6) / D; A0, A1 = LU.A_START - m, LU.A_REP + m                  # v7: texture arcs (both lekku share the strips; past A_REP they mirror back)
    rows = int(np.ceil((A1 - A0) * D)); a = A0 + (np.arange(rows) + 0.5) / D; P = (LU.Wrow(a, sex) * D).astype(np.float32)
    cols = int(np.ceil(P.max() + 2 * (GUT + 10))); Xc = cols / 2.0
    phi = ((np.arange(cols, dtype=np.float32) + 0.5)[None, :] - Xc) / P[:, None] + 0.5
    return rows, cols, A0, Xc, a, P, phi


def strip_frame(D, rng, sex):
    """one lekku's height field, unrolled. -> (h, A0, Xc): row y = posed arc A0 + (y + 0.5) / D; column x: phi = (x - Xc) / (W(a) D) + 0.5, repeating"""
    rows, cols, A0, Xc, a, P, phi = frame_geom(D, sex)
    h = np.zeros((rows, cols), np.float32)
    def rings(spacing, depth, sigma, cover, wave, fade):
        y = rng.uniform(0, spacing[1]) * D
        while y < rows:
            ai = A0 + y / D; fa = _smooth((ai - ROOT_FADE[0]) / (ROOT_FADE[1] - ROOT_FADE[0])) if fade else 1.0
            s = rng.uniform(*sigma) * D; asym = rng.uniform(0.6, 1.4); d = rng.uniform(*depth) * fa * BASE_RINGS; cov = rng.uniform(*cover); c = rng.uniform(0, 1)
            lo = int(max(y - 5 * s - 2 * wave * D, 0)); hi = int(min(y + 5 * s * asym + 2 * wave * D + 1, rows))
            if hi > lo and d > 0:
                ph = phi[lo:hi]; wav = np.zeros_like(ph)
                for k in (1, 2, 3): wav += rng.uniform(-1, 1) * wave * D / k * np.sin(2 * np.pi * k * ph + rng.uniform(0, 2 * np.pi))   # whole cycles around: closes on itself
                kappa = 0.5 if cov > 0.95 else 2.0 / max(cov, 0.15); env = np.exp(kappa * (np.cos(2 * np.pi * (ph - c)) - 1.0))
                if cov > 0.95: env = 0.6 + 0.4 * env
                yy = np.arange(lo, hi, dtype=np.float32)[:, None] - (y + wav)
                prof = np.where(yy < 0, np.exp(-0.5 * (yy / s) ** 2), np.exp(-0.5 * (yy / (s * asym)) ** 2)) - 0.25 * np.exp(-0.5 * (yy / (2.6 * s)) ** 2)
                h[lo:hi] -= d * env * prof
            y += rng.uniform(*spacing) * D
    rings(FOLD_SPACING, FOLD_DEPTH, FOLD_SIGMA, FOLD_COVER, FOLD_WAVE, True)
    rings(CREASE_SPACING, CREASE_DEPTH, CREASE_SIGMA, CREASE_COVER, CREASE_WAVE, True)
    # pits: uniform over the SURFACE (area ~ circumference), minimum distance, drawn at their place and one turn either side
    from scipy.spatial import cKDTree
    area = np.cumsum(P) / D / D; npit = int(area[-1] / PIT_SPACING ** 2)
    ai = np.interp(rng.uniform(0, area[-1], npit), area, a); pi = rng.uniform(0, 1, npit); Wi = LU.Wrow(ai, sex)
    keep = np.ones(npit, bool)
    for i, j in cKDTree(np.stack([pi * Wi, ai], 1)).query_pairs(0.6 * PIT_SPACING):
        if keep[i] and keep[j]: keep[j] = False
    ai, pi = ai[keep], pi[keep]; Pi = LU.Wrow(ai, sex) * D; yi = (ai - A0) * D - 0.5; xi = Xc + (pi - 0.5) * Pi - 0.5
    lib = _kernels(rng, D); which = rng.integers(len(lib), size=len(ai)); dep = rng.uniform(*PIT_DEPTH, size=len(ai)).astype(np.float32)
    _splat(h, np.r_[yi, yi, yi], np.r_[xi, xi - Pi, xi + Pi], np.r_[dep, dep, dep], lib, np.r_[which, which, which])
    # micro relief: isotropic noise, made to repeat around each row by cross-fading with the copy one turn away (variance kept)
    off = 1.6 * float(P.max()); N = _ridged(rng, rows, int(np.ceil(off + Xc + 0.6 * P.max())) + 4)
    pw = np.mod(phi, 1.0); x0 = Xc + (pw - 0.5) * P[:, None]; t = _smooth((pw - 0.8) / 0.2)
    yy = np.broadcast_to(np.arange(rows, dtype=np.float32)[:, None], x0.shape)
    n0 = map_coordinates(N, [yy, x0 - Xc + off], order=1, mode="nearest"); n1 = map_coordinates(N, [yy, x0 - P[:, None] - Xc + off], order=1, mode="nearest")
    h += MICRO * ((1 - t) * n0 + t * n1) / np.sqrt((1 - t) ** 2 + t ** 2)
    _root_creases(h, D, rng, A0, Xc, a, P)
    return h, A0, Xc


def _root_creases(h, D, rng, A0, Xc, a, P):
    """the scalp cap's faint creases (cap_frame) on the strip root too, fading out as the rings fade in (ROOT_FADE): the cap / strip border near the scalp is a
    jagged line of whole triangles, and with creases on the cap side only the strip side showed as a smooth, lighter patch under light (user, 2026-10-26).
    Same density, size and depth as cap_frame; drawn at their place and one turn either side (the frame repeats around)."""
    w = 1.0 - _smooth((a - ROOT_FADE[0]) / (ROOT_FADE[1] - ROOT_FADE[0])); rows = int(np.searchsorted(-w, -1e-4, side="left")) + 1
    rows = min(max(rows, 0), h.shape[0])
    if rows <= 0: return
    Pm = float(P[:rows].max()); hc = np.zeros((rows, h.shape[1]), np.float32); H, W = hc.shape
    for _ in range(int(rows * Pm / (0.3 * D) ** 2)):
        L = rng.uniform(0.15, 0.6) * D; an = rng.uniform(0, np.pi); y0 = rng.uniform(0, H); x0 = Xc + rng.uniform(-0.5, 0.5) * float(P[min(int(y0), H - 1)])
        sg = max(rng.uniform(0.035, 0.05) * D, 1.5); d = rng.uniform(0.0015, 0.004); R = int(L / 2 + 3 * sg) + 1
        for xs in (x0, x0 - float(P[min(int(y0), H - 1)]), x0 + float(P[min(int(y0), H - 1)])):
            xi, yi = int(xs), int(y0); ylo, yhi, xlo, xhi = max(yi - R, 0), min(yi + R + 1, H), max(xi - R, 0), min(xi + R + 1, W)
            if yhi <= ylo or xhi <= xlo: continue
            yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float32); u = (xx - xs) * np.cos(an) + (yy - y0) * np.sin(an); v = -(xx - xs) * np.sin(an) + (yy - y0) * np.cos(an)
            hc[ylo:yhi, xlo:xhi] -= d * np.exp(-0.5 * (v / sg) ** 2) * np.clip(1 - (2 * u / L) ** 2, 0, 1)
    h[:rows] += hc * w[:rows, None] * (DETAIL_CAP / DETAIL_STRIP)                  # the whole frame is scaled by DETAIL_STRIP later: these end at DETAIL_CAP like the cap's


def cap_geom(P, D):
    """the scalp cap's frame (flat cap coordinates, game units, at D texels / unit). -> W, H, u0, v0, s: texel (x, y) = ((u - u0) s, (v - v0) s)"""
    caps = np.array(P["caps"]); s = next(p["s"] for p in P["pieces"] if p["kind"] == "cap") * D / P["D"]; mg = (GUT + 8) / s
    u0, v0 = caps[:, 0].min() - mg, caps[:, 1].min() - mg; u1, v1 = caps[:, 2].max() + mg, caps[:, 3].max() + mg
    return int(np.ceil((u1 - u0) * s)), int(np.ceil((v1 - v0) * s)), u0, v0, s


def cap_frame(P, D, rng):
    """the scalp cap's height field. -> (h, u0, v0, s)"""
    W, H, u0, v0, s = cap_geom(P, D); h = np.zeros((H, W), np.float32)
    for _ in range(int(W * H / (0.3 * D) ** 2)):                                   # faint creases in random directions
        L = rng.uniform(0.15, 0.6) * D; an = rng.uniform(0, np.pi); x0, y0 = rng.uniform(0, W), rng.uniform(0, H); sg = max(rng.uniform(0.035, 0.05) * D, 1.5); d = rng.uniform(0.0015, 0.004)
        R = int(L / 2 + 3 * sg) + 1; xi, yi = int(x0), int(y0); ylo, yhi, xlo, xhi = max(yi - R, 0), min(yi + R + 1, H), max(xi - R, 0), min(xi + R + 1, W)
        if yhi <= ylo or xhi <= xlo: continue
        yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float32); u = (xx - x0) * np.cos(an) + (yy - y0) * np.sin(an); v = -(xx - x0) * np.sin(an) + (yy - y0) * np.cos(an)
        h[ylo:yhi, xlo:xhi] -= d * np.exp(-0.5 * (v / sg) ** 2) * np.clip(1 - (2 * u / L) ** 2, 0, 1)
    n = int(W * H / (PIT_SPACING * D) ** 2); lib = _kernels(rng, D)
    _splat(h, rng.uniform(0, H, n), rng.uniform(0, W, n), rng.uniform(*PIT_DEPTH, size=n).astype(np.float32), lib, rng.integers(len(lib), size=n))
    h += MICRO * _ridged(rng, H, W)
    return h, u0, v0, s


def to_normals(h, px):
    gx = np.gradient(h, axis=1); gy = np.gradient(h, axis=0); n = np.stack([-gx * px, -gy * px, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def _footprint(p, sc, size, P):
    """texels (y, x arrays) of a piece and its gutter, plus its local plan coordinates"""
    corners = [LU.to_tex(p, lx, ly) for lx, ly in ((0, 0), (p["w"], 0), (0, p["h"]), (p["w"], p["h"]))]
    xs = [c[0] * sc for c in corners]; ys = [c[1] * sc for c in corners]
    x0, x1 = int(max(np.floor(min(xs)) - GUT - 2, 0)), int(min(np.ceil(max(xs)) + GUT + 2, size)); y0, y1 = int(max(np.floor(min(ys)) - GUT - 2, 0)), int(min(np.ceil(max(ys)) + GUT + 2, size))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64); lx, ly = LU.from_tex(p, (xx + 0.5) / sc, (yy + 0.5) / sc)
    if p["kind"] == "strip":
        D0 = P["D"]; a = ly / D0 + p["a0"] - LU.CUT_MARGIN; phi = (lx - p["w"] / 2) / (LU.Wrow(a, p["sex"]) * D0) + 0.5
        inside = (phi >= 0) & (phi <= 1) & (a >= p["a0"] - LU.CUT_MARGIN) & (a <= p["a1"] + LU.CUT_MARGIN)
    else:
        from PIL import Image, ImageDraw
        tri = np.array(P["cap_tris"][p["comp"]]); im = Image.new("L", (x1 - x0, y1 - y0), 0); dr = ImageDraw.Draw(im)
        for t in tri:
            pts = [LU.to_tex(p, (u - p["bbox"][0]) * p["s"], (v - p["bbox"][1]) * p["s"]) for u, v in t]
            dr.polygon([(x * sc - x0, y * sc - y0) for x, y in pts], fill=1, outline=1)
        inside = np.array(im, bool)
    fill = binary_dilation(inside, iterations=GUT)
    return (y0, y1, x0, x1), inside, fill, lx, ly


def render_layout(P, size, sex, frames, capf):
    """frames {side: (arr, A0, Xc)} (arr: rows x cols [x channels], strip frame of that lekku) + capf (arr, u0, v0, s) -> the layout image at `size`
    (every piece cut out of its frame, with its gutter). -> img, used (pieces + gutters), strip_used (strip pieces only)"""
    sc = size / LU.SIZE; D = P["D"] * sc; ch = next(iter(frames.values()))[0].shape[2:] ; img = np.zeros((size, size) + ch, np.float32)
    used = np.zeros((size, size), bool); strip_used = np.zeros((size, size), bool)
    def sample(arr, yy, xx):
        if arr.ndim == 2: return map_coordinates(arr, [yy, xx], order=1, mode="nearest")
        return np.stack([map_coordinates(arr[..., c], [yy, xx], order=1, mode="nearest") for c in range(arr.shape[2])], -1)
    for p in P["pieces"]:
        (y0, y1, x0, x1), inside, fill, lx, ly = _footprint(p, sc, size, P)
        if p["kind"] == "strip":
            arr, A0, Xc = frames[p.get("side", 0)]; a = ly / P["D"] + p["a0"] - LU.CUT_MARGIN; phi = (lx - p["w"] / 2) / (LU.Wrow(a, sex) * P["D"]) + 0.5
            af = np.minimum(a[fill], 2 * LU.A_REP - a[fill])                                           # past the mirror line the frame is read mirrored: a point near the line
            val = sample(arr, (af - A0) * D - 0.5, Xc + (phi[fill] - 0.5) * LU.Wrow(a[fill], sex) * D - 0.5); strip_used[y0:y1, x0:x1] |= inside   # gets the same detail from either side
        else:
            arr, u0, v0, s = capf; u = p["bbox"][0] + lx / p["s"]; v = p["bbox"][1] + ly / p["s"]
            val = sample(arr, (v[fill] - v0) * s - 0.5, (u[fill] - u0) * s - 0.5)
        sub = img[y0:y1, x0:x1]; sub[fill] = val; used[y0:y1, x0:x1] |= fill
    return img, used, strip_used


def build(size=4096, seed=7, strength=1.0, sex="female"):
    """-> rgba (normal map + shine mask), N, strip_used, Hgt (height field in the layout, game units), used"""
    P = LU.plan(sex); sc = size / LU.SIZE; D = P["D"] * sc
    frames = {0: strip_frame(D, np.random.default_rng(seed * 101 + 1), sex)}                      # v7: one strip frame, both lekku
    capf = cap_frame(P, D, np.random.default_rng(seed * 101 + 3))
    frames = {k: (v[0] * DETAIL_STRIP,) + tuple(v[1:]) for k, v in frames.items()}; capf = (capf[0] * DETAIL_CAP,) + tuple(capf[1:])   # 11-14: the head's roughness
    Hgt, used, strip_used = render_layout(P, size, sex, frames, capf); Hgt *= strength
    N = to_normals(Hgt, D); N[~used] = (0, 0, 1)
    import twilek_face_tool as F; hp = Hgt - F.gauss(Hgt, 4 * sc); s99 = max(float(np.percentile(np.abs(hp[used]), 99)), 1e-9)
    alpha = np.where(used, np.clip(8.0 * (1.0 + 0.5 * np.clip(hp / s99, -1, 1)), 4, 14), 0)          # shine mask: mild variation (v2: x3 = bright flecks)
    rgba = np.dstack([np.clip(np.rint((N * 0.5 + 0.5) * 255), 0, 255), alpha]).astype(np.uint8)
    return rgba, N, strip_used, Hgt, used


def stats(N, mask):
    ang = np.degrees(np.arccos(np.clip(N[..., 2], -1, 1)))[mask]
    return float(np.median(ang)), float(np.percentile(ang, 90)), float(np.percentile(ang, 99))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--size", type=int, default=4096); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--strength", type=float, default=1.0); ap.add_argument("--preview"); ap.add_argument("--sex", default="female", choices=("female", "male"))
    a = ap.parse_args()
    rgba, N, m, _, _ = build(a.size, a.seed, a.strength, a.sex)
    print("strip detail angle: median %.2f p90 %.2f p99 %.2f deg (head's: ~1.5 / ~3.7 / 7-12)" % stats(N, m))
    from PIL import Image
    if a.preview: Image.fromarray(rgba[..., :3]).save(a.preview)
    import lekku_tex as LT, subprocess, tempfile, shutil
    tmp = tempfile.mkdtemp(); name = os.path.splitext(os.path.basename(a.out))[0]; png = os.path.join(tmp, name + ".png"); Image.fromarray(rgba, "RGBA").save(png)
    subprocess.run([LT._texconv(), "-nologo", "-y", "-f", "BC7_UNORM", "-m", "0", "-o", os.path.dirname(os.path.abspath(a.out)), png], check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    produced = os.path.join(os.path.dirname(os.path.abspath(a.out)), name + ".dds")
    if os.path.abspath(produced).lower() != os.path.abspath(a.out).lower(): os.replace(produced, a.out)
    shutil.rmtree(tmp, ignore_errors=True); print("wrote", a.out)


if __name__ == "__main__":
    main()
