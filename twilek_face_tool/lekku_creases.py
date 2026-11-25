"""
lekku_creases - the lekku's wrinkles in the MARKINGS layout (2026-11-13, the user's idea; v2 the same day: controls + no seam).

The base lekku normal map (lekku_detail) drew wrinkle rings in the skin layout, which bends on posed styles: on wraps and bends they came out skewed and
stair-stepped. The markings layout runs straight along and around every lekku (true size: rows = posed arc, columns = units around, 0 = the middle of the
outer side), so creases drawn here stay straight on every style. The base keeps only pores, pits and micro relief (lekku_detail.BASE_RINGS = 0); creases are
a MARKING now ('Creases' fill in the Skin Studio, the starter markings 'Creases', 'Creases (Fine)', 'Folds'), with an optional relief normal map of their own
(the in-game script puts <pack>\\_Normal\\<name>.dds / _NormalMale on that layer).

Controls (CONTROLS; a region's c_* keys): how many (density, irregular spacing), each crease's width, depth, how far it wraps round, how softly its ends fade,
where round the lekku it sits (rotation + spread), its tilt, waviness, how much the creases differ from each other, and the relief strength. The seed and
'same on both lekku' are the region's own.

The seam (user 11-13: creases broke off where they wrap round): one picture serves every style, and the styles are 7.5 to 16 units round, so the tube's seam
(on the hidden side, against the body) lands on a different column for each style. A crease that reaches it cannot line up on all of them - except where the
picture is the SAME on both sides of the seam. So: rotation and wrap are measured on a typical circumference (C_REF), and in the BACK BAND - beyond the
narrowest common half-circumference (C_LO / 2) - every crease runs level at one strength (the value it has at the back point). Both edges of the seam then
read the same texels' values on every style whose seam lies in the band (all of them, except the last few units of each tip). A crease that wraps all
the way round stays a full ring.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lekku_detail as LD
import lekku_markings as LM
import lekku_uv as LU

LINE_MIN = 3.0                       # texels: thinner lines wobble with the game's half-float UVs (lekku_detail's note)
ROOT_FADE = (13.0, 18.0)             # posed arc over which creases fade in (none right at the scalp, whose own creases differ per style)
RELIEF_SLOPE = 0.3                   # crease depth / half-width at depth 1 (the old folds: ~0.26)

# circumference of the lekku per posed arc, measured on every installed style's layer mesh (v2.2 layout, 11-13; the last 12 units of each tip left out).
# C_REF: the female median - rotation and wrap are fractions of it. C_LO: the female 10th percentile - the back band starts at C_LO / 2 (male lekku are
# thicker: their seam lies further out, inside the band too).
_ARC = np.array([12.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 131.0])
_C_REF = np.array([13.6, 11.6, 10.0, 9.4, 9.3, 8.7, 9.2, 9.0, 8.0])
_C_LO = np.array([9.0, 10.0, 8.8, 7.8, 8.0, 7.4, 7.4, 7.2, 6.5])
BACK_BLEND = 1.0                     # units over which a crease takes the band's strength
BACK_BEND = 2.5                      # units over which it turns level (its tilt / waves ease out: a short bend made hooks, 11-13)
def c_ref(a): return np.interp(a, _ARC, _C_REF)
def c_lo(a): return np.interp(a, _ARC, _C_LO)

# (key, label, lo, hi, step, default, decimals, tip) - the Skin Studio builds its sliders from this list
CONTROLS = (
    ("c_density", "Density", 0.2, 40.0, 0.2, 3.0, 1, "Creases per 10 units along the lekku (a female lekku is 40 to 120 units long)"),
    ("c_irregular", "Irregular", 0.0, 1.0, 0.05, 0.6, 2, "0 = evenly spaced, 1 = in random clusters with smooth stretches between"),
    ("c_width", "Width", 0.03, 0.8, 0.01, 0.12, 2, "Width of a crease (units)"),
    ("c_depth", "Depth", 0.05, 1.0, 0.05, 0.7, 2, "How dark / deep a crease is"),
    ("c_wrap", "Wrap round", 3.0, 100.0, 1.0, 40.0, 0, "How far round the lekku a crease reaches (% of the way round). 100 = full rings"),
    ("c_soft", "End softness", 0.0, 1.0, 0.05, 0.6, 2, "How gently a crease fades out at its ends: 0 = breaks off, 1 = tapers along its whole length"),
    ("c_rot", "Rotation", -180.0, 180.0, 5.0, 0.0, 0, "Where round the lekku the creases sit (degrees): 0 = the outer side, 90 / -90 = the flanks, 180 = the back (against the body). Mirrored on the left lekku"),
    ("c_rot_spread", "Rotation spread", 0.0, 180.0, 5.0, 60.0, 0, "How far each crease may sit from that rotation (degrees, random per crease)"),
    ("c_tilt", "Tilt", -45.0, 45.0, 1.0, 0.0, 0, "Slant of the creases (degrees)"),
    ("c_tilt_spread", "Tilt spread", 0.0, 30.0, 1.0, 6.0, 0, "Random slant per crease (degrees)"),
    ("c_wave", "Waviness", 0.0, 0.6, 0.01, 0.06, 2, "How much a crease wanders up and down (units)"),
    ("c_vary", "Variation", 0.0, 1.0, 0.05, 0.6, 2, "How much the creases differ in depth, width and length"),
    ("c_relief", "Relief", 0.0, 2.0, 0.05, 1.0, 2, "Strength of the creases in the in-game shading (the relief normal map; 'Relief' in the export settings)"),
)
DEFAULTS = {k: d for k, _l, _lo, _hi, _s, d, _dc, _t in CONTROLS}

# looks (the Studio's 'Crease look' list and the starter markings). From the reference pictures: most lekku are smooth, with a few soft creases that wrap
# part of the way round where the lekku bends; old / thick lekku have many fine, broken wrinkles.
LOOKS = {
    "Subtle": dict(c_density=2.0, c_irregular=0.75, c_width=0.14, c_depth=0.55, c_wrap=35.0, c_soft=0.75, c_rot_spread=80.0, c_tilt_spread=8.0, c_wave=0.08, c_vary=0.7),
    "Folds": dict(c_density=1.6, c_irregular=0.5, c_width=0.3, c_depth=0.8, c_wrap=60.0, c_soft=0.6, c_rot_spread=50.0, c_tilt_spread=5.0, c_wave=0.12, c_vary=0.5),
    "Fine wrinkles": dict(c_density=14.0, c_irregular=0.6, c_width=0.07, c_depth=0.5, c_wrap=22.0, c_soft=0.55, c_rot_spread=120.0, c_tilt_spread=12.0, c_wave=0.05, c_vary=0.8),
    "Full rings": dict(c_density=3.0, c_irregular=0.3, c_width=0.12, c_depth=0.6, c_wrap=100.0, c_soft=0.3, c_rot_spread=0.0, c_tilt_spread=3.0, c_wave=0.1, c_vary=0.5),
    "Inner side": dict(c_density=4.0, c_irregular=0.6, c_width=0.1, c_depth=0.6, c_wrap=30.0, c_soft=0.6, c_rot=180.0, c_rot_spread=30.0, c_tilt_spread=6.0, c_wave=0.06, c_vary=0.6),
}


def params(r=None):
    """the crease controls of a region (or of a look name / dict), missing ones at their defaults"""
    p = dict(DEFAULTS)
    if isinstance(r, str): r = LOOKS[r]
    for k in DEFAULTS:
        if r and k in r: p[k] = float(r[k])
    return p


def _smooth(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t)


_CACHE = {}
def field(p=None, W=LM.TEX_W, H=LM.TEX_H, seed=1, mirror=True):
    """the creases over the lekku rows of the markings picture -> (alpha, height): alpha (H, W) 0..1 = how dark the lines are, height (H, W) in game units
    (<= 0 in the creases, a faint ridge beside them) for the relief normal map. mirror: both lekku get the same creases (the layout mirrors the left one, so
    they are mirror images on the body); else each its own."""
    p = params(p); key = (tuple(round(p[k], 4) for k in sorted(p)), W, H, int(seed), bool(mirror))
    if key in _CACHE: return _CACHE[key]
    D = LM.K * W / LM.TEX_W                                                   # texels per unit (the layout is isotropic)
    alpha = np.zeros((H, W), np.float32); height = np.zeros((H, W), np.float32)
    top = LM.LEKKU_TOP * H / LM.TEX_H; hw = W // 2
    rows = np.arange(H, dtype=np.float32)
    u = (np.arange(hw, dtype=np.float32) + 0.5 - hw / 2) / D                # units round from the middle of the outer side (both halves)
    mean_gap = 10.0 / max(p["c_density"], 0.05); g = p["c_irregular"]; shape = 1.0 / max(g * g, 0.02)
    vary = p["c_vary"]; s_min = LINE_MIN / 2.5 / D
    for half, x0 in ((0, 0), (1, hw)):
        rng = np.random.default_rng(int(seed) * 1009 + (0 if mirror else half))
        a = ROOT_FADE[0] + rng.uniform(0, 1) * mean_gap                       # the first crease
        while True:
            y = top + (a - LU.A_START) * D
            if y >= H: break
            fa = _smooth((a - ROOT_FADE[0]) / (ROOT_FADE[1] - ROOT_FADE[0]))
            k = p["c_depth"] * rng.uniform(1.0 - vary, 1.0) * fa
            s = max(p["c_width"] / 4.0 * rng.uniform(1.0 - 0.5 * vary, 1.0 + 0.5 * vary), s_min)     # gaussian sigma (units): the visible width is ~4 sigma
            asym = rng.uniform(0.7, 1.3)
            C = float(c_ref(a)); z = float(c_lo(a)) / 2.0 - 0.4
            w = float(np.clip(p["c_wrap"] / 100.0 * (1.0 + vary * rng.uniform(-0.6, 0.15)), 0.02, 1.0)) if p["c_wrap"] < 99.5 else 1.0
            f = max(0.15, p["c_soft"] * w * C / 2.0)                          # fade length at each end (units)
            L0 = w * (C / 2.0 + f / 2.0)                                      # (w = 1: full strength all the way round)
            uc = (p["c_rot"] + p["c_rot_spread"] * rng.uniform(-1.0, 1.0)) / 360.0 * C
            tilt = np.radians(np.clip(p["c_tilt"] + p["c_tilt_spread"] * rng.normal() * 0.7, -60.0, 60.0))
            wa = [(p["c_wave"] * rng.uniform(0.3, 1.0) / kk, rng.uniform(0, 2 * np.pi)) for kk in (1, 2, 3)]
            def env(d): return _smooth((L0 + f / 2.0 - np.abs(d)) / f)
            def off(d):
                o = np.tan(tilt) * C / (2 * np.pi) * np.sin(2 * np.pi * d / C)   # a tilted plane through the tube (a slanted line on a partial crease)
                for kk, (am, ph) in enumerate(wa, 1): o = o + am * np.sin(2 * np.pi * kk * d / C + ph)
                return o
            d = np.mod(u - uc + C / 2.0, C) - C / 2.0; db = np.mod(C / 2.0 - uc + C / 2.0, C) - C / 2.0      # db: the back point
            b = _smooth((np.abs(u) - (z - BACK_BLEND)) / BACK_BLEND)            # 0 in front, 1 in the back band (seam-safe: level, one strength)
            bo = _smooth((np.abs(u) - (z - BACK_BEND)) / BACK_BEND)
            e = env(d) * (1 - b) + env(db) * b; o = (off(d) * (1 - bo) + off(db) * bo) * D
            if k > 1e-4 and e.max() > 1e-3:
                ext = float(np.abs(o).max()) + 5.0 * s * D * max(asym, 1.0) + 2
                lo, hi = int(max(y - ext, 0)), int(min(y + ext + 1, H))
                if hi > lo:
                    yy = (rows[lo:hi, None] - (y + o[None, :])) / D             # units from the crease's middle line
                    sg = np.where(yy < 0, s, s * asym)
                    line = np.exp(-0.5 * (yy / sg) ** 2)
                    ak = (k * e)[None, :] * line
                    blk = alpha[lo:hi, x0:x0 + hw]; blk[:] = 1.0 - (1.0 - blk) * (1.0 - ak)
                    prof = line - 0.25 * np.exp(-0.5 * (yy / (2.6 * sg)) ** 2)
                    height[lo:hi, x0:x0 + hw] -= (k * RELIEF_SLOPE * s * e)[None, :] * prof
            gap = mean_gap * rng.gamma(shape) / shape
            a += max(gap, 4.0 * s + 0.05)
    if len(_CACHE) > 8: _CACHE.clear()
    _CACHE[key] = (alpha, height); return alpha, height


def pattern(p=None, W=LM.TEX_W, H=LM.TEX_H, seed=1, mirror=True):
    """a crease marking's coverage 0..255 (H, W)"""
    return (field(p, W, H, seed, mirror)[0] * 255.0).astype(np.float32)


def add_relief(rgba, height, strength=1.0):
    """a layer normal map (RGBA uint8 (H, W, 4), markings layout, alpha = specular mask) with the creases' height field (game units, same layout, any size:
    resized) added on top (whiteout blend) -> RGBA uint8"""
    H, W = rgba.shape[:2]; h = np.asarray(height, np.float32)
    if h.shape != (H, W):
        from PIL import Image
        h = np.asarray(Image.fromarray(h).resize((W, H), Image.BILINEAR), np.float32)
    h = h * float(strength); px = LM.K * W / LM.TEX_W
    out = np.array(rgba, np.uint8, copy=True)
    live = np.flatnonzero(h.any(axis=1))                                         # rows with relief: the rest keep the layer normal as it is (11-24: a 4x
    if not len(live): return out                                                 # preview took 6 s on the whole picture; the creases cover a part of it)
    lo, hi = max(int(live[0]) - 1, 0), min(int(live[-1]) + 2, H); CH = 512
    for y0 in range(lo, hi, CH):                                                  # in row chunks with one row of halo: np.gradient's central differences
        y1 = min(y0 + CH, hi); a, b = max(y0 - 1, 0), min(y1 + 1, H)             # match the whole picture's (its own edge rows stay one-sided)
        hc = h[a:b]
        if not hc.any(): continue
        n2 = LD.to_normals(hc, px)[y0 - a:y1 - a]
        n1 = rgba[y0:y1, :, :3].astype(np.float32) / 127.5 - 1.0
        n = np.dstack([n1[..., 0] + n2[..., 0], n1[..., 1] + n2[..., 1], n1[..., 2] * n2[..., 2]]); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
        out[y0:y1, :, :3] = np.clip((n + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    return out
