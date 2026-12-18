"""
studio_markings - the Skin Studio's lekku MARKINGS maker (2026-11-12): masks in the markings layout (lekku_markings: 1024 x 4096, true size, K texels per
game unit, left half = the character's LEFT lekku, the scalp cap band on top), made from simple REGIONS anyone can set up on the 3D lekku, a brush, and/or a
picture painted elsewhere (the converter). Export writes the three brightness versions a marking pack needs (mid grey 128, _Dark 51, _Light 204).

  regions   'lekku': a band along the lekku (from / to in posed arc units; clicked on the 3D lekku), all the way round or only the outer side, the inner side or a
            stripe; 'scalp': the scalp cap from the lekku roots up. Each: left / right / both lekku, a fill (solid, speckles, rings, lines), soft or wavy edges,
            strength, add or cut. The halves of the picture are mirror images on the body (the layout mirrors the left lekku), so 'both' gives symmetric markings.
  brush     paint / erase on the 3D lekku (full-size texels).
  picture   any PNG / DDS (alpha, or brightness when it has no alpha): the converter from other painting programs.

No Qt here (studio_markings_ui is the window); the command line converts a picture:
  python studio_markings.py convert <picture.png|.dds> --out <mod folder> --pack <pack name> [--name <marking name>] [--brightness] [--invert] [--half]
"""
import json, os, subprocess, sys, tempfile, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FACE = os.path.join(os.path.dirname(HERE), "twilek_face_tool")
for _p in (HERE, FACE):
    if _p not in sys.path: sys.path.insert(0, _p)
import lekku_markings as LM
try:
    import studio_core as _C
    LM.CACHE_DIR = os.path.join(_C.WORK, "markings_cache")                        # each style is laid out once (a physics style + its twin take a minute)
except Exception: pass
import lekku_uv as LU
import lekku_creases as LCR

TEX_W, TEX_H, K = LM.TEX_W, LM.TEX_H, LM.K
LAYER_SCALE = 4                                          # the brush / eraser / picture layers are kept at 4x (4096 x 16384, 116 texels per unit: the quadruple export size)
LAYER_W, LAYER_H = TEX_W * LAYER_SCALE, TEX_H * LAYER_SCALE   # at 1x a hard brush edge was a blurred texel stretched 4x in the export (user, 11-23)
TOP = LM.LEKKU_TOP                                   # first row of the lekku area (arc A_START)
CAP_TOP, CAP_BOTTOM = 4.0, 4.0 + LM.CAP_ROWS          # the scalp cap band (rows); the lekku roots meet its lower edge
A_START, A_END, A_CUT = LU.A_START, LU.A_END, LM.A_CUT
HALF_U = TEX_W / 4 / K                               # half of one lekku half, in units (~17.7)
LEVELS = {"": 128, "_Dark": 51, "_Light": 204}       # the colour channels of a marking and its brightness versions (the in-game script picks one per colour)
RELIEF = {"female": "_Normal", "male": "_NormalMale"}  # a marking's relief normal maps (crease regions): the in-game script puts them on the layer showing it
PACKS = os.path.join("textures", "Actors", "Character", "Overlays", "Twilek Lekku")
DESIGN_VERSION = 1

AROUND = ("full", "outer", "inner", "stripe")
FILLS = ("solid", "speckles", "rings", "lines", "creases")
SIDES = ("both", "left", "right")


def new_region(kind="lekku", **kw):
    r = dict(kind=kind, name="", op="add", side="both", a0=A_START, a1=40.0, to_tip=False, around="full", width=6.0, offset=0.0, reach=4.0,
             fill="solid", density=0.5, dot=0.35, period=4.0, duty=0.5, mirror=True, feather=0.4, wave_amp=0.0, wave_len=6.0, strength=1.0, seed=1,
             c_look="Subtle", **LCR.params("Subtle"))                       # the crease controls (lekku_creases.CONTROLS), used by the 'creases' fill
    if kind == "scalp": r.update(feather=1.0)
    r.update(kw); return r


BRUSH = "brush"                                      # the hand painting's place in the region list (11-24): regions after it are drawn over it


def brush_region(on=True):
    """the hand painting (pencil, line, arc, fill) as an entry of the region list: where it sits decides which regions it covers / cuts and which cover it"""
    return dict(kind=BRUSH, name="Hand painting", on=on)


def with_brush(regions):
    """the region list with exactly one hand painting entry (designs before 11-24 had none: it went on top of everything, so it is added last)"""
    out = []; seen = False
    for r in regions:
        if r.get("kind") == BRUSH:
            if not seen: out.append(r); seen = True
        else: out.append(r)
    return out if seen else out + [brush_region()]


def describe(r):
    """a short line for the region list"""
    if r.get("kind") == BRUSH: return "Hand painting (pencil, line, arc, fill)"
    side = {"both": "both", "left": "left", "right": "right"}[r["side"]]; cut = "CUT  " if r["op"] == "cut" else ""
    if r["kind"] == "scalp": what = "scalp, %.1f units up" % r["reach"]
    else:
        to = "the tip" if r["to_tip"] else "%.1f" % r["a1"]
        what = "lekku %.1f to %s, %s" % (r["a0"], to, {"full": "all round", "outer": "outer side", "inner": "inner side", "stripe": "stripe"}[r["around"]])
    fill = "" if r["fill"] == "solid" else ", " + r["fill"]
    return "%s%s%s (%s)%s" % (cut, (r["name"] + ": ") if r.get("name") else "", what, side, fill)


# ----------------------------------------------------------------------------------------------------------------------------- the mask
def _ramp(d, f):
    """0 outside, 1 inside (d = signed distance to the edge, units, > 0 inside), a smooth edge f units wide"""
    if f <= 1e-6: return (d >= 0).astype(np.float32)
    t = np.clip(d / f + 0.5, 0.0, 1.0); return (t * t * (3 - 2 * t)).astype(np.float32)


def _grid(W, H):
    """pixel centres of a W x H mask in FULL-SIZE texel coordinates"""
    return (np.arange(W, dtype=np.float32) + 0.5) * (TEX_W / W), (np.arange(H, dtype=np.float32) + 0.5) * (TEX_H / H)


_DOTS = {}
JUNCTION_GUARD = (0.6, 1.2)            # units above the scalp band's lower edge / below the lekku rows' top that no speckle may reach into (11-15)


def _dots(W, H, density, dot, seed, feather):
    """a field of round speckles over a W x H picture of ONE half (TEX_W / 2 wide): density per square unit, radius 'dot' units (+-40 %), soft edge.
    No speckle crosses the scalp / lekku junction (JUNCTION_GUARD): the junction is a jagged line of whole triangles that lies a little differently on
    every style, and a speckle there came out cut in half (user, 11-15)"""
    key = (W, H, round(density, 3), round(dot, 3), seed, round(feather, 2))
    if key in _DOTS: return _DOTS[key]
    sx, sy = W / TEX_W * K * 2, H / TEX_H * K                 # field pixels per unit (the field is one half: W pixels for TEX_W / 2 texels)
    area = (TEX_W / 2 / K) * (TEX_H / K); n = int(min(60000, max(0, density) * area)); rng = np.random.default_rng(seed)
    S = 4 if max(W, H) <= 2048 else 2                            # supersampled for round small dots
    img = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(img)
    xs = rng.uniform(0, W, n); ys = rng.uniform(0, H, n); rs = dot * rng.uniform(0.6, 1.4, n); vs = rng.uniform(0.65, 1.0, n)
    fy = ys * TEX_H / H; rk = rs * K                              # full-size rows
    ok = (fy + rk < CAP_BOTTOM - JUNCTION_GUARD[0] * K) | (fy - rk > TOP + JUNCTION_GUARD[1] * K)
    xs, ys, rs, vs = xs[ok], ys[ok], rs[ok], vs[ok]
    for x, y, r, v in zip(xs, ys, rs, vs):
        rx, ry = max(0.5, r * sx) * S, max(0.5, r * sy) * S
        d.ellipse((x * S - rx, y * S - ry, x * S + rx, y * S + ry), fill=int(255 * v))
    img = img.resize((W, H), Image.LANCZOS)
    if feather > 0.05: img = img.filter(ImageFilter.GaussianBlur(min(3.0, feather * 0.5 * sy)))
    a = np.asarray(img, np.float32) / 255.0
    if len(_DOTS) > 12: _DOTS.clear()
    _DOTS[key] = a; return a


def _stripes(t, period, duty, f):
    """bands of 'duty' x period every 'period' units along t (units), soft edges f"""
    period = max(0.2, period); duty = min(max(duty, 0.02), 0.98); ph = np.mod(t, period) / period
    inside = ph < duty
    d = np.where(inside, np.minimum(ph, duty - ph), -np.minimum(ph - duty, 1.0 - ph)) * period
    return _ramp(d, f)


def _halves(side): return {"both": (-1, 1), "left": (-1,), "right": (1,)}[side]


def render_region(r, W=TEX_W, H=TEX_H, height=False):
    """one region -> float mask H x W in [0, 1]. height=True: the region's crease RELIEF instead (game units, <= 0; zero for other fills)"""
    xs, ys = _grid(W, H); out = np.zeros((H, W), np.float32); f = max(0.0, r["feather"]); amp, wl = r["wave_amp"], max(0.5, r["wave_len"])
    if height and r["fill"] != "creases": return out
    keep = np.minimum if height else np.maximum
    hw = W // 2
    if r["kind"] == "lekku":
        rows = ys >= TOP - K * 1.0                                       # the lekku area (+ a unit of the empty junction rows: the strip's top edge stays covered)
        if not rows.any(): return out
        y0 = int(np.argmax(rows)); arc = A_START + (ys[y0:] - TOP) / K   # (H',)
        for s in _halves(r["side"]):
            x0 = 0 if s < 0 else hw; cx = TEX_W * (0.25 if s < 0 else 0.75)
            u = (xs[x0:x0 + hw] - cx) / K                                # (W/2,) units around, 0 = the outer middle; the halves are mirror images on the body
            wa = amp * np.sin(2 * np.pi * u / wl)[None, :] if amp else 0.0       # wavy band ends
            ws = amp * np.sin(2 * np.pi * arc / wl)[:, None] if amp else 0.0     # wavy side edges
            a2 = (A_END + 50.0) if r["to_tip"] else r["a1"]
            lo, hi = min(r["a0"], a2), max(r["a0"], a2)
            root = lo <= A_START + 0.25                                  # starts at the root: no fade-in there (the jagged junction would show it, 11-15)
            m = (np.ones_like(arc)[:, None] if root else _ramp(arc[:, None] - (lo + wa), f)) * (1.0 if r["to_tip"] else _ramp((hi + wa) - arc[:, None], f))
            uu = u[None, :] + ws; w2 = max(0.05, r["width"]) / 2
            if r["around"] == "outer": m = m * _ramp(w2 - np.abs(uu), f)
            elif r["around"] == "inner": m = m * _ramp(np.abs(uu) - w2, f)
            elif r["around"] == "stripe": m = m * _ramp(w2 - np.abs(uu - r["offset"]), f)
            m = m * _fill(r, W, H, s, arc[:, None] - lo, u[None, :], y0, height=height)
            out[y0:, x0:x0 + hw] = keep(out[y0:, x0:x0 + hw], m)
            if root and r["around"] == "full" and r.get("reach", 0) > 0:  # ... and carries on up the scalp by 'reach', fading out there (the same on every style)
                srow = ys <= CAP_BOTTOM + K * 0.5; y1 = int(srow.sum()); d = (CAP_BOTTOM - ys[:y1]) / K
                us = (xs[x0:x0 + hw] - TEX_W / 2) / K; was = amp * np.sin(2 * np.pi * us / wl)[None, :] if amp else 0.0
                ms = _ramp((r["reach"] + was) - d[:, None], max(f, 0.8))
                if r["side"] != "both": ms = ms * _ramp(s * us[None, :], 0.6)
                ms = ms * _fill(r, W, H, s, -d[:, None], np.abs(us)[None, :], 0, y1, height=height)
                out[:y1, x0:x0 + hw] = keep(out[:y1, x0:x0 + hw], ms)
    else:                                                                # the scalp cap: from the band's lower edge (the lekku roots) up 'reach' units
        rows = ys <= CAP_BOTTOM + K * 0.5; y1 = int(rows.sum()); d = (CAP_BOTTOM - ys[:y1]) / K
        for s in _halves(r["side"]):
            x0 = 0 if s < 0 else hw; u = (xs[x0:x0 + hw] - TEX_W / 2) / K        # units from the middle of the head (< 0 = the left side)
            wa = amp * np.sin(2 * np.pi * u / wl)[None, :] if amp else 0.0
            m = _ramp((r["reach"] + wa) - d[:, None], f)
            if r["side"] != "both": m = m * _ramp(s * u[None, :], min(f, 0.6))                    # a soft split in the middle
            m = m * _fill(r, W, H, s, d[:, None], np.abs(u)[None, :], 0, y1, height=height)
            out[:y1, x0:x0 + hw] = keep(out[:y1, x0:x0 + hw], m)
    return out * float(r["strength"]) * (float(r.get("c_relief", 1.0)) if height else 1.0)


def _fill(r, W, H, s, t_along, t_around, y0=0, y1=None, height=False):
    """the fill pattern of a region in its rows (t_along: units along, t_around: units around); height: the creases' relief (game units) instead"""
    fl = r["fill"]; f = min(max(0.0, r["feather"]), 0.6)
    if fl == "rings": return _stripes(t_along, r["period"], r["duty"], f)
    if fl == "lines": return _stripes(t_around + r["period"] * r["duty"] / 2, r["period"], r["duty"], f)
    if fl == "speckles":
        seed = int(r["seed"]) + (0 if r["mirror"] or s < 0 else 7919)
        dots = _dots(W // 2, H, r["density"], r["dot"], seed, min(r["feather"], 0.3))   # the region's soft edge is for its border: the speckles stay crisp
        return dots[y0:y1] if y1 is not None else dots[y0:]
    if fl == "creases":                                                         # the lekku's wrinkles (lekku_creases, the region's crease controls)
        alpha, hgt = LCR.field(r, W, H, seed=int(r["seed"]), mirror=bool(r["mirror"])); pat = hgt if height else alpha; x0 = 0 if s < 0 else W // 2
        return pat[y0:y1, x0:x0 + W // 2] if y1 is not None else pat[y0:, x0:x0 + W // 2]
    return 1.0


def compose(regions, W=TEX_W, H=TEX_H, picture=None, paint=None, erase=None):
    """the marking: the picture (converted), then the regions in order (add = the stronger wins, cut = removes) with the hand painting at its place in the
    list (on top when the list has no entry for it) -> float H x W in [0, 1]. picture / paint / erase: uint8 full-size layers or None (resized to W x H)"""
    base = compose_split(regions, W, H, picture)
    return np.clip(mix(base, None if paint is None else _fit(paint, W, H), None if erase is None else _fit(erase, W, H)), 0.0, 1.0)


def compose_split(regions, W=TEX_W, H=TEX_H, picture=None):
    """the marking without the hand painting, split at its place in the list (the window redraws only a stroke's box while painting):
    -> (below, K, B, on): below = the picture + the regions before it; the regions after it act as m -> max(m * K, B) (K, B None: none after it; a run of
    'add' = max and 'cut' = multiply folds into that form); on = the hand painting is shown"""
    below = np.zeros((H, W), np.float32) if picture is None else _fit(picture, W, H); K = B = None; on = True; after = False
    for r in regions:
        if r.get("kind") == BRUSH: after = True; on = bool(r.get("on", True)); continue
        if not r.get("on", True): continue
        v = render_region(r, W, H)
        if not after: below = np.maximum(below, v) if r["op"] == "add" else below * (1.0 - v); continue
        if K is None: K = np.ones((H, W), np.float32); B = np.zeros((H, W), np.float32)
        if r["op"] == "add": B = np.maximum(B, v)
        else: K *= (1.0 - v); B *= (1.0 - v)
    return np.clip(below, 0.0, 1.0), K, B, on


def mix(base, paint=None, erase=None, box=None):
    """compose_split's parts + the hand painting (float [0, 1] layers at the same size, or None) -> the marking; box = (x0, y0, x1, y1): that part only"""
    below, K, B, on = base; sl = np.s_[:, :] if box is None else np.s_[box[1]:box[3], box[0]:box[2]]
    m = below[sl]
    if on and paint is not None: m = np.maximum(m, paint[sl])
    if on and erase is not None: m = m * (1.0 - erase[sl])
    if K is not None: m = np.maximum(m * K[sl], B[sl])
    return m


def compose_height(regions, W=TEX_W, H=TEX_H, erase=None):
    """the marking's crease RELIEF (game units, <= 0): its crease regions, less what later cut regions and the eraser remove. None = no crease region"""
    on = [r for r in regions if r.get("on", True)]
    if not any(r.get("fill") == "creases" and r.get("op") == "add" for r in on): return None
    h = np.zeros((H, W), np.float32); placed = any(r.get("kind") == BRUSH for r in regions)
    for r in on:
        if r.get("kind") == BRUSH:                                                       # the hand painting's negative strokes cut the relief below it
            if erase is not None: h = h * (1.0 - _fit(erase, W, H))
            continue
        if r["op"] == "add":
            if r["fill"] == "creases": h = np.minimum(h, render_region(r, W, H, height=True))
        else: h = h * (1.0 - render_region(r, W, H))
    if erase is not None and not placed: h = h * (1.0 - _fit(erase, W, H))
    return h


def _fit(layer, W, H, box=None):
    """a layer at W x H in [0, 1] (box averaging for whole-number reductions). box = (x0, y0, x1, y1) of the result: only that part"""
    a = np.asarray(layer)
    fy, fx = a.shape[0] // H, a.shape[1] // W
    if fy * H == a.shape[0] and fx * W == a.shape[1]:
        x0, y0, x1, y1 = box or (0, 0, W, H); a = a[y0 * fy:y1 * fy, x0 * fx:x1 * fx]
        if fy == fx == 1: return a.astype(np.float32) / 255.0
        return a.reshape(y1 - y0, fy, x1 - x0, fx).mean((1, 3), dtype=np.float32) / 255.0
    r = np.asarray(Image.fromarray(a).resize((W, H), Image.BILINEAR), np.float32) / 255.0
    return r if box is None else r[box[1]:box[3], box[0]:box[2]]


def stamp_box(shape, uv, radius_px, uv0=None):
    """the box (x0, y0, x1, y1) a stamp / unstamp changes on a layer of that shape, or None"""
    H, W = shape; cx, cy = uv[0] * W, uv[1] * H; r = max(1.0, radius_px)
    ax, ay = (uv0[0] * W, uv0[1] * H) if uv0 is not None else (cx, cy)
    x0, x1 = int(max(0, min(ax, cx) - r - 1)), int(min(W, max(ax, cx) + r + 2)); y0, y1 = int(max(0, min(ay, cy) - r - 1)), int(min(H, max(ay, cy) + r + 2))
    return None if x0 >= x1 or y0 >= y1 else (x0, y0, x1, y1)


def unstamp(layers, uv, radius_px, hardness=0.6, uv0=None):
    """the eraser (11-24): takes a dab / capsule OUT of every layer given (the hand painting and its negative strokes) -> the changed box or None"""
    layers = [l for l in layers if l is not None]
    return stamp(layers[0], uv, radius_px, hardness, 255, uv0=uv0, out_of=layers) if layers else None


def stamp(layer, uv, radius_px, hardness=0.6, value=255, other=None, uv0=None, out_of=None):
    """a round brush dab on a uint8 layer at uv (0..1, v = rows from the top); radius in the layer's texels. uv0: the stroke's previous point - the dab is then
    the whole capsule from uv0 to uv (straight, even edges; a chain of round dabs left a scalloped edge, 11-23). other: a layer the dab is taken OUT of
    (painting removes earlier erasing there and the other way round). out_of: layers the dab is only taken out of (the eraser; `layer` gives the size).
    -> the changed box (x0, y0, x1, y1) or None"""
    H, W = layer.shape; cx, cy = uv[0] * W, uv[1] * H; r = max(1.0, radius_px)
    ax, ay = (uv0[0] * W, uv0[1] * H) if uv0 is not None else (cx, cy)
    box = stamp_box(layer.shape, uv, radius_px, uv0)
    if box is None: return None
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); px, py = xx + 0.5, yy + 0.5
    dx, dy = cx - ax, cy - ay; L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0) if L2 > 1e-9 else 0.0     # the nearest point of the segment
    d = np.sqrt((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) / r
    if hardness >= 0.999: a = np.clip((1.0 - d) * r + 0.5, 0.0, 1.0)                      # hard: a one-texel anti-aliased edge, no soft rim (11-23)
    else: h = min(max(hardness, 0.0), 0.99); a = np.clip((1.0 - d) / (1.0 - h), 0.0, 1.0); a = a * a * (3 - 2 * a)
    if cy >= CAP_BOTTOM * H / TEX_H + 2:                         # on a lekku a dab never crosses into the other lekku's half
        lo, hi = (0, W // 2) if cx < W / 2 else (W // 2, W); a = a * ((xx >= lo) & (xx < hi))
    dab = np.rint(a * value).astype(np.uint8)
    if out_of is not None:
        for l in out_of: l[y0:y1, x0:x1] = np.minimum(l[y0:y1, x0:x1], 255 - dab)
        return (x0, y0, x1, y1)
    layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], dab)
    if other is not None: other[y0:y1, x0:x1] = np.minimum(other[y0:y1, x0:x1], 255 - dab)
    return (x0, y0, x1, y1)


def outline(layer, path, mask=None):
    """a painting guide for other programs: the style's markings layout (its triangles light blue on white, the junction band pink) over the current
    marking (black) -> PNG 1024 x 4096. Paint on it in any colour but white / light blue / pink and import it as it is (picture_mask 'guide'), or paint
    white on black (or in alpha) on a picture of its own."""
    img = Image.new("RGB", (TEX_W, TEX_H), (255, 255, 255)); d = ImageDraw.Draw(img)
    P = layer["UV"] * np.array([TEX_W, TEX_H], np.float32)
    for t in layer["T"]: d.polygon([tuple(P[i]) for i in t], fill=(205, 218, 245))
    y = TOP + K * (A_CUT - A_START); d.rectangle((0, CAP_BOTTOM + 2, TEX_W, y), fill=(245, 200, 200))
    a = np.asarray(img).astype(np.float32)
    if mask is not None: m = _fit(mask, TEX_W, TEX_H) if np.asarray(mask).dtype == np.uint8 else np.asarray(mask, np.float32); a = a * (1.0 - m[..., None])
    Image.fromarray(a.astype(np.uint8)).save(path)


# ----------------------------------------------------------------------------------------------------------------------------- pictures (the converter)
def _texconv():
    import lekku_tex as LT
    return LT._texconv()


def _run(args):
    r = subprocess.run(args, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode: raise RuntimeError((r.stdout + r.stderr).strip()[-600:] or "texconv failed")


def read_rgba(path):
    """RGBA uint8 of a PNG / JPG / ... or a DDS (texconv)"""
    if path.lower().endswith(".dds"):
        tmp = tempfile.mkdtemp()
        try:
            _run([_texconv(), "-nologo", "-y", "-ft", "png", "-f", "R8G8B8A8_UNORM", "-o", tmp, path])
            return np.array(Image.open(os.path.join(tmp, os.path.splitext(os.path.basename(path))[0] + ".png")).convert("RGBA"))
        finally: shutil.rmtree(tmp, ignore_errors=True)
    return np.array(Image.open(path).convert("RGBA"))


GUIDE_COLOURS = ((255, 255, 255), (205, 218, 245), (245, 200, 200))   # the painting guide (outline): white, the layout's triangles, the junction band


def is_guide(rgb):
    """a picture painted over the painting guide: most of it is still the guide's white / light blue (11-24: a GIMP edit of the guide came back solid)"""
    a = np.asarray(rgb, np.int16)[::8, ::8, :3]
    near = lambda c: (np.abs(a - np.array(c, np.int16)).max(-1) <= 6).mean()
    return near(GUIDE_COLOURS[1]) > 0.05 and near(GUIDE_COLOURS[0]) + near(GUIDE_COLOURS[1]) > 0.5


def guide_mask(rgb):
    """the marking in a picture painted over the painting guide: the guide's own colours = nothing, those colours darkened = the marking the guide was
    saved with (black = full), anything else (paint in any colour but white / light blue / pink) = marking -> float H x W 0..255"""
    p = np.asarray(rgb, np.float32)[..., :3]; best = None
    for c in GUIDE_COLOURS:
        c = np.array(c, np.float32); s = np.clip((p @ c) / float(c @ c), 0.0, 1.0)                 # the guide colour scaled to the pixel (darkened = marking)
        r = np.linalg.norm(p - s[..., None] * c, axis=-1)                                          # what no darkening of it explains = paint on top
        m = np.maximum(1.0 - s, np.clip(r / 120.0, 0.0, 1.0))
        best = m if best is None else np.minimum(best, m)
    return best * 255.0


def picture_mask(path, use="auto", invert=False):
    """a picture -> (full-size uint8 mask, note). use: 'auto' (alpha when the picture has any transparency, painted over the painting guide when it is one,
    else brightness), 'alpha', 'brightness', 'guide'. Brightness: white = marking (invert for dark shapes on white). Pictures that are not 1 x 4 are
    stretched (noted)."""
    rgba = read_rgba(path); a = rgba[..., 3]; note = []
    if use == "alpha" or (use == "auto" and a.min() < 250): m = a.astype(np.float32); note.append("shape from the alpha channel")
    elif use == "guide" or (use == "auto" and is_guide(rgba)):
        m = guide_mask(rgba); note.append("painted over the painting guide: everything that is not the guide's white / light blue / pink is the marking")
    else:
        m = rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32); note.append("shape from the brightness (white = marking)")
    if invert: m = 255.0 - m; note.append("inverted")
    h, w = m.shape
    if abs(h / w - 4.0) > 0.02: note.append("the picture is %d x %d, not 1 x 4 (like 1024 x 4096): stretched to fit" % (w, h))
    if (w, h) != (LAYER_W, LAYER_H): m = np.asarray(Image.fromarray(np.clip(m, 0, 255).astype(np.uint8)).resize((LAYER_W, LAYER_H), Image.LANCZOS), np.float32)
    return np.clip(m, 0, 255).astype(np.uint8), "; ".join(note)


def safe_name(s):
    s = "".join(c for c in (s or "").strip() if c not in '<>:"/\\|?*').strip(" .")
    return s


def export(mask, out_root, pack, name, half=False, log=print, scale=None, relief=None):
    """the marking into <out_root>/textures/Actors/Character/Overlays/Twilek Lekku/<pack>/<name>.dds + _Dark/ + _Light/ (BC7, mipmaps).
    mask: float [0, 1] or uint8, any size, resized to 1024 x 4096 x scale (0.5 = half, 2 = double: 2048 x 8192, sharper, 4x the file; the layout's
    UVs fit any size). relief: {sex: RGBA uint8 normal map} -> <pack>/_Normal/ (female), _NormalMale/ (male), else any old ones are removed.
    -> the written paths"""
    pack, name = safe_name(pack), safe_name(name)
    if not pack or pack.startswith("_"): raise ValueError("Give the pack a name (it must not start with '_').")
    if not name: raise ValueError("Give the marking a name.")
    scale = scale or (0.5 if half else 1.0); W, H = int(TEX_W * scale), int(TEX_H * scale)
    m = np.asarray(mask)
    m = (np.clip(m, 0, 1) * 255.0 + 0.5).astype(np.uint8) if m.dtype != np.uint8 else m
    if m.shape != (H, W): m = np.asarray(Image.fromarray(m).resize((W, H), Image.LANCZOS))
    if m.max() == 0: raise ValueError("The marking is empty.")
    base = os.path.join(out_root, PACKS, pack); out = []; tmp = tempfile.mkdtemp()
    try:
        for sub, grey in LEVELS.items():
            d = os.path.join(base, sub) if sub else base; os.makedirs(d, exist_ok=True)
            png = os.path.join(tmp, name + ".png"); Image.fromarray(np.dstack([np.full((H, W, 3), grey, np.uint8), m]), "RGBA").save(png)
            _run([_texconv(), "-nologo", "-y", "-f", "BC7_UNORM", "-bc", "q", "-m", "0", "-o", d, png])
            out.append(os.path.join(d, name + ".dds")); log("  wrote " + out[-1])
        for sex, sub in RELIEF.items():
            d = os.path.join(base, sub); f = os.path.join(d, name + ".dds")
            if relief and relief.get(sex) is not None:
                os.makedirs(d, exist_ok=True); png = os.path.join(tmp, name + ".png"); Image.fromarray(np.asarray(relief[sex], np.uint8), "RGBA").save(png)
                _run([_texconv(), "-nologo", "-y", "-f", "BC7_UNORM", "-bc", "q", "-m", "0", "-o", d, png]); out.append(f); log("  wrote " + f)
            elif os.path.exists(f): os.remove(f); log("  removed the old relief map " + f)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    return out


def physics_styles(cfg, sex):
    """[(label, full path without .nif)] of the physics styles next to the static ones (Twilek/Physics, Twilek/Male/Physics)"""
    a = cfg["assets"]; d = os.path.join(os.path.dirname(a.get("female_shell_dir", "")), "Physics") if sex == "female" else os.path.join(a.get("male_shell_dir", ""), "Physics")
    if not os.path.isdir(d): return []
    out = []
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(".nif") or "_helm" in f.lower() or f.lower().startswith("helm"): continue
        out.append((f[:-4], os.path.join(d, f[:-4])))
    return out


def list_packs(out_root):
    d = os.path.join(out_root, PACKS)
    return sorted(p for p in os.listdir(d) if os.path.isdir(os.path.join(d, p)) and not p.startswith("_")) if os.path.isdir(d) else []


# ----------------------------------------------------------------------------------------------------------------------------- designs (save / open)
def save_design(path, regions, picture=None, paint=None, erase=None, extra=None):
    """<name>.json (regions, settings) + <name>.png beside it when anything is painted / imported (R = picture, G = brush, B = eraser)"""
    side = os.path.splitext(path)[0] + ".png"; layers = None
    if any(x is not None and np.any(x) for x in (picture, paint, erase)):
        z = np.zeros((LAYER_H, LAYER_W), np.uint8)
        Image.fromarray(np.dstack([z if x is None else _layer_size(x) for x in (picture, paint, erase)]), "RGB").save(side, compress_level=3); layers = os.path.basename(side)
    elif os.path.exists(side): os.remove(side)
    json.dump(dict(version=DESIGN_VERSION, regions=regions, layers=layers, **(extra or {})), open(path, "w", encoding="utf8"), indent=1)


def load_design(path):
    """-> (regions, picture, paint, erase, extra)"""
    d = json.load(open(path, encoding="utf8")); regions = with_brush([dict(r) if r.get("kind") == BRUSH else new_region(**r) for r in d.get("regions", [])])
    picture = paint = erase = None
    if d.get("layers"):
        p = os.path.join(os.path.dirname(path), d["layers"])
        if os.path.exists(p):
            a = np.array(Image.open(p).convert("RGB"))                                       # designs saved before 11-23 are 1024 x 4096: scaled up to the layer size
            picture, paint, erase = (_layer_size(a[..., i]) if a[..., i].any() else None for i in range(3))
    extra = {k: v for k, v in d.items() if k not in ("version", "regions", "layers")}
    return regions, picture, paint, erase, extra


def _layer_size(a):
    """a uint8 layer at LAYER_W x LAYER_H"""
    a = np.asarray(a, np.uint8)
    return a.copy() if a.shape == (LAYER_H, LAYER_W) else np.array(Image.fromarray(a).resize((LAYER_W, LAYER_H), Image.BICUBIC), np.uint8)   # writable: the brush paints into it


# ----------------------------------------------------------------------------------------------------------------------------- the 3D layer mesh
def style_nif(cfg, sex, name):
    """the style NIF the Studio shows (the same file Session.shell_geometry reads); a full path (without .nif) is taken as it is (physics styles)"""
    if os.path.isabs(name): return name + ".nif"
    a = cfg["assets"]
    if sex == "female":
        f = os.path.join(a.get("female_shell_dir", ""), name + ".nif")
        return a["female_shell_nif"] if (name == "LynMeLekku" or not os.path.exists(f)) else f
    return os.path.join(a["male_shell_dir"], name + ".nif")


def installed_layer(setup, nif_path):
    """the game's own layer NIF of a style from the load order (meshes/Twilek/Markings/<the style's path under Twilek>), when it carries the current layout
    version: (verts, tris, uvs) in the NIF frame, or None. Reading it is instant; laying a style out takes up to a minute (user 11-13)."""
    if setup is None: return None
    p = nif_path.replace("\\", "/"); key = "/meshes/twilek/"; i = p.lower().find(key)
    if i < 0: return None
    rel = "meshes/Twilek/Markings/" + p[i + len(key):]
    try: hit = setup.find(rel)
    except Exception: hit = None
    if not hit: return None
    try:
        import twilek_face_tool as F
        NifFile, _ = F.load_pynifly(); n = NifFile(hit[1])
        if LM.installed_layout(n) != LM.LAYOUT_VERSION: return None
        sh = next((s for s in n.shapes if s.name == "LekkuMarking"), None)
        if sh is None: return None
        nrm = np.asarray(sh.normals, float) if sh.normals else None
        return np.asarray(sh.verts, float), np.asarray(sh.tris, int), np.asarray(sh.uvs, float), hit[0], nrm
    except Exception: return None


def layer_mesh(session, sex, name, lift=0.0, setup=None, log=None):
    """(lekku shell mesh for the view, markings layer mesh for the view) of a style: the layer is the lekku with the MARKINGS UVs (lekku_markings.marking_uv on
    the NIF's own vertices, exactly like the game files), in the Studio's head frame, lifted 'lift' units along the normals. The layer dict also has
    'scale' = head units per NIF unit (brush sizes in texels)."""
    import lekku_snap as LS, studio_core as C
    nif = style_nif(session.cfg, sex, name); sh = LM._lekku_shape(session.NifFile(nif))      # (physics styles name their lekku shape after the head part)
    raw = np.asarray(sh.verts, float); T = np.asarray(sh.tris, int); SUV = np.asarray(sh.uvs, float)
    if sex == "female": P = raw * C.SM.SK + C.SM.TR; N = np.asarray(sh.normals, float)          # the Studio's head frame (as Session.shell_geometry)
    else: P = LS.to_head(raw); N = np.asarray(sh.normals, float) @ LS.SKIN_R.T
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    shell = dict(P=P.astype(np.float32), N=N.astype(np.float32), UV=SUV.astype(np.float32), T=T.astype(np.uint32), TAN=np.asarray(C.tangents(P, T, SUV, N), np.float32))
    e_raw = np.linalg.norm(raw[T[:, 1]] - raw[T[:, 0]], axis=1); e_p = np.linalg.norm(P[T[:, 1]] - P[T[:, 0]], axis=1); ok = e_raw > 1e-6
    scale = float(np.median(e_p[ok] / e_raw[ok])) if ok.any() else 1.0
    inst = installed_layer(setup, nif)
    if inst is not None:                                                           # the game's own layer mesh: exactly what the game shows, at once
        Lv, LT, Luv, mod, Ln = inst
        if sex == "female": PL = Lv * C.SM.SK + C.SM.TR; NL = Ln
        else: PL = LS.to_head(Lv); NL = None if Ln is None else Ln @ LS.SKIN_R.T
        if NL is None: NL = LM.vertex_normals(PL, LT)                              # the NIF's own normals (= the lekku's, smooth): recomputed over the layer's
        NL = NL / np.maximum(np.linalg.norm(NL, axis=1, keepdims=True), 1e-9)     # triangles they were faceted where it is cut (physics: hundreds of pieces, 11-24)
        PL = PL + NL * (lift * 0.5)                                                # on the lekku's own vertices like the game (no lift, 11-23): the view's polygon offset draws it on top
        U, V = LM._vertex_tangents(PL, NL, LT, Luv); w = np.where((np.cross(NL, U) * V).sum(1) < 0, -1.0, 1.0)
        ch = np.where(Luv[:, 1] * TEX_H <= CAP_BOTTOM + 2, 0, np.where(Luv[:, 0] < 0.5, -1, 1))
        if log: log("layer mesh from %s (the installed markings)" % mod)
        return shell, dict(P=PL.astype(np.float32), N=NL.astype(np.float32), UV=Luv.astype(np.float32), T=LT.astype(np.uint32), scale=scale, chart=ch,
                           TAN=np.hstack([U, w[:, None]]).astype(np.float32), source=mod)
    uv, pr, (src, T2) = LM.marking_uv_twin(raw, T, SUV, sex, LM.twin_candidates(nif, sex))   # as the game files: a physics style shares its static twin's layout
    try: hl = LM.head_lift(sh, sex, style_nif(session.cfg, sex, name)) if LM.OFFSET > 0 else None   # as the game files (no lift since 11-23)
    except Exception: hl = None
    per = np.full(len(src), lift) if hl is None else (np.asarray(hl, float)[src] / LM.OFFSET) * lift
    Pl = P[src] + N[src] * per[:, None]
    U, V = LM._vertex_tangents(Pl, N[src], T2, uv)                              # the frames the game gets (nifly's rule, incl. its fallback on flat-UV vertices)
    w = np.where((np.cross(N[src], U) * V).sum(1) < 0, -1.0, 1.0)
    layer = dict(P=Pl.astype(np.float32), N=N[src].astype(np.float32), UV=uv.astype(np.float32), T=T2.astype(np.uint32), scale=scale, chart=pr["chart"],
                 TAN=np.hstack([U, w[:, None]]).astype(np.float32))
    return shell, layer


_LAYER_N = {}
def _resize_rgba(a, size):
    """RGBA uint8 -> size, colour and alpha resized apart (11-25: PIL resizes RGBA premultiplied; with the layer normal's alpha of 8 that left ~5 colour
    levels, so a flat map came out tilted)"""
    a = np.asarray(a, np.uint8)
    if (a.shape[1], a.shape[0]) == tuple(size): return a
    return np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., :3]), "RGB").resize(size, Image.LANCZOS)),
                      np.asarray(Image.fromarray(np.ascontiguousarray(a[..., 3]), "L").resize(size, Image.LANCZOS))])


def layer_normal(cfg, sex, size=(TEX_W // 2, TEX_H // 2), setup=None):
    """the layers' normal map as the game has it: the installed one (textures/Twilek/Markings/<Sex>Layer_n.dds) or baked here (lekku_markings.bake_layer_normal
    from the reference style). RGB uint8 at size, or None"""
    n = layer_normal_rgba(cfg, sex, size, setup)
    return None if n is None else n[..., :3]


def layer_normal_rgba(cfg, sex, size=(TEX_W // 2, TEX_H // 2), setup=None):
    """layer_normal with its alpha (the specular mask): RGBA uint8 at size, or None"""
    n_path = cfg["assets"].get(sex + "_lekku_n") or ""; ref = os.path.basename(LM.BAKE_REF[sex].replace(chr(92), "/"))[:-4]
    key = (sex, n_path, size)
    if key not in _LAYER_N and setup is not None:
        try: hit = setup.find("textures/" + LM.LAYER_N[sex].replace(chr(92), "/")[len("textures/"):])
        except Exception: hit = None
        if hit:
            try: _LAYER_N[key] = _resize_rgba(read_rgba(hit[1]), size)
            except Exception: pass
    if key not in _LAYER_N:
        if getattr(LM, "FLAT_LAYER_N", False):                                                                   # as the release ships them (11-25): flat
            flat = np.empty((size[1], size[0], 4), np.uint8); flat[...] = (128, 128, 255, LM.LAYER_SPEC_MASK); _LAYER_N[key] = flat; return flat
        nif = style_nif(cfg, sex, ref)
        if not (os.path.exists(n_path) and os.path.exists(nif)): return None
        rgba = LM.bake_layer_normal(nif, read_rgba(n_path), sex, log=lambda s: None)
        _LAYER_N[key] = _resize_rgba(rgba, size)
    return _LAYER_N[key]


def brush_px(layer, tri, radius_units):
    """a brush radius (head units) in full-size texels at a triangle of the layer: sqrt(texel area / true area) of that triangle, so a dab is the same size on
    the head everywhere (the scalp and the strips have slightly different densities, 11-12)"""
    t = layer["T"][tri]; P = layer["P"][t].astype(float); q = layer["UV"][t].astype(float) * np.array([TEX_W, TEX_H])
    a3 = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
    a2 = 0.5 * abs((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
    dens = np.sqrt(a2 / a3) if a3 > 1e-9 and a2 > 1e-9 else K
    return float(radius_units * np.clip(dens, K * 0.3, K * 3.0))            # in 1024 x 4096 texels: x LAYER_SCALE for the brush layers


def uv_at(layer, tri, bary):
    """the markings UV of a hit on the layer mesh (triangle + barycentric u, v of ray_triangles)"""
    t = layer["T"][tri]; u, v = bary; UV = layer["UV"]
    return (1 - u - v) * UV[t[0]] + u * UV[t[1]] + v * UV[t[2]]


def where(uv):
    """what a markings UV is: ('scalp', units up from the roots, units from the middle) or ('lekku', side -1 / 1, posed arc, units around from the outer middle)"""
    x, y = uv[0] * TEX_W, uv[1] * TEX_H
    if y <= CAP_BOTTOM + K * 0.5: return ("scalp", (CAP_BOTTOM - y) / K, (x - TEX_W / 2) / K)
    s = -1 if x < TEX_W / 2 else 1; cx = TEX_W * (0.25 if s < 0 else 0.75)
    return ("lekku", s, A_START + (y - TOP) / K, (x - cx) / K)


# ----------------------------------------------------------------------------------------------------------------------------- command line
# ----------------------------------------------------------------------------------------------------------------------------- the paint tools (11-24)
_TOOL_CACHE = {}
import threading as _threading
_TOOL_LOCK = _threading.RLock()


def _tool_cache(layer, what, make):
    """per layer mesh (a style) and size: the tools' helper arrays, kept for the last two styles. Each entry holds the style's own triangle array and is
    used only for that very array (11-24: keyed by its id alone, a newly loaded style could take a freed style's id and get that style's maps - the
    brush, mirror and fill on the wrong texels; and the 13 helpers of one style overflowed the old limit of 12, so they were rebuilt again and again)"""
    T_ = layer["T"]; k = id(T_)
    with _TOOL_LOCK:                                                                             # (12-17: the brush's arrays are also made in a background thread)
        e = _TOOL_CACHE.get(k)
        if e is None or e[0] is not T_:
            while len(_TOOL_CACHE) >= 2: _TOOL_CACHE.pop(next(iter(_TOOL_CACHE)))
            e = _TOOL_CACHE[k] = (T_, {})
        elif next(reversed(_TOOL_CACHE)) != k: _TOOL_CACHE[k] = _TOOL_CACHE.pop(k)              # the most recent style last
        if what in e[1]: return e[1][what]
    v = make()                                                                                   # (outside the lock: both threads may make it once)
    with _TOOL_LOCK: return e[1].setdefault(what, v)


def layer_weld(layer):
    """per vertex of the layer mesh: one id for all copies with the same position AND the same UV (physics meshes come in hundreds of separate pieces whose
    borders are continuous in the picture; the layout's cuts keep their own ids) -> int array"""
    def make():
        key = np.c_[np.round(np.asarray(layer["P"], np.float64) * 1e4), np.round(np.asarray(layer["UV"], np.float64) * 1e6)].astype(np.int64)
        _, wid = np.unique(key, axis=0, return_inverse=True); return np.asarray(wid).ravel()
    return _tool_cache(layer, "weld", make)


def layer_tri_weld(layer):
    """per triangle: its three welded vertex ids (layer_weld). Two triangles sharing one of them meet without a cut in the picture"""
    return _tool_cache(layer, "triweld", lambda: layer_weld(layer)[np.asarray(layer["T"], np.int64)])


def layer_charts(layer):
    """per triangle of the layer mesh: the piece of the picture (UV chart) it lies in. The layout cuts the mesh at its seams (hidden side of each lekku, the
    scalp / lekku junction), so two hits in different pieces must never be joined by one brush stroke in the picture (the stray lines of 11-24)"""
    def make():
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        T = layer_tri_weld(layer); n = int(T.max()) + 1
        e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        return lab[T[:, 0]]
    return _tool_cache(layer, "charts", make)


def coverage(layer, W=LAYER_W, H=LAYER_H):
    """bool H x W: the texels the layer mesh uses (a fill never runs out into the empty parts of the picture)"""
    return _tool_cache(layer, ("cover", W, H), lambda: tri_map(layer, W, H) >= 0)


def seam_pairs(layer, W=LAYER_W, H=LAYER_H):
    """texels that are neighbours on the lekku but apart in the picture (both sides of every cut of the layout) -> (A, B) flat indices: a fill carries on
    across the hidden seam and the scalp / lekku junction"""
    def make():
        P = np.asarray(layer["P"], np.float64); UV = np.asarray(layer["UV"], np.float64) * [W, H]; T = np.asarray(layer["T"], np.int64)
        _, pid = np.unique(np.round(P * 1e4).astype(np.int64), axis=0, return_inverse=True); pid = np.asarray(pid).ravel()
        a = np.r_[T[:, 0], T[:, 1], T[:, 2]]; b = np.r_[T[:, 1], T[:, 2], T[:, 0]]; o = np.r_[T[:, 2], T[:, 0], T[:, 1]]
        sw = pid[a] > pid[b]; a, b = np.where(sw, b, a), np.where(sw, a, b)                        # both copies of an edge run the same way
        key = pid[a] * (int(pid.max()) + 1) + pid[b]; order = np.argsort(key, kind="stable"); key, a, b, o = key[order], a[order], b[order], o[order]
        same = key[1:] == key[:-1]; cut = same & ((a[1:] != a[:-1]) | (b[1:] != b[:-1]))          # the same edge on the lekku, other vertices = a seam
        i = np.flatnonzero(cut); j = i + 1
        if not len(i): return np.zeros(0, np.int64), np.zeros(0, np.int64)
        L = np.maximum(np.linalg.norm(UV[b[i]] - UV[a[i]], axis=1), np.linalg.norm(UV[b[j]] - UV[a[j]], axis=1))
        n = np.ceil(L).astype(np.int64) + 1; e = np.repeat(np.arange(len(i)), n); t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n - 1, n).clip(1)
        def side(ii):                                                                                 # points along the edge, 1.5 texels into its own triangle
            p = UV[a[ii]][e] + (UV[b[ii]] - UV[a[ii]])[e] * t[:, None]; c = (UV[a[ii]] + UV[b[ii]] + UV[o[ii]])[e] / 3.0
            d = c - p; p = p + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * 1.5
            x = np.clip(p[:, 0].astype(np.int64), 0, W - 1); y = np.clip(p[:, 1].astype(np.int64), 0, H - 1); return y * W + x
        return side(i), side(j)
    return _tool_cache(layer, ("seams", W, H), make)


def _paint_index(layer):
    """the 3D brush's lookup: triangle centres (KD tree), centres, reach (furthest corner)"""
    def make():
        from scipy.spatial import cKDTree
        P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64); Cn = P[T].mean(1)
        return cKDTree(Cn), Cn, np.linalg.norm(P[T] - Cn[:, None], axis=2).max(1)
    return _tool_cache(layer, "paint3d", make)


def tri_map(layer, W=LAYER_W, H=LAYER_H):
    """int32 H x W: the triangle each texel belongs to (-1 = none), drawn once per style and size. Every texel a triangle touches (its drawn edges too),
    then each texel whose CENTRE lies inside a triangle goes to that one: a sliver's drawn edge (a triangle one texel wide) took texels of the triangle
    beside it, and the sliver's own plane put them up to 0.4 units off - a stroke painted them where they did not show (11-24)"""
    def make():
        img = Image.new("I", (W, H), -1); d = ImageDraw.Draw(img); q = np.asarray(layer["UV"], np.float64) * [W, H]; T = np.asarray(layer["T"], np.int64)
        for k, t in enumerate(T): d.polygon([tuple(q[i]) for i in t], fill=k, outline=k)
        out = np.array(img, np.int32)
        for k, t in enumerate(T):
            A, B, C_ = q[t]; x0, y0 = int(np.floor(min(A[0], B[0], C_[0]) - 0.5)), int(np.floor(min(A[1], B[1], C_[1]) - 0.5))
            x1, y1 = int(np.ceil(max(A[0], B[0], C_[0]) - 0.5)), int(np.ceil(max(A[1], B[1], C_[1]) - 0.5))
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            if x1 < x0 or y1 < y0: continue
            v0, v1 = B - A, C_ - A; den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12: continue
            yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]; px, py = xx + 0.5 - A[0], yy + 0.5 - A[1]
            l1 = (px * v1[1] - v1[0] * py) / den; l2 = (v0[0] * py - px * v0[1]) / den; ins = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
            if ins.any(): out[yy[ins], xx[ins]] = k
        return out
    return _tool_cache(layer, ("trimap", W, H), make)


def _tri_affine(layer, W, H):
    """per triangle: picture corner a (n, 2), picture -> barycentric (n, 2, 2), 3D corner + edges (n, 3) x 3, picture texels per unit (n),
    3D -> picture (n, 2, 3) and its largest stretch (n)"""
    def make():
        P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64); Q = np.asarray(layer["UV"], np.float64) * [W, H]
        a = Q[T[:, 0]]; U = np.stack([Q[T[:, 1]] - a, Q[T[:, 2]] - a], -1)                        # (n, 2, 2): columns = picture edges
        det = U[:, 0, 0] * U[:, 1, 1] - U[:, 0, 1] * U[:, 1, 0]; ok = np.abs(det) > 1e-9; d = np.where(ok, det, 1.0)
        Ui = np.stack([np.stack([U[:, 1, 1], -U[:, 0, 1]], -1), np.stack([-U[:, 1, 0], U[:, 0, 0]], -1)], -2) / d[:, None, None]
        P0 = P[T[:, 0]]; E1 = P[T[:, 1]] - P0; E2 = P[T[:, 2]] - P0
        area3 = 0.5 * np.linalg.norm(np.cross(E1, E2), axis=1); dens = np.sqrt(0.5 * np.abs(det) / np.maximum(area3, 1e-12))
        E = np.stack([E1, E2], -1); Ei = np.linalg.pinv(E)                                       # (n, 2, 3): 3D -> barycentric (in the plane)
        M = U @ Ei; stretch = np.linalg.norm(M, ord=2, axis=(1, 2))
        return a, np.where(ok[:, None, None], Ui, 0.0), P0, E1, E2, dens, M, stretch
    return _tool_cache(layer, ("affine", W, H), make)


def _clamp_bary(l):
    """barycentrics (n, 2) kept inside their triangle: a texel on a triangle's drawn edge (or a crack beside it) is that edge's spot. Extended past the
    edge, a thin triangle's plane reached up to 1.2 units away on PhysXLong (11-24), so a stroke there painted texels that show elsewhere"""
    l = np.clip(l, 0.0, None); s = np.maximum(l.sum(1), 1.0); return l / s[:, None]


def _seg_dist(X, p0, p1):
    d = p1 - p0; L2 = float(d @ d)
    t = np.clip(((X - p0) @ d) / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(X))
    return np.linalg.norm(X - (p0 + t[:, None] * d), axis=1)


CRACK = 8                                            # texels (layer size) the 3D brush reaches into unowned texels beside a triangle


def _tri_pack(layer, W, H):
    """per triangle, float32 in one row (one gather per texel instead of six, 12-17): picture corner a (2), picture -> barycentric (4), 3D corner (3),
    edges (3 + 3), texels per unit (1)"""
    def make():
        a, Ui, P0, E1, E2, dens, M, stretch = _tri_affine(layer, W, H)
        return np.ascontiguousarray(np.c_[a, Ui.reshape(-1, 4), P0, E1, E2, dens], np.float32)
    return _tool_cache(layer, ("pack", W, H), make)


def _crack_map(layer, W, H, build=True):
    """the unowned texels within CRACK of a triangle (the cracks between a physics mesh's pieces) and the owned texel nearest to each, for the whole layer
    (12-17: a distance transform per dab took a fifth of the brush's time) -> (targets, sources): sorted flat indices. build=False: None until made"""
    def make():
        from scipy import ndimage as ndi
        tid = tri_map(layer, W, H); tg, sr = [], []; B = 512
        for y0 in range(0, H, B):
            a, b = max(0, y0 - CRACK - 1), min(H, y0 + B + CRACK + 1); hole = tid[a:b] == -1
            if not hole.any(): continue
            dist, (iy, ix) = ndi.distance_transform_edt(hole, return_indices=True)
            ys, xs = np.nonzero(hole & (dist <= CRACK)); keep = (ys + a >= y0) & (ys + a < y0 + B); ys, xs = ys[keep], xs[keep]
            if not len(ys): continue
            tg.append((ys + a).astype(np.int64) * W + xs); sr.append((iy[ys, xs] + a).astype(np.int64) * W + ix[ys, xs])
        if not tg: return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(tg), np.concatenate(sr)                                             # (row bands in order: already sorted)
    if not build:
        with _TOOL_LOCK: e = _TOOL_CACHE.get(id(layer["T"])); return e[1].get(("crack", W, H)) if e is not None and e[0] is layer["T"] else None
    return _tool_cache(layer, ("crack", W, H), make)


def warm_brush(layer, W=LAYER_W, H=LAYER_H):
    """make the brush's helper arrays (run in the background when a style loads, 12-17: the first stroke waited ~2 s for them)"""
    _paint_index(layer); tri_map(layer, W, H); _tri_pack(layer, W, H); _crack_map(layer, W, H)


def stamp3d(layer, layers, p0, p1, radius, hardness=0.6, target=0, erase=False, on_box=None, dabs=None, behind=False):
    """the brush measured ON THE LEKKU (11-24): every texel whose spot on the lekku lies within `radius` (units) of the segment p0-p1 is painted, in
    whichever triangle and piece of the picture it is. A round dab in the picture was wrong where the layout is stretched or cut (slivers stayed unpainted,
    strokes broke at seams). Texels no triangle owns (the cracks between a physics mesh's pieces, sampled at their edges) take the nearest triangle's.
    layers = (paint, erase) uint8 at the layer size; target 0 = paint, 1 = negative (it is taken out of the other one); erase = the eraser (out of both).
    on_box(box) is called before anything changes (undo); dabs: a list that gets each (box, dab) (the live mirror). behind=True: the previous dab of this
    stroke ended at p0 with the same brush, so triangles wholly behind p0 are skipped (they already hold at least this dab's values). -> the changed box or None
    12-17 (speed, ~5x): triangles whose every corner is inside the brush's full-strength core are filled without per-texel work, the rest in float32 with one
    gather, and the crack texels come from a map made once per style."""
    tree, Cn, R = _paint_index(layer); p0 = np.asarray(p0, np.float64); p1 = np.asarray(p1, np.float64)
    near = np.asarray(tree.query_ball_point((p0 + p1) / 2.0, radius + np.linalg.norm(p1 - p0) / 2.0 + float(R.max()) + 1e-6), np.int64)
    if not len(near): return None
    near = near[_seg_dist(Cn[near], p0, p1) - R[near] <= radius + 1e-6]
    if not len(near): return None
    H, W = layers[0].shape; tid = tri_map(layer, W, H); a, Ui, P0, E1, E2, dens, M, stretch = _tri_affine(layer, W, H); pk = _tri_pack(layer, W, H)
    T = np.asarray(layer["T"], np.int64); Pm = np.asarray(layer["P"], np.float64); dv = p1 - p0; L2 = float(dv @ dv)
    corners = Pm[T[near]]                                                                         # (n, 3 corners, 3)
    if behind and L2 > 1e-12:                                                                     # wholly behind the stroke's start: already painted as strongly
        ahead = ((corners - p0) @ dv > 0.0).any(1); near = near[ahead]; corners = corners[ahead]
        if not len(near): return None
    hard = hardness >= 0.999; h = min(max(hardness, 0.0), 0.99)
    cd = _seg_dist(corners.reshape(-1, 3), p0, p1).reshape(-1, 3).max(1)                          # the distance is convex: its largest value is at a corner
    core = cd <= (radius - 0.5 / np.maximum(dens[near], 1e-9) if hard else h * radius) - 1e-6    # full strength everywhere in the triangle
    ends = a[near][:, None, :] + np.einsum("nij,nkj->nki", M[near], np.stack([p0, p1])[None, :, :] - P0[near][:, None, :])   # the segment's ends in each picture
    g = radius * stretch[near] + CRACK + 2
    bx = np.c_[np.floor(ends[:, :, 0].min(1) - g), np.floor(ends[:, :, 1].min(1) - g), np.ceil(ends[:, :, 0].max(1) + g) + 1, np.ceil(ends[:, :, 1].max(1) + g) + 1]
    Q = np.asarray(layer["UV"], np.float64)[T[near]] * [W, H]                                     # ... within each triangle's own box
    bx = np.c_[np.maximum(bx[:, 0], Q[:, :, 0].min(1) - CRACK - 1), np.maximum(bx[:, 1], Q[:, :, 1].min(1) - CRACK - 1),
               np.minimum(bx[:, 2], Q[:, :, 0].max(1) + CRACK + 2), np.minimum(bx[:, 3], Q[:, :, 1].max(1) + CRACK + 2)]
    bx = np.c_[np.clip(bx[:, 0], 0, W), np.clip(bx[:, 1], 0, H), np.clip(bx[:, 2], 0, W), np.clip(bx[:, 3], 0, H)].astype(np.int64)
    keep = (bx[:, 2] > bx[:, 0]) & (bx[:, 3] > bx[:, 1])
    if not keep.any(): return None
    bx = bx[keep]; state = np.zeros(len(R), np.int8); state[near[keep]] = np.where(core[keep], 2, 1)   # 1 = per texel, 2 = full strength
    ch = layer_charts(layer)[near[keep]]; order = np.argsort(ch, kind="stable"); st_ = np.r_[0, np.nonzero(np.diff(ch[order]))[0] + 1]; b_ = bx[order]
    boxes = np.c_[np.minimum.reduceat(b_[:, 0], st_), np.minimum.reduceat(b_[:, 1], st_), np.maximum.reduceat(b_[:, 2], st_), np.maximum.reduceat(b_[:, 3], st_)].tolist()
                                                                                                  # one box per piece of the picture the triangles lie in (12-17:
                                                                                                  # merging them one by one cost ~10 ms at big brushes; pieces whose
                                                                                                  # boxes overlap redo the overlap - painting is idempotent)
    out = (min(c[0] for c in boxes), min(c[1] for c in boxes), max(c[2] for c in boxes), max(c[3] for c in boxes))
    if on_box: on_box(out)
    crack = _crack_map(layer, W, H, build=False)
    nk = near[keep]; loc = np.zeros(len(R), np.int32); loc[nk] = np.arange(len(nk), dtype=np.int32)   # per near triangle: its row in this dab's table
    W0, e1, e2 = P0[nk] - p0, E1[nk], E2[nk]                                                     # the spot X = P0 + l1 E1 + l2 E2, from p0: |X - p0|^2 and (X - p0).dv
    tab = np.ascontiguousarray(np.c_[a[nk], Ui[nk].reshape(-1, 4), W0 @ dv, e1 @ dv, e2 @ dv, (W0 * W0).sum(1), 2 * (W0 * e1).sum(1), 2 * (W0 * e2).sum(1),
                                     (e1 * e1).sum(1), 2 * (e1 * e2).sum(1), (e2 * e2).sum(1), dens[nk]], np.float32)   # are quadratic in l1, l2 (12-17: no 3D
    r32 = np.float32(radius); L2f = np.float32(L2)                                               # spot per texel, ~3x faster)
    for x0, y0, x1, y1 in boxes:
        tb = tid[y0:y1, x0:x1]; st = state[np.maximum(tb, 0)]; st[tb < 0] = 0
        dab = np.zeros(tb.shape, np.uint8); dab[st == 2] = 255
        ys, xs = np.nonzero(st == 1)
        if len(ys):
            q = tab[loc[tb[ys, xs]]]                                                              # (m, 16) float32
            px = xs.astype(np.float32) + np.float32(x0 + 0.5) - q[:, 0]; py = ys.astype(np.float32) + np.float32(y0 + 0.5) - q[:, 1]
            l1 = q[:, 2] * px + q[:, 3] * py; l2 = q[:, 4] * px + q[:, 5] * py
            out_ = (l1 < 0) | (l2 < 0) | (l1 + l2 > 1)
            if out_.any():                                                                        # off the triangle (its drawn edge): the edge's spot
                c1, c2 = np.maximum(l1[out_], 0), np.maximum(l2[out_], 0); sm = np.maximum(c1 + c2, 1.0); l1[out_], l2[out_] = c1 / sm, c2 / sm
            VV = q[:, 9] + l1 * (q[:, 10] + l1 * q[:, 12] + l2 * q[:, 13]) + l2 * (q[:, 11] + l2 * q[:, 14])   # |X - p0|^2
            if L2 > 1e-12:
                Vd = q[:, 6] + l1 * q[:, 7] + l2 * q[:, 8]; t_ = np.clip(Vd / L2f, 0.0, 1.0); VV -= t_ * (2.0 * Vd - t_ * L2f)   # - the part along the segment
            d = np.sqrt(np.maximum(VV, 0.0))
            if hard: al = np.clip((r32 - d) * q[:, 15] + 0.5, 0.0, 1.0)                          # a one-texel anti-aliased edge
            else: al = np.clip((1.0 - d / max(radius, 1e-9)) / (1.0 - h), 0.0, 1.0); al = al * al * (3 - 2 * al)
            dab[ys, xs] = np.rint(al * 255).astype(np.uint8)
        if not dab.any(): continue
        hole = tb == -1
        if hole.any():                                                                             # unowned texels beside it take the paint of their NEAREST
            if crack is not None:                                                                  # owned texel only (11-24: grown from any side, paint crossed a
                tg, sr = crack                                                                     # cut and showed faintly at the far triangle's edge)
                rows = np.arange(y0, y1, dtype=np.int64) * W; lo = np.searchsorted(tg, rows + x0); hi = np.searchsorted(tg, rows + x1)
                ln = hi - lo; m_ = ln > 0
                if m_.any():
                    lo_, ln = lo[m_], ln[m_]; sel = np.repeat(lo_ - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(int(ln.sum())); t_, s_ = tg[sel], sr[sel]
                    sy, sx = s_ // W - y0, s_ % W - x0; inb = (sy >= 0) & (sy < y1 - y0) & (sx >= 0) & (sx < x1 - x0)
                    v_ = np.zeros(len(t_), np.uint8); v_[inb] = dab[sy[inb], sx[inb]]; dab[t_ // W - y0, t_ % W - x0] = v_
            else:
                from scipy import ndimage as ndi
                dist, (iy, ix) = ndi.distance_transform_edt(hole, return_indices=True)
                dab = np.where(hole & (dist <= CRACK), dab[iy, ix], dab)
        sl = np.s_[y0:y1, x0:x1]
        if dabs is not None: dabs.append(((x0, y0, x1, y1), dab))
        if erase:
            for L_ in layers: L_[sl] = np.minimum(L_[sl], 255 - dab)
        else:
            layers[target][sl] = np.maximum(layers[target][sl], dab); o = layers[1 - target]; o[sl] = np.minimum(o[sl], 255 - dab)
    return out


def scalp_rows(H=LAYER_H):
    """rows [0, this) of a picture of height H are the scalp (as where())"""
    return int(np.floor((CAP_BOTTOM + K * 0.5) * H / TEX_H)) + 1


MIRROR_FAR = 1.0                     # units: a mirrored spot with no lekku surface this close (an asymmetric style) takes the layout's own mirror
                                     # (11-24: 0.3 sat inside the normal drift of symmetric styles' hanging lekku - up to ~0.4 units - so a
                                     # mirrored line switched to the layout's mirror, 1.4 units away, and back: breaks; asymmetric ones are units off)


NEAR_LIM = 0.3                       # units: the pieces _nearest_on_mesh starts from are split down to this longest edge
NEAR_K = 16                          # pieces looked at first (exact: where a farther one could still hold a nearer spot, a wider search follows;
                                     # without it, on 900k spots of PhysXLong, 66 came out at most 0.0024 units farther)


def _surface_samples(layer):
    """every triangle split along its longest edge until no piece's edge is over NEAR_LIM (the lekku's triangles are long and thin: a grid wasted
    millions of points on them) -> KD tree of the pieces' centres, their triangle, the largest centre-to-corner reach"""
    def make():
        from scipy.spatial import cKDTree
        P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64)
        A, B, C, par = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]], np.arange(len(T)); cen, tri, reach = [], [], 0.0
        while len(par):
            lab_, lbc, lca = np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1); Lm = np.maximum(np.maximum(lab_, lbc), lca)
            ok = Lm <= NEAR_LIM
            if ok.any():
                c_ = (A[ok] + B[ok] + C[ok]) / 3.0; cen.append(c_); tri.append(par[ok])
                reach = max(reach, float(np.max([np.linalg.norm(X[ok] - c_, axis=1).max() for X in (A, B, C)])))
            k = ~ok; A, B, C, par, lab_, lbc, lca = A[k], B[k], C[k], par[k], lab_[k], lbc[k], lca[k]
            r1 = (lbc >= lab_) & (lbc >= lca); r2 = ~r1 & (lca >= lab_)                                     # rotate: the longest edge = A-B
            A, B, C = np.where(r1[:, None], B, np.where(r2[:, None], C, A)), np.where(r1[:, None], C, np.where(r2[:, None], A, B)), np.where(r1[:, None], A, np.where(r2[:, None], B, C))
            M = 0.5 * (A + B); A, B, C, par = np.r_[A, M], np.r_[M, B], np.r_[C, C], np.r_[par, par]
        cen = np.vstack(cen); return cKDTree(cen), np.concatenate(tri), reach
    return _tool_cache(layer, "samples", make)


def _closest_on_tris(p, A, B, C):
    """exact closest points of triangles (A, B, C) (n, 3) to points p (n, 3) (Ericson, Real-Time Collision Detection 5.1.5) -> barycentric (v, w) of B
    and C (n, 2), distance (n)"""
    ab, ac, ap = B - A, C - A, p - A; d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1); bp = p - B; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - C; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1); va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc; den = np.where(np.abs(den) < 1e-30, 1e-30, den); v, w = vb / den, vc / den           # inside the face
    sd = lambda a_, b_: a_ / np.where(np.abs(b_) < 1e-30, 1e-30, b_)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); v = np.where(m, sd(d1, d1 - d3), v); w = np.where(m, 0.0, w)    # edge AB
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); v = np.where(m, 0.0, v); w = np.where(m, sd(d2, d2 - d6), w)    # edge AC
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); t_ = sd(d4 - d3, (d4 - d3) + (d5 - d6))                # edge BC
    v = np.where(m, 1.0 - t_, v); w = np.where(m, t_, w)
    m = (d1 <= 0) & (d2 <= 0); v = np.where(m, 0.0, v); w = np.where(m, 0.0, w)                               # corners
    m = (d3 >= 0) & (d4 <= d3); v = np.where(m, 1.0, v); w = np.where(m, 0.0, w)
    m = (d6 >= 0) & (d5 <= d6); v = np.where(m, 0.0, v); w = np.where(m, 1.0, w)
    v, w = np.clip(v, 0, 1), np.clip(w, 0, 1); s_ = np.maximum(v + w, 1.0); v, w = v / s_, w / s_
    return np.c_[v, w], np.linalg.norm(A + v[:, None] * ab + w[:, None] * ac - p, axis=1)


def _nearest_on_mesh(layer, q, chunk=20000, exact=None):
    """the EXACT nearest spots of the layer mesh to points q (n, 3) -> (triangle, barycentric u, v (n, 2), distance). The triangles of the nearest
    pieces (_surface_samples) give a spot at d; the true nearest spot is no farther, and its piece's centre lies within d + reach of q, so when a piece that
    close was left out, all of them are checked exactly. (11-24: the triangles with the 8, then 32 nearest centres missed it where the lekku's triangles are long: a mirrored spot read 0.15
    units off between neighbours 0.03 off - the mirrored line jumped). Batches over 20000 spots (copy, fill) skip the wider search: 2.6 s per 300k
    instead of 6-14 s, at most 0.0024 units off"""
    tree, stri, reach = _surface_samples(layer); P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64)
    q = np.asarray(q, np.float64).reshape(-1, 3); out_t = np.zeros(len(q), np.int64); out_l = np.zeros((len(q), 2)); out_d = np.zeros(len(q))
    if exact is None: exact = len(q) <= 20000                                                             # big batches (copy, fill): the first stage only
    def best(qq, pi, ti):
        key = np.unique(pi * len(T) + ti); pi, ti = key // len(T), key % len(T)                              # each (point, triangle) once
        bc, dd = _closest_on_tris(qq[pi], P[T[ti, 0]], P[T[ti, 1]], P[T[ti, 2]])
        o = np.lexsort((dd, pi)); f = o[np.r_[True, pi[o][1:] != pi[o][:-1]]]; return pi[f], ti[f], bc[f], dd[f]
    for i0 in range(0, len(q), chunk):
        qq = q[i0:i0 + chunk]; K = min(NEAR_K, tree.n); dk, ik = tree.query(qq, k=K); dk, ik = dk.reshape(len(qq), K), ik.reshape(len(qq), K)
        tk = stri[ik]; bk, dkk = _closest_on_tris(np.repeat(qq, K, axis=0), P[T[tk.ravel(), 0]], P[T[tk.ravel(), 1]], P[T[tk.ravel(), 2]])
        j_ = np.argmin(dkk.reshape(len(qq), K), 1); r_ = np.arange(len(qq)); pi = r_; ti = tk[r_, j_]           # the nearest pieces' triangles ...
        bc = bk.reshape(len(qq), K, 2)[r_, j_]; dd = dkk.reshape(len(qq), K)[r_, j_]
        more = np.flatnonzero(dk[pi, -1] <= dd + reach) if exact else np.zeros(0, np.int64)              # ... unless a farther piece could still hold
        if len(more):                                                                                     # a nearer spot: every piece that could
            hits = tree.query_ball_point(qq[pi[more]], dd[more] + reach + 1e-9); cnt = np.fromiter((len(h) for h in hits), np.int64, len(hits))
            p2, t2, b2, d2 = best(qq, np.repeat(pi[more], cnt), stri[np.fromiter((x for h in hits for x in h), np.int64, int(cnt.sum()))])
            w = np.searchsorted(pi, p2); bt = d2 < dd[w]; ti[w[bt]], bc[w[bt]], dd[w[bt]] = t2[bt], b2[bt], d2[bt]
        out_t[i0 + pi] = ti; out_l[i0 + pi] = bc; out_d[i0 + pi] = dd
    return out_t, out_l, out_d


def mirror_plane(layer):
    """x of the head's middle, in the layer's coordinates: the plane that mirrors the scalp onto itself best (the median distance of its mirrored vertices
    to the mesh). The middle of the scalp's extent was 0.15 units off on PhysXLong (11-24: its edge flaps are not symmetric), so every mirrored spot sat
    ~0.2 units off the lekku and the brush's mirror jumped between nearby surfaces: broken mirrored lines and short ticks"""
    def make():
        P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64); Q = np.asarray(layer["UV"], np.float64) * [TEX_W, TEX_H]
        st = np.flatnonzero(Q[T][:, :, 1].mean(1) < scalp_rows(TEX_H)); V = np.unique(T[st]) if len(st) else np.arange(len(P))
        best = 0.5 * (P[V, 0].min() + P[V, 0].max())
        S = P[np.random.default_rng(0).choice(V, min(len(V), 3000), replace=False)]
        def cost(x0):
            q = S.copy(); q[:, 0] = 2.0 * x0 - q[:, 0]; return float(np.median(_nearest_on_mesh(layer, q, exact=False)[2]))
        for step, n in ((0.1, 10), (0.02, 5), (0.004, 5)):                              # coarse to fine round the extent's middle
            xs = best + step * np.arange(-n, n + 1); best = float(xs[int(np.argmin([cost(x) for x in xs]))])
        return best
    return _tool_cache(layer, "plane", make)


def mirror_point3d(layer, p, uv=None):
    """the spot on the lekku mirrored from p (3D) across the head's middle; where no lekku surface is that close (an asymmetric style), the spot at the
    layout's own mirror of uv -> 3D point or None"""
    q = np.array(p, np.float64).reshape(1, 3); q[0, 0] = 2.0 * mirror_plane(layer) - q[0, 0]
    t, l, d = _nearest_on_mesh(layer, q)
    if d[0] <= MIRROR_FAR or uv is None:
        P = np.asarray(layer["P"], np.float64); T = np.asarray(layer["T"], np.int64)[t[0]]
        return P[T[0]] + l[0, 0] * (P[T[1]] - P[T[0]]) + l[0, 1] * (P[T[2]] - P[T[0]])
    H1, W1 = TEX_H, TEX_W; x, y = min(W1 - 1, int(uv[0] * W1)), min(H1 - 1, int(uv[1] * H1))
    if y < scalp_rows(H1): return None
    tid = tri_map(layer, W1, H1); mx = (x + W1 // 2) % W1; tt = tid[y, mx]
    if tt < 0: return None
    a, Ui, P0, E1, E2 = _tri_affine(layer, W1, H1)[:5]; l2 = Ui[tt] @ (np.array([mx + 0.5, y + 0.5]) - a[tt])
    return P0[tt] + l2[0] * E1[tt] + l2[1] * E2[tt]


def _texel_spots(layer, ys, xs, W=LAYER_W, H=LAYER_H):
    """the 3D spots of texels (picture size): in their own triangle; a texel in a crack (no triangle) takes the nearest one's within CRACK -> (n, 3), ok"""
    tid = tri_map(layer, W, H); ys = np.asarray(ys, np.int64); xs = np.asarray(xs, np.int64); t = tid[ys, xs].astype(np.int64)
    for d in range(1, CRACK + 1):
        mi = np.flatnonzero(t < 0)
        if not len(mi): break
        for dy, dx in ((0, d), (0, -d), (d, 0), (-d, 0), (d, d), (d, -d), (-d, d), (-d, -d)):
            mi = np.flatnonzero(t < 0)
            if not len(mi): break
            tt = tid[np.clip(ys[mi] + dy, 0, H - 1), np.clip(xs[mi] + dx, 0, W - 1)]; t[mi] = np.where(tt >= 0, tt, t[mi])
    ok = t >= 0; t = np.maximum(t, 0); a, Ui, P0, E1, E2 = _tri_affine(layer, W, H)[:5]
    l = _clamp_bary(np.einsum("nij,nj->ni", Ui[t], np.c_[xs + 0.5, ys + 0.5] - a[t]))
    return P0[t] + l[:, :1] * E1[t] + l[:, 1:] * E2[t], ok


def mirror_texels(layer, ys, xs, W=LAYER_W, H=LAYER_H):
    """the exact mirror of texels (11-24, for fine detail): each texel's own spot on the lekku, mirrored across the head's middle, the nearest spot of the
    mesh -> its place in the picture (x, y floats, texel centres at .5). No precomputed map: a 1x map interpolated over the slivers at the roots turned thin
    lines wavy and doubled. Where the mirrored spot has no surface within MIRROR_FAR (asymmetric styles) a lekku texel takes the layout's own mirror."""
    ys = np.asarray(ys, np.int64); xs = np.asarray(xs, np.int64)
    p, ok = _texel_spots(layer, ys, xs, W, H); q = p.copy(); q[:, 0] = 2.0 * mirror_plane(layer) - q[:, 0]
    tc, lc, d = _nearest_on_mesh(layer, q)
    T = np.asarray(layer["T"], np.int64); Q = np.asarray(layer["UV"], np.float64) * [W, H]; qa = Q[T[tc, 0]]
    tgt = qa + lc[:, :1] * (Q[T[tc, 1]] - qa) + lc[:, 1:] * (Q[T[tc, 2]] - qa)
    far = ((d > MIRROR_FAR) & (ys >= scalp_rows(H))) | ~ok
    tgt[far, 0] = (xs[far] + W // 2) % W + 0.5; tgt[far, 1] = ys[far] + 0.5
    return tgt


def sample(img, pos, origin=(0, 0)):
    """img (uint8 / float, a picture or a box of it starting at origin (x, y)) at positions (x, y) with texel centres at .5, bilinear -> float
    (outside the box: 0)"""
    from scipy import ndimage as ndi
    return ndi.map_coordinates(img, [pos[:, 1] - 0.5 - origin[1], pos[:, 0] - 0.5 - origin[0]], order=1, mode="constant", cval=0.0, output=np.float32)


def mirror_area(layer, ys, xs, side, W=LAYER_W, H=LAYER_H, grow=8):
    """the texels on the OTHER side around the mirrors of these texels (where a copy / fill lands): every second one mirrored, the places grown by `grow`
    texels (the mirror stretches some parts) and kept to the mesh's texels on that side. side(y, x) -> -1 / 1 per texel. -> (ys, xs)"""
    from scipy import ndimage as ndi
    ys = np.asarray(ys, np.int64); xs = np.asarray(xs, np.int64)
    if not len(ys): return ys, xs
    k = max(1, int(np.sqrt(len(ys) / 300000.0)) + 1) if len(ys) > 300000 else 1
    sel = ((ys % k) == 0) & ((xs % k) == 0) if k > 1 else np.ones(len(ys), bool)
    tgt = mirror_texels(layer, ys[sel], xs[sel], W, H); tx = np.clip(tgt[:, 0].astype(np.int64), 0, W - 1); ty = np.clip(tgt[:, 1].astype(np.int64), 0, H - 1)
    g = grow + k; x0, y0, x1, y1 = max(0, tx.min() - g), max(0, ty.min() - g), min(W, tx.max() + g + 1), min(H, ty.max() + g + 1)
    m = np.zeros((y1 - y0, x1 - x0), bool); m[ty - y0, tx - x0] = True; m = ndi.binary_dilation(m, iterations=g)
    used = ndi.binary_dilation(coverage(layer, W, H)[y0:y1, x0:x1], iterations=CRACK); oy, ox = np.nonzero(m & used); oy, ox = oy + y0, ox + x0
    s0 = side(ys[:1], xs[:1])[0]; keep = side(oy, ox) == -s0
    return oy[keep], ox[keep]


def side_of(layer, ys, xs, W=LAYER_W, H=LAYER_H):
    """-1 = the character's left side, 1 = the right: the scalp by the head's own side (its layout is not symmetric), the lekku by their half of the picture"""
    ys = np.asarray(ys, np.int64); xs = np.asarray(xs, np.int64); out = np.where(xs < W // 2, -1, 1).astype(np.int8); sc = ys < scalp_rows(H)
    if sc.any(): S = scalp_side(layer, W, H); v = S[ys[sc], xs[sc]]; out[sc] = np.where(v != 0, v, out[sc])
    return out


def scalp_side(layer, W=LAYER_W, H=LAYER_H):
    """int8 (scalp rows, W): -1 = the head's left side, 1 = its right, 0 = no part of the mesh (beyond the crack margin), at the picture size"""
    def make():
        from scipy import ndimage as ndi
        W1, H1 = TEX_W, TEX_H; r1 = scalp_rows(H1); tid = tri_map(layer, W1, H1)[:r1]; ys, xs = np.nonzero(tid >= 0)
        p, _ = _texel_spots(layer, ys, xs, W1, H1); x0 = mirror_plane(layer); sgn = np.where(p[:, 0] < x0, -1, 1).astype(np.int8)
        if (sgn[xs < W1 / 2] == -1).mean() < 0.5: sgn = -sgn                                       # -1 = the side the picture's left half mostly shows
        S = np.zeros((r1, W1), np.int8); S[ys, xs] = sgn
        _, (iy, ix) = ndi.distance_transform_edt(S == 0, return_indices=True); S = S[iy, ix]
        f = W // TEX_W; r = scalp_rows(H); S = np.repeat(np.repeat(S, f, axis=0), f, axis=1)[:r]
        used = ndi.binary_dilation(coverage(layer, W, H)[:r], iterations=CRACK)
        return np.where(used, S, 0).astype(np.int8)
    return _tool_cache(layer, ("scalpside", W, H), make)


def fill_region(layer, uv, barrier, grow=1):
    """the paint bucket: the area around uv (0..1) up to the barrier (bool H x W: drawn lines), inside the layout and carried on across its seams
    -> ((x0, y0, x1, y1), bool mask of that box) or None when uv is on a line / outside the layout. grow: texels it reaches under the lines' soft edges"""
    from scipy import ndimage as ndi
    H, W = barrier.shape; free = coverage(layer, W, H) & ~barrier
    x, y = min(W - 1, int(uv[0] * W)), min(H - 1, int(uv[1] * H))
    if not free[y, x]:
        win = free[max(0, y - 3):y + 4, max(0, x - 3):x + 4]                                        # a click right beside a line: the nearest free texel
        if not win.any(): return None
        yy, xx = np.nonzero(win); k = np.argmin((yy - min(3, y)) ** 2 + (xx - min(3, x)) ** 2); y, x = max(0, y - 3) + yy[k], max(0, x - 3) + xx[k]
    lab, n = ndi.label(free); A, B = seam_pairs(layer, W, H)
    la, lb = lab.ravel()[A], lab.ravel()[B]; ok = (la > 0) & (lb > 0) & (la != lb); la, lb = la[ok], lb[ok]
    comps = np.zeros(n + 1, bool); comps[lab[y, x]] = True
    while True:
        f, g = comps[la] & ~comps[lb], comps[lb] & ~comps[la]
        if not (f.any() or g.any()): break
        comps[lb[f]] = True; comps[la[g]] = True
    sel = comps[lab]; rows = np.flatnonzero(sel.any(1)); cols = np.flatnonzero(sel.any(0))
    x0, x1 = max(0, cols[0] - grow), min(W, cols[-1] + 1 + grow); y0, y1 = max(0, rows[0] - grow), min(H, rows[-1] + 1 + grow)
    x0, y0, x1, y1 = max(0, x0 - CRACK), max(0, y0 - CRACK), min(W, x1 + CRACK), min(H, y1 + CRACK)
    m = sel[y0:y1, x0:x1]; cv = coverage(layer, W, H)[y0:y1, x0:x1]
    if grow > 0: m = ndi.binary_dilation(m, iterations=int(grow)) & cv
    dist, (iy, ix) = ndi.distance_transform_edt(~cv, return_indices=True)                     # + the unowned texels beside it (cracks between pieces,
    m = m | (~cv & (dist <= CRACK) & m[iy, ix])                                               # sampled at their edges) whose NEAREST owned texel it filled
                                                                                              # (not the far side of a cut, 11-24)
    return (int(x0), int(y0), int(x1), int(y1)), m


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="studio_markings", description="Lekku markings: picture -> marking pack files (mid grey + _Dark + _Light)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert a painted picture (PNG / DDS; alpha or brightness) into a marking")
    c.add_argument("picture"); c.add_argument("--out", required=True, help="the mod folder (the files go to textures\\Actors\\Character\\Overlays\\Twilek Lekku\\<pack>)")
    c.add_argument("--pack", required=True); c.add_argument("--name", help="marking name (default: the picture's file name)")
    c.add_argument("--brightness", action="store_true", help="use the brightness even when the picture has alpha"); c.add_argument("--invert", action="store_true")
    c.add_argument("--half", action="store_true", help="512 x 2048 instead of 1024 x 4096"); c.add_argument("--double", action="store_true", help="2048 x 8192 (sharper; 4x the file size)")
    a = ap.parse_args(argv)
    m, note = picture_mask(a.picture, "brightness" if a.brightness else "auto", a.invert); print(note)
    export(m, a.out, a.pack, a.name or os.path.splitext(os.path.basename(a.picture))[0], a.half, scale=2.0 if a.double else None)


if __name__ == "__main__":
    main(sys.argv[1:])
