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


def describe(r):
    """a short line for the region list"""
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
    """the marking: the picture (converted), then the regions in order (add = the stronger wins, cut = removes), then the brush -> float H x W in [0, 1].
    picture / paint / erase: uint8 full-size layers or None (resized to W x H)"""
    m = np.zeros((H, W), np.float32) if picture is None else _fit(picture, W, H)
    for r in regions:
        if not r.get("on", True): continue
        v = render_region(r, W, H)
        m = np.maximum(m, v) if r["op"] == "add" else m * (1.0 - v)
    if paint is not None: m = np.maximum(m, _fit(paint, W, H))
    if erase is not None: m = m * (1.0 - _fit(erase, W, H))
    return np.clip(m, 0.0, 1.0)


def compose_height(regions, W=TEX_W, H=TEX_H, erase=None):
    """the marking's crease RELIEF (game units, <= 0): its crease regions, less what later cut regions and the eraser remove. None = no crease region"""
    on = [r for r in regions if r.get("on", True)]
    if not any(r["fill"] == "creases" and r["op"] == "add" for r in on): return None
    h = np.zeros((H, W), np.float32)
    for r in on:
        if r["op"] == "add":
            if r["fill"] == "creases": h = np.minimum(h, render_region(r, W, H, height=True))
        else: h = h * (1.0 - render_region(r, W, H))
    if erase is not None: h = h * (1.0 - _fit(erase, W, H))
    return h


def _fit(layer, W, H):
    a = np.asarray(layer)
    if a.shape == (H, W): return a.astype(np.float32) / 255.0
    fy, fx = a.shape[0] // H, a.shape[1] // W
    if fy * H == a.shape[0] and fx * W == a.shape[1]: return a.reshape(H, fy, W, fx).mean((1, 3)).astype(np.float32) / 255.0
    return np.asarray(Image.fromarray(a).resize((W, H), Image.BILINEAR), np.float32) / 255.0


def stamp(layer, uv, radius_px, hardness=0.6, value=255, other=None):
    """a round brush dab on a full-size uint8 layer at uv (0..1, v = rows from the top); radius in full-size texels. other: a layer the dab is taken OUT of
    (painting removes earlier erasing there and the other way round)"""
    H, W = layer.shape; cx, cy = uv[0] * W, uv[1] * H; r = max(1.0, radius_px)
    x0, x1 = int(max(0, cx - r - 1)), int(min(W, cx + r + 2)); y0, y1 = int(max(0, cy - r - 1)), int(min(H, cy + r + 2))
    if x0 >= x1 or y0 >= y1: return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); d = np.sqrt((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / r
    h = min(max(hardness, 0.0), 0.99); a = np.clip((1.0 - d) / (1.0 - h), 0.0, 1.0); a = a * a * (3 - 2 * a)
    if cy >= CAP_BOTTOM * H / TEX_H + 2:                         # on a lekku a dab never crosses into the other lekku's half
        lo, hi = (0, W // 2) if cx < W / 2 else (W // 2, W); a = a * ((xx >= lo) & (xx < hi))
    dab = (a * value).astype(np.uint8); layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], dab)
    if other is not None: other[y0:y1, x0:x1] = np.minimum(other[y0:y1, x0:x1], 255 - dab)


def outline(layer, path, mask=None):
    """a painting guide for other programs: the style's markings layout (its triangles light blue on white, the junction ring red) over the current
    marking (black) -> PNG 1024 x 4096. Paint the marking white on black (or in alpha) and import it with 'Import picture'."""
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


def picture_mask(path, use="auto", invert=False):
    """a picture -> (full-size uint8 mask, note). use: 'auto' (alpha when the picture has any transparency, else brightness), 'alpha', 'brightness'.
    Brightness: white = marking (invert for dark shapes on white). Pictures that are not 1 x 4 are stretched (noted)."""
    rgba = read_rgba(path); a = rgba[..., 3]; note = []
    if use == "alpha" or (use == "auto" and a.min() < 250): m = a.astype(np.float32); note.append("shape from the alpha channel")
    else:
        m = rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32); note.append("shape from the brightness (white = marking)")
    if invert: m = 255.0 - m; note.append("inverted")
    h, w = m.shape
    if abs(h / w - 4.0) > 0.02: note.append("the picture is %d x %d, not 1 x 4 (like 1024 x 4096): stretched to fit" % (w, h))
    if (w, h) != (TEX_W, TEX_H): m = np.asarray(Image.fromarray(np.clip(m, 0, 255).astype(np.uint8)).resize((TEX_W, TEX_H), Image.LANCZOS), np.float32)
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
        z = np.zeros((TEX_H, TEX_W), np.uint8)
        Image.fromarray(np.dstack([z if x is None else x for x in (picture, paint, erase)]), "RGB").save(side); layers = os.path.basename(side)
    elif os.path.exists(side): os.remove(side)
    json.dump(dict(version=DESIGN_VERSION, regions=regions, layers=layers, **(extra or {})), open(path, "w", encoding="utf8"), indent=1)


def load_design(path):
    """-> (regions, picture, paint, erase, extra)"""
    d = json.load(open(path, encoding="utf8")); regions = [new_region(**r) for r in d.get("regions", [])]
    picture = paint = erase = None
    if d.get("layers"):
        p = os.path.join(os.path.dirname(path), d["layers"])
        if os.path.exists(p):
            a = np.array(Image.open(p).convert("RGB").resize((TEX_W, TEX_H)))
            picture, paint, erase = (a[..., i].copy() if a[..., i].any() else None for i in range(3))
    extra = {k: v for k, v in d.items() if k not in ("version", "regions", "layers")}
    return regions, picture, paint, erase, extra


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
        return np.asarray(sh.verts, float), np.asarray(sh.tris, int), np.asarray(sh.uvs, float), hit[0]
    except Exception: return None


def layer_mesh(session, sex, name, lift=0.06, setup=None, log=None):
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
        Lv, LT, Luv, mod = inst
        if sex == "female": PL = Lv * C.SM.SK + C.SM.TR
        else: PL = LS.to_head(Lv)
        NL = LM.vertex_normals(PL, LT); PL = PL + NL * (lift * 0.5)               # (the NIF is lifted already; a little more for the preview's depth test)
        U, V = LM._vertex_tangents(PL, NL, LT, Luv); w = np.where((np.cross(NL, U) * V).sum(1) < 0, -1.0, 1.0)
        ch = np.where(Luv[:, 1] * TEX_H <= CAP_BOTTOM + 2, 0, np.where(Luv[:, 0] < 0.5, -1, 1))
        if log: log("layer mesh from %s (the installed markings)" % mod)
        return shell, dict(P=PL.astype(np.float32), N=NL.astype(np.float32), UV=Luv.astype(np.float32), T=LT.astype(np.uint32), scale=scale, chart=ch,
                           TAN=np.hstack([U, w[:, None]]).astype(np.float32), source=mod)
    uv, pr, (src, T2) = LM.marking_uv_twin(raw, T, SUV, sex, LM.twin_candidates(nif, sex))   # as the game files: a physics style shares its static twin's layout
    try: hl = LM.head_lift(sh, sex, style_nif(session.cfg, sex, name))           # as the game files: no lift where the lekku runs under the head
    except Exception: hl = None
    per = np.full(len(src), lift) if hl is None else (np.asarray(hl, float)[src] / LM.OFFSET) * lift
    Pl = P[src] + N[src] * per[:, None]
    U, V = LM._vertex_tangents(Pl, N[src], T2, uv)                              # the frames the game gets (nifly's rule, incl. its fallback on flat-UV vertices)
    w = np.where((np.cross(N[src], U) * V).sum(1) < 0, -1.0, 1.0)
    layer = dict(P=Pl.astype(np.float32), N=N[src].astype(np.float32), UV=uv.astype(np.float32), T=T2.astype(np.uint32), scale=scale, chart=pr["chart"],
                 TAN=np.hstack([U, w[:, None]]).astype(np.float32))
    return shell, layer


_LAYER_N = {}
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
            try: _LAYER_N[key] = np.asarray(Image.fromarray(read_rgba(hit[1])).resize(size, Image.LANCZOS))
            except Exception: pass
    if key not in _LAYER_N:
        nif = style_nif(cfg, sex, ref)
        if not (os.path.exists(n_path) and os.path.exists(nif)): return None
        rgba = LM.bake_layer_normal(nif, read_rgba(n_path), sex, log=lambda s: None)
        _LAYER_N[key] = np.asarray(Image.fromarray(rgba).resize(size, Image.LANCZOS))
    return _LAYER_N[key]


def brush_px(layer, tri, radius_units):
    """a brush radius (head units) in full-size texels at a triangle of the layer: sqrt(texel area / true area) of that triangle, so a dab is the same size on
    the head everywhere (the scalp and the strips have slightly different densities, 11-12)"""
    t = layer["T"][tri]; P = layer["P"][t].astype(float); q = layer["UV"][t].astype(float) * np.array([TEX_W, TEX_H])
    a3 = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
    a2 = 0.5 * abs((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
    dens = np.sqrt(a2 / a3) if a3 > 1e-9 and a2 > 1e-9 else K
    return float(radius_units * np.clip(dens, K * 0.3, K * 3.0))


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
