"""
studio_preset - a RaceMenu preset (.jslot) on the Skin Studio's 3D view (2026-11-12): the character's SKIN TONE, face TINTS (makeup, warpaint, blush: the game's
tint masks), FACE PAINT overlays (RaceMenu Overlays) and the LEKKU MARKINGS layers, so markings can be made to match the face.

How the game draws them (Community Shaders Lighting.hlsl, the same maths as vanilla):
  head      FACEGEN: out = (b^2 + 2 t b (1 - b)) * detail. b = head diffuse, t = the face tint texture: the skin tone colour with every tint layer blended over
            it (colour, mask x the layer's alpha). detail = the blank detail map (~1).
  lekku     FACEGEN_RGB_TINT (skin-tint head parts): out = 1.0117 * (b^2 + 2 t b (1 - b)), t = the skin tone.
  overlays  a skin-tint copy of the head drawn over it: colour 1.0117 * (b^2 + 2 t b (1 - b)) with b = the overlay picture, t = its colour; alpha = the
            picture's alpha x the overlay's opacity.
  markings  the in-game script picks the brightness version that lands on the chosen colour: shown as that colour, opacity x the pattern.
Every value is in the game's gamma space (no linear conversion), like the shader.

Files are found the way the game finds them: loose files in the load order (Mod Organizer 2 priority / Vortex / Data) first, then the BSA archives.
"""
import json, os, re, glob, hashlib
import numpy as np
from PIL import Image

import studio_markings as MK

MARK_RE = re.compile(r"^(.*)_Mk([1-9])$")
ITEM_RE = re.compile(r"^TwilekMarking([1-9])$")
CARRIER = "twilek lekku colour"                       # the blank colour carrier paints of the markings: invisible, skipped
BLANKS = ("default.dds", "blank.dds")


def _rgb(v):
    v = int(v) & 0xFFFFFFFF; return np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], np.float32) / 255.0


def _alpha(v): return ((int(v) & 0xFFFFFFFF) >> 24) / 255.0


def game_path(p):
    """a preset texture path -> 'textures/...' (forward slashes)"""
    p = (p or "").replace("\\", "/").lstrip("/")
    return p if p.lower().startswith("textures/") else "textures/" + p


def _blank(p): return (not p) or os.path.basename(p.replace("\\", "/")).lower() in BLANKS


# ----------------------------------------------------------------------------------------------------------------------------- reading the preset
def load(path):
    """-> dict(name, tone (rgb 0..1), tints [(path, rgb, a)], face [(path, rgb, alpha)], lekku {hair node: {n: layer}}, items {n: layer}, hair [plugin|formid])"""
    d = json.load(open(path, encoding="utf8"))
    tone = np.ones(3, np.float32); tints = []
    for t in sorted(d.get("tintInfo", []), key=lambda t: t.get("index", 0)):
        tex = t.get("texture", ""); c = t.get("color", 0)
        if tex.lower().endswith("skintone.dds"): tone = _rgb(c); continue
        if _alpha(c) > 0.004 and not _blank(tex): tints.append((tex, _rgb(c), _alpha(c)))
    face = []; lekku = {}; items = {}
    def ovl_index(node):
        m = re.search(r"\[S?Ovl(\d+)\]", node); return int(m.group(1)) if m else 0
    for o in sorted(d.get("overrides", []), key=lambda o: (o["node"].startswith("Face [SOvl"), ovl_index(o["node"]))):
        node = o.get("node", ""); v = {x["key"]: x["data"] for x in o.get("values", []) if x.get("index", 0) in (0, -1)}
        tex = v.get(9, "")
        if node.startswith("Face [Ovl") or node.startswith("Face [SOvl"):
            if _blank(tex) or CARRIER in tex.lower(): continue
            face.append((tex, _rgb(v.get(7, 0xFFFFFF)), float(v.get(8, 1.0))))
            continue
        lay = dict(texture=tex, colour=_rgb(v.get(7, 0xFFFFFF)), alpha=float(v.get(8, 1.0)), glow=_rgb(v.get(0, 0)), glow_mult=float(v.get(1, 0.0)))
        m = MARK_RE.match(node); mi = ITEM_RE.match(node)
        if m: lekku.setdefault(m.group(1), {})[int(m.group(2))] = lay
        elif mi: items[int(mi.group(1))] = lay
    lekku = {h: L for h, L in lekku.items() if any(not _blank(l["texture"]) for l in L.values())}
    hair = [h.get("formIdentifier", "") for h in d.get("headParts", [])]
    return dict(name=os.path.splitext(os.path.basename(path))[0], path=path, tone=tone, tints=tints, face=face, lekku=lekku, items=items, hair=hair)


def worn_hair(preset, resolver):
    """the preset's hair head part among the hairs that carry markings (its EditorID = the layer node prefix), or None"""
    if not preset["lekku"]: return None
    want = {}
    for ident in preset["hair"]:
        if "|" not in ident: continue
        plugin, fid = ident.rsplit("|", 1)
        try: f = int(fid, 16)
        except ValueError: continue
        want.setdefault(plugin, set()).update((f & 0xFFFFFF, f & 0xFFF))       # light plugins (ESL): the runtime id carries the plugin's slot; the record keeps 12 bits
    for plugin, ids in want.items():
        for edid in resolver.edids(plugin, ids):
            if edid in preset["lekku"]: return edid
    return None


# ----------------------------------------------------------------------------------------------------------------------------- finding files
class Resolver:
    """game files the way the game finds them: loose files in the load order, then the BSAs (mods in priority order, then the game's Data folder)"""

    def __init__(self, setup, cache_dir, log=print):
        self.ml, self.cache, self.log = setup, cache_dir, log; self._index = None; self._img = {}; self._edid = {}

    def _bsas(self):
        out = []
        for _, d in getattr(self.ml, "mods", []) or []: out += sorted(glob.glob(os.path.join(d, "*.bsa")))
        try: gd = self.ml.data_dir()
        except Exception: gd = None
        if gd: out += sorted(glob.glob(os.path.join(gd, "*.bsa")))
        return out

    def index(self):
        if self._index is None:
            import bsa_extract as B
            idx = {}
            for p in self._bsas():
                try: b = B.Bsa(p)
                except Exception: continue
                for e in b.entries: idx.setdefault(e[0].lower(), (p, e))
            self._index = idx; self._open = {}
        return self._index

    def find(self, rel):
        """a game path ('textures/...') -> a readable file, or None"""
        r = rel.replace("\\", "/").lstrip("/")
        try: hit = self.ml.find(r)
        except Exception: hit = None
        if hit: return hit[1]
        e = self.index().get(r.lower().replace("/", "\\"))
        if not e: return None
        p = os.path.join(self.cache, hashlib.md5(r.lower().encode()).hexdigest()[:16] + "_" + os.path.basename(r))
        if not os.path.exists(p):
            import bsa_extract as B
            b = self._open.get(e[0]) or self._open.setdefault(e[0], B.Bsa(e[0]))
            os.makedirs(self.cache, exist_ok=True); open(p, "wb").write(b.read(e[1]))
        return p

    def rgba(self, tex, size=None):
        """RGBA float [0, 1] of a preset texture (cached), resized to size (w, h); None when missing"""
        key = (tex.lower(), size)
        if key in self._img: return self._img[key]
        p = self.find(game_path(tex)); a = None
        if p:
            try:
                img = Image.fromarray(MK.read_rgba(p))
                if size and img.size != size: img = img.resize(size, Image.BILINEAR)
                a = np.asarray(img, np.float32) / 255.0
            except Exception as exc: self.log("could not read %s: %s" % (tex, exc))
        else: self.log("not found in the load order: " + tex)
        if len(self._img) > 64: self._img.clear()
        self._img[key] = a; return a

    def edids(self, plugin, ids):
        """EditorIDs of the records with these (24-bit) form ids in a plugin"""
        if plugin not in self._edid:
            m = {}; p = None
            try: hit = self.ml.find(plugin); p = hit[1] if hit else None
            except Exception: pass
            if p is None:
                try:
                    gd = self.ml.data_dir(); q = os.path.join(gd, plugin) if gd else None; p = q if q and os.path.exists(q) else None
                except Exception: p = None
            if p:
                try: m = _plugin_edids(p)
                except Exception as exc: self.log("could not read %s: %s" % (plugin, exc))
            self._edid[plugin] = m
        return [self._edid[plugin][i] for i in ids if i in self._edid[plugin]]


def _plugin_edids(path):
    """{form id & 0xFFFFFF: EditorID} of a plugin's HDPT records (uncompressed records only; head parts are never compressed)"""
    import struct
    b = open(path, "rb").read(); out = {}; o = 0; n = len(b)
    while o + 24 <= n:
        typ = b[o:o + 4]; size = struct.unpack_from("<I", b, o + 4)[0]
        if typ == b"GRUP": o += 24; continue
        flags, fid = struct.unpack_from("<II", b, o + 8)
        if typ == b"HDPT" and not flags & 0x40000:
            q = o + 24; end = q + size
            while q + 6 <= end:
                st = b[q:q + 4]; ss = struct.unpack_from("<H", b, q + 4)[0]
                if st == b"EDID": out[fid & 0xFFFFFF] = b[q + 6:q + 6 + ss].rstrip(b"\0").decode("latin1"); break
                q += 6 + ss
        o += 24 + size
    return out


# ----------------------------------------------------------------------------------------------------------------------------- the pictures
def _soft(b, t): return b * b + 2.0 * t * b * (1.0 - b)


def _mask(rgba):
    """a tint mask: brightness x alpha. The vanilla masks are grey in RGB with a full alpha; RaceMenu tint pictures are white (or grey) with the shape in
    the alpha. An empty mask (the vanilla nose mask: black RGB, full alpha) must stay empty: alpha alone painted the nose tint over the whole face (11-12)."""
    return rgba[..., :3].mean(-1) * rgba[..., 3]


class Look:
    """a preset's look, prepared once per picture size: the face tint (skin tone + tints) and the face paint overlays merged into one layer. Missing files are
    listed in .missing (they are skipped, as the game would show nothing for them)."""

    def __init__(self, preset, resolver, off=()):
        """off: layers left out, ('tone', 0) / ('tint', i) / ('face', i) (i = the position in preset['tints'] / ['face'])"""
        self.p, self.R = preset, resolver; self._sizes = {}; self.missing = []; self.off = set(off)

    def _rgba(self, tex, size):
        a = self.R.rgba(tex, size)
        if a is None and tex not in self.missing: self.missing.append(tex)
        return a

    def _prepared(self, size):
        if size not in self._sizes:
            W, H = size; T = np.empty((H, W, 3), np.float32); T[:] = 0.5 if ("tone", 0) in self.off else self.p["tone"]     # 0.5 = neutral (the shader leaves the skin as it is)
            for i, (tex, c, a) in enumerate(self.p["tints"]):
                if ("tint", i) in self.off: continue
                m = self._rgba(tex, size)
                if m is None: continue
                w = (_mask(m) * a)[..., None]; T = T * (1.0 - w) + c * w
            C = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
            for i, (tex, c, op) in enumerate(self.p["face"]):
                if ("face", i) in self.off: continue
                o = self._rgba(tex, size)
                if o is None: continue
                w = np.clip(o[..., 3] * op, 0, 1); C = np.clip(1.01171875 * _soft(o[..., :3], c), 0, 1) * w[..., None] + C * (1 - w[..., None]); A = w + A * (1 - w)
            if len(self._sizes) > 2: self._sizes.clear()
            self._sizes[size] = (T, C, A)
        return self._sizes[size]

    def head(self, diffuse, max_size=2048):
        """the head diffuse (uint8 RGB) as the game shows it with this preset -> uint8 RGB (at most max_size)"""
        img = Image.fromarray(np.asarray(diffuse)[..., :3])
        if max(img.size) > max_size: img = img.resize((max_size, max_size * img.size[1] // img.size[0]), Image.LANCZOS)
        T, C, A = self._prepared(img.size); D = np.asarray(img, np.float32) / 255.0
        F = np.clip(_soft(D, T), 0.0, 1.0) * (1 - A[..., None]) + C
        return (np.clip(F, 0, 1) * 255.0 + 0.5).astype(np.uint8)

    def lekku(self, diffuse):
        return lekku_diffuse(diffuse, dict(self.p, tone=np.full(3, 0.5, np.float32))) if ("tone", 0) in self.off else lekku_diffuse(diffuse, self.p)


def layer_list(preset, resolver):
    """the preset's face layers for the layer list: [dict(key, kind, name, rgb, amount, found)]"""
    out = [dict(key=("tone", 0), kind="Skin tone", name="", rgb=preset["tone"], amount=1.0, found=True)]
    for i, (tex, c, a) in enumerate(preset["tints"]):
        out.append(dict(key=("tint", i), kind="Tint", name=os.path.splitext(os.path.basename(tex.replace(chr(92), "/")))[0], tex=tex, rgb=c, amount=a,
                        found=resolver.find(game_path(tex)) is not None))
    for i, (tex, c, op) in enumerate(preset["face"]):
        out.append(dict(key=("face", i), kind="Face paint", name=os.path.splitext(os.path.basename(tex.replace(chr(92), "/")))[0], tex=tex, rgb=c, amount=op,
                        found=resolver.find(game_path(tex)) is not None))
    return out


def head_diffuse(diffuse, preset, resolver, max_size=2048):
    return Look(preset, resolver).head(diffuse, max_size)


def lekku_diffuse(diffuse, preset):
    """the lekku colour texture with the skin tone (skin-tint head part)"""
    D = np.asarray(diffuse, np.float32)[..., :3] / 255.0
    return (np.clip(1.01171875 * _soft(D, preset["tone"]), 0, 1) * 255.0 + 0.5).astype(np.uint8)


def marking_layers(preset, hair, resolver, size=(MK.TEX_W // 2, MK.TEX_H // 2)):
    """the hair's three marking layers -> [(rgb (3,), coverage HxW float)], layer 1 first (drawn first; 3 on top)"""
    L = preset["lekku"].get(hair) or preset["items"] or {}; out = []
    for n in sorted(L):
        lay = L[n]
        if _blank(lay["texture"]): continue
        a = resolver.rgba(lay["texture"], size)
        if a is None: continue
        col = np.clip(lay["colour"] + lay["glow"] * lay["glow_mult"], 0, 1)
        out.append((n, col, a[..., 3] * lay["alpha"], lay["texture"], lay["alpha"]))
    return out


def composite_marks(layers, design=None, design_rgb=None, replace=None, size=(MK.TEX_W // 2, MK.TEX_H // 2), box=None):
    """RGBA uint8 of the markings preview: the preset's layers (layer 'replace' swapped for the design) and the design on top when it replaces none.
    box = (x0, y0, x1, y1): that part only (the design is already cut to it, the layers are whole)"""
    W, H = size if box is None else (box[2] - box[0], box[3] - box[1]); sl = np.s_[:, :] if box is None else np.s_[box[1]:box[3], box[0]:box[2]]; C = [np.zeros((H, W), np.float32) for _ in range(3)]; A = np.zeros((H, W), np.float32); done = False
    seq = []
    for n, col, cov, *_ in layers:
        if replace == n and design is not None: seq.append((design_rgb, design)); done = True
        else: seq.append((col, cov[sl]))
    if design is not None and not done: seq.append((design_rgb, design))
    for col, cov in seq:                                                           # 'over' compositing, premultiplied; a channel at a time (contiguous: ~4x faster)
        if not cov.any(): continue
        a = np.clip(cov, 0, 1).astype(np.float32, copy=False); r = 1 - a
        for k in range(3): C[k] = np.float32(col[k]) * a + C[k] * r
        A = a + A * r
    D = np.where(A > 1e-6, A, np.float32(1)); out = np.empty((H, W, 4), np.uint8)
    for k in range(3): out[..., k] = (np.clip(C[k] / D, 0, 1) * 255 + 0.5).astype(np.uint8)
    out[..., 3] = (np.clip(A, 0, 1) * 255 + 0.5).astype(np.uint8)
    return out


def presets_folders(setup):
    """the folders presets are in (SKSE/Plugins/CharGen/Presets in the load order: MO2 overwrite + mods, or Data)"""
    out = []
    for _, d in getattr(setup, "mods", []) or []:
        p = os.path.join(d, "SKSE", "Plugins", "CharGen", "Presets")
        if os.path.isdir(p): out.append(p)
    try:
        gd = setup.data_dir(); p = os.path.join(gd, "SKSE", "Plugins", "CharGen", "Presets") if gd else None
        if p and os.path.isdir(p): out.append(p)
    except Exception: pass
    return out
