#!/usr/bin/env python3
"""
studio_core - the headless engine of the Twi'lek Skin Studio.

For ONE skin set (a female and/or a male head: diffuse + model-space normal map + _s + _sk) it produces everything the Twi'lek needs from that set:

  female  femalehead.dds / _msn / _s / _sk   ear removed from the maps, ear normals baked, shading seam to the lekku removed ("as if the lekku were attached")
          FemaleLekku.dds                    lekku color matched to the head
  male    malehead.dds / _msn / _s / _sk     the user's male head maps (copied) with the seam shading baked into the normal map
          MaleLekku.dds                      lekku color matched to the male head

The work is split so that a viewer can stay live:
  prepare(sex)        the expensive, color-independent part (female: ear clean + ear normal bake, seconds to a minute) - run once per set of input files
  blend(sex, ...)     the seam blend of the head normal map toward the lekku shell normals - a few seconds, depends on radius / strength / shell choice
  color(sex, ...)    lekku color from the head color: gain (auto x manual), saturation, brightness - instant
  write(sex, out)     full-resolution BC7/BC1 files via texconv
"""
import json, os, shutil, sys, threading
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FACE = os.path.normpath(os.path.join(HERE, "..", "twilek_face_tool"))
sys.path.insert(0, FACE)
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FROZEN = bool(getattr(sys, "frozen", False))                                              # running as the packaged TwilekSkinStudio.exe
if FROZEN: ROOT = os.path.dirname(os.path.abspath(sys.executable))                       # the exe's folder holds data/, bin/ and work/ (nothing is written anywhere else)
APP = ROOT if FROZEN else HERE                                                           # the program's own folder
WORK = os.path.join(APP, "work")                                                         # temporary storage: vanilla head meshes read from the BSA, ear masks, the settings file
BUNDLED_TEXCONV = os.path.join(ROOT, "bin", "texconv.exe")
import twilek_face_tool as F
import twilek_skin_match as SM
import lekku_snap as LS

DEFAULT_TEXCONV = "E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
HEAD_TR = np.array([-0.00025573611492291093, -1.5475261211395264, 120.34358215332031])      # world frame of the High Poly Head meshes -> the head-local frame of the vanilla heads and the shells
PLUGIN = "Weak1ing's Twi'lek Race.esp"


def find_mod():
    """the Twi'lek Race 2.0 install (TWILEK_MOD, or the Studio placed inside it: <mod>/tools/Twilek Skin Studio; normally the Auto button finds it in the mod manager / game). Its meshes and textures are
    the Studio's references: the lekku shells, the lekku color and normal maps, the head the installed lekku were matched to."""
    for c in (os.environ.get("TWILEK_MOD"), os.path.normpath(os.path.join(APP, "..", ".."))):
        if c and os.path.exists(os.path.join(c, PLUGIN)): return c
    return None


MOD = find_mod()


def head_bone_verts(shape, fallback=None):
    """a head mesh in head-local space = NPC Head bone space, through the shape's own skin-to-bone transform, as the game places it next to the lekku (LS.to_head is the
    lekku's). Both male heads are turned 0.6 degrees against their nif frame: 0.1 units at the hairline, as much as the lekku's clearance there (2026-10-25)."""
    V = np.array(shape.verts, float)
    try:
        x = shape.get_shape_skin_to_bone("NPC Head [Head]")
        return V @ np.array(x.rotation, float).T * float(x.scale) + np.array(list(x.translation), float)
    except Exception:
        return V if fallback is None else V + fallback


def mod_assets(mod):
    """the reference files inside a Twi'lek Race 2.0 install"""
    m = mod or ""; tw = lambda *p: os.path.join(m, "textures", "Twilek", *p); me = lambda *p: os.path.join(m, "meshes", "Twilek", *p)
    return {"female_shell_nif": me("LynMeLekku.nif"), "female_shell_dir": me("Styles"), "male_shell_dir": me("Male"),
            "female_lekku": tw("FemaleLekku.dds"), "male_lekku": tw("MaleLekku.dds"), "female_lekku_n": tw("FemaleLekku_n.dds"), "male_lekku_n": tw("MaleLekku_n.dds"),
            "female_head_ref": tw("femalehead.dds"), "male_head_ref": tw("malehead.dds")}


def _first(*paths):
    for p in paths:
        if p and os.path.exists(p): return p
    return paths[0]


def default_cfg():
    """Settings: the reference files of the Twi'lek Race 2.0 install the Studio sits in (MOD), plus the original head shape the Studio reshapes the ears of."""
    return {
        "texconv": _first(BUNDLED_TEXCONV, DEFAULT_TEXCONV, shutil.which("texconv") or "texconv.exe"),
        "pynifly": None,
        "setup": None,                                                                       # the load order Auto reads: {"kind", "path", "profile"} (modlist.open_setup); None = where the Studio is installed
        "extra_setups": [],                                                                  # folders added by hand to the load order list
        "lekku_size": 8192,                                                                  # the lekku colour's size: 8192 (default since 1.2.0: the mod's lekku are 8K) or 4096
        "lekku_size_chosen": False,                                                          # True once picked in Settings (an older saved 4096 default is not kept)
        "out_dir": os.path.join(ROOT, "skin_out", "studio"),
        "assets": dict({
            # the Twi'lek head BEFORE the ear reshape (the Studio reshapes the ears itself and bakes their normals; the mod ships the reshaped head)
            "female_head_nif": _first(os.path.join(ROOT, "data", "Twi'lekFHead.nif"), os.path.join(ROOT, "_CONVERTED_BACKUP", "meshes", "Twilek", "Twi'lekFHead.nif")),
            "female_head_hd_nif": os.path.join(ROOT, "Reference Assets", "HD High Poly Head", "05 Female UV", "meshes", "KL", "High Poly Head", "femalehead.nif"),
            "vanilla_female_head_nif": _first(os.path.join(WORK, "ref", "femalehead.nif"), os.path.join(ROOT, "Reference Assets", "Vanilla Head", "femalehead.nif")),
            "male_head_nif": _first(os.path.join(WORK, "ref", "malehead.nif"), os.path.join(ROOT, "Reference Assets", "Vanilla Male", "malehead.nif")),
            "male_head_hd_nif": os.path.join(ROOT, "Reference Assets", "HD High Poly Head", "01 Loose", "meshes", "KL", "High Poly Head", "malehead.nif"),
        }, **mod_assets(MOD)),
        "female": {"enabled": True, "head_dir": "", "files": {}, "sources": {}, "shell": "BackLong", "ear_manual": False, "ear_mask_path": "", "ear_manual_mode": "replace", "hd": False, "ear_detect": True, "ear_inpaint": 10.0, "clean_s_sk": True,
                  "transition": 0.0, "transition_reach": 10.0, "transition_smooth": 6.0, "transition_detail": 0.0, "lekku_grain": 0.0, "regional": 0.0, "regional_width": 6.0, "blend": True, "blend_radius": 3.0, "blend_strength": 0.9, "gain_mult": [1.0, 1.0, 1.0], "saturation": 1.0, "brightness": 1.0},
        "male": {"enabled": True, "head_dir": "", "files": {}, "sources": {}, "hd": False, "shell": "MaleBackRegular",
                 "transition": 0.0, "transition_reach": 10.0, "transition_smooth": 6.0, "transition_detail": 0.0, "lekku_grain": 0.0, "regional": 0.0, "regional_width": 6.0, "blend": True, "blend_radius": 3.0, "blend_strength": 0.9, "gain_mult": [1.0, 1.0, 1.0], "saturation": 1.0, "brightness": 1.0},
    }


def merge_cfg(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict): merge_cfg(base[k], v)
        else: base[k] = v
    return base


OBSOLETE_ASSETS = ("lekku_texture", "lekku_normal")                                         # the original-layout lekku color / normal map (Studio before 2026-10-16)
# TEMPORARY (2026-11-13): the viewers show the load order's winning lekku normal map instead of the one in Twi'lek Race 2.0, because the smooth base
# (no crease rings) is only in the TEST markings mod so far. Normally the Studio must use the included reference (patches can sit on patches).
# Set to False (or remove) once the release ships the smooth FemaleLekku_n / MaleLekku_n inside Twi'lek Race 2.0.
TEMP_LEKKU_N_FROM_LOAD_ORDER = False                                                    # off since 11-13 late: JOJ's Twi'lek Race 2.0 has the smooth maps now
OBSOLETE_DATA = ("female_shells", "male_shells", "LynMeLekku.nif", "lekku_colour_base.dds", "LynMeLekku.dds", "LynMeLekku_n.DDS")   # copies the Studio used to carry


FALLBACK = _first(os.path.join(ROOT, "data", "fallback"), os.path.join(HERE, "..", "data", "studio_fallback"))
FALLBACK_FILES = {"female": ("FemaleLekku.png", "femalehead_mean.png"), "male": ("MaleLekku.png", "malehead_mean.png")}


def use_fallback(a):
    """an install without skin textures (installer option 'None (Skin Studio textures)') has no lekku color and no head it was matched to: use the Studio's own
    pair (tools/studio_fallback.py: the lekku color at 1024 px - only its smoothed tone is used - and the matched head's mean face color). Changes `a` in place
    (always both files of a sex, they belong together). -> the sexes switched to the fallback"""
    out = []
    for sex, (lk, hd) in FALLBACK_FILES.items():
        k1, k2 = sex + "_lekku", sex + "_head_ref"
        if os.path.exists(a.get(k1) or "") and os.path.exists(a.get(k2) or ""): continue
        f1, f2 = os.path.join(FALLBACK, lk), os.path.join(FALLBACK, hd)
        if os.path.exists(f1) and os.path.exists(f2): a[k1], a[k2] = f1, f2; out.append(sex)
    return out


def load_cfg(path=None):
    """defaults + the saved settings. Saved reference paths that no longer exist or point at the copies the Studio used to carry fall back to the install's files."""
    c = default_cfg(); d = c["assets"]
    if path and os.path.exists(path):
        saved = json.load(open(path, encoding="utf8")); a = saved.get("assets") or {}
        for k in list(a):
            v = a[k]; old_copy = isinstance(v, str) and any(os.path.normcase(os.path.join(ROOT, "data", x)) in os.path.normcase(v) for x in OBSOLETE_DATA)
            if k in OBSOLETE_ASSETS or not isinstance(v, str) or (not os.path.exists(v) and os.path.exists(d.get(k, ""))) or old_copy: a.pop(k)
        saved.get("female", {}).pop("aayla", None)
        if not saved.get("lekku_size_chosen"): saved.pop("lekku_size", None)                  # 1.2.0: the 4K default of older settings -> the new 8K default
        merge_cfg(c, saved)
    use_fallback(c["assets"])
    return c


def save_cfg(c, path): json.dump(c, open(path, "w", encoding="utf8"), indent=2)


# ---------------------------------------------------------------------------------------------- small helpers
def read_rgb(path): return np.asarray(Image.open(path).convert("RGB"))


def head_files_for(cfg, sex):
    """the four head maps of a sex: explicit paths (from the modlist auto-detect, one per map, possibly from different mods) or the ones found in the chosen folder"""
    c = cfg[sex]; f = c.get("files") or {}
    if f.get("diffuse"): return {k: (f.get(k) if f.get(k) and os.path.exists(f.get(k)) else None) for k in ("diffuse", "msn", "s", "sk")}
    return find_head_files(c["head_dir"], sex)


def find_head_files(folder, sex):
    """The four head maps of a skin set in `folder` (case-insensitive): {diffuse, msn, s, sk} -> path or None."""
    stem = "femalehead" if sex == "female" else "malehead"
    out = {"diffuse": None, "msn": None, "s": None, "sk": None}
    if not folder or not os.path.isdir(folder): return out
    names = {f.lower(): f for f in os.listdir(folder)}
    for key, suf in (("diffuse", ""), ("msn", "_msn"), ("s", "_s"), ("sk", "_sk")):
        for ext in (".dds", ".png", ".tga"):
            if stem + suf + ext in names: out[key] = os.path.join(folder, names[stem + suf + ext]); break
    return out


def down(rgb, size):
    if max(rgb.shape[:2]) <= size: return rgb
    return np.asarray(Image.fromarray(rgb).resize((size, size) if rgb.shape[0] == rgb.shape[1] else (size, int(rgb.shape[0] * size / rgb.shape[1])), Image.LANCZOS))


# ---------------------------------------------------------------------------------------------- auto-detect from a deployed modlist
def auto_detect(cfg, cache_dir, log=print, start=None):
    """Fill the settings from the setup this program is installed in (Mod Organizer 2, Vortex, or the game folder without a mod manager; modlist.find_setup): the head maps
    that WIN in the game (per map), texconv, the Twi'lek mod's lekku meshes, High Poly Head if the HD head is installed, the vanilla head meshes (read from the game's BSA once)
    and the output folder. Returns a list of report lines; the cfg is changed in place."""
    import modlist as M
    rep = []; chosen = cfg.get("setup")
    if chosen and os.path.exists(chosen.get("path") or ""): ml = M.open_setup(chosen["kind"], chosen["path"], chosen.get("profile") or None)     # picked in the Load order bar
    else: chosen = None; ml = M.find_setup(start or APP)
    if not ml: return ["No Mod Organizer 2 instance, Vortex staging folder or game Data folder found above " + (start or APP) + " - choose one in the Load order bar (Add…), or choose the folders by hand."]
    rep.append("%s: %s" % (ml.kind, ml.where))
    gd = ml.data_dir()
    for sex in ("female", "male"):
        found = ml.head_files(sex); c = cfg[sex]
        if gd and len(found) < 4:                                                                # maps no mod supplies loose: the game's own, from its BSAs (as in game; 2026-10-24)
            try:
                for k, v in M.game_head_files(gd, sex, os.path.join(cache_dir, "game_skin"), log=log).items(): found.setdefault(k, v)
            except Exception as e: rep.append("%s head: the game's own head maps could not be read (%s)" % (sex, e))
        if not found.get("diffuse") or not found.get("msn"):
            rep.append("%s head: no skin set in the game provides %shead.dds + _msn.dds" % (sex, sex)); c["enabled"] = False; continue
        c["files"] = {k: v[1] for k, v in found.items()}; c["sources"] = {k: v[0] for k, v in found.items()}; c["head_dir"] = os.path.dirname(found["diffuse"][1]); c["enabled"] = True
        names = sorted(set(c["sources"].values())); rep.append("%s head maps: %s" % (sex, ", ".join(names)) + ("" if len(found) == 4 else "   (missing: %s)" % ", ".join(k for k in ("diffuse", "msn", "s", "sk") if k not in found)))
    tc = BUNDLED_TEXCONV if os.path.exists(BUNDLED_TEXCONV) else ml.find_texconv_any()
    if tc: cfg["texconv"] = tc; rep.append("texconv: " + tc)
    else: rep.append("texconv.exe not found: set it in Settings (DirectXTex, https://github.com/microsoft/DirectXTex/releases)")
    a = cfg["assets"]
    mod = ml.twilek_mod(PLUGIN) if isinstance(ml, M.VortexSetup) or chosen else (MOD or ml.twilek_mod(PLUGIN))     # Vortex: the staging copy (a deployed Studio output may replace the textures in Data)
    if mod:                                                                                   # the lekku meshes / textures of the Twi'lek mod ITSELF (not of the Studio's output mod, which overrides them in game)
        a.update(mod_assets(mod))
        for k, rel in (("male_shell_dir", "meshes/Twilek/Male/MaleBackRegular.nif"), ("female_shell_dir", "meshes/Twilek/Styles/BackLong.nif")):   # the lekku meshes that win (a patch / test mod below Twi'lek Race 2.0)
            w = ml.find(rel)
            if w and os.path.normcase(os.path.dirname(w[1])) != os.path.normcase(a[k]): a[k] = os.path.dirname(w[1]); rep.append("lekku meshes (%s): from %s" % (k.split("_")[0], w[0]))
        rep.append("Twi'lek Race 2.0: %s (lekku meshes, lekku color + normal maps, the installed heads)" % mod)
        if isinstance(ml, M.PlainSetup):                                                      # the output overwrites these in the game folder: work from copies kept before the first build
            keys = ("female_lekku", "male_lekku", "female_lekku_n", "male_lekku_n", "female_head_ref", "male_head_ref")
            a.update(M.keep_originals({k: a[k] for k in keys}, os.path.join(WORK, "originals"), log=log)); rep.append("reference textures: the originals kept in " + os.path.join(WORK, "originals"))
    else: rep.append("Twi'lek Race 2.0 was not found (the plugin %s): the Studio needs it installed (and enabled) in the same mod manager / game" % PLUGIN)
    fb = use_fallback(a)
    if fb: rep.append("Twi'lek Race 2.0 has no %s skin textures installed (installer option 'None'): the lekku color starts from the Studio's built-in reference" % " and ".join(fb))
    if ml.find("meshes/Twilek/Twi'lekFHeadHD.nif"):
        h = ml.find("meshes/KL/High Poly Head/femalehead.nif")
        if h: a["female_head_hd_nif"] = h[1]; cfg["female"]["hd"] = True; rep.append("HD head: Twi'lek HD head + High Poly Head found ('%s') -> HD variant on" % h[0])
        else: rep.append("HD head installed but High Poly Head's femalehead.nif was not found: HD variant off")
    else: cfg["female"]["hd"] = False
    mh = ml.find("meshes/KL/High Poly Head/malehead.nif")
    if mh: a["male_head_hd_nif"] = mh[1]; cfg["male"]["hd"] = True; rep.append("male head: High Poly Head found ('%s') -> HD male head on" % mh[0])
    else: cfg["male"]["hd"] = False
    dd = ml.data_dir()
    try:
        if dd:
            ref = M.extract_vanilla_heads(dd, cache_dir, log=log); a["vanilla_female_head_nif"] = ref["female"]; a["male_head_nif"] = ref["male"]; rep.append("vanilla head meshes: " + cache_dir)
        else: rep.append("game Data folder not found" + (" (gamePath in ModOrganizer.ini)" if isinstance(ml, M.ModList) else ""))
    except Exception as e: rep.append("vanilla head meshes: %s" % e)
    if isinstance(ml, M.PlainSetup):                                                          # no mod manager: replace the Twi'lek Race 2.0 textures in place (user, 2026-10-26) - wherever that
        cfg["out_dir"] = mod or ""                                                            # install is; never a folder left over from another setup (a Vortex staging folder kept the output)
        rep.append("output: %s" % ("%s  (the Twi'lek Race 2.0 textures are replaced in place; the originals are kept in %s)" % (mod, os.path.join(WORK, "originals")) if mod else
                   "none - Twi'lek Race 2.0 was not found in this game folder (choose the output folder by hand)"))
    elif ml.output_dir(): cfg["out_dir"] = ml.output_dir(); rep.append("output: %s  (%s)" % (cfg["out_dir"], ml.output_note))
    return rep


def _locked(fn):
    def w(self, *a, **k):
        with self.lock: return fn(self, *a, **k)
    w.__name__ = fn.__name__; w.__doc__ = fn.__doc__; return w


class SeamBlend:
    """The geometry half of the 'as if the lekku were attached' normal-map blend, computed once per (head, shell, map size): for every head-map texel within `reach` of the shell it keeps the texel,
    the smooth head normal there and the shell normal (twilek_skin_match.ShellField: smooth, hairline band only). apply(radius, strength) is then a few vector operations, so the sliders can be live.
    The turn of a head normal is limited softly (SM.cap_turn): where the shell stands off the head a full turn made ridges."""

    def __init__(self, Q, T, UV, gid, SP, SN, H, W, reach=4.5, sample_arc=None, legacy=False):
        self.legacy = legacy; field = SM.ShellField(SP, SN, sample_arc, legacy); tree = field.tree
        Nh = F.welded_normals(Q, T, gid, smooth_iters=3, nbr=F.group_adjacency(gid, T))
        dv, _ = tree.query(Q); active = np.where((dv[T] < reach + 1.5).any(1))[0]
        px, py = UV[:, 0] * W, UV[:, 1] * H; flat, pos, nh = [], [], []
        for i in active:
            t = T[i]; x, y = px[t], py[t]
            x0, x1 = int(max(0, np.floor(x.min() - 1))), int(min(W - 1, np.ceil(x.max() + 1))); y0, y1 = int(max(0, np.floor(y.min() - 1))), int(min(H - 1, np.ceil(y.max() + 1)))
            ix, iy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); gx, gy = ix + 0.5, iy + 0.5
            dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(dd) < 1e-9: continue
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd; l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd; l2 = 1 - l0 - l1
            m = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not m.any(): continue
            c0, c1, c2 = [np.clip(a, 0, 1) for a in (l0, l1, l2)]; sm = c0 + c1 + c2; c0, c1, c2 = c0 / sm, c1 / sm, c2 / sm
            pos.append((c0[..., None] * Q[t[0]] + c1[..., None] * Q[t[1]] + c2[..., None] * Q[t[2]])[m])
            n_ = (c0[..., None] * Nh[t[0]] + c1[..., None] * Nh[t[1]] + c2[..., None] * Nh[t[2]])[m]; nh.append(n_ / np.maximum(np.linalg.norm(n_, axis=-1, keepdims=True), 1e-9))
            flat.append((iy * W + ix)[m])
        if not flat:
            self.flat = np.zeros(0, np.int64); self.nh = np.zeros((0, 3)); self.d = np.zeros(0); self.sn = np.zeros((0, 3)); self.shape = (H, W); return
        flat, pos, nh = np.concatenate(flat), np.concatenate(pos), np.concatenate(nh); d0, _ = tree.query(pos, workers=-1); keep = d0 < reach
        flat, pos, nh = flat[keep], pos[keep], nh[keep]; d, sn = field.query(pos, nh)
        self.flat, self.nh, self.d, self.sn, self.shape = flat, nh, d, sn, (H, W)

    def apply(self, msn, radius, strength):
        H, W = self.shape
        if msn.shape[:2] != (H, W): raise ValueError("normal map size differs from the cached blend")
        sel = self.d < radius
        if not sel.any() or strength <= 0: return msn, 0
        flat, nh, d, sn = self.flat[sel], self.nh[sel], self.d[sel], self.sn[sel]
        px = msn.reshape(-1, 3)[flat].astype(np.float32) / 255 * 2 - 1; o = np.stack([px[:, 0], px[:, 2], px[:, 1]], -1); o /= np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-6)
        w = (strength * F.sstep((radius - d) / radius))[:, None]; tgt = nh * (1 - w) + sn * w; tgt /= np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-9)
        if not self.legacy: tgt = SM.cap_turn(nh, tgt)
        res = F.rotate_to(o, nh, tgt); enc = np.clip(np.rint((np.stack([res[:, 0], res[:, 2], res[:, 1]], -1) * .5 + .5) * 255), 0, 255).astype(np.uint8)
        out = np.ascontiguousarray(msn).copy(); out.reshape(-1, 3)[flat] = enc
        return out, int(len(flat))


def read_dds(path):
    """RGB of a .dds (texconv), or of any image PIL reads"""
    if path.lower().endswith(".dds"):
        import lekku_tex as LT
        return LT.read_dds(path)
    return read_rgb(path)


def tangents(X, T, UV, N):
    """per-vertex tangent frame for the lekku normal map: (V, 4) = tangent (along +u) + handedness (the bitangent along +v = image rows down, DirectX like Skyrim)"""
    X, UV, N = np.asarray(X, float), np.asarray(UV, float), np.asarray(N, float); T = np.asarray(T)
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; w0, w1, w2 = UV[T[:, 0]], UV[T[:, 1]], UV[T[:, 2]]
    e1, e2, d1, d2 = p1 - p0, p2 - p0, w1 - w0, w2 - w0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)[:, None]
    tu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; tv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    Tu = np.zeros_like(X); Tv = np.zeros_like(X)
    for k in range(3): np.add.at(Tu, T[:, k], tu); np.add.at(Tv, T[:, k], tv)
    n = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    t = Tu - n * (Tu * n).sum(1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    w = np.where((np.cross(n, t) * Tv).sum(1) < 0, -1.0, 1.0)
    return np.hstack([t, w[:, None]])


# ---------------------------------------------------------------------------------------------- the female head preparation, cached on disk (2026-11-23)
# SM.prepare (ear detection, ear fill, ear normal bake) takes ~20 s for a 4K skin set and gives the same result until an input changes. The result is kept in
# work/cache and reused when the key matches: every input file's size + modification time, the profile settings prepare reads, and the code that computes it
# (the source files; in the packaged exe the exe itself). Anything else -> computed again and the cache replaced. TWILEK_NO_PREP_CACHE=1 switches it off.
PREP_CACHE_VERSION = 1
PREP_CODE = ("twilek_skin_match", "twilek_ear_detect", "twilek_face_tool", "make_hd_head", "lekku_snap")
PREP_UNUSED = ("lekku", "_path", "_base", "name", "texconv", "lekku_nif")                     # profile keys prepare does not read (colour / output settings)
PREP_MSN_UNUSED = ("lekku_blend", "blend_radius", "blend_strength")                            # the seam blend is stage 2
# where: the packaged Studio keeps everything in its own work/ folder; run from source (the project folder, which a sync client mirrors and locks) the ~270 MB
# cache goes to the local app data instead
PREP_CACHE_DIR = os.path.join(WORK, "cache") if FROZEN else os.path.join(os.environ.get("LOCALAPPDATA") or WORK, "Twilek Skin Studio", "cache")


def _code_sig():
    import hashlib, importlib.util
    h = hashlib.sha1(b"prep %d" % PREP_CACHE_VERSION)
    for m in PREP_CODE:
        sp = importlib.util.find_spec(m); f = sp.origin if sp else None
        if f and f.endswith(".py") and os.path.isfile(f):
            with open(f, "rb") as fh: h.update(fh.read())
        else: h.update(m.encode())
    if FROZEN:
        st = os.stat(sys.executable); h.update(b"exe %d %d" % (st.st_size, st.st_mtime_ns))
    return h.hexdigest()


def prep_key(p):
    """the cache key of SM.prepare(p): settings it reads + the stat of every file named in them + the code"""
    q = {k: v for k, v in p.items() if k not in PREP_UNUSED}
    q["msn"] = {k: v for k, v in (p.get("msn") or {}).items() if k not in PREP_MSN_UNUSED}
    files = {}
    def walk(v):
        if isinstance(v, dict):
            for x in v.values(): walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v: walk(x)
        elif isinstance(v, str) and os.path.isabs(v) and os.path.isfile(v):
            st = os.stat(v); files[os.path.normcase(os.path.abspath(v))] = [st.st_size, st.st_mtime_ns]
    walk(q)
    return json.dumps({"code": _code_sig(), "profile": q, "files": files}, sort_keys=True, default=str)


def prep_cached(p, compute, name, log=print):
    """compute() -> state, or the state kept in work/cache/<name>.pkl when its key matches prep_key(p)"""
    import pickle
    if os.environ.get("TWILEK_NO_PREP_CACHE"): return compute()
    path = os.path.join(PREP_CACHE_DIR, name + ".pkl")
    try: key = prep_key(p)
    except Exception as e: log("prepare cache: not used (%s)" % e); return compute()
    if os.path.exists(path):
        try:
            with open(path, "rb") as fh: k0 = pickle.load(fh); st = pickle.load(fh) if k0 == key else None    # the key first: a stale cache is not read further
            if st is not None: log("prepared head loaded from the cache (inputs unchanged)"); return st
            log("prepare cache: an input, a setting or the program changed - preparing again")
        except Exception as e: log("prepare cache: unreadable (%s) - preparing again" % e)
    st = compute()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
        with open(tmp, "wb") as fh: pickle.dump(key, fh, protocol=pickle.HIGHEST_PROTOCOL); pickle.dump(st, fh, protocol=pickle.HIGHEST_PROTOCOL)
        import time
        for i in range(20):                                                                   # a virus scanner / sync client may hold the fresh file for a moment
            try: os.replace(tmp, path); break
            except PermissionError:
                if i == 19: raise
                time.sleep(0.25)
    except Exception as e:
        log("prepare cache: not saved (%s)" % e)
        try: os.remove(path + ".tmp")
        except OSError: pass
    return st


class Session:
    """Holds the loaded geometry and the cached results of the stages for both sexes."""

    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.NifFile, self.NODEID_NONE = F.load_pynifly(cfg.get("pynifly"))
        self.state = {"female": None, "male": None}
        self.shell = {"female": None, "male": None}
        self.lock = threading.RLock()
        self._blenders = {}
        self._lekku_raw, self._bases, self._layers, self._ref_mean = {}, {}, {}, {}

    # ------------------------------------------------------------------------------- profiles / inputs
    def head_files(self, sex): return head_files_for(self.cfg, sex)

    def female_profile(self):
        c, a = self.cfg["female"], self.cfg["assets"]
        files = self.head_files("female")
        if not files["diffuse"]: raise ValueError("female head folder has no femalehead.dds")
        p = {"name": "studio_female", "_base": os.getcwd(), "_path": os.path.join(self.cfg["out_dir"], "female_profile.json"),
             "skin_dir": "",
             "head": {k: (os.path.abspath(v) if v else None) for k, v in files.items()},
             "original_head_nif": os.path.abspath(a["female_head_nif"]), "lekku_nif": os.path.abspath(a["female_shell_nif"]),
             "texconv": self.cfg["texconv"], "aayla_lekku": False, "clean_s_sk": bool(c["clean_s_sk"]), "ear_detect": bool(c["ear_detect"]), "ear_inpaint": float(c["ear_inpaint"]),
             "diffuse_bc7": bool(c["ear_detect"]), "ear_clean_radius": 3.8}
        if c["hd"]:
            p["hd"] = True; p["hd_head_nif"] = os.path.abspath(a["female_head_hd_nif"]); p["vanilla_head_nif"] = os.path.abspath(a["vanilla_female_head_nif"])
        elif c["ear_detect"] and os.path.exists(a["vanilla_female_head_nif"]): p["vanilla_head_nif"] = os.path.abspath(a["vanilla_female_head_nif"])
        if c.get("ear_manual") and c.get("ear_mask_path") and os.path.exists(c["ear_mask_path"]):          # the ear area painted by hand on the 3D view
            p["ear_manual_mask"] = os.path.abspath(c["ear_mask_path"]); p["ear_manual_mode"] = c.get("ear_manual_mode", "replace")
        for k, v in SM.DEFAULTS.items(): p.setdefault(k, dict(v) if isinstance(v, dict) else v)
        p["lekku"] = dict(SM.DEFAULTS["lekku"], gain_mult=list(c["gain_mult"]), saturation=c["saturation"], brightness=c["brightness"])
        p["msn"] = dict(SM.DEFAULTS["msn"], lekku_blend=bool(c["blend"]), blend_radius=c["blend_radius"], blend_strength=c["blend_strength"], ear_clean=bool(c["ear_detect"]))
        return p

    # ------------------------------------------------------------------------------- stage 1
    def _ensure_vanilla(self, sex):
        """the vanilla head meshes are read from the user's own Skyrim (Skyrim - Meshes0/1.bsa) the first time they are needed; returns a reason when that was not possible"""
        a = self.cfg["assets"]; key = "vanilla_female_head_nif" if sex == "female" else "male_head_nif"
        if os.path.exists(a[key]): return None
        try:
            import modlist as M
            base = M.find_instance(APP) or M.find_instance(HERE)
            if not base: return "no Mod Organizer 2 instance above the program folder, so your Skyrim Data folder is unknown"
            dd = M.ModList(base).data_dir()
            if not dd: return "the Skyrim Data folder was not found (gamePath in %s)" % os.path.join(base, "ModOrganizer.ini")
            ref = M.extract_vanilla_heads(dd, os.path.join(WORK, "ref"), log=self.log)
            a["vanilla_female_head_nif"] = ref["female"]; a["male_head_nif"] = ref["male"]; self.log("vanilla head meshes read from %s" % dd)
        except Exception as e: return "reading them from your Skyrim BSA failed: %s: %s" % (type(e).__name__, e)
        return None if os.path.exists(a[key]) else "they were not found in the game's BSA files"

    def check_assets(self, sex):
        a = self.cfg["assets"]
        if sex == "female" and os.path.basename(a["female_head_nif"]).lower().endswith("hd.nif"):      # the HD mesh was chosen where the STANDARD head (996 vertices) belongs: use the packaged one
            std = os.path.join(ROOT, "data", "Twi'lekFHead.nif")
            if os.path.exists(std): self.log("settings: 'Twi'lek female head' was the HD mesh; using the standard head %s" % std); a["female_head_nif"] = std
        if sex == "male" or self.cfg["female"]["ear_detect"]:
            why = self._ensure_vanilla(sex)
            if why: self.log("vanilla head meshes: " + why)
        need = {"female": ["female_head_nif", "female_shell_nif", "female_lekku", "female_head_ref"], "male": ["male_head_nif", "male_shell_dir", "male_lekku", "male_head_ref"]}[sex]
        miss = [a[k] for k in need if not os.path.exists(a.get(k) or "")]
        if miss and not MOD: miss.append("(the Studio reads the lekku meshes and textures of the installed Twi'lek Race 2.0: press Auto, or set them in Settings)")
        if sex == "female" and self.cfg["female"]["hd"] and not os.path.exists(a["female_head_hd_nif"]): miss.append(a["female_head_hd_nif"])
        if sex == "female" and self.cfg["female"]["ear_detect"] and not os.path.exists(a["vanilla_female_head_nif"]): miss.append(a["vanilla_female_head_nif"] + "   (vanilla female head: the Auto button reads it from your Skyrim BSA; or set the file in Settings; or switch the ear detection off)")
        if sex == "male" and self.cfg["male"].get("hd") and not os.path.exists(a["male_head_hd_nif"]): miss.append(a["male_head_hd_nif"] + "   (High Poly Head's male head, or switch the HD option off)")
        if sex == "male" and not os.path.exists(os.path.join(a["male_shell_dir"], self.cfg["male"]["shell"] + ".nif")): miss.append(os.path.join(a["male_shell_dir"], self.cfg["male"]["shell"] + ".nif"))
        if miss: raise ValueError("missing reference file(s):" + chr(10) + "  " + (chr(10) + "  ").join(miss) + chr(10) + "(the vanilla heads are read from your Skyrim BSA by the Auto button; every path can be set in Settings)")

    def prepare(self, sex, log=None):
        log = log or self.log
        self.check_assets(sex)
        with self.lock:
            if sex == "female":
                p = self.female_profile()
                st = prep_cached(p, lambda: SM.prepare(p, self.NifFile, bc7_diffuse=bool(p["diffuse_bc7"]), log=log), "prepare_female", log=log); st["profile"] = p
                st["head_file_dif"] = st["dif"]; self.state["female"] = st; self.shell["female"] = None
            else:
                c, a = self.cfg["male"], self.cfg["assets"]
                files = self.head_files("male")
                if not files["diffuse"]: raise ValueError("male head folder has no malehead.dds")
                if not files["msn"]: raise ValueError("male head folder has no malehead_msn.dds")
                if c.get("hd"):                                                  # High Poly Head male head: same UV layout
                    h = self.NifFile(a["male_head_hd_nif"]).shapes[0]; Q = head_bone_verts(h, -HEAD_TR); log("male head mesh: High Poly Head (%d vertices)" % len(Q))
                else:
                    h = self.NifFile(a["male_head_nif"]).shapes[0]; Q = head_bone_verts(h)
                T, UV = np.array(h.tris), np.array(h.uvs, float)
                dif, msn = read_rgb(files["diffuse"]), read_rgb(files["msn"])
                log("male head maps: diffuse %dx%d, normal map %dx%d" % (dif.shape[1], dif.shape[0], msn.shape[1], msn.shape[0]))
                out = {}
                for key, stem in (("diffuse", "malehead"), ("s", "malehead_s"), ("sk", "malehead_sk")):
                    if files[key]: out[stem] = ("copy", files[key])
                self.state["male"] = dict(out=out, msn=msn, dif=dif, Q=Q, T=T, UV=UV, gid=F.weld_groups(Q), files=files); self.shell["male"] = None
        return self.state[sex]

    # ------------------------------------------------------------------------------- shells
    def shell_geometry(self, sex, name=None):
        """(X head-local verts, N normals, T tris, UV) of the lekku shell used for the seam and for the viewer."""
        a, c = self.cfg["assets"], self.cfg[sex]
        if sex == "female":
            nm = name or c.get("shell") or "BackLong"; f = os.path.join(a.get("female_shell_dir", ""), nm + ".nif")                 # default Back Long (newer than Lyn Me; user 2026-10-22)
            if nm == "LynMeLekku" or not os.path.exists(f): f = a["female_shell_nif"]                            # the original shape (or a style that is not installed)
            sh = [s for s in self.NifFile(f).shapes if s.name == "Lekku"][0]
            X = np.array(sh.verts) * SM.SK + SM.TR; N = np.array(sh.normals)
        else:
            nm = name or c["shell"]; sh = [s for s in self.NifFile(os.path.join(a["male_shell_dir"], nm + ".nif")).shapes if s.name == "Lekku"][0]
            X = LS.to_head(sh.verts); N = np.array(sh.normals) @ LS.SKIN_R.T
        return X, N, np.array(sh.tris), np.array(sh.uvs, float)                           # the mod's lekku layout (lekku_uv), the same as the textures

    def samples(self, sex, name=None):
        key = (sex, name or self.cfg[sex].get("shell"))
        c = self.shell.get(sex)
        if c is None or c[0] != key:
            X, N, T, _ = self.shell_geometry(sex, name); self.shell[sex] = (key, SM.shell_samples(X, T, N))
        return self.shell[sex][1]

    # ------------------------------------------------------------------------------- stage 2
    def blender(self, sex, size=None):
        """cached SeamBlend for the current shell and map size (size = longest side to work at, None = the map's own size)"""
        st = self.state[sex]; msn = st["msn"]; H, W = msn.shape[:2]
        if size and max(H, W) > size: H, W = (size, size) if H == W else (int(H * size / max(H, W)), int(W * size / max(H, W)))
        key = (sex, self.cfg[sex].get("shell"), id(st), H, W); c = self._blenders.get(sex)
        if c is None or c[0] != key:
            sp = self.samples(sex); arcs = None
            try:
                X, N, Ts, _ = self.shell_geometry(sex); arcs = SM.sample_arcs(SM.shell_arc(X, Ts), Ts)
                if len(arcs) != len(sp[0]): arcs = None
            except Exception as e:
                self.log("seam blend: shell arcs unavailable (%s)" % e)
            self._blenders[sex] = (key, SeamBlend(st["Q"], st["T"], st["UV"], st["gid"], sp[0], sp[1], H, W, sample_arc=arcs, legacy=bool(os.environ.get("TWILEK_SEAM_LEGACY")))); c = self._blenders[sex]
        return c[1], (H, W)

    @_locked
    def blend(self, sex, radius=None, strength=None, size=None):
        """Head normal map with the lekku seam shading. size = work at reduced resolution (viewer); None = full size. -> (map, texels changed)"""
        st = self.state[sex]; c = self.cfg[sex]
        msn = st.get("msn")
        if msn is None: return None, 0
        r = c["blend_radius"] if radius is None else radius; s = c["blend_strength"] if strength is None else strength
        bl, (H, W) = self.blender(sex, size)
        if msn.shape[:2] != (H, W): msn = down(msn, max(H, W))
        if not c["blend"] or s <= 0: return msn, 0
        return bl.apply(msn, r, s)

    # ------------------------------------------------------------------------------- colour
    FULL = 4096                                                                                   # the size of the mod's lekku textures

    def lekku_base(self, sex, size):
        """the INSTALLED lekku color (the mod's FemaleLekku / MaleLekku.dds, in the mod's layout, matched to the installed head) smoothed per piece: tone and
        gradients only (its skin detail comes back from THIS head in detail_layer). float 0..255, size x size"""
        a = self.cfg["assets"]; key = (sex, a[sex + "_lekku"], size)
        if key not in self._bases:
            import lekku_color as LC
            if a[sex + "_lekku"] not in self._lekku_raw: self._lekku_raw[a[sex + "_lekku"]] = read_dds(a[sex + "_lekku"])
            self._bases[key] = LC.smooth_base(self._lekku_raw[a[sex + "_lekku"]], sex, size) * 255.0
        return self._bases[key]

    def detail_layer(self, sex, size):
        """this head's skin detail + the fold shading on the lekku (lekku_color, as in the mod's build), cached per head and size"""
        st = self.state[sex]; key = (sex, id(st), size)
        if key not in self._layers:
            import lekku_color as LC
            self.log("lekku skin detail from the %s head (%d) …" % (sex, size)); self._layers[key] = LC.detail_layer(st["dif"], sex, size)
        return self._layers[key]

    def auto_gain(self, sex):
        """the installed lekku match the installed head: scale them by how THIS head's face color differs from it (per channel)"""
        ref = self.cfg["assets"][sex + "_head_ref"]
        if ref not in self._ref_mean: self._ref_mean[ref] = F.face_mean(read_dds(ref))
        return F.face_mean(self.state[sex]["dif"]) / np.maximum(self._ref_mean[ref], 1e-3)

    def colour(self, sex, size=None, gain_mult=None, saturation=None, brightness=None, transition=None, reach=None, detail=None, grain=None, smooth=None, rgba=False,
               regional=None, regional_width=None):
        """-> (lekku color uint8 RGB (RGBA with rgba=True: transparent outside the pieces), final gain, auto gain); size None = the mod's texture size"""
        c = self.cfg[sex]; size = size or int(self.cfg.get("lekku_size") or self.FULL)              # settings 'lekku_size': 4096 (default) or 8192 (8K lekku, 11-23)
        auto = self.auto_gain(sex); g = auto * np.array(c["gain_mult"] if gain_mult is None else gain_mult, float)
        base = self.lekku_base(sex, size)
        out = SM.tweak(np.clip(base * g, 0, 255), c["saturation"] if saturation is None else saturation, c["brightness"] if brightness is None else brightness)
        st = c.get("transition", 0.0) if transition is None else transition; dt = c.get("transition_detail", 0.0) if detail is None else detail; gr = c.get("lekku_grain", 0.0) if grain is None else grain
        if st > 0 or dt > 0 or gr > 0:                                                                    # carry the head's colour and fine detail onto the base of the lekku
            try:
                tr = self.transition(sex, out.shape[0]); out = tr.apply(out, c.get("transition_reach", 10.0) if reach is None else reach, st, dt, grain=gr, smooth=c.get("transition_smooth", 6.0) if smooth is None else smooth)
            except Exception as e:
                self.log("transition skipped: %s" % e)
        import lekku_color as LC
        res = LC.compose(np.clip(out, 0, 255) / 255.0, self.detail_layer(sex, size))                  # + this head's skin detail and the folds: what the game shows
        rg = c.get("regional", 0.0) if regional is None else regional
        if rg > 0:                                                                                        # last: the lekku next to the seam recoloured region by region (studio_transition.regional)
            try:
                tr = self.transition(sex, size); rgw = c.get("regional_width", 6.0) if regional_width is None else regional_width
                res[..., :3] = np.clip(np.rint(tr.regional(res[..., :3], rg, rgw)), 0, 255).astype(np.uint8)
            except Exception as e:
                self.log("regional recoloring skipped: %s" % e)
        res = LC.sync_overlaps(res, sex)                                                                  # the layout's pieces agree where they overlap (no ring at the hairline cut, 11-15)
        return (res if rgba else np.ascontiguousarray(res[..., :3])), g, auto

    # ------------------------------------------------------------------------------- auto match
    AUTO_ADVANCED = {"transition": 1.0, "transition_reach": 25.0, "transition_smooth": 6.0, "transition_detail": 0.5, "lekku_grain": 0.5}                                        # (regional recoloring: off until it proves itself in game, 2026-10-26)

    def auto_match(self, sex, params=None, advanced=False, log=None, iters=5):
        """Match the lekku color to the head by itself - the 'Match by points' of the 3D view, but with the points chosen along the whole hairline:
          1. pairs: every lekku texel within ~3.5 units of the hairline that lies on the head is paired with the head color at its nearest head point; the texels are grouped in 3 unit cells
             along the hairline, one (lekku, head) pair per cell (trimmed: the lekku is blurred a little, the head color is the pore-free low frequency one)
          2. tone: lekku / head per channel, median over the pairs (pairs far from the median are dropped), the gains are multiplied by head / lekku; repeated until the two agree
          3. advanced (optional): Transition / reach / smooth / detail / grain are set to a natural look; the gains still come from step 2 (without transition)
        returns dict(gain_mult, ratio_before, ratio_after, pairs, kept, spread, clipped, settings)"""
        from scipy.ndimage import gaussian_filter
        log = log or self.log; c = self.cfg[sex]; p = dict(params or {})
        cur = np.array(p.get("gain_mult", c["gain_mult"]), float); sat = p.get("saturation", c["saturation"]); bri = p.get("brightness", c["brightness"])
        size = 1024; tr = self.transition(sex, size)
        for arc_max, d_max in ((3.5, 1.5), (6.0, 3.0), (10.0, 6.0)):
            band = (tr.arc >= 0.3) & (tr.arc <= arc_max) & (tr.hdist <= d_max)
            if int(band.sum()) >= 400: break
        if int(band.sum()) < 50: raise RuntimeError("could not find the hairline of the lekku on the head (%d texels)" % int(band.sum()))
        idx = tr.flat[band]; cell = np.floor(tr.pos[band] / 3.0).astype(np.int64)
        _, inv = np.unique(cell, axis=0, return_inverse=True); inv = inv.ravel(); n = int(inv.max()) + 1; cnt = np.bincount(inv, minlength=n).astype(float); okc = cnt >= 6
        Hc = np.stack([np.bincount(inv, tr.target[band][:, k], n) / np.maximum(cnt, 1) for k in range(3)], 1)
        before = after = None; kept = okc.copy(); spread = 0.0; clipped = False
        for it in range(iters):
            lk, _, _ = self.colour(sex, size=size, gain_mult=cur.tolist(), saturation=sat, brightness=bri, transition=0.0, detail=0.0, grain=0.0)
            L = F.gauss(lk[..., :3].astype(np.float32), 3.0).reshape(-1, 3)[idx]
            Lc = np.stack([np.bincount(inv, L[:, k], n) / np.maximum(cnt, 1) for k in range(3)], 1)
            q = np.log(np.maximum(Hc, 1.0) / np.maximum(Lc, 1.0))                                  # > 0: the lekku is too dark there
            m = np.median(q[okc], 0); dev = np.abs(q - m).max(1); mad = float(np.median(dev[okc])); kept = okc & (dev <= max(3.0 * mad, 0.02))
            r = np.exp(np.median(q[kept], 0)); spread = float(np.median(np.abs(q[kept] - np.log(r)).max(1)))
            if before is None: before = r.copy()
            after = r
            if float(np.max(np.abs(r - 1.0))) < 0.004: break
            new = np.clip(cur * r, 0.5, 1.6); clipped = clipped or bool(np.any(np.abs(new - cur * r) > 1e-9)); cur = new
        out = {"gain_mult": [float(x) for x in cur], "ratio_before": [float(x) for x in before], "ratio_after": [float(x) for x in after], "pairs": int(okc.sum()), "kept": int(kept.sum()), "spread": spread, "clipped": clipped}
        out["settings"] = dict(self.AUTO_ADVANCED) if advanced else {}
        log("auto match (%s): %d pairs along the hairline, %d kept; head/lekku before %s -> gains x %s (%s)" % (sex, out["pairs"], out["kept"], np.round(before, 3).tolist(), np.round(cur, 3).tolist(),
            "residual %.1f %%" % (100 * spread)))
        return out

    def transition(self, sex, size):
        """cached Transition (shell border distances, head target colors, texel map) for the current shell / head / texture size"""
        import studio_transition as TR
        st = self.state[sex]; key = (sex, self.cfg[sex].get("shell"), id(st), size); c = getattr(self, "_trans", {}).get(sex)
        if c is None or c[0] != key:
            X, N, T, UV = self.shell_geometry(sex); self._trans = getattr(self, "_trans", {}); self._trans[sex] = (key, TR.Transition(X, T, UV, st["Q"], st["T"], st["UV"], st["dif"], size)); c = self._trans[sex]
        return c[1]

    # ------------------------------------------------------------------------------- outputs
    @_locked
    def write(self, sex, out_dir, log=None, progress=None):
        log = log or self.log
        st = self.state[sex]
        if st is None: raise RuntimeError("prepare(%s) first" % sex)
        tex = os.path.join(out_dir, "textures", "Twilek"); os.makedirs(tex, exist_ok=True); tc = self.cfg["texconv"]
        if not os.path.exists(tc): raise RuntimeError("texconv not found: " + tc)
        msn_name = "femalehead_msn" if sex == "female" else "malehead_msn"
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(5) as pool:                                                       # texconv runs while the next texture is computed, several at once
            jobs = []; save = lambda *a: jobs.append(pool.submit(F.save_texture, *a))
            for name, o in st["out"].items():
                if o[0] == "arr": save(o[1], name, tex, tc, o[2])
                else:
                    dst = os.path.join(tex, name + ".dds")
                    if o[1].lower().endswith(".dds"): shutil.copyfile(o[1], dst); log("  copied %s" % name)
                    else: save(read_rgb(o[1]), name, tex, tc, "BC7_UNORM")
            if progress: progress(0.3)
            if st.get("msn") is not None:
                new, n = self.blend(sex); log("  seam blend: %d texels adjusted" % n)
                save(new, msn_name, tex, tc, "BC7_UNORM")
            if progress: progress(0.6)
            lk, g, auto = self.colour(sex, rgba=True); self.cfg[sex]["built_gain_mult"] = [float(x) for x in self.cfg[sex]["gain_mult"]]      # what the files in game were made with (the point matcher corrects from here)
            log("  lekku gain: auto %s x manual -> %s" % (np.round(auto, 3).tolist(), np.round(g, 3).tolist()))
            save(lk, "FemaleLekku" if sex == "female" else "MaleLekku", tex, tc, "BC7_UNORM")          # the mod's name and layout (texture_names, lekku_uv), lekku_size
            if progress: progress(0.8)
            for j in jobs: j.result()                                                             # a texconv failure is raised here
        if progress: progress(1.0)
        return tex

    # ------------------------------------------------------------------------------- viewer data
    def head_mesh(self, sex):
        st = self.state[sex]; Q, T, UV, gid = st["Q"], st["T"], st["UV"], st["gid"]
        N = F.welded_normals(Q, T, gid, smooth_iters=2, nbr=F.group_adjacency(gid, T))
        return dict(P=np.asarray(Q, np.float32), N=np.asarray(N, np.float32), UV=np.asarray(UV, np.float32), T=np.asarray(T, np.uint32))

    def shell_mesh(self, sex, name=None):
        X, N, T, UV = self.shell_geometry(sex, name)
        return dict(P=np.asarray(X, np.float32), N=np.asarray(N, np.float32), UV=np.asarray(UV, np.float32), T=np.asarray(T, np.uint32), TAN=np.asarray(tangents(X, T, UV, N), np.float32))

    def installed_lekku_n(self, sex):
        """the path of the load order's winner of textures/Twilek/<Sex>Lekku_n.dds (the setup chosen in the Studio, else the one it is installed in), or None"""
        if not TEMP_LEKKU_N_FROM_LOAD_ORDER: return None
        ch = self.cfg.get("setup"); key = repr(ch)
        if getattr(self, "_setup_key", None) != key:
            self._setup_key = key; self._setup = None
            try:
                import modlist as M
                self._setup = M.open_setup(ch["kind"], ch["path"], ch.get("profile") or None) if ch and os.path.exists(ch.get("path") or "") else M.find_setup(APP)
            except Exception: self._setup = None
        if self._setup is None: return None
        try: hit = self._setup.find("textures/Twilek/%sLekku_n.dds" % ("Female" if sex == "female" else "Male"))
        except Exception: return None
        return hit[1] if hit and os.path.exists(hit[1]) else None

    def lekku_normal(self, sex, size=2048):
        """the lekku normal map the game uses (tangent space, the mod's layout) for the viewer, reduced: the included one (Twi'lek Race 2.0),
        or while TEMP_LEKKU_N_FROM_LOAD_ORDER is on the load order's winner (the TEST mod's smooth base)"""
        p = self.installed_lekku_n(sex) or self.cfg["assets"].get(sex + "_lekku_n") or ""
        if not os.path.exists(p): return None
        key = ("n", p, size)
        if key not in self._lekku_raw: self._lekku_raw[key] = down(read_dds(p), size)
        return self._lekku_raw[key]
