#!/usr/bin/env python3
"""
lekku_tex - lekku colour textures for the new layout (lekku_uv) + the 'Classic' copies for meshes that keep the original layout.

Every skin pipeline (twilek_skin_match, twilek_male_match, the Skin Studio) still makes the lekku colour in the ORIGINAL layout (its base texture, its seam
transition and its tools all work there). to_new() resamples such a texture into the new layout with a texel -> original-UV map, made once per sex by
rasterising the longest style in the new layout with its original UVs (cached in data/lekku_map_v3_<sex>_<size>.npz; shorter styles use the root part of the
same pieces). Gaps between the pieces take the nearest piece's colour (mip-maps do not bleed a dark border in); further out the texture is transparent (alpha 0:
easy to read in an image editor - the lekku shaders have no alpha, the game ignores it).

Meshes that keep the original UVs - the followers' FaceGen heads, the original Lyn Me hair (LynMeLekku.nif) - point at '...Classic' copies of the textures
(classic_tree() / repoint_classic()).

  python lekku_tex.py map female|male [--size 2048]        build the map now (else on first use)
  python lekku_tex.py convert <old.dds> <out.dds> female|male
"""
import argparse, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

FROZEN = getattr(sys, "frozen", False)
DATA = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "data") if FROZEN else os.path.join(HERE, "data")           # the Skin Studio exe ships the maps in its data folder
REF_STYLE = {"female": ["BackExtraLong"], "male": ["MaleNeckWrapBack", "MaleBackExtraLong"]}   # reference styles of each sex, in order; later ones only fill texels the earlier ones leave empty (the extra-long tips)
NAMES = {"lynmelekku.dds": "LynMeLekkuClassic.dds", "lynmelekkumale.dds": "LynMeLekkuMaleClassic.dds", "lynmelekku_n.dds": "LynMeLekkuClassic_n.dds", "lynmelekkumale_n.dds": "LynMeLekkuClassic_n.dds"}


def _texconv():
    if FROZEN: return os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "bin", "texconv.exe")
    return os.path.join(os.path.dirname(HERE), "Twilek Skin Studio", "bin", "texconv.exe")


def ref_mesh(sex, style=None):
    """(T, new UV, old UV) of a reference style, posed with the current code"""
    import lekku_pose as LP, refine as RF
    if sex == "female":
        import lekku_styles as ST
        inp = LP.load_inputs(); cat = ST.build(inp)
    else:
        import male_lekku as ML
        inp = ML.load_male_inputs(); cat = ML.catalog(inp)
    st = style or REF_STYLE[sex][0]; Y, kl, Pn, info, M = RF.pose_refined(LP, inp, st, dict(cat[st]["pose"]))
    return np.asarray(M["T"]), np.asarray(M["UV"], float), np.asarray(M["UV_OLD"], float)


def rasterise(T, UVn, UVo, size):
    """texel -> old UV (nan where no triangle)"""
    out = np.full((size, size, 2), np.nan, np.float32)
    P = UVn * size - 0.5
    for t in T:
        p = P[t]; x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); q = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
        a, b, c = p; v0, v1 = b - a, c - a; d = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(d) < 1e-12: continue
        w = q - a; l1 = (w[:, 0] * v1[1] - w[:, 1] * v1[0]) / d; l2 = (v0[0] * w[:, 1] - v0[1] * w[:, 0]) / d; l0 = 1 - l1 - l2
        inside = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
        if not inside.any(): continue
        uo = l0[inside, None] * UVo[t[0]] + l1[inside, None] * UVo[t[1]] + l2[inside, None] * UVo[t[2]]
        out[q[inside, 1].astype(int), q[inside, 0].astype(int)] = uo
    return out


MAP_VERSION = "v8"                                                                  # lekku_uv layout version the maps belong to
_COVER = {}


def get_map(sex, size=2048):
    import lekku_uv as LU
    path = os.path.join(DATA, "lekku_map_%s%s_%s_%d.npz" % (MAP_VERSION, "u" if LU.A_UNSHARE.get(sex) else "", sex, size))   # (v9 test: the male layout has the own hairline band)
    if os.path.exists(path):
        z = np.load(path); _COVER[(sex, size)] = z["covered"]; return z["m"].astype(np.float32)
    from scipy.ndimage import distance_transform_edt
    m = None
    for st in REF_STYLE[sex]:
        T, UVn, UVo = ref_mesh(sex, st); r = rasterise(T, UVn, UVo, size)
        m = r if m is None else np.where(np.isnan(m), r, m)
    empty = np.isnan(m[..., 0]); _, (iy, ix) = distance_transform_edt(empty, return_indices=True)
    m = m[iy, ix]                                                                     # gutters: the nearest island texel's source
    os.makedirs(DATA, exist_ok=True); np.savez_compressed(path, m=m.astype(np.float16), covered=~empty); _COVER[(sex, size)] = ~empty
    print("lekku map %s %d: %.1f%% of the texels covered" % (sex, size, 100.0 * (~empty).mean()))
    return m


def sample(img, uv):
    """bilinear sample of img (H, W, C) at UVs (..., 2)"""
    H, W = img.shape[:2]; x = uv[..., 0] * W - 0.5; y = uv[..., 1] * H - 0.5
    x0 = np.clip(np.floor(x).astype(int), 0, W - 1); y0 = np.clip(np.floor(y).astype(int), 0, H - 1); x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(x - x0, 0, 1)[..., None]; fy = np.clip(y - y0, 0, 1)[..., None]; im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy) + im[y1, x0] * (1 - fx) * fy + im[y1, x1] * fx * fy)


def old_uv(uv, sex, size=2048):
    """original-layout UVs for new-layout UVs (per vertex), through the map: exact near the hairline (the root is not stretched in any style) - what the Skin
    Studio needs to work on a new-layout mesh in the original layout. Leaves original-layout UVs alone."""
    uv = np.asarray(uv, float)
    if not len(uv) or uv[:, 1].max() <= 0.72: return uv
    m = get_map(sex, size); H, W = m.shape[:2]                                                       # nearest texel: bilinear mixed the gutters of neighbouring pieces
    x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)   # at island borders (white seams in the Studio view)
    return m[y, x].astype(float)


def to_new(old_rgb, sex, size=2048, gutter=12):
    """an original-layout lekku colour texture (H, W, 3 uint8) -> the new layout (size x size x 4: alpha 255 on the pieces and `gutter` texels around them, 0 beyond)"""
    from scipy.ndimage import binary_dilation
    rgb = np.clip(np.rint(sample(np.asarray(old_rgb)[..., :3], get_map(sex, size))), 0, 255).astype(np.uint8)
    used = binary_dilation(_COVER[(sex, size)], iterations=gutter)
    return np.dstack([rgb, np.where(used, 255, 0).astype(np.uint8)])


def read_dds(path):
    from PIL import Image
    import tempfile, shutil
    tmp = tempfile.mkdtemp(); subprocess.run([_texconv(), "-nologo", "-y", "-ft", "png", "-f", "R8G8B8A8_UNORM", "-o", tmp, path], check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    png = os.path.join(tmp, os.path.splitext(os.path.basename(path))[0] + ".png"); a = np.array(Image.open(png).convert("RGB")); shutil.rmtree(tmp, ignore_errors=True); return a


def write_dds(rgb, path, fmt="BC7_UNORM"):
    from PIL import Image
    import tempfile, shutil
    tmp = tempfile.mkdtemp(); name = os.path.splitext(os.path.basename(path))[0]; png = os.path.join(tmp, name + ".png"); Image.fromarray(rgb).save(png)
    subprocess.run([_texconv(), "-nologo", "-y", "-f", fmt, "-m", "0", "-o", os.path.dirname(path), png], check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    shutil.rmtree(tmp, ignore_errors=True); produced = os.path.join(os.path.dirname(path), name + ".dds")
    if os.path.abspath(produced).lower() != os.path.abspath(path).lower(): os.replace(produced, path)


def classic_tree(tex_dir, log=print):
    """in a Textures/Twilek folder: every lekku colour texture -> keep it as ...Classic.dds, write the new-layout version under the original name"""
    n = 0
    for f in os.listdir(tex_dir):
        lo = f.lower()
        if lo not in ("lynmelekku.dds", "lynmelekkumale.dds"): continue
        src = os.path.join(tex_dir, f); classic = os.path.join(tex_dir, NAMES[lo]); sex = "male" if "male" in lo else "female"
        if not os.path.exists(classic): os.replace(src, classic)                     # the original layout is kept as ...Classic (and is the source from then on)
        n += 1
        head = os.path.join(tex_dir, "malehead.dds" if sex == "male" else "femalehead.dds")
        if os.path.exists(head):                                                       # the detailed 4096 diffuse: this skin's head detail (lekku_color)
            import lekku_color as LC
            write_dds(LC.make(read_dds(classic), read_dds(head), sex), os.path.join(tex_dir, f))
            log("  lekku colour -> new layout, 4096, with %s's skin detail: %s (%s; original layout kept as %s)" % (os.path.basename(head), f, sex, NAMES[lo]))
        else:
            write_dds(to_new(read_dds(classic), sex), os.path.join(tex_dir, f))
            log("  lekku colour -> new layout (no head diffuse here for the skin detail): %s (%s; original layout kept as %s)" % (f, sex, NAMES[lo]))
    return n


def male_normal_txst(plugin_path, log=print):
    """the male lekku have their own normal map (lekku_uv: one layout per sex): the male lekku texture set's normal slot -> Twilek\\LynMeLekkuMale_n.dds"""
    import struct, zlib
    sys.path.insert(0, os.path.dirname(HERE)); import esp_patch as E
    NUL = bytes([0]); d = open(plugin_path, "rb").read(); items = E.parse(d, 0, len(d)); n = 0
    for it in E.walk_records(items):
        if bytes(it[1][:4]) != b"TXST": continue
        fl = struct.unpack_from("<I", it[1], 8)[0]; raw = bytes(it[2]); S = E.subs(zlib.decompress(raw[4:]) if fl & 0x40000 else raw)
        tx0 = next((v for k, v in S if k == b"TX00"), b"").split(NUL)[0].decode("cp1252").lower()
        if not tx0.endswith("lynmelekkumale.dds"): continue
        S = [[k, (b"Twilek\\LynMeLekkuMale_n.dds" + NUL) if k == b"TX01" else v] for k, v in S]
        if fl & 0x40000: struct.pack_into("<I", it[1], 8, fl & ~0x40000)
        it[2] = E.unsubs(S); n += 1; log("  texture set %s: normal map -> Twilek\\LynMeLekkuMale_n.dds" % next(v for k, v in S if k == b"EDID").split(NUL)[0].decode())
    if n: open(plugin_path, "wb").write(E.ser(items))
    return n


def lekku_txst_sk(plugin_path, log=print):
    """lekku texture sets (applied INSTEAD of the mesh's textures when RaceMenu attaches a newly picked style; a head rebuild - weight slider - uses the mesh's own):
    - the soft-lighting slot (TX03) -> Twilek\\LynMeLekku_sk.dds, as the meshes name it
    - DNAM flag 0x04 'Has Model Space Normal Map' OFF: it was copied from the head's texture set (model-space _msn), but the lekku normal maps are TANGENT space;
      read as model space, a picked style was lit wrongly (darker) until the head was rebuilt; the items have no texture set and were fine (2026-10-16)"""
    import struct, zlib
    sys.path.insert(0, os.path.dirname(HERE)); import esp_patch as E
    NUL = bytes([0]); SK = b"Twilek\\LynMeLekku_sk.dds" + NUL; d = open(plugin_path, "rb").read(); items = E.parse(d, 0, len(d)); n = 0
    for it in E.walk_records(items):
        if bytes(it[1][:4]) != b"TXST": continue
        fl = struct.unpack_from("<I", it[1], 8)[0]; raw = bytes(it[2]); S = [list(x) for x in E.subs(zlib.decompress(raw[4:]) if fl & 0x40000 else raw)]
        tx0 = os.path.basename(next((v for k, v in S if k == b"TX00"), b"").split(NUL)[0].decode("cp1252").replace("\\", "/")).lower()
        if tx0 not in ("lynmelekku.dds", "lynmelekkumale.dds"): continue
        ed = next(v for k, v in S if k == b"EDID").split(NUL)[0].decode(); ch = []
        if not any(k == b"TX03" for k, v in S):
            i = max(j for j, (k, v) in enumerate(S) if k in (b"EDID", b"OBND", b"TX00", b"TX01", b"TX02")) + 1        # subrecords stay in slot order
            S.insert(i, [b"TX03", SK]); ch.append("soft lighting -> Twilek\\LynMeLekku_sk.dds")
        for x in S:
            if x[0] == b"DNAM" and len(x[1]) >= 2 and struct.unpack_from("<H", x[1])[0] & 0x04:
                f2 = struct.unpack_from("<H", x[1])[0] & ~0x04; x[1] = struct.pack("<H", f2) + bytes(x[1][2:]); ch.append("model-space normal flag off (DNAM 0x%02X)" % f2)
        if not ch: continue
        if fl & 0x40000: struct.pack_into("<I", it[1], 8, fl & ~0x40000)
        it[2] = E.unsubs([tuple(x) for x in S]); n += 1; log("  texture set %s: %s" % (ed, ", ".join(ch)))
    if n: open(plugin_path, "wb").write(E.ser(items))
    return n


def male_normal_nifs(root, log=print):
    """male lekku meshes (Meshes/Twilek/Male/...): lynmelekku_n.dds -> lynmelekkumale_n.dds, lynmelekku.dds -> lynmelekkumale.dds. Returns the number of NIFs changed."""
    import twilek_face_tool as F
    NifFile = F.load_pynifly()[0]; n = 0
    for dp, dn, fs in os.walk(root):
        in_male = (os.sep + "male") in dp.lower().replace("/", os.sep)
        for f in fs:
            if not f.lower().endswith(".nif") or not (in_male or f.lower().startswith("twilekmale")): continue      # TwilekMaleHP.nif = the default male lekku, in Twilek/
            p = os.path.join(dp, f); nf = NifFile(p); ch = False
            for s in nf.shapes:
                for slot, a, b in (("Normal", "lynmelekku_n.dds", "lynmelekkumale_n.dds"), ("Diffuse", "lynmelekku.dds", "lynmelekkumale.dds")):   # the mesh names the MALE textures
                    nm = s.textures.get(slot) or ""                                                                                  # itself (not only via the texture set:
                    if os.path.basename(nm.replace("\\", "/")).lower() == a: s.set_texture(slot, nm[: len(nm) - len(a)] + b); ch = True    # a male style showed the female colour)
            if ch: nf.save(); n += 1
    return n


def hair_skin_tint(root, log=print):
    """lekku HEAD PART meshes (face-tint shader, type 4) -> skin-tint shader (type 5), like the lekku armour items. A face-tint part has no tint texture of its own:
    the engine hands it the face tint when the head is generated, so a style picked in RaceMenu stayed darker until the head was regenerated (e.g. by the weight
    slider; 2026-10-16). Skin tint takes the actor's skin tone directly. FaceGen NIFs (NPC heads) keep theirs. Returns the number of NIFs changed."""
    import twilek_face_tool as F
    NifFile = F.load_pynifly()[0]; n = 0
    for dp, dn, fs in os.walk(root):
        if "facegendata" in dp.lower(): continue
        for f in fs:
            if not f.lower().endswith(".nif"): continue
            p = os.path.join(dp, f); nf = NifFile(p); ch = False
            for s in nf.shapes:
                if not s.shader: continue
                d = os.path.basename(str(s.textures.get("Diffuse", "")).replace("\\", "/")).lower()
                if d in ("lynmelekku.dds", "lynmelekkumale.dds") and s.shader.properties.Shader_Type == 4:
                    s.shader.properties.Shader_Type = 5; s.save_shader_attributes(); ch = True
            if ch: nf.save(); n += 1
    return n


_SRC = []


def convert_classic(nif_path, log=print):
    """lekku shapes in the ORIGINAL layout that ARE the source shell (same vertices, order and UVs - the original hairline, the Lyn Me variants, the Aayla
    headpiece) -> the new layout, in their rest pose (2026-10-16: the original layout is being retired). Returns the number of shapes converted."""
    import twilek_face_tool as F, lekku_pose as LP, lekku_uv as LU, collections
    sys.path.insert(0, os.path.dirname(HERE)); import facegen_refresh as FR
    if not _SRC:
        inp = LP.load_inputs(); _SRC.append((inp, LU.Layout(inp)))
    inp, lay = _SRC[0]; UV0 = np.asarray(inp["shell"].uvs, float); NifFile = F.load_pynifly()[0]; done = 0
    back = {v.lower(): k for k, v in NAMES.items() if "male" not in k}                                 # Classic name -> the new layout's
    for name in [s.name for s in NifFile(nif_path).shapes]:
        s = [x for x in NifFile(nif_path).shapes if x.name == name][0]; d = str(s.textures.get("Diffuse", "")).lower()
        if "lynmelekku" not in d or "lynmelekku2" in d or not len(s.uvs): continue
        U = np.asarray(s.uvs, float)
        if U[:, 1].max() > 0.72 or len(U) != len(UV0) or not np.allclose(U, UV0, atol=1e-4): continue
        T = np.asarray(s.tris, int); Pn = {sd: lay.P0[sd] for sd in (1, -1)}
        T2, src, UV2 = LU.build(lay, np.asarray(inp["X"], float), T, U, lay.kv0, lay.side0, Pn)
        inv = collections.defaultdict(list)
        for j, i in enumerate(src): inv[int(i)].append(j)
        W = {b: [(j, w) for i, w in vw for j in inv[int(i)]] for b, vw in s.bone_weights.items()}
        tex = {}
        for slot, path in s.textures.items():
            base = os.path.basename(str(path).replace("\\", "/")).lower()
            if base in back: tex[slot] = path[: len(path) - len(base)] + back[base]
        geo = dict(verts=np.asarray(s.verts, float)[src], tris=T2, uvs=UV2, normals=np.asarray(s.normals, float)[src] if s.normals else None,
                   colors=[s.colors[i] for i in src] if s.colors else None, weights=W, partition_tris=s.partition_tris if s.partitions else None, textures=tex)
        FR.replace_geometry(nif_path, name, geo); done += 1
        log("  %s: %s -> the new layout (%d -> %d vertices)" % (os.path.basename(nif_path), name, len(U), len(src)))
    return done


def repoint_classic(nif_path, log=print):
    """shapes of a NIF that still have the ORIGINAL UVs (v never past 0.72) and use the lekku textures -> the Classic textures. Returns the number of shapes changed."""
    import twilek_face_tool as F
    NifFile = F.load_pynifly()[0]; n = NifFile(nif_path); changed = 0
    for s in n.shapes:
        tex = {k: v for k, v in s.textures.items() if v}; hit = {k: v for k, v in tex.items() if os.path.basename(v.replace("\\", "/")).lower() in NAMES}
        if not hit or not len(s.uvs): continue
        uv = np.asarray(s.uvs, float)
        if uv[:, 1].max() > 0.72: continue                                             # new layout
        for k, v in hit.items():
            base = os.path.basename(v.replace("\\", "/")); s.set_texture(k, v[: len(v) - len(base)] + NAMES[base.lower()])
        changed += 1
    if changed:
        n.save(); log("  %s: %d shape(s) with the original UVs -> Classic lekku textures" % (os.path.basename(nif_path), changed))
    return changed


def _model_is_old(path):
    """does the NIF have lekku-textured shapes with the ORIGINAL UVs?"""
    import twilek_face_tool as F
    NifFile = F.load_pynifly()[0]
    for s in NifFile(path).shapes:
        tex = " ".join(v for v in s.textures.values() if v).lower()
        if "lynmelekku" in tex and len(s.uvs) and np.asarray(s.uvs, float)[:, 1].max() <= 0.72: return True
    return False


def classic_txst(plugin_path, files_root, log=print):
    """Head parts / armour addons whose texture set (TXST) names the lekku textures, but whose model keeps the ORIGINAL UVs (the hairline, the Lyn Me hair
    variants, the Lyn Me / Aayla headpiece lekku): a texture set overrides the model's own textures in game, so they get a '...Classic' copy of the set.
    files_root: the release's files folder (the models are looked up in every option's Meshes folder). Changes the plugin in place; returns the number of changes."""
    import struct, zlib
    sys.path.insert(0, os.path.dirname(HERE)); import esp_patch as E
    NUL = bytes([0])
    def subs(it):
        fl = struct.unpack_from("<I", it[1], 8)[0]; raw = bytes(it[2]); return E.subs(zlib.decompress(raw[4:]) if fl & 0x40000 else raw)
    def put(it, S):
        fl = struct.unpack_from("<I", it[1], 8)[0]
        if fl & 0x40000: struct.pack_into("<I", it[1], 8, fl & ~0x40000)
        it[2] = E.unsubs(S)
    edid = lambda S: next((v for k, v in S if k == b"EDID"), b"").split(NUL)[0].decode("cp1252")
    d = open(plugin_path, "rb").read(); items = E.parse(d, 0, len(d)); tes4 = items[0]; th = E.subs(tes4[2]); own = len([1 for k, v in th if k == b"MAST"])
    recs = [it for it in E.walk_records(items) if bytes(it[1][:4]) != b"TES4"]; byid = {E.fid(it[1]): it for it in recs}
    lek = {f: it for f, it in byid.items() if bytes(it[1][:4]) == b"TXST" and any(k.startswith(b"TX") and b"lynmelekku" in v.lower() for k, v in subs(it))}
    if not lek: return 0
    models = {}
    for dp, dn, fs in os.walk(files_root):
        for f in fs:
            if f.lower().endswith(".nif"):
                full = os.path.join(dp, f); low = full.replace("/", "\\").lower(); i = low.find("\\meshes\\")
                if i >= 0: models.setdefault(low[i + 8:], full)
    cache = {}
    def is_old(modl):
        key = modl.replace("/", "\\").lower().lstrip("\\")
        if key not in cache: cache[key] = _model_is_old(models[key]) if key in models else False
        return cache[key]
    used = {E.fid(it[1]) & 0xFFFFFF for it in recs if (E.fid(it[1]) >> 24) == own}
    def new_id():
        i = max([x for x in used if x <= 0xFFF] + [0x7FF]) + 1
        while i in used: i += 1
        if i > 0xFFF: raise SystemExit("no free FormID left in the ESL range")
        used.add(i); return (own << 24) | i
    grp = next(it for it in items if it[0] == "G" and bytes(it[1][8:12]) == b"TXST")
    classic = {}
    def classic_of(f):
        if f not in classic:
            S = []
            for k, v in subs(lek[f]):
                if k == b"EDID": v = (edid(subs(lek[f])) + "Classic").encode("cp1252") + NUL
                elif k.startswith(b"TX"):
                    path = v.split(NUL)[0].decode("cp1252"); base = os.path.basename(path.replace("\\", "/")); nb = NAMES.get(base.lower())
                    if nb: v = (path[: len(path) - len(base)] + nb).encode("cp1252") + NUL
                S.append([k, v])
            nf = new_id(); hdr = bytearray(lek[f][1]); struct.pack_into("<I", hdr, 12, nf); struct.pack_into("<I", hdr, 8, struct.unpack_from("<I", hdr, 8)[0] & ~0x40000)
            grp[2].append(["R", hdr, E.unsubs(S)]); classic[f] = nf; log("  texture set %s -> new %sClassic %08X" % (edid(subs(lek[f])), edid(subs(lek[f])), nf))
        return classic[f]
    changes = 0
    for it in recs:
        sig = bytes(it[1][:4])
        if sig not in (b"HDPT", b"ARMA"): continue
        S = subs(it); mod = {k: v.split(NUL)[0].decode("cp1252") for k, v in S if k in (b"MODL", b"MOD2", b"MOD3")}; ch = False
        pairs = {b"TNAM": "MODL"} if sig == b"HDPT" else {b"NAM0": "MOD2", b"NAM2": "MOD2", b"NAM1": "MOD3", b"NAM3": "MOD3"}
        for i, (k, v) in enumerate(S):
            if k in pairs and len(v) == 4 and struct.unpack("<I", v)[0] in lek and pairs[k].encode() in mod and is_old(mod[pairs[k].encode()]):
                S[i] = [k, struct.pack("<I", classic_of(struct.unpack("<I", v)[0]))]; ch = True
        if ch: put(it, S); changes += 1; log("  %s %s (%s): original UVs -> Classic texture set" % (sig.decode(), edid(S), " / ".join(mod.values())))
    if changes:
        out = []
        for k, v in th:
            if k == b"HEDR": ver, _, nxt = struct.unpack("<fII", v); v = struct.pack("<fII", ver, E.numrecords(items), max(nxt, max(used) + 1))
            out.append([k, v])
        tes4[2] = E.unsubs(out); open(plugin_path, "wb").write(E.ser(items))
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd")
    m = sub.add_parser("map"); m.add_argument("sex"); m.add_argument("--size", type=int, default=2048)
    c = sub.add_parser("convert"); c.add_argument("old"); c.add_argument("out"); c.add_argument("sex"); c.add_argument("--size", type=int, default=2048)
    a = ap.parse_args()
    if a.cmd == "map": get_map(a.sex, a.size)
    elif a.cmd == "convert": write_dds(to_new(read_dds(a.old), a.sex, a.size), a.out)
    else: ap.print_help()


if __name__ == "__main__":
    main()
