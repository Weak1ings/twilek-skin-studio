"""
modlist - find things the way the game would: the skin set that WINS for the head textures, the Twi'lek mod, texconv, the game's Data folder, and where the output goes.
Three setups, each with the same methods (find, head_files, find_texconv_any, data_dir, twilek_mod, output_dir, output_note). find_setup() gives the one the Studio
is installed in; discover_setups() / read_setup() / open_setup() let the user choose another one (the "Load order" bar, 2026-10-22):

  Mod Organizer 2   the Studio runs from a folder inside the instance (the Skin Kit is installed as a mod): walk up to the folder with ModOrganizer.ini. The enabled mods of the
                    selected profile are in profiles/<profile>/modlist.txt, highest priority FIRST ('+Name' = enabled); the 'overwrite' folder beats every mod.
                    Output: a new mod 'Twilek Skin Studio Output' in the mods folder.
  Vortex            mods sit in a staging folder (marker file __vortex_staging_folder) and are deployed into the game's Data folder as links. The Studio runs either from
                    the staging folder or from Data (the deployed copy). The deployed Data folder is what the game sees, so the winning head textures are read there; the
                    Twi'lek mod's own reference files are read from its staging folder (in Data a Studio output may already have replaced them). Vortex's deployment
                    manifest (Data/vortex.deployment*.json: files[].relPath / .source, stagingPath) names the mod of each file when it is there.
                    Output: a new mod folder 'Twilek Skin Studio Output' in the staging folder (Vortex lists it after a restart / refresh).
  No mod manager    the mod was copied into the game: the Studio runs from Data/tools/... . Output: straight into Data (overwriting the shipped textures), so the Twi'lek
                    reference textures are copied once to the Studio's work folder before anything is overwritten (keep_originals).
"""
import json, os, re, shutil, string

OUTPUT_NAME = "Twilek Skin Studio Output"
OUTPUT_MARKER = "Twilek Skin Studio Output.txt"                                     # the file of the (empty) output mod 'Twi'lek Skin Studio Output' installed through the mod manager:
                                                                                    # the folder holding it is the output, whatever the mod manager named it (Vortex: archive name + version)


def is_output(name, folder):
    """the Studio's own output (never a source of head maps / meshes: it holds the Studio's results)"""
    return name == OUTPUT_NAME or os.path.exists(os.path.join(folder, OUTPUT_MARKER))


def output_mod(root, default_name=OUTPUT_NAME):
    """the installed output mod in a mods / staging folder (by its marker), else <root>/Twilek Skin Studio Output (a new folder)"""
    try:
        for e in sorted(os.scandir(root), key=lambda e: e.name.lower()):
            if e.is_dir() and os.path.exists(os.path.join(e.path, OUTPUT_MARKER)): return e.path
    except OSError: pass
    return os.path.join(root, default_name)

FEMALE = "textures/actors/character/female/femalehead"
MALE = "textures/actors/character/male/malehead"


def find_instance(start):
    p = os.path.abspath(start)
    while True:
        if os.path.exists(os.path.join(p, "ModOrganizer.ini")): return p
        q = os.path.dirname(p)
        if q == p: return None
        p = q


def read_ini(base, name="ModOrganizer.ini"):
    """the keys of a Qt-style ini (MO2), all sections in one dict (the first occurrence of a key wins)"""
    out = {}
    try:
        for line in open(os.path.join(base, name), encoding="utf8", errors="replace"):
            if "=" in line and not line.startswith("["):
                k, v = line.rstrip("\r\n").split("=", 1); m = re.match(r"@ByteArray\((.*)\)$", v); v = m.group(1) if m else v; out.setdefault(k.strip(), v.replace("\\\\", "\\"))
    except OSError: pass
    return out


def mo2_dirs(base, ini):
    """(mods, profiles, overwrite) folders of an MO2 instance: ModOrganizer.ini [Settings], %BASE_DIR% = base_directory (default: the instance folder)"""
    root = (ini.get("base_directory") or base).replace("%BASE_DIR%", base)
    if not os.path.isabs(root): root = os.path.join(base, root)
    def d(key, name):
        p = (ini.get(key) or os.path.join("%BASE_DIR%", name)).replace("%BASE_DIR%", root)
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(root, p))
    return d("mod_directory", "mods"), d("profiles_directory", "profiles"), d("overwrite_directory", "overwrite")


def mo2_profiles(base):
    """the profile names of an MO2 instance (folders with a modlist.txt)"""
    pd = mo2_dirs(base, read_ini(base))[1]
    try: return sorted((e.name for e in os.scandir(pd) if e.is_dir() and os.path.exists(os.path.join(e.path, "modlist.txt"))), key=str.lower)
    except OSError: return []


class ModList:
    def __init__(self, base, profile=None):
        """profile: one of the instance's profiles; None = the one selected in MO2"""
        self.base = base; ini = read_ini(base); self.ini = ini
        self.profile = profile or ini.get("selected_profile", "")
        self.mods_dir, self.profiles_dir, ov = mo2_dirs(base, ini)
        self.game_path = ini.get("gamePath", "")
        self.mods = []                                                              # [(name, folder)] highest priority first
        if os.path.isdir(ov): self.mods.append(("overwrite", ov))
        path = os.path.join(self.profiles_dir, self.profile, "modlist.txt")
        try:
            for line in open(path, encoding="utf8", errors="replace"):
                line = line.rstrip("\r\n")
                if line.startswith("+"):
                    n = line[1:]; d = os.path.join(self.mods_dir, n)
                    if os.path.isdir(d): self.mods.append((n, d))
        except OSError: pass

    SKIP = ("vramr",)                                                              # texture-optimiser outputs: re-compressed copies of the real skin, the original is the better source

    def find(self, rel, skip=SKIP):
        """(mod name, full path) of the winning file for a game-relative path (forward slashes), or None"""
        parts = rel.split("/")
        for n, d in self.mods:
            if any(k in n.lower() for k in skip) or is_output(n, d): continue
            p = os.path.join(d, *parts)
            if os.path.exists(p): return n, p
        return None

    def find_all_exts(self, stem, exts=(".dds",)):
        out = []
        for e in exts:
            r = self.find(stem + e)
            if r: out.append(r)
        return out

    def head_files(self, sex):
        """{diffuse, msn, s, sk} -> (mod, path) winning for each map of the female / male head"""
        stem = FEMALE if sex == "female" else MALE; out = {}
        for key, suf in (("diffuse", ""), ("msn", "_msn"), ("s", "_s"), ("sk", "_sk")):
            r = self.find(stem + suf + ".dds")
            if r: out[key] = r
        return out

    def find_texconv(self):
        for n, d in self.mods:
            for sub in ("", "tools", "Tools"):
                p = os.path.join(d, sub, "texconv.exe")
                if os.path.exists(p): return p
            try:
                for e in os.scandir(d):                                           # one level deeper (e.g. VRAMr/tools/texconv.exe)
                    if e.is_dir():
                        for sub in ("tools", "Tools", ""):
                            p = os.path.join(e.path, sub, "texconv.exe")
                            if os.path.exists(p): return p
            except OSError: pass
        return None

    def find_texconv_any(self):
        """texconv from a mod, else from the instance's tools folder (xEdit / DynDOLOD / xLODGen scripts ship one), else the PATH"""
        import shutil
        r = self.find_texconv()
        if r: return r
        cands = []
        for dp, dn, fs in os.walk(os.path.join(self.base, "tools")):
            if dp[len(self.base):].count(os.sep) > 4: dn[:] = []; continue
            for f in fs:
                if f.lower() in ("texconv.exe", "texconvx64.exe"): full = os.path.join(dp, f); cands.append((f.lower() == "texconv.exe", os.path.getmtime(full), full))
        if cands: return max(cands)[2]                                                  # the plain texconv.exe, the newest one
        return shutil.which("texconv") or shutil.which("texconv.exe")

    def data_dir(self):
        for c in (os.path.join(self.game_path, "Data"), os.path.join(self.game_path, "data")):
            if os.path.isdir(c): return c
        return None

    kind = "Mod Organizer 2"
    where = property(lambda self: "%s  (profile '%s', %d enabled mods)" % (self.base, self.profile, len(self.mods)))

    def twilek_mod(self, plugin):
        return next((d for n, d in self.mods if n != "overwrite" and os.path.exists(os.path.join(d, plugin))), None)

    def output_dir(self): return output_mod(self.mods_dir)
    output_note = "enable it BELOW 'Twi'lek Race 2.0' in MO2 so it wins"


# ---------------------------------------------------------------------------------------------- Vortex / no mod manager
def game_dir_from_registry():
    """the Skyrim SE / AE install folder (Steam, then GOG)"""
    try: import winreg
    except ImportError: return None
    for key, val in ((r"SOFTWARE\WOW6432Node\Bethesda Softworks\Skyrim Special Edition", "installed path"), (r"SOFTWARE\WOW6432Node\GOG.com\Games\1711230643", "path"),
                     (r"SOFTWARE\WOW6432Node\GOG.com\Games\1162721350", "path")):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k: p = winreg.QueryValueEx(k, val)[0]
            if p and os.path.isdir(os.path.join(p, "Data")): return os.path.normpath(p)
        except OSError: pass
    return None


def _up(start, test):
    p = os.path.abspath(start)
    while True:
        if test(p): return p
        q = os.path.dirname(p)
        if q == p: return None
        p = q


def _is_data(p): return os.path.basename(p).lower() == "data" and os.path.exists(os.path.join(p, "Skyrim.esm"))


def _find_in(folder, rel):
    """case-insensitive file lookup (forward-slash relative path) below `folder`"""
    p = os.path.join(folder, *rel.split("/"))
    if os.path.exists(p): return p
    cur = folder
    for part in rel.split("/"):
        try: hit = next((e.name for e in os.scandir(cur) if e.name.lower() == part.lower()), None)
        except OSError: return None
        if hit is None: return None
        cur = os.path.join(cur, hit)
    return cur


class _FolderSetup:
    """shared by Vortex and the plain game: the deployed Data folder is the game's view"""
    def head_files(self, sex):
        stem = FEMALE if sex == "female" else MALE; out = {}
        for key, suf in (("diffuse", ""), ("msn", "_msn"), ("s", "_s"), ("sk", "_sk")):
            r = self.find(stem + suf + ".dds")
            if r: out[key] = r
        return out

    def find_texconv_any(self):
        """texconv from a 'tools' folder in the game (or in a staged mod), else the PATH (the Studio's own bin/texconv.exe is tried before this)"""
        roots = [os.path.join(self.data, "tools")] if self.data else []
        roots += [os.path.join(d, "tools") for n, d in self.mods]
        for r in roots:
            for dp, dn, fs in os.walk(r):
                if dp[len(r):].count(os.sep) > 3: dn[:] = []; continue
                hit = next((f for f in fs if f.lower() == "texconv.exe"), None)
                if hit: return os.path.join(dp, hit)
        return shutil.which("texconv") or shutil.which("texconv.exe")

    def data_dir(self): return self.data


class VortexSetup(_FolderSetup):
    kind = "Vortex"

    def __init__(self, staging=None, data=None):
        self.data = data or (os.path.join(game_dir_from_registry(), "Data") if game_dir_from_registry() else None)
        self.manifest = {}; self.staging = staging
        for f in (sorted(os.listdir(self.data)) if self.data and os.path.isdir(self.data) else []):
            if f.lower().startswith("vortex.deployment") and f.lower().endswith(".json"):
                try:
                    m = json.load(open(os.path.join(self.data, f), encoding="utf8"))
                    self.staging = self.staging or m.get("stagingPath")
                    for e in m.get("files", []):
                        if e.get("relPath") and e.get("source"): self.manifest[e["relPath"].replace("\\", "/").lower()] = e["source"]
                except (OSError, ValueError, AttributeError): pass
        self.mods = sorted((e.name, e.path) for e in os.scandir(self.staging) if e.is_dir()) if self.staging and os.path.isdir(self.staging) else []

    where = property(lambda self: "staging folder %s, game Data %s (%s)" % (self.staging, self.data, "deployment manifest: %d files" % len(self.manifest) if self.manifest else "no deployment manifest: not deployed?"))

    def find(self, rel, skip=ModList.SKIP):
        """(mod, path) of the file the game uses: the deployed one in Data (its mod from the manifest), else the first staging mod that has it"""
        if self.data:
            p = _find_in(self.data, rel)
            if p:
                src = self.manifest.get(rel.lower())
                if src and any(k in src.lower() for k in skip): p = None                       # a texture optimiser's copy: look for the original below
                else: return (src or "game Data"), p
        for n, d in self.mods:
            if is_output(n, d) or any(k in n.lower() for k in skip): continue
            p = _find_in(d, rel)
            if p: return n, p
        return None

    def twilek_mod(self, plugin):
        src = self.manifest.get(plugin.lower())
        if src and self.staging and os.path.isdir(os.path.join(self.staging, src)): return os.path.join(self.staging, src)
        return next((d for n, d in self.mods if not is_output(n, d) and os.path.exists(os.path.join(d, plugin))), None)

    def output_dir(self): return output_mod(self.staging) if self.staging else None

    @property
    def output_note(self):
        o = self.output_dir()
        if o and os.path.exists(os.path.join(o, OUTPUT_MARKER)): return "the installed mod '%s': press Deploy in Vortex after building (let it load AFTER 'Twi'lek Race 2.0')" % os.path.basename(o)
        return ("a new folder in the staging folder: Vortex lists it only after a restart. Easier: install the empty 'Twi'lek Skin Studio Output' mod through Vortex once, "
                "then the Studio writes into it and Deploy is enough")


class PlainSetup(_FolderSetup):
    """the mod copied into the game without a mod manager: everything is in Data"""
    kind = "no mod manager (game folder)"

    def __init__(self, data): self.data = data; self.mods = []
    where = property(lambda self: "game Data %s" % self.data)

    def find(self, rel, skip=None):
        p = _find_in(self.data, rel); return ("game Data", p) if p else None

    def twilek_mod(self, plugin): return self.data if os.path.exists(os.path.join(self.data, plugin)) else None
    def output_dir(self): return self.data
    output_note = "written straight into the game (the shipped Twi'lek textures are replaced; originals kept in the Studio's work folder)"


def find_setup(start):
    """the setup the program runs in: MO2 instance above it; Vortex staging folder above it; a Data folder above it (Vortex when it has Vortex's manifest, else no
    mod manager). None if none of these."""
    here = locate(start)
    return open_setup(*here) if here else None


# ---------------------------------------------------------------------------------------------- choosing the setup
# A setup is (kind, folder): MO2 = the instance folder, VORTEX = a staging folder (or a Data folder Vortex deployed to), GAME = the game's Data folder.
# Discovery as in MuscleGen (core/mo2.py, core/vortex.py): MO2's global instances (%LOCALAPPDATA%/ModOrganizer/<name>), portable ones registered as the Nexus link
# handler (nxmhandler.ini: Wabbajack lists), Vortex staging folders (their marker file) in Vortex's default place and the usual folders on each drive, the game from the
# registry, and folders the user added by hand.
MO2, VORTEX, GAME = "mo2", "vortex", "game"
STAGING_MARKER = "__vortex_staging_folder"
SKYRIM_MO2 = ("skyrim special edition", "skyrimse", "skyrim special edition gog", "skyrim anniversary edition", "skyrim vr", "skyrimvr")
SKYRIM_VORTEX = ("skyrimse", "skyrimspecialedition", "skyrimvr")
VORTEX_ROOTS = ("Vortex Mods", "Vortex", "Games/Vortex Mods", "Mods/Vortex", "Modding/Vortex Mods")


def _vortex_manifest(data):
    try: return any(f.lower().startswith("vortex.deployment") for f in os.listdir(data))
    except OSError: return False


def _vortex_game(folder):
    """the game id in a staging folder's marker file ('' when unreadable), None when the folder is not a staging folder"""
    try: txt = open(os.path.join(folder, STAGING_MARKER), encoding="utf8", errors="replace").read()
    except OSError: return None
    try: d = json.loads(txt)
    except ValueError: return ""
    return str(d.get("game") or "") if isinstance(d, dict) else ""


def locate(start):
    """(kind, folder) of the setup around `start` (see find_setup), or None"""
    base = find_instance(start)
    if base: return MO2, base
    st = _up(start, lambda p: os.path.exists(os.path.join(p, STAGING_MARKER)))
    if st: return VORTEX, st
    data = _up(start, _is_data)
    if data: return (VORTEX if _vortex_manifest(data) else GAME), data
    return None


def open_setup(kind, folder, profile=None):
    if kind == MO2: return ModList(folder, profile or None)
    if kind == VORTEX: return VortexSetup(staging=folder) if _vortex_game(folder) is not None else VortexSetup(data=folder)
    return VortexSetup(data=folder) if _vortex_manifest(folder) else PlainSetup(folder)


def read_setup(folder):
    """(kind, folder) for a folder the user picked: an MO2 instance (or its ModOrganizer.ini), a Vortex staging folder, the game's Data folder or the game folder.
    ValueError with the reason otherwise."""
    f = os.path.normpath(folder)
    if os.path.basename(f).lower() == "modorganizer.ini": f = os.path.dirname(f)
    if os.path.exists(os.path.join(f, "ModOrganizer.ini")): return MO2, f
    if _vortex_game(f) is not None: return VORTEX, f
    for d in (f, os.path.join(f, "Data")):
        if os.path.exists(os.path.join(d, "Skyrim.esm")): return (VORTEX if _vortex_manifest(d) else GAME), os.path.normpath(d)
    raise ValueError("%s is not a Mod Organizer 2 instance (no ModOrganizer.ini), a Vortex staging folder (no %s) or the game's Data folder (no Skyrim.esm)." % (f, STAGING_MARKER))


def _mo2_instances():
    la = os.environ.get("LOCALAPPDATA"); out = []
    root = os.path.join(la, "ModOrganizer") if la else None
    if not root or not os.path.isdir(root): return out
    try: out += [e.path for e in os.scandir(root) if e.is_dir() and os.path.exists(os.path.join(e.path, "ModOrganizer.ini"))]
    except OSError: pass
    for k, v in read_ini(root, "nxmhandler.ini").items():                                     # portable installs register their ModOrganizer.exe there
        if k.endswith("executable") and v.lower().endswith("modorganizer.exe"):
            d = os.path.dirname(v)
            if os.path.exists(os.path.join(d, "portable.txt")) and os.path.exists(os.path.join(d, "ModOrganizer.ini")): out.append(d)
    return [b for b in out if read_ini(b).get("gameName", "").lower() in SKYRIM_MO2 + ("",)]


def _vortex_stagings():
    cands = []; ad = os.environ.get("APPDATA")
    if ad and os.path.isdir(os.path.join(ad, "Vortex")):                                       # Vortex's default: %APPDATA%/Vortex/<game>/mods
        try: cands += [os.path.join(e.path, "mods") for e in os.scandir(os.path.join(ad, "Vortex")) if e.is_dir()]
        except OSError: pass
    for letter in string.ascii_uppercase:
        drive = letter + ":" + os.sep
        if not os.path.isdir(drive): continue
        for r in VORTEX_ROOTS:
            b = os.path.join(drive, *r.split("/"))
            if not os.path.isdir(b): continue
            cands.append(b)
            try: cands += [e.path for e in os.scandir(b) if e.is_dir()]
            except OSError: pass
    return [c for c in cands if (_vortex_game(c) is not None) and (_vortex_game(c) or "skyrimse") in SKYRIM_VORTEX]


def discover_setups(extra=(), start=None):
    """[(kind, folder)] the setup around `start` first, then every MO2 instance, Vortex staging folder and game folder found, then the folders added by hand"""
    out, seen = [], set()
    def add(kind, folder):
        key = (kind, os.path.normcase(os.path.normpath(folder)))
        if key not in seen: seen.add(key); out.append((kind, os.path.normpath(folder)))
    here = locate(start) if start else None
    if here: add(*here)
    for b in _mo2_instances(): add(MO2, b)
    for st in _vortex_stagings(): add(VORTEX, st)
    g = game_dir_from_registry()
    if g:
        try: add(*read_setup(g))
        except ValueError: pass
    for f in extra or ():
        try: add(*read_setup(f))
        except ValueError: pass
    return out


def describe(kind, folder):
    """one line for the setup list"""
    if kind == MO2: return "Mod Organizer 2:  %s   (%s)" % (os.path.basename(folder), folder)
    if kind == VORTEX:
        g = _vortex_game(folder)
        return ("Vortex:  %s staging folder   (%s)" % (g or "Skyrim", folder)) if g is not None else "Vortex:  deployed game Data   (%s)" % folder
    return "Game folder, no mod manager   (%s)" % folder


def keep_originals(files, store, log=print):
    """{key: path} -> {key: path of a kept copy}: the first time each file is seen it is copied to `store` (before the output overwrites it in the game folder)"""
    os.makedirs(store, exist_ok=True); out = {}
    for k, p in files.items():
        if not p or not os.path.exists(p): out[k] = p; continue
        q = os.path.join(store, os.path.basename(p))
        if not os.path.exists(q): shutil.copy2(p, q); log("kept the original %s (the output replaces it in the game folder)" % os.path.basename(p))
        out[k] = q
    return out


def game_head_files(data_dir, sex, cache, log=print):
    """{diffuse, msn, s, sk} -> ("Skyrim (game BSA)", path) of the game's own head maps, read once from its Skyrim - Textures*.bsa into `cache`. What the game shows
    when no mod supplies a head map as a loose file (no skin mod: the vanilla skin; 2026-10-24). Bethesda's files: read from the user's game, never shipped."""
    import bsa_extract as B, glob
    stem = "%shead" % sex; want = {k: "textures\\actors\\character\\%s\\%s%s.dds" % (sex, stem, suf) for k, suf in (("diffuse", ""), ("msn", "_msn"), ("s", "_s"), ("sk", "_sk"))}
    d = os.path.join(cache, sex); out = {}
    for k, rel in want.items():
        p = os.path.join(d, os.path.basename(rel))
        if os.path.exists(p): out[k] = ("Skyrim (game BSA)", p)
    if len(out) == len(want): return out
    for bsa_path in sorted(glob.glob(os.path.join(data_dir, "Skyrim - Textures*.bsa"))):
        bsa = B.Bsa(bsa_path); names = {e[0].lower(): e for e in bsa.entries}
        for k, rel in want.items():
            if k in out or rel not in names: continue
            os.makedirs(d, exist_ok=True); p = os.path.join(d, os.path.basename(rel)); open(p, "wb").write(bsa.read(names[rel])); out[k] = ("Skyrim (game BSA)", p)
            log("read the game's %s from %s (once)" % (os.path.basename(rel), os.path.basename(bsa_path)))
        if len(out) == len(want): break
    return out


def extract_vanilla_heads(data_dir, cache, log=print):
    """female / male head meshes from the game's Skyrim - Meshes0.bsa into `cache` (they are Bethesda's, so they are read from the user's own game and never shipped). -> {female, male} paths"""
    import bsa_extract as B
    want = {"female": "character assets\\femalehead.nif", "male": "character assets\\malehead.nif"}; out = {}
    for k in want:
        p = os.path.join(cache, "%shead.nif" % k)
        if os.path.exists(p): out[k] = p
    if len(out) == 2: return out
    bsa_path = os.path.join(data_dir, "Skyrim - Meshes0.bsa")
    if not os.path.exists(bsa_path): raise FileNotFoundError("Skyrim - Meshes0.bsa not found in " + data_dir)
    log("reading the vanilla head meshes from %s (once)…" % bsa_path); bsa = B.Bsa(bsa_path)
    os.makedirs(cache, exist_ok=True)
    for e in bsa.entries:
        low = e[0].lower()
        for k, tail in want.items():
            if low.endswith(tail) and low.startswith("meshes\\actors\\character\\"):
                p = os.path.join(cache, "%shead.nif" % k); open(p, "wb").write(bsa.read(e)); out[k] = p
    return out
