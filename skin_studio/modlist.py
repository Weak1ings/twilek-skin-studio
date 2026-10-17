"""
modlist - find things in a deployed Mod Organizer 2 modlist, the way the game would: the skin set that WINS for the head textures, the Twi'lek mod, texconv, the game's Data folder.

The Skin Studio runs from a folder inside the modlist (the Skin Kit is installed as a mod), so the MO2 instance is found by walking up from the program's folder to the folder that contains ModOrganizer.ini.
MO2 lists the enabled mods of the selected profile in profiles/<profile>/modlist.txt, highest priority FIRST ('+Name' = enabled); the 'overwrite' folder beats every mod.
"""
import os, re

FEMALE = "textures/actors/character/female/femalehead"
MALE = "textures/actors/character/male/malehead"


def find_instance(start):
    p = os.path.abspath(start)
    while True:
        if os.path.exists(os.path.join(p, "ModOrganizer.ini")): return p
        q = os.path.dirname(p)
        if q == p: return None
        p = q


def read_ini(base):
    out = {}
    try:
        for line in open(os.path.join(base, "ModOrganizer.ini"), encoding="utf8", errors="replace"):
            if "=" in line and not line.startswith("["):
                k, v = line.rstrip("\r\n").split("=", 1); m = re.match(r"@ByteArray\((.*)\)$", v); v = m.group(1) if m else v; out.setdefault(k.strip(), v.replace("\\\\", "\\"))
    except OSError: pass
    return out


class ModList:
    def __init__(self, base):
        self.base = base; ini = read_ini(base); self.ini = ini
        self.profile = ini.get("selected_profile", "")
        self.mods_dir = ini.get("mod_directory") or os.path.join(base, "mods")
        if "%BASE_DIR%" in self.mods_dir: self.mods_dir = self.mods_dir.replace("%BASE_DIR%", base)
        self.game_path = ini.get("gamePath", "")
        self.mods = []                                                              # [(name, folder)] highest priority first
        ov = os.path.join(base, "overwrite")
        if os.path.isdir(ov): self.mods.append(("overwrite", ov))
        path = os.path.join(base, "profiles", self.profile, "modlist.txt")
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
            if any(k in n.lower() for k in skip): continue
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
