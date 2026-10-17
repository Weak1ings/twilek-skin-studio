#!/usr/bin/env python3
"""
make_skin_kit - the Skin Kit (modder's resource) that lets anybody support another female skin set (other than Bijin / BnP) with the Twi'lek head.

  python tools/make_skin_kit.py [--out <folder>]

The kit has two parts:
  1. layers/   transparent PNG overlays at 2048 and 4096: the work that depends only on the head GEOMETRY (the same for every skin set, because every set uses the vanilla UV layout):
                 * ear_zone_mask        white = where the vanilla human ear is painted into the textures (repaint it from the surrounding skin in diffuse / _s / _sk)
                 * geometry_msn_overlay RGBA model-space normal patch: the Twi'lek ear dome AND the shading of the hairline seam ("as if the lekku were attached"); alpha = where to apply it
                 (the lekku color: the README explains how to scale the mod's FemaleLekku.dds to your head)
  2. tools/    the same Python tool chain used for Bijin / BnP, in the folder layout it expects (run twilek_skin_match.py build --profile ...): does everything automatically,
               including the ear clean-up of the diffuse and the lekku color match, for the standard head and the High Poly Head.
"""
import argparse, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
TOOL = os.path.join(HERE, "twilek_face_tool"); TEXCONV = "E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"


def decode(path, work):
    tmp = os.path.join(work, "_in.dds"); shutil.copyfile(path, tmp)
    subprocess.check_call([TEXCONV, "-nologo", "-ft", "png", "-y", "-m", "1", "-o", work, "_in.dds"], cwd=work, stdout=subprocess.DEVNULL)
    im = Image.open(os.path.join(work, "_in.png")); im.load(); os.remove(os.path.join(work, "_in.png")); os.remove(tmp); return im


def layers(out, work):
    d = os.path.join(out, "layers"); os.makedirs(d, exist_ok=True)
    src = np.asarray(decode(os.path.join(ROOT, "skin_sets", "bijin", "femalehead_msn.dds"), work).convert("RGB"), np.float32)
    new = np.asarray(decode(os.path.join(ROOT, "skin_out", "bijin", "textures", "Twilek", "femalehead_msn.dds"), work).convert("RGB"), np.float32)
    H, W = src.shape[:2]; diff = np.abs(new - src).max(-1); bl = ndimage.gaussian_filter(diff, 3.0)                  # blurred: the BC7 / DXT1 compression noise averages out, the real edits (ears, crown seam shading) stay
    zone = ndimage.binary_fill_holes(ndimage.binary_opening(bl > 9.0, iterations=2)); zone = ndimage.binary_dilation(zone, iterations=3)
    feather = np.clip(ndimage.gaussian_filter(zone.astype(np.float32), 3.0) * 1.6, 0, 1)                         # soft edge so the patch melts into the skin set's own normal map
    patch = np.stack([ndimage.gaussian_filter(new[..., k], 1.6) for k in range(3)], -1)                           # the pores of the sample skin set must not travel with the patch
    ov = np.dstack([np.clip(patch, 0, 255), feather * 255]).astype(np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]; side = (np.abs(xx / W - 0.5) > 0.30) & (yy / H > 0.22) & (yy / H < 0.72)
    ear = ndimage.binary_dilation(ndimage.binary_fill_holes(ndimage.binary_opening((bl > 28.0) & side, iterations=3)), iterations=8)            # only the ears (the strong edits at the sides), for the diffuse / _s / _sk clean-up
    earm = np.clip(ndimage.gaussian_filter(ear.astype(np.float32), 5.0) * 1.4, 0, 1)
    for size in (2048, 4096):
        Image.fromarray(ov, "RGBA").resize((size, size), Image.BICUBIC).save(os.path.join(d, "geometry_msn_overlay_%d.png" % size))
        Image.fromarray((earm * 255).astype(np.uint8), "L").resize((size, size), Image.BICUBIC).save(os.path.join(d, "ear_zone_mask_%d.png" % size))
    print("layers written: msn patch covers %.1f%% of the map, ear mask %.1f%%" % (100 * zone.mean(), 100 * ear.mean()))
    old = os.path.join(d, "lekku_diffuse_neutral_2048.png")                            # the original-layout lekku texture is not a layer any more (the mod's FemaleLekku.dds is the starting point)
    if os.path.exists(old): os.remove(old)


def tools(out, work):
    t = os.path.join(out, "tools", "twilek_face_tool"); os.makedirs(t, exist_ok=True)
    for f in ("twilek_skin_match.py", "twilek_face_tool.py", "twilek_ear_detect.py", "make_hd_head.py", "lekku_snap.py", "bsa_extract.py", "twilek_male_match.py", "lekku_tex.py", "lekku_color.py", "lekku_uv.py", "lekku_detail.py"): shutil.copyfile(os.path.join(TOOL, f), os.path.join(t, f))
    os.makedirs(os.path.join(t, "data"), exist_ok=True)
    for f in os.listdir(os.path.join(TOOL, "data")):                                 # the new lekku layout's texel maps (lekku_tex)
        if (f.startswith("lekku_map_") and f.endswith(".npz")) or (f.startswith("lekku_layout_") and f.endswith(".json")): shutil.copyfile(os.path.join(TOOL, "data", f), os.path.join(t, "data", f))
    shutil.copytree(os.path.join(TOOL, "pynlib"), os.path.join(t, "pynlib"), ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    os.makedirs(os.path.join(out, "_CONVERTED_BACKUP", "meshes", "Twilek"), exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "_CONVERTED_BACKUP", "meshes", "Twilek", "Twi'lekFHead.nif"), os.path.join(out, "_CONVERTED_BACKUP", "meshes", "Twilek", "Twi'lekFHead.nif"))
    dd = os.path.join(out, "data"); os.makedirs(dd, exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "Weak1ing's Twilek Race Mod V1.2", "Meshes", "Twilek", "LynMeLekku.nif"), os.path.join(dd, "LynMeLekku.nif"))
    os.makedirs(os.path.join(out, "_ORIGINAL_BACKUP", "textures", "Twilek"), exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "_ORIGINAL_BACKUP", "textures", "Twilek", "LynMeLekku.dds"), os.path.join(out, "_ORIGINAL_BACKUP", "textures", "Twilek", "LynMeLekku.dds"))
    import json
    prof = json.load(open(os.path.join(TOOL, "skin_profiles", "bijin.json")))
    prof.update(name="my_skin", skin_dir="../../my_skin", original_head_nif="../../_CONVERTED_BACKUP/meshes/Twilek/Twi'lekFHead.nif", lekku_nif="../../data/LynMeLekku.nif",
                lekku_original="../../_ORIGINAL_BACKUP/textures/Twilek/LynMeLekku.dds", mod_dir="../../install", texconv="texconv.exe")
    prof["msn"] = dict(prof["msn"], ear_clean=True); prof["clean_s_sk"] = True; prof["ear_inpaint"] = 10.0; prof["ear_clean_radius"] = 3.8; prof["aayla_lekku"] = False
    os.makedirs(os.path.join(t, "skin_profiles"), exist_ok=True); json.dump(prof, open(os.path.join(t, "skin_profiles", "my_skin.json"), "w"), indent=2)
    os.makedirs(os.path.join(out, "my_skin"), exist_ok=True); open(os.path.join(out, "my_skin", "PUT YOUR SKIN SET'S femalehead.dds + _msn + _s + _sk HERE.txt"), "w").write("Copy the four female head textures of the skin set you want to support into this folder (textures\\actors\\character\\female\\femalehead.dds, femalehead_msn.dds, femalehead_s.dds, femalehead_sk.dds).\n")
    open(os.path.join(t, "get_reference_assets.py"), "w", encoding="utf8").write(REFERENCE)
    sd = os.path.join(out, "tools", "skin_studio"); os.makedirs(sd, exist_ok=True)                                              # the Skin Studio (window + 3D preview) and its command-line twin
    for f in ("studio_core.py", "studio_cli.py", "studio_app.py", "studio_gl.py", "qt_boot.py", "modlist.py", "studio_match.py", "studio_ear.py", "studio_transition.py"): shutil.copyfile(os.path.join(HERE, "skin_studio", f), os.path.join(sd, f))
    msd = os.path.join(out, "data", "male_shells"); os.makedirs(msd, exist_ok=True); src = os.path.join(ROOT, "Twilek Race Mod 2.0 (FOMOD)", "files", "00 Core", "Meshes", "Twilek", "Male")
    if not os.path.isdir(src): src = os.path.join(ROOT, "Weak1ing's Twilek Male Lekku (TEST)", "Meshes", "Twilek", "Male")
    for f in os.listdir(src):
        if f.lower().endswith(".nif") and not f.lower().endswith("_helm.nif"): shutil.copyfile(os.path.join(src, f), os.path.join(msd, f))                    # the lekku shells the seam is blended toward
    BS = chr(92)
    BAT = ["@echo off", "setlocal", "rem Opens the Twi'lek Skin Studio. Checks Python and the packages it needs (requirements.txt) and offers to install what is missing.",
           'cd /d "%~dp0tools' + BS + 'skin_studio"', "where python >nul 2>nul", "if errorlevel 1 (", "  echo Python 3.10 or newer is needed: https://www.python.org/downloads/  ^(tick 'Add python.exe to PATH'^)", "  pause", "  exit /b 1", ")",
           'python -c "import sys; sys.path.insert(0, chr(46)); import numpy, scipy, PIL, qt_boot; sys.exit(0 if qt_boot.ensure_qt() else 1)" >nul 2>nul', "if errorlevel 1 (",
           "  echo Some required Python packages are missing: numpy, scipy, Pillow, PySide6  ^(about 350 MB^)", "  choice /m \"Install them now with pip\"", "  if errorlevel 2 exit /b 1",
           '  python -m pip install -r "%~dp0requirements.txt"', "  if errorlevel 1 ( pause & exit /b 1 )", ")", "python studio_app.py", "if errorlevel 1 pause"]
    open(os.path.join(out, "Run Skin Studio.bat"), "w", encoding="ascii", newline="").write((chr(13) + chr(10)).join(BAT) + chr(13) + chr(10))
    open(os.path.join(out, "requirements.txt"), "w", encoding="ascii", newline="").write((chr(13) + chr(10)).join(["# Python packages of the Twi'lek Skin Studio (pip install -r requirements.txt). Python 3.10 - 3.14, 64 bit, Windows.", "numpy>=1.26", "scipy>=1.11", "Pillow>=10.1", "PySide6>=6.6"]) + chr(13) + chr(10))


REFERENCE = '''"""get_reference_assets - extract the vanilla female and male head meshes from YOUR Skyrim (the kit cannot ship Bethesda's files; the tools need them for the ear footprint and the male seam).
usage:  python get_reference_assets.py "C:/.../Skyrim Special Edition/Data/Skyrim - Meshes0.bsa"
For the High Poly Head variant also copy High Poly Head's KL/High Poly Head/femalehead.nif (from the '05 Female UV' option of that mod) to
../../Reference Assets/HD High Poly Head/05 Female UV/meshes/KL/High Poly Head/femalehead.nif"""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, "..", ".."))
tmp = os.path.join(root, "_tmp_extract")
for name, folder in (("femalehead.nif", "Vanilla Head"), ("malehead.nif", "Vanilla Male")):
    out = os.path.join(root, "Reference Assets", folder); os.makedirs(out, exist_ok=True)
    subprocess.check_call([sys.executable, os.path.join(here, "bsa_extract.py"), sys.argv[1], "character assets" + chr(92) + name, "--out", tmp])
    for dp, dn, fs in os.walk(tmp):
        for f in fs:
            if f.lower() == name: os.replace(os.path.join(dp, f), os.path.join(out, name)); print("wrote", os.path.join(out, name))
'''


README = """Twi'lek Skin Kit - support any skin set (female and male)
=========================================================

The Twi'lek head must use the SAME skin set as the body (otherwise the head color jumps at the neck). Bijin and BnP (female) and four male sets are included in the installer; this kit is for every other set.

REQUIREMENTS
  * Windows 10 / 11 (64 bit).  Mod Organizer 2 is optional but recommended: the Auto button reads its modlist.
  * Python 3.10 - 3.14 (64 bit) from python.org, with the packages in requirements.txt:  numpy, scipy, Pillow, PySide6   ("Run Skin Studio.bat" offers to install them with pip; about 350 MB).
  * texconv.exe (Microsoft DirectXTex) to write the .dds files. The Studio finds one in your modlist's tools folder if there is one (xEdit, DynDOLOD and xLODGen ship it); otherwise download
    texconv.exe from https://github.com/microsoft/DirectXTex/releases and put its path in Settings.
  * Your own skin textures (the head maps of your female and/or male skin set) and Skyrim SE / AE (the vanilla head meshes are read from your Skyrim - Meshes0.bsa; they are not included).
  * Optional: High Poly Head (HD head option).  Everything else (PyNifly, the Twi'lek meshes, the lekku texture) is included.

THE SKIN STUDIO (recommended): a window with a 3D preview
  Needs Python 3.10+ with  numpy scipy Pillow PySide6  (pip install numpy scipy Pillow PySide6).
  Install the Skin Kit as a mod in your Mod Organizer 2 modlist (the FOMOD does that); the Studio finds the modlist it sits in.
  1. Double-click "Run Skin Studio.bat" (in the kit mod's folder) and press the blue AUTO button. It finds, the way the game would, the female and male head textures that WIN in your load order, texconv, the Twi'lek
     mod's lekku meshes (and the HD head when installed), reads the vanilla head meshes from your own Skyrim BSA (once), sets the output folder to a new mod "Twilek Skin Studio Output" and loads both heads.
  2. Or do it by hand: Female / Male tabs, choose the folder with the skin set's head maps (femalehead.dds + _msn + _s + _sk, or malehead.dds + ...), Settings for the reference files, then Load.
     (Without a modlist: python tools/twilek_face_tool/get_reference_assets.py "<your Skyrim>/Data/Skyrim - Meshes0.bsa" extracts the vanilla heads, and texconv.exe is set in Settings.)
  3. Look at the hairline in the 3D view (Hairline 3/4, Back, Crown buttons; turn the light). Adjust the seam shading (radius / strength) and the lekku color (gains, saturation, brightness): the view updates live.
     Color sliders: the game lights colors non-linearly (about gain^2.4), so 5% is clearly visible. Double-click a slider to reset it.
  4. Build textures: writes <output>/textures/Twilek/ (femalehead*, FemaleLekku, malehead*, MaleLekku). In MO2 refresh and enable the output mod BELOW the Twi'lek mod (lower in the list = higher priority) so its textures win.
  5. Check the color in game. Take a screenshot across the hairline, then in the Studio press "Match by points...": open (or paste) the screenshot, click a SKIN point and the LEKKU point right next to it
     (2-3 pairs along the hairline), and Apply: the colors around each point are averaged (pores and shadows are trimmed) and the lekku gains are corrected. Build, screenshot again, repeat once: the second
     measurement teaches the Studio how strongly the screen follows the gain. 'Use the 3D view' does the same on the preview (a rough match before you go into the game).
  The window's twin without a window:  python tools/skin_studio/studio_cli.py build --female <folder> --male <folder> --out <mod folder>   (--help for options)
  "Female head": the human ear is removed from every map (diffuse, _s, _sk) and the ear normals are baked; "High Poly Head variant" needs High Poly Head's female head mesh (see get_reference_assets.py).
  "Male head": the male Twi'lek wears the standard male head with your male skin's maps copied under Textures/Twilek (malehead*.dds); the normal map gets the seam shading, and the lekku color is matched.

WITHOUT PYTHON: the layers in layers/ (female only)
  All layers are transparent PNGs in the UV layout of the head textures; use the 4096 version for a 4096 diffuse, 2048 for 2048 maps (scale the layer to your map size).
  * ear_zone_mask_*.png          grayscale mask of the vanilla ear area (feathered). Use it to select the ear in femalehead.dds, _s and _sk and repaint with content-aware fill / clone from the cheek and
                                 temple (the Twi'lek ear sits at that place and should look like plain skin). Keep a little skin grain.
  * geometry_msn_overlay_*.png   RGBA model-space normal map patch (RGB = normal, A = where it applies, feathered). Place it ABOVE the skin set's femalehead_msn.dds in a single layer
                                 (normal blend mode, 100%), then flatten and save as BC7 (no alpha needed). It contains the Twi'lek ear dome and the hairline seam shading.
  * The lekku color: start from the mod's own Textures/Twilek/FemaleLekku.dds (it matches the head installed with the mod, Textures/Twilek/femalehead.dds). Multiply it per channel by
                                 gain = face mean color of YOUR head diffuse / face mean color of the installed femalehead.dds
                                 where "face mean color" = average RGB of the central face area of femalehead.dds (25-80% height, 25-75% width, ignoring the black gutter).
                                 Keep its alpha (transparent outside the lekku) and save as FemaleLekku.dds (BC7) in your output mod. Same for the male: MaleLekku.dds / malehead.dds.

OLDER COMMAND LINE (female only, profile based): tools/twilek_face_tool/twilek_skin_match.py build --profile tools/twilek_face_tool/skin_profiles/my_skin.json   (the Studio uses the same code).

Do NOT ship Bethesda's or the skin author's textures in your own release without their permission: publish only the files you made from the patches/tools, as a patch for the skin set.
"""


def main():
    ap = argparse.ArgumentParser(description="the Skin Kit option of the installer = the packaged Twi'lek Skin Studio (tools/Twilek Skin Studio, built by build_studio_exe.py), placed in <out>/tools/Twilek Skin Studio")
    ap.add_argument("--out", default=os.path.join(ROOT, "Twilek Race Mod 2.0 (FOMOD)", "files", "50 Skin Kit")); a = ap.parse_args()
    app = os.path.join(HERE, "Twilek Skin Studio")
    if not os.path.exists(os.path.join(app, "TwilekSkinStudio.exe")): raise SystemExit("the packaged Studio is missing: run  python tools/build_studio_exe.py  first")
    if os.path.exists(a.out): shutil.rmtree(a.out)
    dst = os.path.join(a.out, "tools", "Twilek Skin Studio")
    shutil.copytree(app, dst, ignore=shutil.ignore_patterns("work", "__pycache__")); os.makedirs(os.path.join(dst, "work"), exist_ok=True)
    print("skin kit:", dst)


if __name__ == "__main__":
    main()
