#!/usr/bin/env python3
"""
build_studio_exe - package the Twi'lek Skin Studio as a self-contained program: tools/Twilek Skin Studio/TwilekSkinStudio.exe

  python build_studio_exe.py [--assets <released Studio folder>] [--texconv <texconv.exe>]
      needs the build environment _studio_build/venv (in this folder, or one level up): python -m venv _studio_build/venv, then
      _studio_build/venv/Scripts/python -m pip install numpy scipy pillow PySide6 pyinstaller
      --assets: the files the repository does not carry - the original Twi'lek head (data/Twi'lekFHead.nif), the image-editor layers (resources/layers)
      and texconv (bin/texconv.exe) - taken from an extracted release of the Studio ('tools/Twilek Skin Studio' in 'Twi'lek Skin Studio - <version>.zip').
      Without it they are made from the project folders around this one (the author's setup).

Result (zip_studio.py packages this folder as the 'Twi'lek Skin Studio' download; it installs to <mod>/tools/Twilek Skin Studio):
  TwilekSkinStudio.exe + _internal/   the program with Python, numpy, scipy, Pillow, PySide6 and PyNifly inside (nothing to install)
  data/                               the original Twi'lek head (before the ear reshape) and the lekku layout; everything else comes from the Twi'lek Race 2.0 install
  bin/texconv.exe                     Microsoft DirectXTex texconv (MIT licence) for writing the .dds files
  resources/layers/                   transparent PNG layers for people who prefer an image editor to the Studio
  work/                               the only place the program writes to besides your output folder (settings, the vanilla heads read from your BSA, ear masks)
  README - Twilek Skin Studio.txt
"""
import argparse, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
BUILD = next((b for b in (os.path.join(HERE, "_studio_build"), os.path.join(ROOT, "_studio_build")) if os.path.exists(os.path.join(b, "venv", "Scripts", "python.exe"))),
             os.path.join(HERE, "_studio_build"))                                             # a clone of the repository: here; the author's project: one level up
VENV_PY = os.path.join(BUILD, "venv", "Scripts", "python.exe")
ASSETS = None; TEXCONV = None                                                                   # --assets / --texconv (main)
APPDIR = os.path.join(HERE, "Twilek Skin Studio")
SRC_STUDIO = os.path.join(HERE, "skin_studio"); SRC_FACE = os.path.join(HERE, "twilek_face_tool")
TEXCONV_CANDIDATES = [r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"]
EXCLUDES = ["tkinter", "matplotlib", "pytest", "IPython", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
            "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtNetwork", "PySide6.QtSql", "PySide6.QtSvg", "PySide6.QtTest", "PySide6.QtDesigner"]


def build_exe():
    dist = os.path.join(BUILD, "dist"); work = os.path.join(BUILD, "pyi_work")
    for d in (dist, work):
        if os.path.exists(d): shutil.rmtree(d)
    pyn = os.path.join(SRC_FACE, "pynlib")
    cmd = [VENV_PY, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "TwilekSkinStudio", "--distpath", dist, "--workpath", work, "--specpath", BUILD,
           "--paths", SRC_STUDIO, "--paths", SRC_FACE,
           "--add-data", "%s%s%s" % (pyn, os.pathsep, "pynlib"), "--add-binary", "%s%s%s" % (os.path.join(pyn, "NiflyDLL.dll"), os.pathsep, ".")]
    for e in EXCLUDES: cmd += ["--exclude-module", e]
    cmd += [os.path.join(SRC_STUDIO, "studio_app.py")]
    print(" ".join(cmd)); subprocess.check_call(cmd)
    return os.path.join(dist, "TwilekSkinStudio")


def data_files(app):
    """data/: only what the Twi'lek Race 2.0 install does not have. The lekku meshes, the lekku color + normal maps and the installed heads are read from the install
    (the Studio is installed with the mod, <mod>/tools/Twilek Skin Studio)."""
    d = os.path.join(app, "data"); os.makedirs(d, exist_ok=True)
    head = os.path.join(ASSETS, "data", "Twi'lekFHead.nif") if ASSETS else os.path.join(ROOT, "_CONVERTED_BACKUP", "meshes", "Twilek", "Twi'lekFHead.nif")
    if not os.path.exists(head): raise SystemExit("the original Twi'lek head is missing: %s (use --assets <released Studio folder>)" % head)
    shutil.copyfile(head, os.path.join(d, "Twi'lekFHead.nif"))                                   # the head BEFORE the ear reshape (the Studio reshapes it)
    sys.path.insert(0, SRC_FACE); import lekku_uv as LU
    for sex in ("female", "male"): shutil.copyfile(LU.plan_path(sex), os.path.join(d, os.path.basename(LU.plan_path(sex))))   # the lekku layout (lekku_uv): pieces for the detail synthesis
    import lekku_markings as LMK
    for sex in ("female", "male"): shutil.copyfile(LMK.SCALP_FILE % sex, os.path.join(d, os.path.basename(LMK.SCALP_FILE % sex)))   # the markings' scalp layout
    fb = os.path.join(HERE, "data", "studio_fallback")                                      # the references for an install without skin textures (tools/studio_fallback.py)
    if not os.path.isdir(fb): raise SystemExit("missing %s: run tools/studio_fallback.py <release FOMOD folder>" % fb)
    shutil.copytree(fb, os.path.join(d, "fallback"), dirs_exist_ok=True)
    print("data: original head + %s + fallback references" % ", ".join(os.path.basename(LU.plan_path(s)) for s in ("female", "male")))
    bin_ = os.path.join(app, "bin"); os.makedirs(bin_, exist_ok=True)
    cands = [TEXCONV, os.environ.get("TEXCONV"), os.path.join(ASSETS, "bin", "texconv.exe") if ASSETS else None, shutil.which("texconv.exe")] + TEXCONV_CANDIDATES
    tc = next((p for p in cands if p and os.path.exists(p)), None)
    if not tc: raise SystemExit("texconv.exe not found: give --texconv <path>, set TEXCONV, or put it on the PATH (DirectXTex releases: https://github.com/microsoft/DirectXTex/releases)")
    shutil.copyfile(tc, os.path.join(bin_, "texconv.exe"))
    open(os.path.join(bin_, "texconv - LICENSE.txt"), "w", encoding="utf8").write(
        "texconv.exe is part of Microsoft DirectXTex (https://github.com/microsoft/DirectXTex), released under the MIT licence:\n"
        "Copyright (c) Microsoft Corporation. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the software\n"
        "without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software. The software is provided \"as is\",\n"
        "without warranty of any kind.\n")


def layers_and_readme(app):
    sys.path.insert(0, HERE)
    import studio_readme
    import tempfile
    res = os.path.join(app, "resources"); os.makedirs(res, exist_ok=True)
    if ASSETS:                                                                                   # the layers of a released Studio (made from project files the repository does not carry)
        src = os.path.join(ASSETS, "resources", "layers")
        if not os.path.isdir(src): raise SystemExit("no resources/layers in %s" % ASSETS)
        shutil.copytree(src, os.path.join(res, "layers"), dirs_exist_ok=True)
    else:
        import make_skin_kit as K
        w = tempfile.mkdtemp(prefix="studio_layers_")
        try: K.layers(res, w)
        finally: shutil.rmtree(w, ignore_errors=True)
    os.makedirs(os.path.join(app, "work"), exist_ok=True)
    open(os.path.join(app, "README - Twilek Skin Studio.txt"), "w", encoding="utf8").write(studio_readme.TEXT)
    markings_kit(app)


def markings_kit(app):
    """Blender kit/: the lekku markings kit for Blender (make_markings_kit.py; needs Blender and the mod install), or the kit of a released Studio (--assets)"""
    dst = os.path.join(app, "Blender kit")
    src = os.path.join(ASSETS, "Blender kit") if ASSETS else None
    if src and os.path.isdir(src): shutil.copytree(src, dst, dirs_exist_ok=True); print("Blender kit: copied from --assets"); return
    r = subprocess.run([sys.executable, os.path.join(HERE, "make_markings_kit.py"), "--out", dst])
    if r.returncode != 0 or not os.path.exists(os.path.join(dst, "Lekku Markings Kit.blend")):
        print("WARNING: no Blender kit (make_markings_kit.py failed: Blender or the mod install missing); the Studio works without it")


def licence_and_source(app):
    """GPL-3.0 (PyNifly is GPL-3.0, so the packaged Studio is too): LICENSE.txt, THIRD-PARTY-NOTICES.txt and the corresponding source code -
    every file the Studio's git repository tracks, as it is in the working tree the exe was built from -> source/Twilek Skin Studio - source code.zip"""
    import zipfile
    shutil.copyfile(os.path.join(HERE, "LICENSE"), os.path.join(app, "LICENSE.txt")); shutil.copyfile(os.path.join(HERE, "THIRD-PARTY-NOTICES.txt"), os.path.join(app, "THIRD-PARTY-NOTICES.txt"))
    r = subprocess.run(["git", "-C", HERE, "ls-files", "-z"], capture_output=True)
    if r.returncode != 0: raise SystemExit("the source zip needs the Studio's git repository (git ls-files failed): " + r.stderr.decode(errors="replace"))
    files = [f for f in r.stdout.decode("utf-8").split("\0") if f]
    sd = os.path.join(app, "source"); os.makedirs(sd, exist_ok=True); zp = os.path.join(sd, "Twilek Skin Studio - source code.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(os.path.join(HERE, f), "twilek-skin-studio/" + f)
    print("source: %d files -> %s (%.1f MB)" % (len(files), zp, os.path.getsize(zp) / 1e6))


def main():
    global ASSETS, TEXCONV
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", help="an extracted released Studio folder (tools/Twilek Skin Studio): the original head, the layers and texconv")
    ap.add_argument("--texconv", help="texconv.exe to bundle (default: TEXCONV, the --assets folder, the PATH)")
    a = ap.parse_args(); ASSETS = os.path.abspath(a.assets) if a.assets else None; TEXCONV = a.texconv
    if ASSETS and os.path.normcase(ASSETS) == os.path.normcase(APPDIR): raise SystemExit("--assets must not be the build output folder (%s): extract the release elsewhere" % APPDIR)
    if not os.path.exists(VENV_PY): raise SystemExit("build environment missing: " + VENV_PY)
    built = build_exe()
    if os.path.exists(APPDIR): shutil.rmtree(APPDIR)
    shutil.copytree(built, APPDIR)
    data_files(APPDIR); layers_and_readme(APPDIR); licence_and_source(APPDIR)
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fs in os.walk(APPDIR) for f in fs)
    print("built %s (%.0f MB)" % (APPDIR, size / 1e6))
    r = subprocess.run([os.path.join(APPDIR, "TwilekSkinStudio.exe"), "--selftest"], cwd=APPDIR, timeout=300)
    st = os.path.join(APPDIR, "work", "selftest.txt")
    print(open(st, encoding="utf8").read() if os.path.exists(st) else "no selftest output")
    print("selftest exit code", r.returncode)


if __name__ == "__main__":
    main()
