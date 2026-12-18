"""zip_studio - the packaged Twi'lek Skin Studio as its own download (2026-10-22: no longer an option of the main installer; Nexus flagged the main file because of the .exe).
The zip is a mod: tools/Twilek Skin Studio/... (exe + _internal + data + bin + resources + source + README) and a minimal FOMOD that installs the tools folder, so Mod Organizer 2
and Vortex install it without asking for a data folder. Without a mod manager: extract into the game's Data folder. It needs Twi'lek Race 2.0 installed (it reads its lekku files).
usage: python tools/zip_studio.py [studio folder] [zip] [version]      (build the folder first: python tools/build_studio_exe.py)"""
import os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Twilek Skin Studio")
VERSION = sys.argv[3] if len(sys.argv) > 3 else "1.2.1"
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "Twi'lek Skin Studio - %s.zip" % VERSION)
if not os.path.exists(os.path.join(src, "TwilekSkinStudio.exe")): raise SystemExit("not built: " + src)
INFO = ("<fomod>\n  <Name>Twi'lek Skin Studio</Name>\n  <Author>Weak1ings</Author>\n  <Version>%s</Version>\n  <Website>https://github.com/Weak1ings/twilek-skin-studio</Website>\n"
        "  <Description>Builds the Twi'lek head and lekku textures for any skin set. Requires Twi'lek Race 2.0.</Description>\n</fomod>\n") % VERSION
CONFIG = ('<?xml version="1.0" encoding="UTF-16"?>\n<config xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://qconsulting.ca/fo3/ModConfig5.0.xsd">\n'
          "  <moduleName>Twi'lek Skin Studio</moduleName>\n  <requiredInstallFiles><folder source=\"tools\" destination=\"tools\"/></requiredInstallFiles>\n</config>\n")
n = 0
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.writestr("fomod/info.xml", INFO.encode("utf-8-sig")); z.writestr("fomod/ModuleConfig.xml", CONFIG.encode("utf-16"))
    for dp, dn, fs in os.walk(src):
        dn[:] = [d for d in dn if d not in ("__pycache__", "work")]
        for f in sorted(fs):
            full = os.path.join(dp, f)
            z.write(full, os.path.join("tools", "Twilek Skin Studio", os.path.relpath(full, src)))
            n += 1
    z.writestr("tools/Twilek Skin Studio/work/README.txt", "The program stores its settings and temporary files here.\n")
print("zipped %d files -> %s (%.1f MB)" % (n, dst, os.path.getsize(dst) / 1e6))
