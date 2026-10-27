"""zip_studio_output - 'Twi'lek Skin Studio Output', an empty mod for the Skin Studio's results (2026-10-26). Installed once through the mod manager (Vortex, MO2) it is a mod the
manager already knows: the Studio finds it by its marker file (modlist.OUTPUT_MARKER) and writes the textures into it, so Vortex only needs Deploy (a folder the Studio
created itself appears in Vortex only after a restart).

usage: python tools/zip_studio_output.py [zip] [version]"""
import os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
VERSION = sys.argv[2] if len(sys.argv) > 2 else "1.0.0"
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Twi'lek Skin Studio Output - %s.zip" % VERSION)
sys.path.insert(0, os.path.join(HERE, "skin_studio")); import modlist as M

MARKER = """Twi'lek Skin Studio Output
==========================

This mod is intentionally empty. It holds the textures that the Twi'lek Skin Studio builds for your skin set.

Install it once with your mod manager, like any other mod. When the Skin Studio builds textures, it finds this mod by this file and writes
into it (textures/Twilek/...), so the mod manager already knows the mod:
  Vortex: press Deploy after building. Let this mod load AFTER Twi'lek Race 2.0 when Vortex asks about the conflict.
  Mod Organizer 2: place it BELOW Twi'lek Race 2.0 in the left pane (lower = higher priority).

Do not delete or rename this file: the Skin Studio uses it to recognise the mod. To return to the textures shipped with Twi'lek Race 2.0,
disable this mod (or delete the files in textures/Twilek).

Version %s
""" % VERSION
PLACEHOLDER = "The Twi'lek Skin Studio writes its textures into this folder.\n"

with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr(M.OUTPUT_MARKER, MARKER.replace("\n", "\r\n"))
    z.writestr("textures/Twilek/Twi'lek Skin Studio Output - placeholder.txt", PLACEHOLDER.replace("\n", "\r\n"))
print("wrote %s (%d bytes)" % (dst, os.path.getsize(dst)))
