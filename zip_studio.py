"""zip_studio - the packaged Twi'lek Skin Studio as its own download: tools/Twilek Skin Studio (exe + _internal + data + bin + resources + README) inside a 'Twilek Skin Studio' folder.
usage: python tools/zip_studio.py [studio folder] [zip]      (build the folder first: python tools/build_studio_exe.py)"""
import os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Twilek Skin Studio")
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "Twilek Skin Studio.zip")
if not os.path.exists(os.path.join(src, "TwilekSkinStudio.exe")): raise SystemExit("not built: " + src)
n = 0
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for dp, dn, fs in os.walk(src):
        dn[:] = [d for d in dn if d not in ("__pycache__", "work")]
        for f in sorted(fs):
            full = os.path.join(dp, f)
            z.write(full, os.path.join("Twilek Skin Studio", os.path.relpath(full, src)))
            n += 1
    z.writestr("Twilek Skin Studio/work/README.txt", "The program stores its settings and temporary files here.\n")
print("zipped %d files -> %s (%.1f MB)" % (n, dst, os.path.getsize(dst) / 1e6))
