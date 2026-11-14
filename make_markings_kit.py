"""
make_markings_kit - the Blender kit for painting lekku markings freehand (2026-11-12): 'Lekku Markings Kit.blend' + 'Lekku Marking.png' + a readme.

Several lekku styles (female and male, short to extra long) carry the MARKINGS UVs (lekku_markings.marking_uv, exactly as the game files) and share one black
picture; paint white on any of them in Blender's Texture Paint, save the picture, and turn it into a marking with the Skin Studio ('Lekku markings' ->
Import picture -> Export) or studio_markings.py convert.

  python make_markings_kit.py [--mod "<Twi'lek Race 2.0 mod folder>"] [--out <folder>] [--blender <blender.exe>]
"""
import argparse, glob, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "twilek_face_tool")); sys.path.insert(0, os.path.join(HERE, "skin_studio"))
import twilek_face_tool as F
import lekku_markings as LM
import lekku_tex as LT

MOD = r"E:\Modlists\JOJ\mods\Twi'lek Race 2.0"
STYLES = [("female", "Styles", "FrontalPartedShort", "Female - Short (Frontal Parted Short)"), ("female", "Styles", "BackRegular", "Female - Regular (Back Regular)"),
          ("female", "Styles", "BackLong", "Female - Long (Back Long)"), ("female", "Styles", "BackExtraLong", "Female - Extra Long (Back Extra Long)"),
          ("male", "Male", "MaleBackShort", "Male - Short (Male Back Short)"), ("male", "Male", "MaleBackRegular", "Male - Regular (Male Back Regular)"),
          ("male", "Male", "MaleBackLong", "Male - Long (Male Back Long)")]

README = """Lekku Markings Kit (Twi'lek Race 2.0) - paint lekku markings in Blender
=====================================================================

What is in it
  Lekku Markings Kit.blend   lekku styles, female and male, short to extra long. They all use the markings layout of the game, and they all show ONE picture:
  Lekku Marking.png          the marking (1024 x 4096, black). White = marking. Keep it next to the .blend.

Painting
  1. Open the .blend in Blender (4.x or newer). Click a lekku, switch to the 'Texture Paint' workspace (tab at the top) or press Ctrl+Tab -> Texture Paint.
  2. Paint WHITE where the marking goes (black or the eraser removes it). Grey = a see-through marking. X symmetry is on: both lekku get the same stroke.
     Untick the X mirror (the butterfly icon at the top right of the 3D view) to paint one lekku only.
  3. Every style shows the same picture: check a short and a long style, the female and the male. The marking sits at the same distance from the roots on
     every style; longer styles simply reach further down.
  4. Save the picture: in the Image Editor (or Texture Paint's 'Image' menu) choose Image -> Save (Alt+S). It writes Lekku Marking.png.
     (File -> Save only saves the .blend, not the picture.)
  5. Turn the picture into a marking: in the Twi'lek Skin Studio press 'Lekku markings...', 'Import picture...' (choose Lekku Marking.png), check it on the
     3D lekku, give the pack and the marking a name, press 'Export marking'. Copy Lekku Marking.png first if you want to keep several.

Good to know
  * The preview colour is the 'Marking colour' node of the materials (Shading workspace). In game the colour, opacity and glow are picked in RaceMenu.
  * Do not paint on the line where the scalp meets the lekku: it is a seam (the picture is cut there).
  * The lekku skin shown under the marking is only a preview (the mod's own lekku texture).
"""


def corners(sh, sex):
    raw = np.asarray(sh.verts, float); T = np.asarray(sh.tris, int); UV = np.asarray(sh.uvs, float)
    uv, pr, (src, T2) = LM.marking_uv(raw, T, UV, sex)
    return raw, T, uv[T2], UV[T]                                  # per corner: markings UV, skin UV (the triangles of T2 match T)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mod", default=MOD); ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "lekku_markings_kit"))
    ap.add_argument("--blender", default=None); a = ap.parse_args()
    bl = a.blender or next(iter(sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), reverse=True)), None)
    if not bl or not os.path.exists(bl): raise SystemExit("blender.exe not found (--blender)")
    NifFile, _ = F.load_pynifly(); tmp = tempfile.mkdtemp(); data = {}; names = []
    for i, (sex, sub, nm, label) in enumerate(STYLES):
        sh = [s for s in NifFile(os.path.join(a.mod, "meshes", "Twilek", sub, nm + ".nif")).shapes if s.name == "Lekku"][0]
        V, T, M, S = corners(sh, sex)
        data.update({"V_%d" % i: V.astype(np.float32), "T_%d" % i: T.astype(np.int32), "M_%d" % i: M.astype(np.float32), "S_%d" % i: S.astype(np.float32), "sex_%d" % i: sex})
        names.append(label); print("  ", label, len(V), "vertices")
    for sex, f in (("female", "FemaleLekku.dds"), ("male", "MaleLekku.dds")):
        p = os.path.join(a.mod, "textures", "Twilek", f); png = os.path.join(tmp, sex + "_skin.png")
        if os.path.exists(p): Image.fromarray(LT.read_dds(p)).resize((2048, 2048), Image.LANCZOS).save(png)
        data[sex + "_skin"] = png if os.path.exists(png) else ""
    npz = os.path.join(tmp, "kit.npz"); np.savez(npz, names=np.array(names, object), readme=README, **data)
    script = os.path.join(HERE, "skin_studio", "blender", "markings_kit_blend.py")
    r = subprocess.run([bl, "--background", "--factory-startup", "--python", script, "--", npz, a.out], capture_output=True, text=True)
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "KIT OK" in l or "Error" in l or "Traceback" in l or l.startswith("  File")))
    if "KIT OK" not in r.stdout: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("the Blender build failed")
    open(os.path.join(a.out, "README - Lekku Markings Kit.txt"), "w", encoding="utf8", newline="\r\n").write(README)
    print("kit:", a.out)


if __name__ == "__main__":
    main()
