"""studio_fallback - the Skin Studio's fallback references, for an install of Twi'lek Race 2.0 without skin textures (installer option 'None (Skin Studio textures)').

The Studio reads two references per sex from the install: the lekku color (FemaleLekku.dds / MaleLekku.dds) and the head it was matched to (femalehead.dds /
malehead.dds). It only uses the lekku color smoothed per piece (lekku_color.smooth_base works at 512 px) and the head's mean face color (face_mean). So the
fallback is small: the lekku color at 1024 px (our texture) and a solid image of the matched head's mean face color (no copy of a skin mod's head texture).
Pairs: female = the BnP set, male = the SkySight set (the middle one of the male sets).

  python tools/studio_fallback.py <release FOMOD folder>      -> tools/data/studio_fallback/  (build_studio_exe copies it to data/fallback)
"""
import os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "twilek_face_tool"))
OUT = os.path.join(HERE, "data", "studio_fallback")
PAIRS = {"female": ("20 Skin BnP", "FemaleLekku.dds", "femalehead.dds"), "male": ("21 Male SkySight", "MaleLekku.dds", "malehead.dds")}


def main(rel, force=False):
    import lekku_tex as LT, twilek_face_tool as F
    anchor = os.path.join(OUT, "ANCHOR.txt")
    if os.path.exists(anchor) and not force:                                                    # frozen references (2026-10-26): regenerated from a release whose sets were BUILT from them,
        raise SystemExit("studio_fallback: the references are frozen (%s). --force to replace them anyway" % anchor)   # the lighting match compounded every round (lekku 75 -> 105)
    os.makedirs(OUT, exist_ok=True)
    for sex, (opt, lekku, head) in PAIRS.items():
        d = os.path.join(rel, "files", opt, "Textures", "Twilek")
        lk = LT.read_dds(os.path.join(d, lekku))[..., :3]
        Image.fromarray(np.asarray(lk, np.uint8)).resize((1024, 1024), Image.LANCZOS).save(os.path.join(OUT, os.path.splitext(lekku)[0] + ".png"), optimize=True)
        m = F.face_mean(LT.read_dds(os.path.join(d, head))[..., :3])
        Image.new("RGB", (64, 64), tuple(int(round(x)) for x in m)).save(os.path.join(OUT, os.path.splitext(head)[0] + "_mean.png"))
        print("%s: %s (1024) + %s mean face color %s  [from %s]" % (sex, lekku, head, np.round(m, 1).tolist(), opt))


if __name__ == "__main__":
    main(sys.argv[1], "--force" in sys.argv[2:])
