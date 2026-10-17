import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import studio_core as C, studio_ear as EAR
from PIL import Image
cfg = C.load_cfg(); cfg["male"]["enabled"] = False
cfg["female"]["head_dir"] = r"E:/Modlists/SME/mods/BnP female skin (Replacer+Player version)/textures/actors/character/female"
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
S = C.Session(cfg, log=lambda s: None)
a = S.prepare("female"); msnA = a["msn"].copy(); difA = a["out"]["femalehead"][1].copy(); sA = a["out"]["femalehead_s"][1].copy() if a["out"]["femalehead_s"][0] == "arr" else None
# a hand-painted patch on the temple, away from the ear (so only the manual mask can explain a change there)
Q, T, UV = a["Q"], a["T"], a["UV"]; e = EAR.EarPaint(Q, T, UV)
rng = np.where(e.cov & (np.abs(e.pos[..., 0]) > 4.0) & (e.pos[..., 2] > 3.5) & (e.pos[..., 1] > 1.5))     # the temple, in front of the ear
yy, xx = rng[0][len(rng[0]) // 2], rng[1][len(rng[1]) // 2]; hit = e.pos[yy, xx]
e.stroke(hit, 2.0); print("painted texels (1024 map):", e.coverage(), "at", np.round(hit, 2))
path = os.path.join(os.environ["TEMP"], "ear_probe_mask.png"); e.save(path)
cfg["female"]["ear_manual"] = True; cfg["female"]["ear_mask_path"] = path; cfg["female"]["ear_manual_mode"] = "add"
b = S.prepare("female"); msnB = b["msn"]; difB = b["out"]["femalehead"][1]
H, W = msnB.shape[:2]
m = np.asarray(Image.open(path).resize((W, H), Image.NEAREST)) > 100
dm = np.abs(msnB.astype(int) - msnA.astype(int)).max(-1)
print("msn: texels in the painted area %d; changed there: %d (%.0f %%) ; changed outside the area: %d" % (m.sum(), (dm[m] > 0).sum(), 100.0 * (dm[m] > 0).mean(), (dm[~m] > 0).sum()))
mm = np.asarray(Image.open(path).resize((difA.shape[1], difA.shape[0]), Image.NEAREST)) > 100
dd = np.abs(difB.astype(int) - difA.astype(int)).max(-1); print("diffuse: changed in the area %.0f %%" % (100.0 * (dd[mm] > 0).mean()))
