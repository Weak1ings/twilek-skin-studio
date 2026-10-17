import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_app as A, studio_match as MT
C.HERE = r"E:\Modlists\SME\mods\Twilek Skin Kit\tools\skin_studio"
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.resize(1500, 900); w.show()
def wait(cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.cfg["female"]["enabled"] = False
w.btn_auto.click(); wait(lambda: w.prepared["male"]); wait(lambda: not any(w.busy.values()))
for _ in range(40): app.processEvents(); time.sleep(0.05)
w.tabs.setCurrentIndex(1); w.view.view(145, 24, 0.6, (0, -2, 5)); app.processEvents()
V = w.view; W, H = 1400, 900
def img(show_head, show_shell, **kw):
    V.set_visible("head", show_head); V.set_visible("shell", show_shell); im = V.render_image(W, H, **kw).convertToFormat(MT.QImage.Format.Format_RGB888)
    return np.frombuffer(im.constBits(), np.uint8).reshape(H, im.bytesPerLine())[:, :W * 3].reshape(H, W, 3).copy()
bg = np.array([0x20, 0x23, 0x29])
hm = (np.abs(img(True, False, flat=True, normals=False).astype(int) - bg).sum(-1) > 12); sm = (np.abs(img(False, True, flat=True, normals=False).astype(int) - bg).sum(-1) > 12)
V.set_visible("head", True); V.set_visible("shell", True)
# a shell pixel with a head-only pixel about 40 px to its left; both well inside their regions
from scipy.ndimage import binary_erosion
he, se = binary_erosion(hm & ~sm, iterations=12), binary_erosion(sm, iterations=12)
pairs = []
ys, xs = np.where(se)
for y, x in zip(ys[::997], xs[::997]):
    for dx in range(-90, 91, 10):
        if 0 <= x + dx < W and he[y, x + dx] and abs(dx) > 30: pairs.append(((x + dx, y), (x, y))); break
    if len(pairs) >= 3: break
print("pairs", pairs)
p = w.panels["male"]; res = []
for mult in (0.85, 1.0):
    for s_ in p.gain: s_.set(mult)
    p.pull(); w.refresh_colour("male"); app.processEvents()
    for tag, kw in (("unlit", dict(flat=True, normals=False)), ("lit", dict(flat=False, normals=False))):
        im = img(True, True, **kw); r = []
        for (sx, sy), (lx, ly) in pairs: r.append(MT.sample(im, lx, ly, 6) / np.maximum(MT.sample(im, sx, sy, 6), 1))
        res.append((mult, tag, np.round(np.median(r, 0), 3).tolist()))
for r in res: print(r)
# the real dialog path with the view showing normals + unlit toggled on
w.view.set_show_normals(True); w.view.set_flat(True)
class Host:
    def __init__(h): h.sex = "male"; h.history = []
    def gain_mult(h): p.pull(); return list(w.cfg["male"]["gain_mult"])
    def built_gain_mult(h): return None
    def apply_gain(h, g):
        for s_, v in zip(p.gain, g): s_.set(min(max(v, 0.5), 1.6))
        p.pull(); w.refresh_colour("male")
    def render(h, lit=False): return img(True, True, flat=not lit, normals=False)
for s_ in p.gain: s_.set(0.85)
p.pull(); w.refresh_colour("male")
d = MT.MatchDialog(Host()); d.show(); app.processEvents(); d.use_view()
for (a, b) in pairs: d.click(*a); d.click(*b)
print("before:", d.out.text().splitlines()[-1])
d.apply(); app.processEvents(); print("after :", d.out.text().splitlines()[-1]); print(d.note.text()); print("gain mults", [round(s_.value(), 3) for s_ in p.gain])
