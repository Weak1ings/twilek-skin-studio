import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_app as A
C.HERE = r"E:\Modlists\SME\mods\Twilek Skin Kit\tools\skin_studio"
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.show()
orig = w.cfg["assets"]["female_head_nif"]
class Patched(dict): pass
def wait(cond, timeout=200):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
# make the FEMALE side fail: point its head mesh at a missing file after auto-detect has run
import types
real = C.auto_detect
def patched(cfg, cache, log=print, start=None):
    r = real(cfg, cache, log=log, start=start); cfg["assets"]["female_head_nif"] = "nope.nif"; return r
C.auto_detect = patched
w.btn_auto.click(); wait(lambda: w.prepared["male"], 200); wait(lambda: not any(w.busy.values()))
print("prepared:", w.prepared); print("female state:", w.panels["female"].loadstate.text()); print("male state:", w.panels["male"].loadstate.text()); print("male folder:", w.panels["male"].folder.text()); print("male status:", w.panels["male"].status.text())
