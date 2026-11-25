#!/usr/bin/env python3
"""
Twi'lek Skin Studio - make the Twi'lek head maps and lekku colors for ANY skin set (female and male), with a live 3D preview.

  python studio_app.py [project.json]

1. pick the folder of your skin set's head maps (femalehead.dds / _msn / _s / _sk and/or malehead.dds / ...), press Load
2. look at the hairline in the 3D view: the seam between head and lekku. Color sliders (gain / saturation / brightness) and the seam-shading sliders update the view live
3. Build: writes <output>/textures/Twilek/*.dds - install that folder as a mod below the Twi'lek mod (or copy it over the mod's Textures\\Twilek)

The preview shades head and lekku through the same simple pipeline, so a color or shading step between them shows up the way it does in game (it is a preview, not the game's renderer). Final color: check in game.
"""
import json, os, sys, threading, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot
if not qt_boot.ensure_qt():
    sys.exit("PySide6 not found. Install it (pip install PySide6) or set STUDIO_QT_PATH to a folder that contains it.")
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QObject, QRectF
from PySide6.QtGui import QColor, QPalette, QDesktopServices, QPainter, QPen, QImage
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSplitter, QTabBar, QVBoxLayout, QWidget)
import studio_core as C
import modlist as M
import studio_match as MT
import studio_ear as EAR
import studio_gl as G

APP = "Twi'lek Skin Studio"


def shell_label(name):
    """FrontalCenteredBackLongMirror -> 'Frontal Centered Back Long Mirror'"""
    import re
    if name == "LynMeLekku": return "Lyn Me"
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
CFG_DIR = C.WORK if hasattr(C, "WORK") else os.path.join(HERE, "work")                  # everything the program stores lives in its own folder (work/)
CFG_PATH = os.path.join(CFG_DIR, "studio_config.json")


def dark(app):
    app.setStyle("Fusion"); p = QPalette()
    for role, col in ((QPalette.Window, "#1f2126"), (QPalette.Base, "#16181c"), (QPalette.AlternateBase, "#272a31"), (QPalette.Text, "#e6e8ec"), (QPalette.WindowText, "#e6e8ec"), (QPalette.Button, "#2d3139"),
                      (QPalette.ButtonText, "#e6e8ec"), (QPalette.Highlight, "#5aa2ff"), (QPalette.HighlightedText, "#0b1220"), (QPalette.ToolTipBase, "#2d3139"), (QPalette.ToolTipText, "#e6e8ec"), (QPalette.PlaceholderText, "#7d8490")):
        p.setColor(role, QColor(col))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor("#6d7480")); p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#6d7480")); app.setPalette(p)


class Job(QThread):
    """runs fn(log) in a thread; log lines and the result come back as signals"""
    line = Signal(str); done = Signal(object); failed = Signal(str); progress = Signal(float)

    def __init__(self, fn, parent=None):
        super().__init__(parent); self.fn = fn

    def run(self):
        try: self.done.emit(self.fn(self.line.emit, self.progress.emit))
        except SystemExit as e: self.failed.emit(str(e))
        except Exception as e: self.failed.emit("%s\n%s" % (e, traceback.format_exc()))


class Spinner(QWidget):
    """a small spinning wheel; spins while `spinning` is on, empty otherwise"""
    def __init__(self, parent=None):
        super().__init__(parent); self.setFixedSize(22, 22); self.angle = 0; self.on = False; self.t = QTimer(self); self.t.setInterval(40); self.t.timeout.connect(self._tick)

    def _tick(self): self.angle = (self.angle + 30) % 360; self.update()

    def set_spinning(self, on):
        if on == self.on: return
        self.on = on
        if on: self.t.start()
        else: self.t.stop()
        self.update()

    def paintEvent(self, e):
        if not self.on: return
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing); pen = QPen(QColor("#6aa6ff")); pen.setWidth(3); pen.setCapStyle(Qt.RoundCap); p.setPen(pen)
        p.drawArc(QRectF(3, 3, self.width() - 6, self.height() - 6), -self.angle * 16, 270 * 16)


class FloatSlider(QWidget):
    changed = Signal(float)

    def __init__(self, label, lo, hi, value, step=0.01, tip="", soft_max=None):
        """slider from lo to hi; the number box beside it can be typed into. A typed value may be anywhere in [lo, soft_max] (default hi): beyond the slider's end the slider just sits at its end"""
        super().__init__(); self.step = step; self.lo = lo; self.hi = hi; self.soft_max = hi if soft_max is None else soft_max; self._v = value
        h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0)
        self.lab = QLabel(label); self.lab.setMinimumWidth(92); self.s = QSlider(Qt.Horizontal); self.s.setRange(int(round(lo / step)), int(round(hi / step)))
        self.val = QLineEdit(); self.val.setFixedWidth(54); self.val.setAlignment(Qt.AlignRight); self.val.setToolTip("Type a number and press Enter (up to %g)" % self.soft_max)
        h.addWidget(self.lab); h.addWidget(self.s, 1); h.addWidget(self.val); self.setToolTip(tip); self.set(value); self.s.valueChanged.connect(self._ch); self.s.mouseDoubleClickEvent = lambda e: self.reset()
        self.val.editingFinished.connect(self._typed)
        self.default = value

    def _fmt(self, v): return "%.*f" % (2 if self.step < 0.1 else 1, v)
    def _ch(self, v): self._v = v * self.step; self.val.setText(self._fmt(self._v)); self.changed.emit(self._v)
    def _typed(self):
        try: v = float(self.val.text().replace(",", "."))
        except ValueError: self.val.setText(self._fmt(self._v)); return
        v = min(max(v, self.lo), self.soft_max)
        if abs(v - self._v) < 1e-9: self.val.setText(self._fmt(self._v)); return
        self.set(v); self.changed.emit(self._v)
    def value(self): return self._v
    def set(self, v):
        self._v = v; self.s.blockSignals(True); self.s.setValue(int(round(min(max(v, self.lo), self.hi) / self.step))); self.s.blockSignals(False); self.val.setText(self._fmt(v))
    def reset(self): self.set(self.default); self.changed.emit(self.default)


class PathRow(QWidget):
    changed = Signal(str)

    def __init__(self, folder=True, filt="All files (*)"):
        super().__init__(); self.folder, self.filt = folder, filt; h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0)
        self.e = QLineEdit(); b = QPushButton("Browse…"); b.setFixedWidth(78); h.addWidget(self.e, 1); h.addWidget(b); b.clicked.connect(self.pick); self.e.editingFinished.connect(lambda: self.changed.emit(self.e.text()))

    def pick(self):
        cur = self.e.text() or ""; p = QFileDialog.getExistingDirectory(self, "Choose folder", cur) if self.folder else QFileDialog.getOpenFileName(self, "Choose file", cur, self.filt)[0]
        if p: self.e.setText(p); self.changed.emit(p)

    def text(self): return self.e.text()
    def set(self, t): self.e.setText(t or "")


class SettingsDialog(QDialog):
    ROWS = (("texconv", "texconv.exe (DirectXTex)", False),
            ("assets.female_head_nif", "Original Twi'lek female head, before the ear reshape (Twi'lekFHead.nif)", False), ("assets.female_head_hd_nif", "High Poly Head female head (HD option)", False),
            ("assets.vanilla_female_head_nif", "Vanilla female head (femalehead.nif, for ear detection)", False),
            ("assets.male_head_nif", "Male head (vanilla malehead.nif)", False), ("assets.male_head_hd_nif", "High Poly Head male head (HD option)", False),
            ("assets.female_shell_nif", "Twi'lek Race 2.0: female lekku (Meshes/Twilek/LynMeLekku.nif)", False),
            ("assets.female_shell_dir", "Twi'lek Race 2.0: female lekku styles (Meshes/Twilek/Styles)", True), ("assets.male_shell_dir", "Twi'lek Race 2.0: male lekku (Meshes/Twilek/Male)", True),
            ("assets.female_lekku", "Twi'lek Race 2.0: female lekku color (Textures/Twilek/FemaleLekku.dds)", False), ("assets.male_lekku", "Twi'lek Race 2.0: male lekku color (Textures/Twilek/MaleLekku.dds)", False),
            ("assets.female_lekku_n", "Twi'lek Race 2.0: female lekku normal map (FemaleLekku_n.dds)", False), ("assets.male_lekku_n", "Twi'lek Race 2.0: male lekku normal map (MaleLekku_n.dds)", False),
            ("assets.female_head_ref", "Twi'lek Race 2.0: installed female head (femalehead.dds, the lekku color was matched to it)", False),
            ("assets.male_head_ref", "Twi'lek Race 2.0: installed male head (malehead.dds)", False))

    def __init__(self, cfg, parent=None):
        super().__init__(parent); self.setWindowTitle("Settings: tools and reference files"); self.cfg = cfg; self.resize(780, 360); f = QFormLayout(self); self.rows = {}
        for key, label, folder in self.ROWS:
            r = PathRow(folder); cur = cfg
            for k in key.split("."): cur = cur[k]
            r.set(cur); f.addRow(label, r); self.rows[key] = r
        self.size = QComboBox(); self.size.addItems(["8K (8192 x 8192, matches Twi'lek Race 2.0 1.2.0)", "4K (4096 x 4096, less video memory)"])
        self.size.setCurrentIndex(1 if int(cfg.get("lekku_size") or 8192) == 4096 else 0); f.addRow("Lekku colour texture size", self.size)
        b = QPushButton("OK"); b.clicked.connect(self.accept); f.addRow(b)

    def apply(self):
        for key, r in self.rows.items():
            parts = key.split("."); d = self.cfg
            for k in parts[:-1]: d = d[k]
            d[parts[-1]] = r.text()
        size = 4096 if self.size.currentIndex() == 1 else 8192
        if size != int(self.cfg.get("lekku_size") or 8192) or self.cfg.get("lekku_size_chosen"): self.cfg["lekku_size"] = size; self.cfg["lekku_size_chosen"] = True


class SexPanel(QWidget):
    """controls of one sex"""
    edited = Signal(str)                              # "blend" / "color" / "input"
    match = Signal()
    reload = Signal()
    ear_toggle = Signal(bool)
    ear_action = Signal(str)
    autofit = Signal(bool)                            # Auto match (True = advanced: also the transition settings)

    def __init__(self, sex, cfg):
        super().__init__(); self.sex, self.cfg = sex, cfg; c = cfg[sex]; v = QVBoxLayout(self); v.setContentsMargins(4, 4, 4, 4)
        g = QGroupBox("Head maps of the skin set"); f = QVBoxLayout(g)
        self.folder = PathRow(True); self.folder.set(c["head_dir"]); f.addWidget(self.folder)
        self.status = QLabel("(no folder chosen)"); self.status.setWordWrap(True); self.status.setStyleSheet("color:#9aa1ad"); f.addWidget(self.status)
        if sex == "female":
            self.hd = QCheckBox("High Poly Head variant (HD head)"); self.hd.setChecked(c["hd"]); f.addWidget(self.hd)
            self.ear = QCheckBox("Find the painted human ear on the texture (recommended)"); self.ear.setChecked(c["ear_detect"]); self.ear.setToolTip("Needs the vanilla female head; fills the ear area from the surrounding skin in every map"); f.addWidget(self.ear)
        else:
            self.hd = QCheckBox("High Poly Head male head (HD)"); self.hd.setChecked(c.get("hd", False)); self.hd.setToolTip("Shows and blends against High Poly Head's male head mesh (same UV layout as the vanilla head); needs its malehead.nif"); f.addWidget(self.hd)
        row = QHBoxLayout(); row.addWidget(QLabel("Lekku style shown / used for the seam:")); self.shell = QComboBox(); row.addWidget(self.shell, 1); f.addLayout(row)
        self.shell.setToolTip("The lekku style the preview shows and whose shape the head normals are blended toward. All styles share the same hairline and the same texture; pick the one you use most.")
        self.hd.toggled.connect(lambda _: self.reload.emit())                  # a different head mesh: load again
        self.loadstate = QLabel(""); self.loadstate.setWordWrap(True); f.addWidget(self.loadstate)
        self.load = QPushButton("Load / reload this skin set"); self.load.setToolTip("Reads the maps; for the female head this also cleans the ear and bakes the ear normals (about a minute)"); f.addWidget(self.load); v.addWidget(g)
        if sex == "female":
            g = QGroupBox("Ear area by hand (paint it on the 3D view)"); fe = QVBoxLayout(g)
            self.ear_paint = QCheckBox("Paint mode on the 3D view (left = paint, right = turn, middle = move)"); fe.addWidget(self.ear_paint)
            r_ = QHBoxLayout(); self.ear_tool = QComboBox(); self.ear_tool.addItems(["Add to the ear area", "Erase from the ear area"]); r_.addWidget(self.ear_tool, 1)
            self.ear_brush = FloatSlider("Brush", 0.5, 8.0, 2.0, 0.1, "Brush radius on the head surface (model units; the ear is about 3-4 units across)"); r_.addWidget(self.ear_brush, 2); fe.addLayout(r_)
            r_ = QHBoxLayout(); b1 = QPushButton("Start from the detected ear"); b2 = QPushButton("Clear"); r_.addWidget(b1); r_.addWidget(b2); fe.addLayout(r_)
            self.ear_use = QCheckBox("Use my ear area when loading"); self.ear_use.setChecked(c.get("ear_manual", False)); fe.addWidget(self.ear_use)
            r_ = QHBoxLayout(); r_.addWidget(QLabel("it")); self.ear_mode = QComboBox(); self.ear_mode.addItems(["replaces the detection", "is added to the detection"]); self.ear_mode.setCurrentIndex(0 if c.get("ear_manual_mode", "replace") == "replace" else 1); r_.addWidget(self.ear_mode, 1); fe.addLayout(r_)
            self.ear_info = QLabel("Painted texels are red in the view. Press 'Load / reload' to rebuild the maps with your area."); self.ear_info.setWordWrap(True); self.ear_info.setStyleSheet("color:#9aa1ad"); fe.addWidget(self.ear_info)
            self.ear_paint.toggled.connect(self.ear_toggle.emit); b1.clicked.connect(lambda: self.ear_action.emit("detected")); b2.clicked.connect(lambda: self.ear_action.emit("clear")); v.addWidget(g)
        g = QGroupBox("Seam shading (head normal map blended toward the lekku)"); f = QVBoxLayout(g)
        self.blend = QCheckBox("Blend the head normals toward the lekku near the hairline"); self.blend.setChecked(c["blend"]); f.addWidget(self.blend)
        self.radius = FloatSlider("Radius", 0.5, 4.5, c["blend_radius"], 0.1, "How far from the shell edge the head shading follows the lekku (model units). Double-click a slider to reset it.")
        self.strength = FloatSlider("Strength", 0.0, 1.0, c["blend_strength"], 0.05, "0 = original head shading, 1 = fully the lekku's shading at the edge")
        f.addWidget(self.radius); f.addWidget(self.strength); v.addWidget(g)
        g = QGroupBox("Lekku color (matched to the head)"); f = QVBoxLayout(g)
        self.btn_autofit = QPushButton("Auto match the lekku to the head"); self.btn_autofit.setMinimumHeight(30)
        self.btn_autofit.setToolTip("Measures the lekku and the head along the whole hairline (pairs of points next to each other) and sets the three gains so they agree. Takes a few seconds.")
        self.btn_autofit.setStyleSheet("QPushButton { background: #2f6fd6; color: white; font-weight: bold; } QPushButton:disabled { background: #3a3f49; color: #8a909c; }")
        self.cb_adv = QCheckBox("Advanced: also set Transition, reach, smooth, detail and Skin grain"); self.cb_adv.setToolTip("Adds a natural-looking starting point for the sliders below: the head's local color and pores carried onto the base of the lekku. More subjective; adjust to taste.")
        self.autofit_info = QLabel(""); self.autofit_info.setWordWrap(True); self.autofit_info.setStyleSheet("color:#9aa1ad")
        rb = QHBoxLayout(); self.btn_undo = QPushButton("Undo auto match"); self.btn_undo.setEnabled(False); self.btn_reset = QPushButton("Reset sliders to defaults")
        self.btn_reset.setToolTip("Puts every slider of this tab (seam shading and lekku color) back to its default value. Folders and options stay."); rb.addWidget(self.btn_undo); rb.addWidget(self.btn_reset)
        self.cb_lit = QCheckBox("Then match with lighting (the lit 3D view, closer to the game)")
        self.cb_lit.setToolTip("After the texture match, renders the lit 3D view from three hairline angles and corrects the gains until the head and the lekku look the same next to each other "
                               "WITH the light: the lekku and the head react differently to light (normal maps, shine), so equal texture colors can still look different in game.")
        self.cb_lit.setChecked(True)
        f.addWidget(self.btn_autofit); f.addWidget(self.cb_adv); f.addWidget(self.cb_lit); f.addWidget(self.autofit_info); f.addLayout(rb)
        self._undo = None
        self.btn_autofit.clicked.connect(lambda: self.autofit.emit(self.cb_adv.isChecked())); self.btn_undo.clicked.connect(self.undo_auto); self.btn_reset.clicked.connect(self.reset_defaults)
        self.auto = QLabel("auto gain: -"); self.auto.setStyleSheet("color:#9aa1ad"); f.addWidget(self.auto)
        self.gain = [FloatSlider(n, 0.5, 1.6, c["gain_mult"][i], 0.005, "Multiplier on the automatic gain. The game lights colors non-linearly (about gain^2.4): 5% here is clearly visible.") for i, n in enumerate(("Gain red", "Gain green", "Gain blue"))]
        for s in self.gain: f.addWidget(s)
        self.gall = FloatSlider("All gains", 0.8, 1.2, 1.0, 0.005, "Moves the three gains together (brighter / darker)"); f.addWidget(self.gall)
        self.sat = FloatSlider("Saturation", 0.5, 1.5, c["saturation"], 0.01); self.bri = FloatSlider("Brightness", 0.7, 1.3, c["brightness"], 0.01); f.addWidget(self.sat); f.addWidget(self.bri)
        self.trans = FloatSlider("Transition", 0.0, 2.0, c.get("transition", 0.0), 0.05, "Carries the head's slow color variations (a darker forehead, blush) onto the base of the lekku so the hairline has no step. 0 = off, 1 = the head's color. Type a number for more than the slider shows (up to 5)", soft_max=5.0)
        self.reach = FloatSlider("  reach", 2.0, 60.0, c.get("transition_reach", 10.0), 0.5, "How far down the lekku (model units) the transition fades out")
        self.smooth = FloatSlider("  smooth", 0.0, 20.0, c.get("transition_smooth", 6.0), 0.5, "Blurs the head color over the lekku surface (model units). The head texture has borders (hair / skin, shaded zones, UV islands); without this each one shows as a line on the lekku. 0 = off. Raise it if you see a line or a patch edge")
        self.detail = FloatSlider("  detail", 0.0, 2.0, c.get("transition_detail", 0.0), 0.05, "Also carries the head's fine detail (pores, grain) onto the lekku base. 0 = color only. Type a number for more (up to 5)", soft_max=5.0)
        self.grain = FloatSlider("Skin grain", 0.0, 2.0, c.get("lekku_grain", 0.0), 0.05, "Adds the head's own pore / grain pattern over the WHOLE lekku, so it is not a flat color. 0 = off, 1 = as strong as the head. Type a number for more (up to 4)", soft_max=4.0)
        f.addWidget(self.trans); f.addWidget(self.reach); f.addWidget(self.smooth); f.addWidget(self.detail); f.addWidget(self.grain)
        self.btn_match = QPushButton("Match by points…"); self.btn_match.setToolTip("Click a skin point and a lekku point next to it on a screenshot (or the 3D view); the gains are corrected from the averaged colors")
        self.btn_match.clicked.connect(self.match.emit); f.addWidget(self.btn_match)
        self.swatch = QLabel(); self.swatch.setFixedHeight(46); f.addWidget(self.swatch); v.addWidget(g); v.addStretch(1)
        self.folder.changed.connect(self._folder_picked); self.blend.toggled.connect(lambda _: self.edited.emit("blend"))
        for s in (self.radius, self.strength): s.changed.connect(lambda _: self.edited.emit("blend"))
        for s in self.gain + [self.sat, self.bri, self.trans, self.reach, self.smooth, self.detail, self.grain]: s.changed.connect(lambda _: self.edited.emit("color"))
        self._gall_last = 1.0; self.gall.changed.connect(self._all_gains); self.refresh_status()

    def _folder_picked(self, _):
        c = self.cfg[self.sex]; c["files"] = {}; c["sources"] = {}; c["head_dir"] = self.folder.text(); self.refresh_status()

    def _all_gains(self, v):
        k = v / self._gall_last; self._gall_last = v
        for s in self.gain: s.set(s.value() * k)
        self.edited.emit("color")

    def refresh_status(self):
        files = C.head_files_for(self.cfg, self.sex); names = {"diffuse": "diffuse", "msn": "normal (_msn)", "s": "_s", "sk": "_sk"}
        if not self.folder.text() and not files["diffuse"]: self.status.setText("(no folder chosen)"); return
        src = sorted(set((self.cfg[self.sex].get("sources") or {}).values()))
        self.status.setText("   ".join(("✓ " if files[k] else "✗ ") + n for k, n in names.items()) + ("" if files["diffuse"] and files["msn"] else "\nneeds at least the diffuse and the _msn file") + (("\nfrom: " + ", ".join(src)) if src and files["diffuse"] else ""))

    def push(self):
        """cfg -> panel (after a project was loaded); no signals are emitted"""
        c = self.cfg[self.sex]
        def chk(w, v):
            w.blockSignals(True); w.setChecked(bool(v)); w.blockSignals(False)
        self.folder.set(c.get("head_dir", "")); chk(self.blend, c["blend"]); chk(self.hd, c.get("hd", False))
        for sl, key, dflt in ((self.radius, "blend_radius", 3.0), (self.strength, "blend_strength", 0.9), (self.sat, "saturation", 1.0), (self.bri, "brightness", 1.0), (self.trans, "transition", 0.0), (self.reach, "transition_reach", 10.0),
                              (self.smooth, "transition_smooth", 6.0), (self.detail, "transition_detail", 0.0), (self.grain, "lekku_grain", 0.0)): sl.set(c.get(key, dflt))
        for sl, v in zip(self.gain, c["gain_mult"]): sl.set(v)
        self.gall.set(1.0); self._gall_last = 1.0
        if self.sex == "female":
            chk(self.ear, c["ear_detect"]); chk(self.ear_use, c.get("ear_manual", False)); self.ear_mode.setCurrentIndex(0 if c.get("ear_manual_mode", "replace") == "replace" else 1)
        i = self.shell.findData(c.get("shell", ""))
        if i >= 0: self.shell.blockSignals(True); self.shell.setCurrentIndex(i); self.shell.blockSignals(False)
        self.refresh_status()

    def _set_colour(self, d):
        """slider values from a dict of color_params-like keys (no signals); the caller emits the edit"""
        for sl, key in ((self.sat, "saturation"), (self.bri, "brightness"), (self.trans, "transition"), (self.reach, "reach"), (self.smooth, "smooth"), (self.detail, "detail"), (self.grain, "grain")):
            if key in d: sl.set(d[key])
        if "gain_mult" in d:
            for sl, v in zip(self.gain, d["gain_mult"]): sl.set(v)
            self.gall.set(1.0); self._gall_last = 1.0

    def apply_auto(self, res):
        """result of Session.auto_match -> sliders (the old values are kept for 'Undo')"""
        self._undo = self.colour_params(); d = {"gain_mult": res["gain_mult"]}
        st = res.get("settings") or {}
        for k_, k2 in (("transition", "transition"), ("transition_reach", "reach"), ("transition_smooth", "smooth"), ("transition_detail", "detail"), ("lekku_grain", "grain")):
            if k_ in st: d[k2] = st[k_]
        self._set_colour(d); self.btn_undo.setEnabled(True)
        txt = "%d pairs along the hairline (%d used). Head / lekku was %s; the gains now agree to within %.1f %% (spread along the hairline %.1f %%)." % (
            res["pairs"], res["kept"], [round(x, 3) for x in res["ratio_before"]], 100 * max(abs(x - 1) for x in res["ratio_after"]), 100 * res["spread"])
        if res.get("clipped"): txt += " A gain reached the slider's limit."
        if res["spread"] > 0.04 and not st: txt += " The head varies along the hairline: tick Advanced (Transition) to follow it."
        self.autofit_info.setText(txt)
        self.edited.emit("color")

    def undo_auto(self):
        if self._undo:
            self._set_colour(self._undo); self._undo = None; self.btn_undo.setEnabled(False); self.autofit_info.setText("auto match undone"); self.edited.emit("color")

    def reset_defaults(self):
        """seam shading and lekku color sliders back to the program's defaults"""
        d = C.default_cfg()[self.sex]
        self.radius.set(d["blend_radius"]); self.strength.set(d["blend_strength"]); self.blend.blockSignals(True); self.blend.setChecked(d["blend"]); self.blend.blockSignals(False)
        self._set_colour(dict(gain_mult=d["gain_mult"], saturation=d["saturation"], brightness=d["brightness"], transition=d["transition"], reach=d["transition_reach"], smooth=d["transition_smooth"],
                              detail=d["transition_detail"], grain=d["lekku_grain"]))
        self._undo = None; self.btn_undo.setEnabled(False); self.autofit_info.setText("sliders reset to the defaults")
        self.edited.emit("blend"); self.edited.emit("color")

    def colour_params(self):
        """the color settings as they are right now (for a background computation)"""
        return dict(gain_mult=[x.value() for x in self.gain], saturation=self.sat.value(), brightness=self.bri.value(), transition=self.trans.value(), reach=self.reach.value(),
                    detail=self.detail.value(), grain=self.grain.value(), smooth=self.smooth.value())

    def pull(self):
        """panel -> cfg"""
        c = self.cfg[self.sex]; c["head_dir"] = self.folder.text() or c["head_dir"]; c["blend"] = self.blend.isChecked(); c["blend_radius"] = self.radius.value(); c["blend_strength"] = self.strength.value()
        c["gain_mult"] = [s.value() for s in self.gain]; c["saturation"] = self.sat.value(); c["brightness"] = self.bri.value(); c["transition"] = self.trans.value(); c["transition_reach"] = self.reach.value(); c["transition_smooth"] = self.smooth.value(); c["transition_detail"] = self.detail.value(); c["lekku_grain"] = self.grain.value()
        c["shell"] = self.shell.currentData() or c.get("shell"); c["hd"] = self.hd.isChecked()
        if self.sex == "female": c["ear_detect"] = self.ear.isChecked()
        if self.sex == "female": c["ear_manual"] = self.ear_use.isChecked(); c["ear_manual_mode"] = "replace" if self.ear_mode.currentIndex() == 0 else "add"


class Main(QMainWindow):
    logline = Signal(str)                             # log lines from worker threads (see log())

    def __init__(self, project=None, overwrite=None):
        super().__init__(); self.setWindowTitle(APP); self.resize(1500, 920); self.logline.connect(self._append_log, Qt.QueuedConnection)
        self.proj_path = project; self.cfg = C.load_cfg(CFG_PATH); self.overwrite = os.path.abspath(overwrite) if overwrite else None
        if project and os.path.exists(project): C.merge_cfg(self.cfg, json.load(open(project, encoding="utf8")))
        self.S = None; self.jobs = []; self.prepared = {"female": False, "male": False}; self.cur = "female" if self.cfg["female"]["enabled"] else "male"
        self.shown = {}; self.pending = {}; self.busy = {"female": False, "male": False}; self.tex = {}; self.meshes = {}
        split = QSplitter(); self.setCentralWidget(split)
        # left: panels
        self.panels = {s: SexPanel(s, self.cfg) for s in ("female", "male")}
        self.tabs = QTabBar(); self.tabs.addTab("Female"); self.tabs.addTab("Male"); self.tabs.setExpanding(False)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(6, 6, 6, 6)
        self.setup_bar(lv)
        self.btn_auto = QPushButton("Auto: find my skins and load them"); self.btn_auto.setMinimumHeight(34)
        self.btn_auto.setToolTip("Finds the head textures that win in the load order above (female and male), texconv, the Twi'lek meshes and the vanilla heads, fills everything in and loads it. Then adjust and press Build.")
        self.btn_auto.setStyleSheet("QPushButton { background: #2f6fd6; color: white; font-weight: bold; } QPushButton:disabled { background: #3a3f49; color: #8a909c; }"); lv.addWidget(self.btn_auto); lv.addWidget(self.tabs)
        self.stack = QWidget(); sv = QVBoxLayout(self.stack); sv.setContentsMargins(0, 0, 0, 0)
        for p in self.panels.values(): sv.addWidget(p)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(self.stack); sc.setFrameShape(QFrame.NoFrame); lv.addWidget(sc, 1); left.setMinimumWidth(430); left.setMaximumWidth(560)
        # right: view + toolbar + build
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 6, 6, 6)
        self.view = G.SkinView(); self.view.unavailable.connect(lambda t: self.log("3D preview unavailable: " + t)); rv.addWidget(self.view, 1)
        tb = QGridLayout(); rv.addLayout(tb)
        for i, (name, args) in enumerate((("Front", (0, 6, 1.0)), ("Left side", (90, 6, 1.0)), ("Right side", (-90, 6, 1.0)), ("Back", (180, 10, 1.0)), ("Hairline ¾", (145, 24, 0.65, (0, -2, 5))), ("Crown", (180, 72, 0.7, (0, -2, 3))), ("Reset", None))):
            b = QPushButton(name); b.clicked.connect((lambda a: (lambda: self.view.view(*a)) if a else self.view.reset_view)(args)); tb.addWidget(b, 0, i)
        self.lrot = FloatSlider("Light turn", -180, 180, 35, 1); self.lhgt = FloatSlider("Light height", -30, 85, 30, 1); self.expo = FloatSlider("Exposure", 0.4, 2.0, 1.0, 0.05); self.amb = FloatSlider("Ambient", 0.0, 1.5, 0.5, 0.05)
        for s in (self.lrot, self.lhgt): s.changed.connect(lambda _: self.view.set_light(self.lrot.value(), self.lhgt.value()))
        self.expo.changed.connect(lambda v: self.view.set_rig(exposure=v)); self.amb.changed.connect(lambda v: self.view.set_rig(ambient=v))
        tb.addWidget(self.lrot, 1, 0, 1, 3); tb.addWidget(self.lhgt, 1, 3, 1, 4); tb.addWidget(self.expo, 2, 0, 1, 3); tb.addWidget(self.amb, 2, 3, 1, 4)
        row = QHBoxLayout(); rv.addLayout(row)
        self.cb_shell = QCheckBox("Lekku"); self.cb_shell.setChecked(True); self.cb_head = QCheckBox("Head"); self.cb_head.setChecked(True); self.cb_flat = QCheckBox("Unlit (colors only)"); self.cb_nrm = QCheckBox("Show normals")
        self.cb_shell.toggled.connect(lambda on: self.view.set_visible("shell", on)); self.cb_head.toggled.connect(lambda on: self.view.set_visible("head", on)); self.cb_flat.toggled.connect(self.view.set_flat); self.cb_nrm.toggled.connect(self.view.set_show_normals)
        self.tint = QPushButton("Skin tint…"); self.tint.setToolTip("Tint color multiplied onto both head and lekku (the game tints both with your skin tone / face tint)"); self.tint.clicked.connect(self.pick_tint)
        self.btn_preset = QPushButton("RaceMenu preset…"); self.btn_preset.setToolTip("Show a RaceMenu preset on the 3D view: its skin tone, makeup / face tints, face paint and lekku markings (to match markings to the face)")
        pm = QMenu(self.btn_preset); pm.addAction("Load preset…", self.load_preset); self.act_preset_layers = pm.addAction("Preset layers (on / off)…", self.open_preset_layers)
        self.act_preset_off = pm.addAction("Remove preset", self.remove_preset); self.act_preset_off.setEnabled(False); self.act_preset_layers.setEnabled(False); self.btn_preset.setMenu(pm)
        self.preset = None; self.preset_look = None; self.preset_resolver = None; self._tone_before = None; self.preset_off = set(); self.preset_win = None
        self.btn_marks = QPushButton("Lekku markings…"); self.btn_marks.setToolTip("Make lekku markings (patterns for the Lekku Markings option) on the 3D lekku, or convert a picture painted elsewhere"); self.btn_marks.clicked.connect(self.open_markings)
        for w in (self.cb_head, self.cb_shell, self.cb_flat, self.cb_nrm, self.tint, self.btn_preset, self.btn_marks): row.addWidget(w)
        row.addStretch(1)
        self.spin_label = QLabel("updating…"); self.spin_label.setStyleSheet("color:#9aa1ad"); self.spin_label.setVisible(False); self.spinner = Spinner(); row.addWidget(self.spin_label); row.addWidget(self.spinner)
        self.cbusy = {"female": False, "male": False}; self.cpending = {"female": False, "male": False}; self.loading = {"female": False, "male": False}; self.matching = {"female": False, "male": False}; self.building = False
        self._spin_timer = QTimer(self, interval=120); self._spin_timer.timeout.connect(self.update_spinner); self._spin_timer.start()
        # build bar
        bar = QHBoxLayout(); rv.addLayout(bar); self.out = PathRow(True); self.out.set(self.overwrite or self.cfg["out_dir"]); bar.addWidget(QLabel("Output folder:")); bar.addWidget(self.out, 1)
        self.btn_build = QPushButton("Build textures"); self.btn_build.clicked.connect(self.build); self.btn_open = QPushButton("Open folder"); self.btn_open.clicked.connect(self.open_out)
        self.btn_set = QPushButton("Settings…"); self.btn_set.clicked.connect(self.settings); self.btn_save = QPushButton("Save project…"); self.btn_save.clicked.connect(self.save_project); self.btn_openproj = QPushButton("Load project…"); self.btn_openproj.clicked.connect(self.load_project)
        self.btn_save.setToolTip("Saves all settings (folders, sliders, options) to a .json file. The Studio also remembers the last settings by itself when you close it."); self.btn_openproj.setToolTip("Loads a saved project: settings and sliders; then press 'Load / reload' on the skin set to read its textures")
        for b in (self.btn_build, self.btn_open, self.btn_save, self.btn_openproj, self.btn_set): bar.addWidget(b)
        self.prog = QProgressBar(); self.prog.setRange(0, 1000); self.prog.setTextVisible(False); self.prog.setFixedHeight(8); rv.addWidget(self.prog)
        self.logw = QPlainTextEdit(); self.logw.setReadOnly(True); self.logw.setMaximumHeight(140); self.logw.setStyleSheet("font-family: Consolas, monospace; font-size: 11px"); rv.addWidget(self.logw)
        split.addWidget(left); split.addWidget(right); split.setStretchFactor(1, 1)
        self.tabs.currentChanged.connect(self.tab_changed); self.btn_auto.clicked.connect(self.auto); self.queue = []; self.chain = False
        for s, p in self.panels.items():
            p.load.clicked.connect((lambda s_: lambda: self.load(s_))(s)); p.edited.connect((lambda s_: lambda what: self.edited(s_, what))(s)); p.match.connect((lambda s_: lambda: self.open_match(s_))(s)); p.reload.connect((lambda s_: lambda: self.prepared.get(s_) and not self.busy[s_] and self.load(s_))(s)); p.autofit.connect((lambda s_: lambda adv: self.autofit(s_, adv))(s))
        fp = self.panels["female"]; fp.ear_toggle.connect(self.ear_paint_toggled); fp.ear_action.connect(self.ear_action); self.view.stroke.connect(self.ear_stroke); self.view.stroke_end.connect(self.ear_stroke_end)
        fp.ear_brush.changed.connect(lambda v: setattr(self.view, "brush_units", v)); self.view.brush_units = fp.ear_brush.value()
        self.ear = None; self._ear_timer = QTimer(self, singleShot=True, interval=50); self._ear_timer.timeout.connect(self.ear_refresh)
        self.debounce = {s: QTimer(self, singleShot=True, interval=140) for s in self.panels}
        for s in self.panels: self.debounce[s].timeout.connect((lambda s_: lambda: self.refresh_blend(s_))(s))
        self.scan_shells(); self.tabs.setCurrentIndex(0 if self.cur == "female" else 1); self.tab_changed(self.tabs.currentIndex())
        miss = self.missing_assets()
        if miss: self.log("Missing reference files (open Settings…):\n  " + "\n  ".join(miss))
        if self.overwrite: self.setWindowTitle(APP + "  -  overwriting " + self.overwrite); self.log("Overwrite mode: the textures are written straight into  %s\\textures\\Twilek  (existing files are replaced)." % self.overwrite)

    # ------------------------------------------------------------------ load order (which mod manager / profile / game folder Auto reads)
    def setup_bar(self, lay):
        """the Load order bar: every Mod Organizer 2 instance, Vortex staging folder and game folder found (modlist.discover_setups; the one the Studio is installed in
        first), the MO2 profile, and Add… for one that was not found. The choice is saved (cfg 'setup'); None = where the Studio is installed (user, 2026-10-22)."""
        box = QGroupBox("Load order"); g = QGridLayout(box); g.setContentsMargins(8, 6, 8, 6); g.setVerticalSpacing(4)
        self.setup_combo = QComboBox(); self.setup_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); self.setup_combo.setMinimumContentsLength(18)
        self.setup_combo.setToolTip("Where Auto looks for your skins and for Twi'lek Race 2.0, and where the output goes.")
        self.setup_add = QPushButton("Add…"); self.setup_add.setToolTip("A Mod Organizer 2 instance, a Vortex staging folder or the game folder that is not in the list")
        self.profile_label = QLabel("Profile"); self.profile_combo = QComboBox(); self.profile_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); self.profile_combo.setMinimumContentsLength(18)
        self.setup_info = QLabel(); self.setup_info.setWordWrap(True); self.setup_info.setStyleSheet("color:#9aa1ad; font-size: 11px")
        g.addWidget(self.setup_combo, 0, 0, 1, 2); g.addWidget(self.setup_add, 0, 2); g.addWidget(self.profile_label, 1, 0); g.addWidget(self.profile_combo, 1, 1, 1, 2); g.addWidget(self.setup_info, 2, 0, 1, 3)
        g.setColumnStretch(1, 1); lay.addWidget(box)
        self.setup_here = M.locate(C.APP); self.fill_setups()
        self.setup_combo.activated.connect(lambda _: self.setup_changed(True)); self.profile_combo.activated.connect(lambda _: self.setup_changed()); self.setup_add.clicked.connect(self.add_setup)

    def fill_setups(self, select=None):
        """select: (kind, path) to show; default the saved choice, else where the Studio is installed"""
        saved = self.cfg.get("setup") or {}
        cur = select or ((saved["kind"], saved["path"]) if saved.get("path") else self.setup_here)
        found = M.discover_setups(self.cfg.get("extra_setups") or [], start=C.APP)
        if cur and os.path.exists(cur[1]) and not any(k == cur[0] and os.path.normcase(p) == os.path.normcase(cur[1]) for k, p in found): found.append(cur)
        self.setup_combo.clear()
        for k, p in found:
            here = self.setup_here and k == self.setup_here[0] and os.path.normcase(p) == os.path.normcase(self.setup_here[1])
            self.setup_combo.addItem(M.describe(k, p) + ("   [the Studio is installed here]" if here else ""), (k, p))
            self.setup_combo.setItemData(self.setup_combo.count() - 1, M.describe(k, p), Qt.ToolTipRole)
        if not found: self.setup_combo.addItem("No mod manager or game folder found: use Add…", None)
        i = next((n for n, (k, p) in enumerate(found) if cur and k == cur[0] and os.path.normcase(p) == os.path.normcase(cur[1])), 0)
        self.setup_combo.setCurrentIndex(i); self.fill_profiles(saved.get("profile", "") if not select else ""); self.show_setup()

    def fill_profiles(self, profile=""):
        d = self.setup_combo.currentData(); mo2 = bool(d) and d[0] == M.MO2
        self.profile_label.setVisible(mo2); self.profile_combo.setVisible(mo2); self.profile_combo.clear()
        if not mo2: return
        sel = M.read_ini(d[1]).get("selected_profile", "")
        self.profile_combo.addItem("The profile selected in MO2 (%s)" % sel if sel else "The profile selected in MO2", "")
        for n in M.mo2_profiles(d[1]): self.profile_combo.addItem(n, n)
        self.profile_combo.setCurrentIndex(max(0, self.profile_combo.findData(profile)))

    def chosen_setup(self):
        """(kind, path, profile) shown in the bar, or None"""
        d = self.setup_combo.currentData()
        return (d[0], d[1], self.profile_combo.currentData() or "" if d[0] == M.MO2 else "") if d else None

    def show_setup(self):
        """one line under the bar: what Auto will read and where the output goes"""
        ch = self.chosen_setup()
        if not ch: self.setup_info.setText("Auto needs a load order: add your Mod Organizer 2 instance, Vortex staging folder or game folder."); return
        try:
            ml = M.open_setup(*ch)
            what = ("profile '%s': %d enabled mods" % (ml.profile, len([n for n, _ in ml.mods if n != "overwrite"]))) if ch[0] == M.MO2 else \
                   ("%d mods in the staging folder" % len(ml.mods)) if isinstance(ml, M.VortexSetup) and ml.staging else "the files in the game's Data folder"
            out = ml.output_dir(); tw = ml.twilek_mod(C.PLUGIN)
            if isinstance(ml, M.PlainSetup):                                                       # no mod manager: the Twi'lek Race 2.0 install itself (as auto_detect)
                tw = tw or C.MOD; out = ("%s (the Twi'lek textures are replaced in place)" % tw) if tw else None
            self.setup_info.setText("Auto reads %s.%s  Output: %s" % (what, "" if tw else "  Twi'lek Race 2.0 is NOT installed (or not enabled) here.", out or "(none)"))
        except Exception as e: self.setup_info.setText("This load order could not be read: %s" % e)

    def setup_changed(self, new_setup=False):
        if new_setup: self.fill_profiles("")
        ch = self.chosen_setup()
        here = ch and self.setup_here and ch[0] == self.setup_here[0] and os.path.normcase(ch[1]) == os.path.normcase(self.setup_here[1]) and not ch[2]
        self.cfg["setup"] = None if (not ch or here) else {"kind": ch[0], "path": ch[1], "profile": ch[2]}       # where the Studio is installed: not stored, it follows the install
        self.show_setup(); self.persist()
        if ch: self.log("load order: %s%s  (press Auto to read it)" % (M.describe(ch[0], ch[1]), ", profile '%s'" % ch[2] if ch[2] else ""))

    def add_setup(self):
        f = QFileDialog.getExistingDirectory(self, "Choose a Mod Organizer 2 instance, a Vortex staging folder or the game folder")
        if not f: return
        try: k, p = M.read_setup(f)
        except ValueError as e: QMessageBox.warning(self, APP, str(e)); return
        ex = self.cfg.setdefault("extra_setups", [])
        if not any(os.path.normcase(x) == os.path.normcase(p) for x in ex): ex.append(p)
        self.fill_setups(select=(k, p)); self.setup_changed()

    # ------------------------------------------------------------------ helpers
    def log(self, s):
        """the Session logs from worker threads too (vanilla head check, lekku detail, seam blend): the text widget may only be changed in the GUI thread,
        so those lines are queued (a direct call crashed in Qt's QTextEngine, 2026-10-22)"""
        if QThread.currentThread() == self.thread(): self._append_log(s)
        else: self.logline.emit(s)

    def _append_log(self, s): self.logw.appendPlainText(s)

    def missing_assets(self, sex=None):
        a = self.cfg["assets"]; need = [("texconv", self.cfg["texconv"])]
        if sex in (None, "female"): need += [("female head", a["female_head_nif"]), ("Twi'lek Race 2.0 female lekku", a["female_shell_nif"]), ("Twi'lek Race 2.0 female lekku color", a["female_lekku"]), ("Twi'lek Race 2.0 female head", a["female_head_ref"])]
        if sex in (None, "male"): need += [("male head", a["male_head_nif"]), ("Twi'lek Race 2.0 male lekku folder", a["male_shell_dir"]), ("Twi'lek Race 2.0 male lekku color", a["male_lekku"]), ("Twi'lek Race 2.0 male head", a["male_head_ref"])]
        return ["%s: %s" % (n, p_) for n, p_ in need if not os.path.exists(p_ or "")]

    def scan_shells(self):
        a = self.cfg["assets"]
        for sex in ("female", "male"):
            cb = self.panels[sex].shell; cb.blockSignals(True); cb.clear(); names = []
            if sex == "male": d = a["male_shell_dir"]
            else: d = a.get("female_shell_dir", ""); names = ["LynMeLekku"]                       # the original shape is always there (female_shell_nif)
            if os.path.isdir(d):
                names += sorted(f[:-4] for f in os.listdir(d) if f.lower().endswith(".nif") and not f.lower().endswith("_helm.nif") and "physics" not in f.lower() and not f.lower().startswith("helm_") and f[:-4] not in names)
            for n in names: cb.addItem(shell_label(n), n)
            i = cb.findData(self.cfg[sex].get("shell"))
            if i >= 0: cb.setCurrentIndex(i)
            cb.blockSignals(False)
            if not getattr(self, "_shell_conn_" + sex, False): setattr(self, "_shell_conn_" + sex, True); cb.currentIndexChanged.connect((lambda s_: lambda _: self.shell_changed(s_))(sex))

    def reset_session(self, reload=True):
        """a new Session (settings / reference files changed): what was loaded belongs to the old one, so it is marked unloaded and (reload=True) loaded again.
        Keeping the 'loaded' flags with a fresh, empty Session made Auto match fail ('NoneType' object is not subscriptable, 2026-10-16)."""
        was = [s_ for s_, v in self.prepared.items() if v]
        self.S = None; self.prepared = {"female": False, "male": False}; self.shown = {}
        for s_ in was:
            self.panels[s_].loadstate.setStyleSheet("color:#6aa6ff"); self.panels[s_].loadstate.setText("reloading (the settings changed) …" if reload else "not loaded")
        if reload and was:
            self.queue = was + [q for q in self.queue if q not in was]
            if not self.chain: self.chain = True; self.next_load()

    # ------------------------------------------------------------------ a RaceMenu preset on the view (studio_preset)
    def preset_filter(self, slot, rgb):
        """the view's texture filter while a preset is shown: the head through the face tint + face paint, the lekku through the skin tone"""
        L = self.preset_look
        if L is None: return rgb
        if slot == "head.diffuse": return L.head(rgb)
        if slot == "shell.diffuse": return L.lekku(rgb)
        return rgb

    def load_preset(self, path=None):
        import studio_preset as P
        ch = self.chosen_setup()
        try: ml = M.open_setup(*ch) if ch else None
        except Exception: ml = None
        if path is None:
            last = self.cfg.get("last_preset") or ""
            start = os.path.dirname(last) if os.path.isdir(os.path.dirname(last)) else (next(iter(P.presets_folders(ml)), "") if ml else "")
            path, _ = QFileDialog.getOpenFileName(self, "RaceMenu preset", start, "RaceMenu presets (*.jslot)")
            if not path: return
        try: pr = P.load(path)
        except Exception as exc: QMessageBox.warning(self, APP, "Could not read the preset: %s" % exc); return
        self.cfg["last_preset"] = path
        try: own = M.find_setup(path)                      # a preset inside a Mod Organizer 2 instance / Vortex / Data: ITS load order has its textures (user 11-12: CO 36 was not found)
        except Exception: own = None
        if own is not None: ml = own
        if ml is None: QMessageBox.information(self, APP, "Choose the load order first (the bar at the top left): the preset's textures are read from it."); return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            R = P.Resolver(ml, os.path.join(C.WORK, "preset_cache"), log=lambda s_: None); R.index()
            pr["worn"] = P.worn_hair(pr, R); self.preset_off = set(); look = P.Look(pr, R)
            self.preset, self.preset_resolver, self.preset_look = pr, R, look; pr["setup"] = "%s %s" % (getattr(ml, "kind", ""), getattr(ml, "where", "") or getattr(ml, "base", ""))
            if self._tone_before is None: self._tone_before = self.view.tone
            self.view.set_tone((1.0, 1.0, 1.0)); self.view.set_filter(self.preset_filter)                 # the preset's skin tone replaces the Skin tint
        finally: QApplication.restoreOverrideCursor()
        self.act_preset_off.setEnabled(True); self.act_preset_layers.setEnabled(True); self.btn_preset.setText("Preset: " + pr["name"]); self.tint.setEnabled(False)
        self.log("  textures read from the load order of %s%s" % (getattr(ml, "base", None) or getattr(ml, "where", ""), (" (profile '%s')" % ml.profile) if getattr(ml, "profile", "") else ""))
        if self.preset_win is not None: self.preset_win.refill()
        self.log("RaceMenu preset '%s': skin tone #%02x%02x%02x, %d face tints, %d face paint overlays, lekku markings of %d styles (worn: %s)." % (
            pr["name"], *(int(round(c * 255)) for c in pr["tone"]), len(pr["tints"]), len(pr["face"]), len(pr["lekku"]), pr["worn"] or "unknown"))
        if look.missing: self.log("  not in the load order (not shown): " + ", ".join(look.missing))
        if getattr(self, "mk_win", None) is not None: self.mk_win.preset_changed()

    def set_preset_layer(self, key, on):
        """the layer list switched a preset layer on / off: a new look, every view shows it"""
        if self.preset is None: return
        (self.preset_off.discard if on else self.preset_off.add)(key)
        import studio_preset as P
        self.preset_look = P.Look(self.preset, self.preset_resolver, self.preset_off)
        self.view.set_filter(self.preset_filter)
        if getattr(self, "mk_win", None) is not None and self.mk_win.view.tex_filter is not None: self.mk_win.view.set_filter(self.preset_filter)

    def open_preset_layers(self):
        if self.preset is None: return
        if self.preset_win is None:
            import studio_preset_ui as PU
            self.preset_win = PU.PresetLayers(self)
        self.preset_win.refill(); self.preset_win.show(); self.preset_win.raise_(); self.preset_win.activateWindow()

    def remove_preset(self):
        self.preset = self.preset_look = self.preset_resolver = None; self.view.set_filter(None); self.act_preset_layers.setEnabled(False)
        if self.preset_win is not None: self.preset_win.hide()
        if self._tone_before is not None: self.view.set_tone(self._tone_before); self._tone_before = None
        self.act_preset_off.setEnabled(False); self.btn_preset.setText("RaceMenu preset…"); self.tint.setEnabled(True); self.log("RaceMenu preset removed from the view.")
        if getattr(self, "mk_win", None) is not None: self.mk_win.preset_changed()

    def open_markings(self):
        """the Lekku markings window (studio_markings_ui): one per Studio, kept when closed"""
        if getattr(self, "mk_win", None) is None:
            try:
                import studio_markings_ui as MKU
                self.mk_win = MKU.MarkingsWindow(self)
            except Exception as exc:
                traceback.print_exc(); QMessageBox.warning(self, APP, "The Lekku markings window could not open: %s" % exc); return
        self.mk_win.show(); self.mk_win.raise_(); self.mk_win.activateWindow()

    def session(self):
        if self.S is None or self.S.cfg is not self.cfg:
            self.S = C.Session(self.cfg, log=self.log)
        return self.S

    def tab_changed(self, i):
        self.cur = "female" if i == 0 else "male"
        for s, p in self.panels.items(): p.setVisible(s == self.cur)
        self.show_sex(self.cur)

    # ------------------------------------------------------------------ loading
    def load(self, sex):
        panel = self.panels[sex]; panel.pull(); self.cfg["out_dir"] = self.out.text() or self.cfg["out_dir"]
        files = C.head_files_for(self.cfg, sex)
        if not files["diffuse"] or not files["msn"]: self.fail_load(sex, "Choose the folder that contains %shead.dds and %shead_msn.dds (or press Auto)." % (sex, sex)); return
        self.busy[sex] = True; self.loading[sex] = True; panel.load.setEnabled(False); self.prog.setRange(0, 0); self.log("== loading %s skin set ==" % sex)
        panel.loadstate.setStyleSheet("color:#6aa6ff"); panel.loadstate.setText("loading … (the female head also cleans the ear: about a minute)" if sex == "female" else "loading …"); self.update_spinner()
        sess = self.session(); need_vanilla = sex == "male" or self.cfg["female"]["ear_detect"]
        def run(log, prog):
            why = None
            if need_vanilla:                                                                     # the vanilla head meshes are read from the user's Skyrim BSA the first time they are needed
                log("checking the vanilla head meshes …"); why = sess._ensure_vanilla(sex)
                if why: log("vanilla head meshes: " + why)
            miss = self.missing_assets(sex)
            if miss: raise SystemExit("Reference files are missing: " + "; ".join(miss) + (chr(10) + "(" + why + ")" if why else "") + chr(10) + "Set them in Settings, or press Auto.")
            sess.prepare(sex, log=log); return True
        j = Job(run, self); self.jobs.append(j)
        j.line.connect(self.log); j.failed.connect(lambda t, s=sex: self.job_failed(s, t)); j.done.connect(lambda _, s=sex: self.loaded(s)); j.start()

    def auto(self):
        for p in self.panels.values(): p.pull()
        self.btn_auto.setEnabled(False); self.prog.setRange(0, 0); self.log("== auto-detect ==")
        cfg, cache = self.cfg, os.path.join(CFG_DIR, "ref")
        j = Job(lambda log, prog: C.auto_detect(cfg, cache, log=log), self); self.jobs.append(j); j.line.connect(self.log)
        j.failed.connect(lambda t: (self.btn_auto.setEnabled(True), self.prog.setRange(0, 1000), self.log("FAILED: " + t))); j.done.connect(self.auto_done); j.start()

    def auto_done(self, rep):
        self.btn_auto.setEnabled(True); self.prog.setRange(0, 1000); self.prog.setValue(0)
        for line in rep: self.log("  " + line)
        for s_, p in self.panels.items():
            p.folder.set(self.cfg[s_]["head_dir"]); p.refresh_status()
            p.hd.blockSignals(True); p.hd.setChecked(self.cfg[s_]["hd"]); p.hd.blockSignals(False)
        if self.overwrite: self.cfg["out_dir"] = self.overwrite                                       # --overwrite <mod>: the output stays in that mod
        self.out.set(self.cfg["out_dir"]); self.reset_session(reload=False); self.scan_shells(); self.persist()
        miss = self.missing_assets()
        if miss: self.log("Missing reference files (a sex still loads when its own files are there):\n  " + "\n  ".join(miss))
        self.queue = [s_ for s_ in ("female", "male") if self.cfg[s_]["enabled"] and C.head_files_for(self.cfg, s_)["diffuse"]]
        self.chain = bool(self.queue)
        if self.queue: self.next_load()

    def next_load(self):
        if self.queue: self.load(self.queue.pop(0))
        else: self.chain = False

    def fail_load(self, sex, text):
        """a failed load never stops the rest of an Auto run: say so on the panel and in the log, go on with the next sex"""
        self.log("FAILED (%s): %s" % (sex, text))
        lines = []
        for l in text.splitlines():                                                          # the message (and the file list), not the Python traceback
            if l.startswith(("Traceback", "  File ")): break
            if l.strip(): lines.append(l.rstrip())
        short = chr(10).join(lines[:8]) or text.splitlines()[0]
        self.panels[sex].loadstate.setStyleSheet("color:#ff6b6b"); self.panels[sex].loadstate.setText("not loaded: " + short)
        if not self.chain: QMessageBox.warning(self, APP, short)
        self.next_load()

    def job_failed(self, sex, text):
        self.busy[sex] = False; self.loading[sex] = False; self.panels[sex].load.setEnabled(True); self.prog.setRange(0, 1000); self.prog.setValue(0); self.fail_load(sex, text)

    def loaded(self, sex):
        self.busy[sex] = False; self.loading[sex] = False; self.panels[sex].load.setEnabled(True); self.prog.setRange(0, 1000); self.prog.setValue(0); self.prepared[sex] = True; self.shown.pop(sex, None); self.log("loaded %s" % sex)
        if sex == "female": self.ear = None
        self.panels[sex].loadstate.setStyleSheet("color:#62c48a"); self.panels[sex].loadstate.setText("loaded")
        if not self.prepared.get(self.cur): self.tabs.setCurrentIndex(0 if sex == "female" else 1)      # show the first loaded sex
        self.build_meshes(sex); self.refresh_colour(sex); self.refresh_blend(sex, first=True); self.next_load()

    # ------------------------------------------------------------------ preview
    def build_meshes(self, sex):
        S = self.S; self.preview_maps(sex)
        try: self.meshes[sex] = (S.head_mesh(sex), S.shell_mesh(sex))
        except Exception as e: self.log("could not build the preview meshes: %s" % e)
        if self.cur == sex: self.show_sex(sex)

    def preview_maps(self, sex):
        """head diffuse / _sk textures (reduced) into the cache"""
        st = self.S.state[sex]; cache = self.tex.setdefault(sex, {}); cache["head.diffuse"] = C.down(st["dif"], 1024)
        key = "femalehead_sk" if sex == "female" else "malehead_sk"; o = st["out"].get(key)
        try:
            if o is not None: cache["head.sk"] = C.down(o[1] if o[0] == "arr" else C.read_rgb(o[1]), 256)
        except Exception: pass
        cache["head.msn"] = C.down(st["msn"], 1024) if st.get("msn") is not None else None
        try: cache["shell.msn"] = self.S.lekku_normal(sex)                                       # the mod's lekku normal map: the folds and pores the game shows
        except Exception as e: self.log("lekku normal map not shown: %s" % e); cache["shell.msn"] = None

    def show_sex(self, sex):
        if not self.prepared.get(sex) or sex not in self.meshes: self.view.set_meshes(None, None); return
        head, shell = self.meshes[sex]; self.view.set_meshes(head, shell, frame=self.shown.get("mesh") != sex); self.shown["mesh"] = sex
        for slot, rgb in self.tex.get(sex, {}).items(): self.view.set_texture(slot, rgb)

    def edited(self, sex, what):
        self.panels[sex].pull()
        if not self.prepared.get(sex): return
        if what == "color": self.refresh_colour(sex)
        else: self.debounce[sex].start()

    def shell_changed(self, sex="male"):
        self.panels[sex].pull()
        if self.S is not None: self.S.shell[sex] = None
        if self.prepared.get(sex):
            self.build_meshes(sex); self.refresh_blend(sex, first=True)

    def update_spinner(self):
        """spin while any preview computation is running, queued or about to start (slider just moved)"""
        ld = [s_ for s_, v in self.loading.items() if v]; am = [s_ for s_, v in self.matching.items() if v]
        on = self.building or bool(ld) or bool(am) or any(self.busy.values()) or any(self.cbusy.values()) or any(self.cpending.values()) or any(self.pending.values()) or any(t.isActive() for t in self.debounce.values())
        self.spin_label.setText("building the textures …" if self.building else ("loading the %s skin set …" % " and ".join(ld)) if ld else ("matching the %s lekku to the head …" % " and ".join(am)) if am else "updating…")
        self.spinner.set_spinning(on); self.spin_label.setVisible(on)

    def refresh_colour(self, sex):
        """the lekku color of the preview is computed in a background thread, so the sliders stay smooth; moves made meanwhile are merged into ONE follow-up computation with the latest values"""
        if not self.prepared.get(sex): return
        if self.cbusy[sex]: self.cpending[sex] = True; return
        self.cbusy[sex] = True; S = self.S; params = self.panels[sex].colour_params()
        def run(log, prog):
            lk, g, auto = S.colour(sex, size=1024, **params)
            return lk, g, auto, C.F.face_mean(S.state[sex]["dif"]), C.F.face_mean(lk)
        j = Job(run, self); self.jobs.append(j)
        j.done.connect(lambda r, s_=sex, S_=S: self.coloured(s_, r, S_)); j.failed.connect(lambda t, s_=sex: self.colour_failed(s_, t)); j.start(); self.update_spinner()

    def autofit(self, sex, advanced):
        if not self.prepared.get(sex):
            QMessageBox.information(self, APP, "Load the %s skin set first (Auto, or Load / reload)." % sex); return
        if self.matching[sex]: return
        p = self.panels[sex]; p.pull(); params = p.colour_params(); S = self.S; self.matching[sex] = True; p.btn_autofit.setEnabled(False); self.update_spinner()
        self.log("== auto match (%s) ==" % sex)
        j = Job(lambda log, prog: S.auto_match(sex, params, advanced, log=log), self); self.jobs.append(j); j.line.connect(self.log)
        j.done.connect(lambda res, s_=sex, S_=S: self.autofit_done(s_, res, S_)); j.failed.connect(lambda t, s_=sex: self.autofit_failed(s_, t)); j.start()

    def autofit_done(self, sex, res, S):
        self.matching[sex] = False; self.panels[sex].btn_autofit.setEnabled(True)
        if S is self.S:
            self.panels[sex].apply_auto(res)
            if self.panels[sex].cb_lit.isChecked(): QTimer.singleShot(0, lambda s_=sex: self.lit_match(s_))
        self.update_spinner()

    def sync_colour(self, sex):
        """the preview lekku color for the current sliders, computed NOW (the matchers render right after changing the gains; refresh_colour runs in the background)"""
        S = self.S; running = self.cbusy[sex]; params = self.panels[sex].colour_params(); lk, g, auto = S.colour(sex, size=1024, **params)
        self.coloured(sex, (lk, g, auto, C.F.face_mean(S.state[sex]["dif"]), C.F.face_mean(lk)), S)
        if running: self.cbusy[sex] = True; self.cpending[sex] = True                            # a background result still on its way is followed by one with these values

    LIT_VIEWS = ((145, 24, 0.65, (0, -2, 5)), (-145, 24, 0.65, (0, -2, 5)), (180, 72, 0.7, (0, -2, 3)))

    def lit_match(self, sex, iters=6):
        """correct the gains so the head and the lekku agree in the LIT 3D view: pairs along the projected hairline (one per 3 unit cell), head pixels vs lekku pixels next to each
        other; lit brightness follows the gain about ^2.2 (as in Match by points)"""
        if not self.prepared.get(sex): return
        if self.cur != sex: self.tabs.setCurrentIndex(0 if sex == "female" else 1)
        v = self.view; saved = (v.yaw, v.pitch, v.distance, v.target.copy()); p = self.panels[sex]
        try:
            tr = self.S.transition(sex, 1024); band = (tr.arc >= 0.3) & (tr.arc <= 3.5) & (tr.hdist <= 1.5)
            if int(band.sum()) < 50: self.log("lit match: no hairline found"); return
            cell = np.floor(tr.pos[band] / 3.0).astype(np.int64); _, inv = np.unique(cell, axis=0, return_inverse=True); inv = inv.ravel(); n = int(inv.max()) + 1
            cnt = np.bincount(inv, minlength=n).astype(float); P = np.stack([np.bincount(inv, tr.pos[band][:, k], n) / np.maximum(cnt, 1) for k in range(3)], 1)[cnt >= 6]
            W = 1600; H = max(300, int(W * v.height() / max(1, v.width()))); R = max(8, W // 120)
            def grab(flat, shell=True):
                was = v.visible["shell"]; v.visible["shell"] = shell
                try: im = v.render_image(W, H, flat=flat, normals=False).convertToFormat(QImage.Format.Format_RGB888)
                finally: v.visible["shell"] = was
                return np.frombuffer(im.constBits(), np.uint8).reshape(H, im.bytesPerLine())[:, :W * 3].reshape(H, W, 3).astype(np.float32)
            setup = []                                                                       # per view: (head mask, lekku mask, sample windows)
            for args in self.LIT_VIEWS:
                v.view(*args); a, b = grab(True), grab(True, shell=False); bg = np.array([v.background.red(), v.background.green(), v.background.blue()], np.float32)
                lek = np.abs(a - b).max(2) > 0; head = ~lek & (np.abs(b - bg).max(2) > 0)
                proj, view = v._matrices(W, H); M = np.array((proj * view).data(), float).reshape(4, 4).T
                c = np.c_[P, np.ones(len(P))] @ M.T; ok = c[:, 3] > 1e-6; ndc = c[ok, :3] / c[ok, 3:4]
                xs, ys = (ndc[:, 0] * 0.5 + 0.5) * W, (0.5 - ndc[:, 1] * 0.5) * H; win = []
                yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disk = (xx * xx + yy * yy) <= R * R
                for x, y in zip(xs.astype(int), ys.astype(int)):
                    if x < R or y < R or x >= W - R or y >= H - R: continue
                    sl = (slice(y - R, y + R + 1), slice(x - R, x + R + 1)); hm, lm = head[sl] & disk, lek[sl] & disk
                    if hm.sum() >= 0.12 * disk.sum() and lm.sum() >= 0.12 * disk.sum(): win.append((sl, hm, lm))
                setup.append((args, win))
            npairs = sum(len(w) for _, w in setup)
            if npairs < 8: self.log("lit match: only %d hairline points visible next to the head; kept the texture match" % npairs); return
            params = p.colour_params(); cur = np.array(params["gain_mult"], float); base = cur.copy(); first = None
            meas = dict(params, transition=0.0, detail=0.0, grain=0.0)                       # measured like the texture match: the Transition carries the head's own color onto
            def show(g):                                                                     # the lekku base, which no gain moves (the gains then ran away, 2026-10-19)
                lk, _, _ = self.S.colour(sex, size=1024, **dict(meas, gain_mult=[float(x) for x in g])); v.set_texture("shell.diffuse", lk)
            for it in range(iters):
                show(cur); q = []
                for args, win in setup:
                    v.view(*args); img = grab(False)
                    for sl, hm, lm in win: q.append(img[sl][lm].mean(0) / np.maximum(img[sl][hm].mean(0), 1.0))
                q = np.array(q, float); ratio = np.median(q, 0)                                          # lekku / head, lit
                if first is None: first = ratio.copy()
                if np.max(np.abs(ratio - 1)) < 0.01: break
                cur = np.clip(cur * ratio ** (-1.0 / 2.2), np.maximum(base * 0.75, 0.5), np.minimum(base * 1.35, 1.6))   # at most -25 / +35 % on the texture match
            for s_, g_ in zip(p.gain, cur): s_.set(min(max(g_, s_.s.minimum() * s_.step), s_.s.maximum() * s_.step))
            p._gall_last = 1.0; p.gall.set(1.0); p.pull(); self.sync_colour(sex)                 # the preview with every setting again (Transition, detail, grain)
            txt = "Lit match: %d points in 3 views; lekku / head with lighting was %s, now %s." % (npairs, np.round(first, 3).tolist(), np.round(ratio, 3).tolist())
            self.log("lit match (%s): gains -> %s; %s" % (sex, np.round(cur, 3).tolist(), txt)); p.autofit_info.setText(p.autofit_info.text() + " " + txt)
        except Exception as e:
            self.log("lit match failed: %s: %s" % (type(e).__name__, e))
        finally:
            v.yaw, v.pitch, v.distance, v.target = saved; v.update(); self.persist()

    def autofit_failed(self, sex, text):
        self.matching[sex] = False; self.panels[sex].btn_autofit.setEnabled(True); self.log("auto match failed: " + text.splitlines()[0])
        self.panels[sex].autofit_info.setText("auto match failed: " + text.splitlines()[0]); self.update_spinner()

    def colour_failed(self, sex, text):
        self.cbusy[sex] = False; self.cpending[sex] = False; self.log("color preview failed: " + text.splitlines()[0]); self.update_spinner()

    def coloured(self, sex, r, S):
        self.cbusy[sex] = False; self.jobs = [j for j in self.jobs if j.isRunning()]
        if S is self.S:                                                                                 # the session was replaced (settings changed) while this ran: drop the result
            lk, g, auto, hm, lm = r; self.tex.setdefault(sex, {})["shell.diffuse"] = lk
            p = self.panels[sex]; p.auto.setText("auto gain %s   final %s" % (np.round(auto, 3).tolist(), np.round(g, 3).tolist()))
            p.swatch.setStyleSheet("background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgb(%d,%d,%d), stop:0.495 rgb(%d,%d,%d), stop:0.505 rgb(%d,%d,%d), stop:1 rgb(%d,%d,%d)); border:1px solid #3a3f49" % (*[int(x) for x in hm] * 2, *[int(x) for x in lm] * 2))
            p.swatch.setText("left: head face color    right: lekku texture color"); p.swatch.setAlignment(Qt.AlignCenter)
            if self.cur == sex: self.view.set_texture("shell.diffuse", lk)
        if self.cpending[sex]: self.cpending[sex] = False; self.refresh_colour(sex)
        self.update_spinner()

    def refresh_blend(self, sex, first=False):
        if not self.prepared.get(sex): return
        if self.busy[sex]: self.pending[sex] = True; return
        self.busy[sex] = True; sess = self.S; self.prog.setRange(0, 0 if first else 1000)
        c = self.cfg[sex]; r, st_, size = c["blend_radius"], c["blend_strength"], 1024
        j = Job(lambda log, prog: sess.blend(sex, radius=r, strength=st_, size=size)[0], self); self.jobs.append(j)
        j.failed.connect(lambda t, s=sex: self.job_failed(s, t)); j.done.connect(lambda m, s=sex: self.blended(s, m)); j.start()
        if first: self.log("computing the seam shading for the %s preview (first time takes a few seconds)…" % sex)

    def blended(self, sex, msn):
        self.busy[sex] = False; self.prog.setRange(0, 1000); self.prog.setValue(0)
        if msn is not None:
            self.tex.setdefault(sex, {})["head.msn"] = msn
            if self.cur == sex: self.view.set_texture("head.msn", msn)
        if self.pending.pop(sex, False): self.debounce[sex].start()

    def open_match(self, sex):
        if not self.prepared.get(sex): QMessageBox.information(self, APP, "Load the %s skin set first." % sex); return
        self.panels[sex].pull(); main = self
        class Host:
            def __init__(h): h.sex = sex; h.history = main.cfg[sex].setdefault("measure_history", [])
            def gain_mult(h): main.panels[sex].pull(); return list(main.cfg[sex]["gain_mult"])
            def built_gain_mult(h): return main.cfg[sex].get("built_gain_mult")
            def apply_gain(h, g):
                p = main.panels[sex]
                for s_, v in zip(p.gain, g): s_.set(min(max(v, s_.s.minimum() * s_.step), s_.s.maximum() * s_.step))
                p._gall_last = 1.0; p.gall.set(1.0); p.pull(); main.sync_colour(sex); main.view.repaint()      # synchronous: the dialog renders right after
            def render(h, lit=False):
                if main.cur != sex: main.tabs.setCurrentIndex(0 if sex == "female" else 1)
                W = 2400; H = max(300, int(W * main.view.height() / max(1, main.view.width())))
                im = main.view.render_image(W, H, flat=not lit, normals=False).convertToFormat(MT.QImage.Format.Format_RGB888); w, hh = im.width(), im.height()
                return MT.np.frombuffer(im.constBits(), MT.np.uint8).reshape(hh, im.bytesPerLine())[:, :w * 3].reshape(hh, w, 3).copy()
        self.match_dlg = MT.MatchDialog(Host(), self); self.match_dlg.setModal(False); self.match_dlg.finished.connect(lambda _: self.persist()); self.match_dlg.show()

    # ------------------------------------------------------------------ hand-drawn ear area
    def ear_obj(self):
        if self.ear is None and self.prepared.get("female"):
            st = self.S.state["female"]; self.ear = EAR.EarPaint(st["Q"], st["T"], st["UV"])
            path = self.cfg["female"].get("ear_mask_path")
            if path and os.path.exists(path):
                try: self.ear.load(path)
                except Exception: pass
        return self.ear

    def ear_paint_toggled(self, on):
        fp = self.panels["female"]
        if on and not self.prepared.get("female"):
            QMessageBox.information(self, APP, "Load the female skin set first."); fp.ear_paint.blockSignals(True); fp.ear_paint.setChecked(False); fp.ear_paint.blockSignals(False); return
        if on:
            self.tabs.setCurrentIndex(0); self.ear_obj(); self.view.paint_mode = True; self.cb_shell.setChecked(False); self.view.view(90, 6, 0.6, (0, 0, 0))
            self.log("ear paint mode: paint with the left button, turn with the right, move with the middle")
        else:
            self.view.paint_mode = False; self.cb_shell.setChecked(True)
        self.ear_refresh()

    def ear_refresh(self):
        if not self.prepared.get("female") or self.ear is None: return
        base = self.tex.get("female", {}).get("head.diffuse")
        if base is None: return
        show = self.view.paint_mode or (self.ear.coverage() > 0 and self.panels["female"].ear_use.isChecked())
        self.view.set_texture("head.diffuse", self.ear.overlay(base) if show else base)
        self.panels["female"].ear_info.setText("Ear area: %d texels (%.1f %% of the map). Press 'Load / reload' to rebuild the maps with it." % (self.ear.coverage(), 100.0 * self.ear.coverage() / self.ear.S ** 2))

    def ear_stroke(self, x, y, z):
        e = self.ear_obj()
        if e is None or self.cur != "female": return
        fp = self.panels["female"]; e.stroke((x, y, z), fp.ear_brush.value(), erase=fp.ear_tool.currentIndex() == 1); self._ear_timer.start()

    def ear_stroke_end(self):
        e = self.ear
        if e is None: return
        path = os.path.join(CFG_DIR, "ear_mask_female.png")
        try:
            os.makedirs(CFG_DIR, exist_ok=True); e.save(path); self.cfg["female"]["ear_mask_path"] = path; self.panels["female"].ear_use.setChecked(True); self.persist()
        except OSError as ex:
            self.log("could not save the ear mask: %s" % ex)
        self.ear_refresh()

    def ear_action(self, what):
        e = self.ear_obj()
        if e is None: QMessageBox.information(self, APP, "Load the female skin set first."); return
        if what == "clear": e.clear()
        else:
            det = self.S.state["female"].get("ear_detected")
            if det is None: self.log("no detected ear (the detection is off or found nothing)"); return
            e.set_from(det)
        self.ear_stroke_end()

    def pick_tint(self):
        c = QColorDialog.getColor(QColor(255, 255, 255), self, "Skin tint (multiplied onto head and lekku)")
        if c.isValid(): self.view.set_tone((c.redF(), c.greenF(), c.blueF()))

    # ------------------------------------------------------------------ build / project
    def build(self):
        todo = [s for s in ("female", "male") if self.prepared.get(s)]
        if not todo: QMessageBox.information(self, APP, "Load a skin set first."); return
        for s in todo: self.panels[s].pull()
        self.cfg["out_dir"] = self.out.text(); out = self.cfg["out_dir"]
        if not out: QMessageBox.warning(self, APP, "Choose an output folder."); return
        self.btn_build.setEnabled(False); self.prog.setRange(0, 1000); sess = self.S; self.building = True; self.build_t0 = time.monotonic(); self.update_spinner()     # the wheel turns for the whole build (user, 2026-10-22)
        def run(log, prog):
            for i, s in enumerate(todo):
                log("== building %s ==" % s); sess.write(s, out, log=log, progress=lambda f, i=i: prog((i + f) / len(todo)))
            return out
        j = Job(run, self); self.jobs.append(j); j.line.connect(self.log); j.progress.connect(lambda f: self.prog.setValue(int(f * 1000)))
        j.failed.connect(lambda t: (self.log("FAILED (after %s): %s" % (self.build_finished(), t)), QMessageBox.warning(self, APP, t.splitlines()[0])))
        j.done.connect(lambda o: (self.prog.setValue(1000), self.log("done -> %s  (built in %s)" % (os.path.join(o, "textures", "Twilek"), self.build_finished())))); j.start()

    def build_finished(self):
        """the build ended: button back, spinner off -> how long it took ('1 min 23 s'; user, 2026-10-22: show the build time in the log)"""
        self.building = False; self.btn_build.setEnabled(True); self.update_spinner()
        sec = time.monotonic() - getattr(self, "build_t0", time.monotonic())
        return ("%d min %02d s" % divmod(round(sec), 60)) if sec >= 60 else "%.0f s" % sec

    def open_out(self):
        p = self.out.text()
        if p and os.path.isdir(p): QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def settings(self):
        d = SettingsDialog(self.cfg, self)
        if d.exec(): d.apply(); self.scan_shells(); self.persist(); self.log("settings saved"); self.reset_session()

    def persist(self):
        for p in self.panels.values(): p.pull()
        try: os.makedirs(CFG_DIR, exist_ok=True); C.save_cfg(self.cfg, CFG_PATH)
        except OSError: pass

    def save_project(self):
        for p in self.panels.values(): p.pull()
        self.cfg["out_dir"] = self.out.text(); path = QFileDialog.getSaveFileName(self, "Save project", self.proj_path or "twilek_skin_project.json", "Project (*.json)")[0]
        if path: C.save_cfg(self.cfg, path); self.proj_path = path; self.log("saved " + path)

    def load_project(self):
        path = QFileDialog.getOpenFileName(self, "Load project", self.proj_path or C.APP, "Project (*.json)")[0]
        if not path: return
        try: data = json.load(open(path, encoding="utf8"))
        except (OSError, ValueError) as e: QMessageBox.warning(self, APP, "Could not read the project: %s" % e); return
        data = dict(data); a_ = data.get("assets")
        if isinstance(a_, dict): data["assets"] = {k: v for k, v in a_.items() if isinstance(v, str) and os.path.exists(v)}           # a project from another folder / machine keeps this one's reference files
        if isinstance(data.get("texconv"), str) and not os.path.exists(data["texconv"]): data.pop("texconv")
        C.merge_cfg(self.cfg, data); self.proj_path = path; self.out.set(self.cfg.get("out_dir", ""))
        self.S = None; self.prepared = {"female": False, "male": False}; self.tex = {}; self.meshes = {}; self.shown = {}
        for p in self.panels.values(): p.push()
        self.scan_shells(); self.persist()
        self.view.set_meshes(None, None)
        self.queue = [s_ for s_ in ("female", "male") if self.cfg[s_].get("enabled", True) and C.head_files_for(self.cfg, s_)["diffuse"]]; self.chain = bool(self.queue)
        self.log("project loaded: %s" % path)
        if self.queue: self.log("loading the skin sets of the project …"); self.next_load()
        else: self.log("the project has no skin set folders yet: choose them (or press Auto) and load.")

    def closeEvent(self, e):
        self.persist()
        for j in self.jobs: j.wait(2000)                                                                # let a running preview computation end before the window goes
        super().closeEvent(e)


def selftest():
    """--selftest: what a packaged exe needs at run time (modules, PyNifly, texconv, the bundled meshes / textures); the result goes to work/selftest.txt"""
    lines = []

    def chk(name, fn):
        try: lines.append("ok    %s %s" % (name, fn() or ""))
        except Exception as e: lines.append("FAIL  %s: %s: %s" % (name, type(e).__name__, e))

    def exists(p):
        if not os.path.exists(p): raise FileNotFoundError(p)
        return p
    import importlib
    for m in ("numpy", "scipy.ndimage", "scipy.sparse.csgraph", "scipy.spatial", "PIL.Image", "PySide6.QtOpenGLWidgets", "studio_transition", "studio_ear", "studio_match", "modlist", "bsa_extract", "twilek_skin_match", "lekku_snap",
              "lekku_uv", "lekku_detail", "lekku_color", "lekku_tex"):
        chk("import " + m, lambda m=m: (importlib.import_module(m), "")[1])
    cfg = C.default_cfg(); a = cfg["assets"]

    def nif():
        NifFile, _ = C.F.load_pynifly(); n = NifFile(a["female_head_nif"]); return "%s: %s" % (os.path.basename(a["female_head_nif"]), [s.name for s in n.shapes])
    chk("PyNifly + original head mesh", nif)
    import lekku_uv as LU
    for sex in ("female", "male"): chk("lekku layout (%s)" % sex, lambda sex=sex: "%d pieces" % len(LU.plan(sex)["pieces"]))
    chk("texconv", lambda: exists(cfg["texconv"]))
    if C.MOD:                                                                                # installed with the mod: its lekku meshes and textures are the references
        for k in ("female_shell_nif", "female_lekku", "male_lekku", "female_lekku_n", "male_lekku_n", "female_head_ref", "male_head_ref"): chk("Twi'lek Race 2.0 " + k, lambda k=k: exists(a[k]))
        for k in ("male_shell_dir", "female_shell_dir"): chk("Twi'lek Race 2.0 " + k, lambda k=k: "%d files" % len([f for f in os.listdir(a[k]) if f.lower().endswith(".nif")]))
    else: lines.append("info  not inside a Twi'lek Race 2.0 install (%s): the lekku references are checked when it runs from <mod>/tools/Twilek Skin Studio" % C.APP)
    chk("work folder", lambda: (os.makedirs(CFG_DIR, exist_ok=True), CFG_DIR)[1])
    out = chr(10).join(lines) + chr(10)
    try: os.makedirs(CFG_DIR, exist_ok=True); open(os.path.join(CFG_DIR, "selftest.txt"), "w", encoding="utf8").write(out)
    except OSError: pass
    if sys.stdout: print(out)
    return 0 if not any(l.startswith("FAIL") for l in lines) else 1


def main():
    if "--selftest" in sys.argv: sys.exit(selftest())
    argv = list(sys.argv); overwrite = None
    for i, a_ in enumerate(argv):                                                   # --overwrite <mod folder>  /  --overwrite=<mod folder>
        if a_ == "--overwrite" and i + 1 < len(argv): overwrite = argv[i + 1]; del argv[i:i + 2]; break
        if a_.startswith("--overwrite="): overwrite = a_.split("=", 1)[1]; del argv[i]; break
    marks = "--markings" in argv
    if marks: argv.remove("--markings")
    app = QApplication(argv); dark(app); w = Main(argv[1] if len(argv) > 1 else None, overwrite); w.show()
    if marks: w.open_markings()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
