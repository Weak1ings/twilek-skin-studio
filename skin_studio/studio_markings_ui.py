"""
studio_markings_ui - the Skin Studio's 'Lekku markings' window (2026-11-12): make a lekku marking for the Lekku Markings option of Twi'lek Race 2.0 without a
painting program. The marking is built from REGIONS set up on the 3D lekku (click where a band starts and ends), a brush, and/or a picture painted elsewhere
(PNG / DDS: the converter), shown live on the chosen style, and exported into a marking pack (mid grey + _Dark + _Light). The engine is studio_markings.
"""
import os
import numpy as np
import threading
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

import studio_core as C
import studio_gl as G
import studio_markings as MK
import studio_preset as P
import lekku_creases as LCR
CREASE_KEYS = tuple(c[0] for c in LCR.CONTROLS)

TITLE = "Lekku markings"
PREVIEW = (MK.TEX_W // 2, MK.TEX_H // 2)              # the live preview while something changes; FULL half a second later (user 11-13: it looked soft)
FULL = (MK.TEX_W, MK.TEX_H)
SIZES = (("1024 x 4096 (standard)", 1.0), ("2048 x 8192 (double: sharper edges, 4x the file size)", 2.0), ("512 x 2048 (half: a small file, softer)", 0.5))
HINT = "#9aa1ad"


class _Worker(QObject):
    """runs a function in a thread; its result comes back to the GUI thread through a signal (the window never freezes while a style is laid out)"""
    done = Signal(object)
    failed = Signal(str)

    def start(self, fn):
        def run():
            try: self.done.emit(fn())
            except Exception as exc:
                import traceback; traceback.print_exc(); self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        threading.Thread(target=run, daemon=True).start()


class Num(QWidget):
    """label + slider + number box (floats)"""
    changed = Signal(float)

    def __init__(self, lo, hi, step, value, decimals=1, tip=""):
        super().__init__(); h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0); self.step = step
        self.s = QSlider(Qt.Horizontal); self.s.setRange(int(round(lo / step)), int(round(hi / step)))
        self.b = QDoubleSpinBox(); self.b.setRange(lo, hi); self.b.setSingleStep(step); self.b.setDecimals(decimals); self.b.setFixedWidth(70); self.b.setKeyboardTracking(False)
        h.addWidget(self.s, 1); h.addWidget(self.b); self.setToolTip(tip); self.set(value)
        self.s.valueChanged.connect(lambda v: self._from(v * self.step)); self.b.valueChanged.connect(self._from)

    def _from(self, v):
        self.set(v); self.changed.emit(float(v))

    def set(self, v):
        for w in (self.s, self.b): w.blockSignals(True)
        self.s.setValue(int(round(v / self.step))); self.b.setValue(v)
        for w in (self.s, self.b): w.blockSignals(False)

    def value(self): return float(self.b.value())


def _btn(text, tip="", slot=None, w=None):
    b = QPushButton(text); b.setToolTip(tip)
    if slot: b.clicked.connect(slot)
    if w: b.setFixedWidth(w)
    return b


class MarkingsWindow(QMainWindow):
    def __init__(self, owner):
        super().__init__(owner); self.owner = owner; self.setWindowTitle("Twi'lek Skin Studio - " + TITLE); self.resize(1400, 900)
        self.regions = []; self.picture = None; self.paint = None; self.erase = None; self.pic_path = None
        self.layer = None; self.sex = None; self.style = None; self.arm = None; self.last_uv = None; self.colour = QColor(40, 30, 60); self.opacity = 1.0
        self.design_path = None; self._lekku_tex = {}; self._loading = False
        self.preview_timer = QTimer(self, singleShot=True, interval=60); self.preview_timer.timeout.connect(lambda: self.update_preview(False))
        self.full_timer = QTimer(self, singleShot=True, interval=500); self.full_timer.timeout.connect(lambda: self.update_preview(True)); self._preset_full = None; self._preset_full_size = None
        self.stroke_timer = QTimer(self, singleShot=True, interval=40); self.stroke_timer.timeout.connect(lambda: self.update_preview(False))   # brush: redraw at most every 40 ms
        self.last_pt = None
        split = QSplitter(); self.setCentralWidget(split)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(6, 6, 6, 6)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(left); sc.setFrameShape(QFrame.NoFrame); sc.setMinimumWidth(470); sc.setMaximumWidth(600)
        self._build_left(lv)
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 6, 6, 6)
        self.view = G.SkinView(); self.view.paint_part = "marks"; self.view.reset_on_double_click = False; rv.addWidget(self.view, 1); self.preset_layers = []
        if getattr(owner, "preset_look", None) is not None: self.view.tex_filter = owner.preset_filter; self.view.set_tone((1.0, 1.0, 1.0))
        self.view.hit.connect(self.on_hit); self.view.stroke_end.connect(self.on_stroke_end)
        self.view.unavailable.connect(lambda t: self.say("3D preview unavailable: " + t))
        vb = QHBoxLayout(); rv.addLayout(vb)
        for name, args in (("Back", (180, 10, 1.0)), ("Left side", (90, 6, 1.0)), ("Right side", (-90, 6, 1.0)), ("Front", (0, 6, 1.0)), ("Roots", (160, 40, 0.55, (0, -4, 2))), ("Tips", (180, 0, 0.8, (0, -6, -30)))):
            vb.addWidget(_btn(name, slot=(lambda a: lambda: self.view.view(*a))(args)))
        vb.addWidget(_btn("Reset", slot=self.view.reset_view))
        row = QHBoxLayout(); rv.addLayout(row)
        self.cb_head = QCheckBox("Head"); self.cb_head.setChecked(True); self.cb_head.toggled.connect(lambda on: self.view.set_visible("head", on))
        self.cb_marks = QCheckBox("Marking"); self.cb_marks.setChecked(True); self.cb_marks.toggled.connect(lambda on: self.view.set_visible("marks", on))
        self.cb_flat = QCheckBox("Unlit"); self.cb_flat.toggled.connect(self.view.set_flat)
        for w in (self.cb_head, self.cb_marks, self.cb_flat): row.addWidget(w)
        row.addStretch(1)
        self.status = QLabel("Left click = the current tool, right drag = turn, middle drag = move, wheel = zoom."); self.status.setStyleSheet("color:" + HINT); self.status.setWordWrap(True); rv.addWidget(self.status)
        from PySide6.QtWidgets import QProgressBar
        self.busy = QProgressBar(); self.busy.setRange(0, 0); self.busy.setTextVisible(False); self.busy.setFixedHeight(8); self.busy.hide(); rv.addWidget(self.busy)   # moves while a style is laid out
        self._loading_style = None; self._pending_style = False; self._base = None; self._base_key = None; self._setup = None; self._setup_key = None
        self._lnorm = None; self._relief_key = None
        split.addWidget(sc); split.addWidget(right); split.setStretchFactor(1, 1)
        self.view.paint_mode = True                                               # left = tool (pick / brush), right = turn, middle = move: the whole time
        self.fill_styles(); self.select_region(-1); self.preset_changed()

    # ------------------------------------------------------------------ the left panel
    def _build_left(self, lv):
        intro = QLabel("Make a marking for the Lekku Markings option: set up regions on the 3D lekku (or paint, or import a picture), then Export it into a "
                       "marking pack. In game the marking takes any colour (RaceMenu face paint 'Lekku Layer 1-3'); the colour here is a preview only.")
        intro.setWordWrap(True); intro.setStyleSheet("color:" + HINT); lv.addWidget(intro)
        # style
        g = QGroupBox("Preview on"); f = QGridLayout(g)
        self.sex_cb = QComboBox(); self.sex_cb.addItem("Female", "female"); self.sex_cb.addItem("Male", "male"); self.style_cb = QComboBox()
        self.sex_cb.currentIndexChanged.connect(lambda _: self.fill_styles()); self.style_cb.currentIndexChanged.connect(lambda _: self.load_style())
        f.addWidget(self.sex_cb, 0, 0); f.addWidget(self.style_cb, 0, 1); f.setColumnStretch(1, 1)
        n = QLabel("One marking file fits every style of both sexes: bands sit at the same distance from the roots on every style (longer styles reach further). "
                   "Check it on a short and a long style.")
        n.setWordWrap(True); n.setStyleSheet("color:" + HINT); f.addWidget(n, 1, 0, 1, 2); lv.addWidget(g)
        # a RaceMenu preset (the Studio's 'RaceMenu preset…'): its face and its lekku markings beside the new one
        g = QGroupBox("RaceMenu preset (to match the face)"); f = QGridLayout(g)
        self.pr_info = QLabel(); self.pr_info.setWordWrap(True); self.pr_info.setStyleSheet("color:" + HINT); f.addWidget(self.pr_info, 0, 0, 1, 3)
        f.addWidget(_btn("Load preset…", "A RaceMenu preset (.jslot): its skin tone, makeup, face paint and lekku markings are shown", lambda: self.owner.load_preset()), 1, 0)
        f.addWidget(_btn("Face layers…", "Switch the preset's skin tone, tints and face paint on / off", lambda: self.owner.open_preset_layers()), 1, 1)
        self.pr_show = QCheckBox("Show its lekku markings"); self.pr_show.setChecked(True); self.pr_show.toggled.connect(lambda _: self.preview_timer.start()); f.addWidget(self.pr_show, 1, 2)
        self.pr_hair = QComboBox(); self.pr_hair.setToolTip("The preset keeps markings per lekku style: the one worn is chosen first"); self.pr_hair.currentIndexChanged.connect(lambda _: self.preset_layers_changed())
        f.addWidget(QLabel("Markings of"), 2, 0); f.addWidget(self.pr_hair, 2, 1, 1, 2)
        self.pr_mine = QComboBox(); self.pr_mine.addItems(["is drawn on top of them", "replaces layer 1", "replaces layer 2", "replaces layer 3"])
        self.pr_mine.setToolTip("Replacing a layer shows the new marking in that layer's colour, opacity and order, as the game would"); self.pr_mine.currentIndexChanged.connect(lambda _: self.preview_timer.start())
        f.addWidget(QLabel("My marking"), 3, 0); f.addWidget(self.pr_mine, 3, 1, 1, 2); self.pr_group = g; lv.addWidget(g)
        f.addWidget(_btn("Remove preset", "", lambda: self.owner.remove_preset()), 4, 0)
        # regions
        g = QGroupBox("Regions"); v = QVBoxLayout(g)
        r = QHBoxLayout(); v.addLayout(r)
        r.addWidget(_btn("+ Lekku band", "A band along the lekku: click where it starts and ends", lambda: self.add_region("lekku")))
        r.addWidget(_btn("+ Scalp", "The scalp from the lekku roots up", lambda: self.add_region("scalp")))
        r.addWidget(_btn("Copy", "Duplicate the selected region", self.dup_region)); r.addWidget(_btn("Delete", "", self.del_region))
        r.addWidget(_btn("▲", "Earlier (regions apply top to bottom: a Cut removes what is above it)", lambda: self.move_region(-1), 30)); r.addWidget(_btn("▼", "Later", lambda: self.move_region(1), 30))
        self.list = QListWidget(); self.list.setMinimumHeight(110); self.list.setMaximumHeight(170); v.addWidget(self.list)
        self.list.currentRowChanged.connect(self.select_region); self.list.itemChanged.connect(self.item_checked)
        r = QHBoxLayout(); v.addLayout(r); r.addWidget(QLabel("Quick start:")); self.quick = QComboBox()
        for name in ("(choose)", "Painted tips", "Root bands", "Freckles", "Two-tone (left lekku)", "Stripe down the back", "Rings", "Scalp blush", "Creases"): self.quick.addItem(name)
        self.quick.activated.connect(self.quick_start); r.addWidget(self.quick, 1)
        self.editor = QWidget(); fl = QFormLayout(self.editor); fl.setContentsMargins(0, 4, 0, 0); self.form = fl; v.addWidget(self.editor); self.rows = {}
        self.e_name = QLineEdit(); self._row("name", "Name", self.e_name); self.e_name.textEdited.connect(lambda t: self.set_param("name", t))
        self.e_op = QComboBox(); self.e_op.addItems(["Add", "Cut (remove from the regions above)"]); self._row("op", "Does", self.e_op)
        self.e_op.currentIndexChanged.connect(lambda i: self.set_param("op", "add" if i == 0 else "cut"))
        self.e_side = QComboBox(); self.e_side.addItems(["Both lekku (mirrored)", "Left lekku", "Right lekku"]); self._row("side", "On", self.e_side)
        self.e_side.currentIndexChanged.connect(lambda i: self.set_param("side", MK.SIDES[i]))
        self.e_a0 = Num(MK.A_START, MK.A_END, 0.5, 20.0, 1, "Where the band starts: units from the top of the head along the lekku (15 = the roots)")
        self._row("a0", "From", self._with_pick(self.e_a0, "a0")); self.e_a0.changed.connect(lambda x: self.set_param("a0", x))
        self.e_a1 = Num(MK.A_START, MK.A_END, 0.5, 40.0, 1, "Where the band ends"); self.e_tip = QCheckBox("to the tip")
        w = self._with_pick(self.e_a1, "a1"); w.layout().addWidget(self.e_tip); self._row("a1", "To", w)
        self.e_a1.changed.connect(lambda x: self.set_param("a1", x)); self.e_tip.toggled.connect(lambda on: self.set_param("to_tip", on))
        self.e_around = QComboBox(); self.e_around.addItems(["All the way round", "Outer side (the visible side)", "Inner side (against the body)", "A stripe"]); self._row("around", "Around", self.e_around)
        self.e_around.currentIndexChanged.connect(lambda i: self.set_param("around", MK.AROUND[i]))
        self.e_width = Num(0.5, 2 * MK.HALF_U, 0.5, 6.0, 1, "Width around the lekku (units; a female lekku is about 8-15 units round)"); self._row("width", "Width", self.e_width)
        self.e_width.changed.connect(lambda x: self.set_param("width", x))
        self.e_offset = Num(-MK.HALF_U, MK.HALF_U, 0.25, 0.0, 2, "Where the stripe runs: 0 = the middle of the outer side")
        self._row("offset", "Stripe at", self._with_pick(self.e_offset, "offset")); self.e_offset.changed.connect(lambda x: self.set_param("offset", x))
        self.e_reach = Num(0.0, 20.0, 0.25, 4.0, 2, "How far up the scalp from the lekku roots (units)"); self._row("reach", "Reach", self._with_pick(self.e_reach, "reach"))
        self.e_reach.changed.connect(lambda x: self.set_param("reach", x))
        self.e_fill = QComboBox(); self.e_fill.addItems(["Solid", "Speckles (freckles, spots)", "Rings (bands across)", "Lines (along the lekku)", "Creases (the lekku's wrinkles)"]); self._row("fill", "Fill", self.e_fill)
        self.e_fill.currentIndexChanged.connect(lambda i: self.set_param("fill", MK.FILLS[i]))
        self.e_look = QComboBox(); self.e_look.addItems(list(LCR.LOOKS) + ["Custom"]); self.e_look.setToolTip("A starting point for the crease controls below (most lekku are smooth with a few soft creases: 'Subtle')")
        self._row("c_look", "Crease look", self.e_look); self.e_look.activated.connect(self.crease_look)
        self.e_crease = {}
        for key, label, lo, hi, step, dflt, dec, tip in LCR.CONTROLS:
            w = Num(lo, hi, step, dflt, dec, tip); self.e_crease[key] = w; self._row(key, label, w)
            w.changed.connect(lambda x, k=key: self.set_crease(k, x))
        self.e_density = Num(0.05, 4.0, 0.05, 0.5, 2, "Speckles per square unit"); self._row("density", "Density", self.e_density); self.e_density.changed.connect(lambda x: self.set_param("density", x))
        self.e_dot = Num(0.1, 2.5, 0.05, 0.35, 2, "Speckle radius (units)"); self._row("dot", "Speckle size", self.e_dot); self.e_dot.changed.connect(lambda x: self.set_param("dot", x))
        rr = QWidget(); h = QHBoxLayout(rr); h.setContentsMargins(0, 0, 0, 0); self.e_seed = QSpinBox(); self.e_seed.setRange(1, 9999); self.e_mirror = QCheckBox("same on both lekku")
        h.addWidget(QLabel("Variation")); h.addWidget(self.e_seed); h.addWidget(self.e_mirror); h.addStretch(1); self._row("seed", "", rr)
        self.e_seed.valueChanged.connect(lambda x: self.set_param("seed", int(x))); self.e_mirror.toggled.connect(lambda on: self.set_param("mirror", on))
        self.e_period = Num(0.5, 30.0, 0.5, 4.0, 1, "Distance from one ring / line to the next (units)"); self._row("period", "Spacing", self.e_period); self.e_period.changed.connect(lambda x: self.set_param("period", x))
        self.e_duty = Num(0.05, 0.95, 0.05, 0.5, 2, "How much of the spacing is painted"); self._row("duty", "Thickness", self.e_duty); self.e_duty.changed.connect(lambda x: self.set_param("duty", x))
        self.e_feather = Num(0.0, 6.0, 0.1, 0.4, 1, "Soft edge width (units): 0 = sharp"); self._row("feather", "Soft edge", self.e_feather); self.e_feather.changed.connect(lambda x: self.set_param("feather", x))
        self.e_wamp = Num(0.0, 6.0, 0.1, 0.0, 1, "Wavy edges: how far the edge swings (units)"); self._row("wave_amp", "Wave", self.e_wamp); self.e_wamp.changed.connect(lambda x: self.set_param("wave_amp", x))
        self.e_wlen = Num(1.0, 30.0, 0.5, 6.0, 1, "Wavy edges: the length of one wave (units)"); self._row("wave_len", "Wave length", self.e_wlen); self.e_wlen.changed.connect(lambda x: self.set_param("wave_len", x))
        self.e_strength = Num(0.0, 1.0, 0.05, 1.0, 2, "How opaque the region is in the marking"); self._row("strength", "Strength", self.e_strength); self.e_strength.changed.connect(lambda x: self.set_param("strength", x))
        lv.addWidget(g)
        # brush
        g = QGroupBox("Brush (on the 3D lekku)"); f = QGridLayout(g)
        self.b_mode = QComboBox(); self.b_mode.addItems(["Off (left click picks)", "Paint", "Erase"]); self.b_mode.currentIndexChanged.connect(self.brush_mode)
        self.b_size = Num(0.2, 6.0, 0.1, 1.0, 1, "Brush radius (units)"); self.b_size.changed.connect(lambda v: setattr(self.view, "brush_units", v) if self.brushing() else None)
        self.b_hard = Num(0.0, 0.95, 0.05, 0.5, 2, "Brush edge: 0 = soft, 0.95 = hard")
        f.addWidget(self.b_mode, 0, 0, 1, 2); f.addWidget(_btn("Clear brush", "Remove everything painted and erased with the brush", self.clear_brush), 0, 2)
        f.addWidget(QLabel("Size"), 1, 0); f.addWidget(self.b_size, 1, 1, 1, 2); f.addWidget(QLabel("Hardness"), 2, 0); f.addWidget(self.b_hard, 2, 1, 1, 2); lv.addWidget(g)
        # picture
        g = QGroupBox("Picture (painted in another program)"); f = QGridLayout(g)
        self.p_use = QComboBox(); self.p_use.addItems(["Shape: alpha if it has one, else brightness", "Shape: alpha channel", "Shape: brightness (white = marking)"])
        self.p_inv = QCheckBox("Invert"); self.p_info = QLabel("No picture."); self.p_info.setWordWrap(True); self.p_info.setStyleSheet("color:" + HINT)
        f.addWidget(_btn("Import picture…", "A PNG / DDS / TGA / JPG in the markings layout (1024 x 4096; left half = left lekku, scalp on top). Existing markings (.dds) open too.", self.import_picture), 0, 0)
        f.addWidget(_btn("Remove", "", self.remove_picture), 0, 1); f.addWidget(_btn("Save painting guide…", "Saves this style's layout (and the current marking) as a PNG to paint over in another program", self.save_guide), 0, 2)
        f.addWidget(self.p_use, 1, 0, 1, 2); f.addWidget(self.p_inv, 1, 2); f.addWidget(self.p_info, 2, 0, 1, 3)
        self.p_use.currentIndexChanged.connect(lambda _: self.reload_picture()); self.p_inv.toggled.connect(lambda _: self.reload_picture()); lv.addWidget(g)
        # preview colour
        g = QGroupBox("Preview colour"); f = QHBoxLayout(g)
        self.c_btn = _btn("Colour…", "Only for the preview: the colour is picked in game", self.pick_colour); self.c_op = Num(0.0, 1.0, 0.05, 1.0, 2, "Preview opacity")
        self.c_op.changed.connect(lambda v: (setattr(self, "opacity", v), self.preview_timer.start())); f.addWidget(self.c_btn); f.addWidget(QLabel("Opacity")); f.addWidget(self.c_op, 1); lv.addWidget(g)
        self._colour_btn()
        # design + export
        g = QGroupBox("Save and export"); f = QGridLayout(g)
        f.addWidget(_btn("New", "Start over", self.new_design), 0, 0); f.addWidget(_btn("Open design…", "", self.open_design), 0, 1); f.addWidget(_btn("Save design…", "Regions, brush and picture, to change later (.json + .png)", self.save_design), 0, 2)
        self.x_out = QLineEdit(); self.x_out.setText(self.owner.out.text() if hasattr(self.owner, "out") else ""); self.x_out.setToolTip("The mod folder the marking goes to (the Studio's output folder by default)")
        f.addWidget(QLabel("Mod folder"), 1, 0); f.addWidget(self.x_out, 1, 1); f.addWidget(_btn("Browse…", "", self.pick_out), 1, 2)
        self.x_pack = QComboBox(); self.x_pack.setEditable(True); self.x_pack.setToolTip("The pack (a folder of markings). In game the patterns show as '<pack>: <marking>'.")
        f.addWidget(QLabel("Pack"), 2, 0); f.addWidget(self.x_pack, 2, 1, 1, 2)
        self.x_name = QLineEdit(); self.x_name.setPlaceholderText("for example: Tip Bands"); f.addWidget(QLabel("Marking"), 3, 0); f.addWidget(self.x_name, 3, 1, 1, 2)
        self.x_size = QComboBox(); [self.x_size.addItem(t, v) for t, v in SIZES]; self.x_size.setToolTip("The texture size. The same marking fits every size (the lekku meshes do not change); double is sharper in close-ups")
        f.addWidget(QLabel("Size"), 4, 0); f.addWidget(self.x_size, 4, 1, 1, 2)
        self.x_size.currentIndexChanged.connect(lambda _: self.update_preview(True))      # the preview follows: double = 2048 x 8192
        self.x_relief = QCheckBox("Crease relief (the creases shade in game)"); self.x_relief.setChecked(True)
        self.x_relief.setToolTip("Marking with Creases regions: also writes their relief normal maps (_Normal for female, _NormalMale for male lekku). The in-game script "
                                 "puts them on the layer showing this marking, so the creases catch the light instead of being only drawn on. Two extra files.")
        self.x_relief.toggled.connect(lambda _: self.update_preview(True)); f.addWidget(self.x_relief, 5, 0, 1, 3)
        self.x_go = _btn("Export marking", "Writes <pack>\\<marking>.dds and the _Dark / _Light versions", self.export); self.x_go.setMinimumHeight(32)
        self.x_go.setStyleSheet("QPushButton { background: #2f6fd6; color: white; font-weight: bold; }"); f.addWidget(self.x_go, 6, 0, 1, 3)
        self.x_info = QLabel(""); self.x_info.setWordWrap(True); self.x_info.setStyleSheet("color:" + HINT); f.addWidget(self.x_info, 7, 0, 1, 3); lv.addWidget(g)
        self.x_out.editingFinished.connect(self.fill_packs); self.fill_packs()
        lv.addStretch(1)

    def _row(self, key, label, w):
        lab = QLabel(label); self.form.addRow(lab, w); self.rows[key] = (lab, w)

    def _with_pick(self, num, what):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.addWidget(num, 1)
        b = _btn("Pick", "Then click on the lekku in the 3D view", lambda: self.arm_pick(what), 44); h.addWidget(b); return w

    def _show_rows(self, keys):
        for k, (lab, w) in self.rows.items(): lab.setVisible(k in keys); w.setVisible(k in keys)

    # ------------------------------------------------------------------ styles and the 3D view
    def fill_styles(self):
        sex = self.sex_cb.currentData(); cb = self.owner.panels[sex].shell; cur = self.style_cb.currentData()
        self.style_cb.blockSignals(True); self.style_cb.clear()
        for i in range(cb.count()): self.style_cb.addItem(cb.itemText(i), cb.itemData(i))
        for label, path in MK.physics_styles(self.owner.cfg, sex): self.style_cb.addItem("Physics: " + label, path)   # as worn in game (they share their static twin's layout)
        i = self.style_cb.findData(cur if cur is not None else cb.currentData()); self.style_cb.setCurrentIndex(max(0, i if i >= 0 else cb.currentIndex()))
        self.style_cb.blockSignals(False); self.load_style()

    def lekku_texture(self, sex):
        t = self.owner.tex.get(sex, {}) if self.owner.prepared.get(sex) else {}
        if t.get("shell.diffuse") is not None: return t["shell.diffuse"]
        if sex not in self._lekku_tex:
            p = self.owner.cfg["assets"].get(sex + "_lekku") or ""
            try: self._lekku_tex[sex] = C.down(C.read_dds(p), 2048) if os.path.exists(p) else np.full((64, 64, 3), (150, 120, 160), np.uint8)
            except Exception as exc: self.say("the lekku texture could not be read (%s): a plain colour is shown" % exc); self._lekku_tex[sex] = np.full((64, 64, 3), (150, 120, 160), np.uint8)
        return self._lekku_tex[sex]

    def setup(self):
        """the load order chosen in the Studio (its installed markings meshes and textures are read from it)"""
        try: ch = self.owner.chosen_setup()
        except Exception: ch = None
        if ch != self._setup_key:
            self._setup_key = ch; self._setup = None
            if ch:
                try:
                    import modlist as M
                    self._setup = M.open_setup(*ch)
                except Exception: self._setup = None
        return self._setup

    def load_style(self):
        """lay the chosen style out in a background thread (instant when the installed markings meshes carry the current layout; the first time otherwise up to a
        minute, then remembered) while a bar moves; the view switches when it is ready"""
        sex, name = self.sex_cb.currentData(), self.style_cb.currentData()
        if not name: self.say("No lekku styles found: check the Studio's Settings (the Twi'lek Race 2.0 meshes)."); return
        if self._loading_style is not None: self._pending_style = True; return          # one at a time: the latest choice follows
        S = self.owner.session(); setup = self.setup(); self._loading_style = (sex, name)
        self.busy.show(); self.say("Loading %s …" % self.style_cb.currentText())
        w = _Worker(self); self._worker = w
        w.done.connect(lambda res, sx=sex, nm=name, S_=S: self._style_ready(sx, nm, S_, res)); w.failed.connect(lambda t, nm=name: self._style_failed(nm, t))
        w.start(lambda: (MK.layer_mesh(S, sex, name, setup=setup), MK.layer_normal(self.owner.cfg, sex, setup=setup), self.installed_lekku_n(sex, setup)))

    _LEKKU_N = {}
    def installed_lekku_n(self, sex, setup):
        """the lekku normal map the game uses (the load order's winner of textures/Twilek/<Sex>Lekku_n.dds), reduced for the view, or None. The Studio's
        settings point at the mod's own file, TEMPORARY: see C.TEMP_LEKKU_N_FROM_LOAD_ORDER (off = the included one)"""
        if setup is None or not C.TEMP_LEKKU_N_FROM_LOAD_ORDER: return None
        try: hit = setup.find("textures/Twilek/%sLekku_n.dds" % ("Female" if sex == "female" else "Male"))
        except Exception: hit = None
        if not hit: return None
        if hit[1] not in self._LEKKU_N:
            try: self._LEKKU_N[hit[1]] = C.down(C.read_dds(hit[1]), 2048)
            except Exception: return None
        return self._LEKKU_N[hit[1]]

    def _style_failed(self, name, text):
        self._loading_style = None; self.busy.hide(); self.say("Could not load %s: %s" % (name, text)); self._next_style()

    def _next_style(self):
        if self._pending_style: self._pending_style = False; self.load_style()

    def _style_ready(self, sex, name, S, res):
        (shell, layer), lnorm, lekku_n = res; self._loading_style = None; self.busy.hide()
        if self._pending_style: self._next_style(); return                            # the user picked another one meanwhile
        first = self.layer is None; same_sex = sex == self.sex; self.sex, self.style, self.layer = sex, name, layer
        head = None; t = {}
        if self.owner.prepared.get(sex) and sex in self.owner.meshes: head = self.owner.meshes[sex][0]; t = self.owner.tex.get(sex, {})
        self.view.set_meshes(head, shell, frame=first or not same_sex); self.view.set_part("marks", layer)
        self.view.set_texture("marks.msn", lnorm); self._lnorm = lnorm; self._relief_key = None   # the layer's normal map (the lekku's sheen), as in game
        for slot in ("head.diffuse", "head.msn", "head.sk"): self.view.set_texture(slot, t.get(slot))
        self.view.set_texture("shell.diffuse", self.lekku_texture(sex))
        try: self.view.set_texture("shell.msn", lekku_n if lekku_n is not None else S.lekku_normal(sex))
        except Exception: self.view.set_texture("shell.msn", None)
        if first or not same_sex: self.view.view(180, 10, 1.0)
        self.cb_head.setEnabled(head is not None)
        src = layer.get("source")
        self.say(("%s: the installed markings mesh (%s)." % (self.style_cb.currentText(), src) if src else "%s: laid out here (remembered for next time)." % self.style_cb.currentText())
                 + ("" if head is not None else "  Showing the lekku only (load the %s skin set in the Studio to see the head too)." % sex))
        self.update_preview()

    # ------------------------------------------------------------------ the RaceMenu preset
    def preset_changed(self):
        """the Studio loaded / removed a preset: its look on this view, its marking styles in the list"""
        pr = getattr(self.owner, "preset", None); look = getattr(self.owner, "preset_look", None)
        if look is not None: self.view.set_tone((1.0, 1.0, 1.0)); self.view.set_filter(self.owner.preset_filter)
        else: self.view.set_filter(None); self.view.set_tone(self.owner.view.tone)
        self.pr_hair.blockSignals(True); self.pr_hair.clear()
        if pr:
            names = sorted(pr["lekku"]); worn = pr.get("worn")
            if worn in names: names.remove(worn); names.insert(0, worn)
            for h in names: self.pr_hair.addItem(h + ("  (worn)" if h == worn else ""), h)
            if pr["items"]: self.pr_hair.addItem("lekku items (TwilekMarking1-3)", None)
        self.pr_hair.blockSignals(False)
        for w in (self.pr_show, self.pr_hair, self.pr_mine): w.setEnabled(bool(pr))
        self.preset_layers_changed()

    def preset_layers_changed(self):
        pr = getattr(self.owner, "preset", None); self.preset_layers = []
        if pr is None: self.pr_info.setText("No preset. 'Load preset…' shows a RaceMenu preset's skin tone, makeup, face paint and lekku markings, so a new marking can match them."); self.preview_timer.start(); return
        if self.pr_hair.count():
            self.preset_layers = P.marking_layers(pr, self.pr_hair.currentData(), self.owner.preset_resolver, size=PREVIEW); self._preset_full = None
        lay = ", ".join("layer %d %s #%02x%02x%02x" % (n, os.path.splitext(os.path.basename(t.replace("\\", "/")))[0], *(int(round(c * 255)) for c in col)) for n, col, _, t, _ in self.preset_layers) or "none found"
        miss = self.owner.preset_look.missing if self.owner.preset_look else []
        self.pr_info.setText("Preset '%s': %d face tints, %d face paints; lekku markings: %s.%s" % (pr["name"], len(pr["tints"]), len(pr["face"]), lay,
                             ("  Not in the load order: %d file(s) (see the Studio log)." % len(miss)) if miss else ""))
        self.preview_timer.start()

    def full_size(self):
        sc = max(1.0, self.x_size.currentData() or 1.0) if hasattr(self, "x_size") else 1.0        # 'double' previews at 2048 x 8192
        return (int(MK.TEX_W * sc), int(MK.TEX_H * sc))

    def update_preview(self, full=True):
        size = self.full_size() if full else PREVIEW
        if not full: self.full_timer.start()                                       # the sharp version once things settle
        key = (size, repr(self.regions), id(self.picture))
        if self._base_key != key:                                                  # the regions (+ picture): the slow part, redone only when they change
            self._base = MK.compose(self.regions, *size, picture=self.picture); self._base_key = key
        self.update_relief(size)
        m = self._base
        if self.paint is not None: m = np.maximum(m, MK._fit(self.paint, *size))
        if self.erase is not None: m = m * (1.0 - MK._fit(self.erase, *size))
        layers = self.preset_layers
        if layers and full:
            if self._preset_full is None or self._preset_full_size != size:
                self._preset_full = P.marking_layers(self.owner.preset, self.pr_hair.currentData(), self.owner.preset_resolver, size=size); self._preset_full_size = size
            layers = self._preset_full
        if layers and self.pr_show.isChecked():
            rep_ = self.pr_mine.currentIndex() or None; lay = {x[0]: x for x in layers}
            if rep_ in lay: col, cov = lay[rep_][1], m * lay[rep_][4]                                   # in that layer's colour and opacity
            else: col, cov = np.array([self.colour.redF(), self.colour.greenF(), self.colour.blueF()], np.float32), m * self.opacity
            self.view.set_texture("marks.diffuse", P.composite_marks(layers, cov, col, rep_ if rep_ in lay else None, size=size)); return
        c = self.colour; rgba = np.empty(m.shape + (4,), np.uint8); rgba[..., 0], rgba[..., 1], rgba[..., 2] = c.red(), c.green(), c.blue()
        rgba[..., 3] = np.clip(m * self.opacity * 255.0 + 0.5, 0, 255).astype(np.uint8); self.view.set_texture("marks.diffuse", rgba)

    def update_relief(self, size):
        """the marking layer's normal map in the view: the layers' own, or with the crease regions' relief on top (as the in-game script does with _Normal)"""
        key = (size, repr([r for r in self.regions if r["fill"] == "creases" or r["op"] == "cut"]), self.sex, self.x_relief.isChecked())
        if self._relief_key == key or self.layer is None: return
        self._relief_key = key; h = MK.compose_height(self.regions, *size) if self.x_relief.isChecked() else None
        base = MK.layer_normal_rgba(self.owner.cfg, self.sex, size, self.setup()) if h is not None else None
        if base is None: self.view.set_texture("marks.msn", self._lnorm); return
        self.view.set_texture("marks.msn", LCR.add_relief(base, h)[..., :3])

    def say(self, text): self.status.setText(text)

    # ------------------------------------------------------------------ regions
    def add_region(self, kind, **kw):
        r = MK.new_region(kind, **kw); i = self.list.currentRow()
        if kind == "lekku" and not kw:
            r.update(a0=20.0, a1=30.0)
        self.regions.append(r); self.refresh_list(len(self.regions) - 1); self.preview_timer.start()
        if kind == "lekku" and not kw: self.say("New band: press Pick next to From, click on the lekku where it starts; then Pick next to To.")
        return r

    def dup_region(self):
        i = self.list.currentRow()
        if i < 0: return
        self.regions.insert(i + 1, dict(self.regions[i])); self.refresh_list(i + 1); self.preview_timer.start()

    def del_region(self):
        i = self.list.currentRow()
        if i < 0: return
        del self.regions[i]; self.refresh_list(min(i, len(self.regions) - 1)); self.preview_timer.start()

    def move_region(self, d):
        i = self.list.currentRow(); j = i + d
        if i < 0 or not (0 <= j < len(self.regions)): return
        self.regions[i], self.regions[j] = self.regions[j], self.regions[i]; self.refresh_list(j); self.preview_timer.start()

    def refresh_list(self, sel=None):
        self.list.blockSignals(True); self.list.clear()
        for r in self.regions:
            it = QListWidgetItem(MK.describe(r)); it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Checked if r.get("on", True) else Qt.Unchecked); self.list.addItem(it)
        self.list.blockSignals(False)
        if sel is not None: self.list.setCurrentRow(sel); self.select_region(sel)

    def item_checked(self, it):
        i = self.list.row(it)
        if 0 <= i < len(self.regions): self.regions[i]["on"] = it.checkState() == Qt.Checked; self.preview_timer.start()

    def cur(self):
        i = self.list.currentRow(); return self.regions[i] if 0 <= i < len(self.regions) else None

    def select_region(self, i):
        r = self.regions[i] if 0 <= i < len(self.regions) else None
        self.editor.setVisible(r is not None)
        if r is None: return
        self._loading = True
        try:
            self.e_name.setText(r.get("name", "")); self.e_op.setCurrentIndex(0 if r["op"] == "add" else 1); self.e_side.setCurrentIndex(MK.SIDES.index(r["side"]))
            self.e_a0.set(r["a0"]); self.e_a1.set(r["a1"]); self.e_tip.setChecked(r["to_tip"]); self.e_around.setCurrentIndex(MK.AROUND.index(r["around"]))
            self.e_width.set(r["width"]); self.e_offset.set(r["offset"]); self.e_reach.set(r["reach"]); self.e_fill.setCurrentIndex(MK.FILLS.index(r["fill"]))
            self.e_density.set(r["density"]); self.e_dot.set(r["dot"]); self.e_seed.setValue(int(r["seed"])); self.e_mirror.setChecked(r["mirror"])
            self.e_period.set(r["period"]); self.e_duty.set(r["duty"]); self.e_feather.set(r["feather"]); self.e_wamp.set(r["wave_amp"]); self.e_wlen.set(r["wave_len"])
            self.e_strength.set(r["strength"])
            cp = LCR.params(r)
            for k, w in self.e_crease.items(): w.set(cp[k])
            look = r.get("c_look", "Custom"); self.e_look.setCurrentIndex(max(0, self.e_look.findText(look if look in LCR.LOOKS else "Custom")))
        finally: self._loading = False
        self.show_fields(r)

    def show_fields(self, r):
        keys = {"name", "op", "side", "fill", "feather", "wave_amp", "strength"}
        if r["kind"] == "lekku":
            keys |= {"a0", "a1", "around"}
            if r["around"] != "full": keys.add("width")
            if r["around"] == "stripe": keys.add("offset")
        else: keys.add("reach")
        if r["fill"] == "speckles": keys |= {"density", "dot", "seed"}
        if r["fill"] == "creases": keys |= {"c_look", "seed", *CREASE_KEYS}
        if r["fill"] in ("rings", "lines"): keys |= {"period", "duty"}
        if r["wave_amp"] > 0: keys.add("wave_len")
        self._show_rows(keys); self.e_a1.setEnabled(not r["to_tip"])

    def set_param(self, key, value):
        if self._loading: return
        r = self.cur()
        if r is None: return
        r[key] = value
        if key in ("around", "fill", "wave_amp", "to_tip"): self.show_fields(r)
        it = self.list.currentItem()
        if it is not None: self.list.blockSignals(True); it.setText(MK.describe(r)); self.list.blockSignals(False)
        self.preview_timer.start()

    def set_crease(self, key, value):
        """a crease control changed: the region's look becomes 'Custom'"""
        if self._loading or self.cur() is None: return
        self.cur()["c_look"] = "Custom"; self.e_look.setCurrentIndex(self.e_look.findText("Custom")); self.set_param(key, value)

    def crease_look(self, i):
        r = self.cur(); name = self.e_look.itemText(i)
        if r is None or name not in LCR.LOOKS: return
        r.update(LCR.params(name)); r["c_look"] = name; self.select_region(self.list.currentRow()); self.preview_timer.start()

    def quick_start(self, i):
        name = self.quick.itemText(i); self.quick.setCurrentIndex(0)
        if i == 0: return
        q = {"Painted tips": [("lekku", dict(name="Tips", a0=45.0, to_tip=True, feather=1.5))],
             "Root bands": [("lekku", dict(name="Band", a0=17.0, a1=19.0, feather=0.3)), ("lekku", dict(name="Band", a0=21.0, a1=22.0, feather=0.3))],
             "Freckles": [("lekku", dict(name="Freckles", a0=14.0, a1=45.0, around="outer", width=9.0, fill="speckles", density=0.8, dot=0.25, feather=3.0, mirror=False)),
                          ("scalp", dict(name="Freckles", reach=5.0, fill="speckles", density=0.8, dot=0.25, feather=2.0, mirror=False))],
             "Two-tone (left lekku)": [("lekku", dict(name="Two-tone", side="left", a0=14.0, to_tip=True, feather=0.4)), ("scalp", dict(name="Two-tone", side="left", reach=6.0, feather=1.5))],
             "Stripe down the back": [("lekku", dict(name="Stripe", a0=14.0, to_tip=True, around="stripe", width=1.5, offset=0.0, feather=0.4)),
                                      ("scalp", dict(name="Stripe", reach=3.0, fill="lines", period=34.0, duty=0.05, feather=0.4))],
             "Rings": [("lekku", dict(name="Rings", a0=25.0, to_tip=True, fill="rings", period=6.0, duty=0.35, feather=0.4))],
             "Scalp blush": [("scalp", dict(name="Blush", reach=6.0, feather=4.0, strength=0.7))],
             "Creases": [("lekku", dict(name="Creases", a0=MK.A_START, to_tip=True, fill="creases", feather=0.0, c_look="Subtle", **LCR.params("Subtle")))]}[name]
        for kind, kw in q: self.add_region(kind, **kw)
        self.say("Added '%s': select a region in the list to change it." % name)

    # ------------------------------------------------------------------ picking and the brush
    def brushing(self): return self.b_mode.currentIndex() > 0

    def brush_mode(self, i):
        self.arm = None; self.view.brush_units = self.b_size.value() if i > 0 else 0.25
        self.say(["Left click picks (with the Pick buttons).", "Brush: paint with the left button on the lekku.", "Eraser: erase with the left button on the lekku."][i])

    def arm_pick(self, what):
        if self.cur() is None: return
        self.arm = what; self.view.brush_units = 0.25
        self.say({"a0": "Click on the lekku where the band STARTS.", "a1": "Click on the lekku where the band ENDS.", "offset": "Click on the lekku where the stripe runs.",
                  "reach": "Click on the scalp where the region should reach up to."}[what])

    def on_hit(self, h):
        part, tri, bary, point = h
        if self.layer is None or part != "marks": return
        uv = MK.uv_at(self.layer, tri, bary); w = MK.where(uv)
        if self.arm:
            what = self.arm; self.arm = None; self.view.brush_units = self.b_size.value() if self.brushing() else 0.25
            r = self.cur()
            if r is None: return
            if what in ("a0", "a1", "offset") and w[0] != "lekku":
                if what == "a0": r["a0"] = MK.A_START; self.say("That is the scalp: the band starts at the roots.")
                else: self.say("That is the scalp, not a lekku: press Pick and click on a lekku."); return
            elif what == "a0": r["a0"] = round(w[2] * 2) / 2
            elif what == "a1": r["a1"] = round(w[2] * 2) / 2; r["to_tip"] = False
            elif what == "offset": r["offset"] = round(w[3] * 4) / 4
            elif what == "reach":
                if w[0] != "scalp": r["reach"] = 0.0; self.say("That is a lekku: the scalp region was set to the roots only.")
                else: r["reach"] = round(max(0.0, w[1]) * 4) / 4
            if what == "a0" and r["a0"] >= r["a1"]: r["a1"] = min(MK.A_END, r["a0"] + 4.0)                 # a start past the end moves the end along
            if what == "a1" and r["a1"] < r["a0"]: r["a0"], r["a1"] = r["a1"], r["a0"]
            self.select_region(self.list.currentRow()); self.set_param("on", r.get("on", True))
            if what == "a0" and not r["to_tip"]: self.say("Start set (%.1f). Now press Pick next to To, or tick 'to the tip'." % r["a0"])
            return
        if not self.brushing():
            if w[0] == "lekku": self.say("%s lekku: %.1f units from the top of the head, %.1f units from the middle of the outer side." % ("Left" if w[1] < 0 else "Right", w[2], w[3]))
            else: self.say("Scalp: %.1f units above the lekku roots." % w[1])
            return
        erase = self.b_mode.currentIndex() == 2
        if self.paint is None: self.paint = np.zeros((MK.TEX_H, MK.TEX_W), np.uint8)
        if self.erase is None: self.erase = np.zeros((MK.TEX_H, MK.TEX_W), np.uint8)
        tgt, oth = (self.erase, self.paint) if erase else (self.paint, self.erase)
        rad = MK.brush_px(self.layer, tri, self.b_size.value()); hard = self.b_hard.value()        # the same size on the head anywhere (local texel density)
        pts = [uv]; pt = np.asarray(point, float)
        if self.last_uv is not None:                                              # fill the gap from the last dab: the view sends hits about half a brush circle
            d = np.hypot((uv[0] - self.last_uv[0]) * MK.TEX_W, (uv[1] - self.last_uv[1]) * MK.TEX_H)   # apart along the mouse path; not across the
            near = self.last_pt is not None and np.linalg.norm(pt - self.last_pt) < 2.5 * self.b_size.value()   # silhouette, the other lekku or the hidden seam
            if 0 < d < rad * 8 and near: n = int(d / max(1.0, rad / 3)); pts = [self.last_uv + (uv - self.last_uv) * (k + 1) / (n + 1) for k in range(n)] + [uv]
        for p in pts: MK.stamp(tgt, p, rad, hard, 255, oth)
        self.last_uv = uv; self.last_pt = pt
        if not self.stroke_timer.isActive(): self.stroke_timer.start()            # the redraw is the slow part: once per 40 ms, not per hit

    def on_stroke_end(self):
        self.last_uv = self.last_pt = None
        if self.stroke_timer.isActive(): self.stroke_timer.stop(); self.update_preview(False)   # the last dabs now; the sharp version half a second later

    def clear_brush(self):
        self.paint = self.erase = None; self.preview_timer.start()

    # ------------------------------------------------------------------ picture
    def import_picture(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import picture", os.path.dirname(self.pic_path or ""), "Pictures (*.png *.dds *.tga *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not p: return
        self.pic_path = p; self.reload_picture()

    def reload_picture(self):
        if not self.pic_path: return
        try: self.picture, note = MK.picture_mask(self.pic_path, ("auto", "alpha", "brightness")[self.p_use.currentIndex()], self.p_inv.isChecked())
        except Exception as exc: QMessageBox.warning(self, TITLE, "Could not read the picture:\n%s" % exc); return
        self.p_info.setText("%s: %s." % (os.path.basename(self.pic_path), note))
        if not self.x_name.text(): self.x_name.setText(os.path.splitext(os.path.basename(self.pic_path))[0])
        self.preview_timer.start()

    def remove_picture(self):
        self.picture = None; self.pic_path = None; self.p_info.setText("No picture."); self.preview_timer.start()

    def save_guide(self):
        if self.layer is None: return
        p, _ = QFileDialog.getSaveFileName(self, "Save painting guide", "Lekku markings guide - %s.png" % self.style, "PNG (*.png)")
        if not p: return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            m = MK.compose(self.regions, picture=self.picture, paint=self.paint, erase=self.erase); MK.outline(self.layer, p, m)
            from PIL import Image
            mp = os.path.splitext(p)[0] + " - marking.png"; Image.fromarray((m * 255 + 0.5).astype(np.uint8)).save(mp)
        finally: QApplication.restoreOverrideCursor()
        self.say("Saved %s (the layout: blue = this style, red = the junction, do not paint there; black = the current marking) and %s (the marking alone, white "
                 "on black). Paint white on black at 1024 x 4096 and bring it back with Import picture." % (os.path.basename(p), os.path.basename(mp)))

    # ------------------------------------------------------------------ colour, designs, export
    def _colour_btn(self):
        c = self.colour; self.c_btn.setStyleSheet("QPushButton { background: %s; color: %s; }" % (c.name(), "#000" if c.lightness() > 140 else "#fff"))

    def pick_colour(self):
        c = QColorDialog.getColor(self.colour, self, "Preview colour")
        if c.isValid(): self.colour = c; self._colour_btn(); self.preview_timer.start()

    def new_design(self):
        if (self.regions or self.picture is not None or self.paint is not None) and QMessageBox.question(self, TITLE, "Start a new marking (the current one is not saved)?") != QMessageBox.Yes: return
        self.regions = []; self.picture = self.paint = self.erase = None; self.pic_path = None; self.design_path = None; self.p_info.setText("No picture.")
        self.x_name.clear(); self.refresh_list(-1); self.update_preview()

    def save_design(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save design", self.design_path or (self.x_name.text() or "Lekku marking") + ".json", "Lekku marking design (*.json)")
        if not p: return
        MK.save_design(p, self.regions, self.picture, self.paint, self.erase, extra=dict(name=self.x_name.text(), pack=self.x_pack.currentText(), colour=self.colour.name()))
        self.design_path = p; self.say("Saved " + p)

    def open_design(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open design", os.path.dirname(self.design_path or ""), "Lekku marking design (*.json)")
        if not p: return
        try: self.regions, self.picture, self.paint, self.erase, extra = MK.load_design(p)
        except Exception as exc: QMessageBox.warning(self, TITLE, "Could not open the design:\n%s" % exc); return
        self.design_path = p; self.x_name.setText(extra.get("name", "")); self.x_pack.setEditText(extra.get("pack", "") or self.x_pack.currentText())
        if extra.get("colour"): self.colour = QColor(extra["colour"]); self._colour_btn()
        self.p_info.setText("Picture from the design." if self.picture is not None else "No picture."); self.refresh_list(0 if self.regions else -1); self.update_preview()

    def pick_out(self):
        p = QFileDialog.getExistingDirectory(self, "Mod folder for the marking", self.x_out.text())
        if p: self.x_out.setText(p); self.fill_packs()

    def fill_packs(self):
        cur = self.x_pack.currentText(); self.x_pack.clear(); packs = MK.list_packs(self.x_out.text()) if self.x_out.text() else []
        self.x_pack.addItems(packs or ["My Markings"]); self.x_pack.setEditText(cur or (packs[0] if packs else "My Markings"))

    def export(self):
        out = self.x_out.text().strip()
        if not out: QMessageBox.information(self, TITLE, "Choose the mod folder first."); return
        sc = self.x_size.currentData()                                                   # regions drawn at the export size itself (sharp at double size)
        m = MK.compose(self.regions, int(MK.TEX_W * sc), int(MK.TEX_H * sc), picture=self.picture, paint=self.paint, erase=self.erase)
        pack, name = self.x_pack.currentText().strip(), self.x_name.text().strip()
        target = os.path.join(out, MK.PACKS, MK.safe_name(pack), MK.safe_name(name) + ".dds")
        if os.path.exists(target) and QMessageBox.question(self, TITLE, "%s already exists. Replace it?" % target) != QMessageBox.Yes: return
        QApplication.setOverrideCursor(Qt.WaitCursor); self.x_info.setText("exporting …"); QApplication.processEvents()
        relief = None; W_, H_ = int(MK.TEX_W * sc), int(MK.TEX_H * sc)
        h = MK.compose_height(self.regions, W_, H_, erase=self.erase) if self.x_relief.isChecked() else None
        if h is not None:
            relief = {}
            for sx in ("female", "male"):
                base = MK.layer_normal_rgba(self.owner.cfg, sx, (W_, H_), self.setup())
                if base is not None: relief[sx] = LCR.add_relief(base, h)
        try: files = MK.export(m, out, pack, name, log=lambda s: None, scale=self.x_size.currentData(), relief=relief)
        except Exception as exc:
            QApplication.restoreOverrideCursor(); self.x_info.setText(""); QMessageBox.warning(self, TITLE, str(exc)); return
        QApplication.restoreOverrideCursor(); self.fill_packs()
        self.x_info.setText("Exported '%s: %s' (%d files) to %s. Install / enable that folder as a mod (after Twi'lek Race 2.0); in game it is in the Lekku "
                            "Layer pattern sliders as '%s: %s'." % (MK.safe_name(pack), MK.safe_name(name), len(files), os.path.dirname(files[0]), MK.safe_name(pack), MK.safe_name(name)))
        try: self.owner.log("Lekku marking exported: " + files[0])
        except Exception: pass
